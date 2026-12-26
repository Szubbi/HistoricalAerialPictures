
from __future__ import annotations

from datetime import datetime
from typing import Optional, Tuple

import cv2
import geopandas as gpd
import numpy as np
import rasterio
import torch
from rasterio.features import shapes
from rasterio.transform import array_bounds
from rasterio.windows import from_bounds
from scipy.ndimage import distance_transform_edt, gaussian_filter
from shapely import geometry
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from util import *


def _clip_window(win, width: int, height: int):
    row_off = max(0, int(np.floor(win.row_off)))
    col_off = max(0, int(np.floor(win.col_off)))
    row_end = min(height, int(np.ceil(win.row_off + win.height)))
    col_end = min(width, int(np.ceil(win.col_off + win.width)))
    return row_off, row_end, col_off, col_end


def _mask_to_full_window(mask: np.ndarray, patch_transform, full_transform, full_width: int, full_height: int):
    h, w = mask.shape[:2]
    left, bottom, right, top = array_bounds(h, w, patch_transform)
    raw_win = from_bounds(left, bottom, right, top, transform=full_transform)
    row0, row1, col0, col1 = _clip_window(raw_win, full_width, full_height)

    out_h = row1 - row0
    out_w = col1 - col0
    if out_h <= 0 or out_w <= 0:
        return None, None

    if mask.shape != (out_h, out_w):
        mask = cv2.resize(mask.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_LINEAR)

    return (row0, row1, col0, col1), mask


def _make_center_weight(h: int, w: int, power: float = 1.5, min_weight: float = 0.15) -> np.ndarray:
    """
    Higher weights in the patch center, lower near patch borders.
    Helps reduce seams and cut buildings near overlap boundaries.
    """
    yy, xx = np.mgrid[0:h, 0:w]
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    dy = np.abs(yy - cy) / max(cy, 1.0)
    dx = np.abs(xx - cx) / max(cx, 1.0)
    d = np.maximum(dx, dy)
    weight = (1.0 - d) ** power
    weight = np.clip(weight, min_weight, 1.0).astype(np.float32)
    return weight


def _separate_instances_watershed(
    binary: np.ndarray,
    min_distance: int = 7,
    footprint_size: int = 9,
    distance_sigma: float = 0.0,
    erode_kernel: int = 0,
) -> np.ndarray:
    """
    Splits merged building blobs into likely building instances.
    Returns an integer label raster (0 = background).
    """
    if binary.dtype != np.uint8:
        binary = binary.astype(np.uint8)

    if erode_kernel and erode_kernel > 1:
        kernel = np.ones((erode_kernel, erode_kernel), np.uint8)
        binary = cv2.erode(binary, kernel, iterations=1)
        binary = cv2.dilate(binary, kernel, iterations=1)

    if binary.max() == 0:
        return np.zeros_like(binary, dtype=np.int32)

    dist = distance_transform_edt(binary)
    if distance_sigma and distance_sigma > 0:
        dist = gaussian_filter(dist, sigma=distance_sigma)

    footprint = np.ones((footprint_size, footprint_size), dtype=bool)
    coords = peak_local_max(
        dist,
        min_distance=min_distance,
        footprint=footprint,
        labels=binary,
        exclude_border=False,
    )

    markers = np.zeros(binary.shape, dtype=np.int32)

    if len(coords) == 0:
        # fallback: connected components without splitting
        _, labels = cv2.connectedComponents(binary.astype(np.uint8))
        return labels.astype(np.int32)

    for i, (r, c) in enumerate(coords, start=1):
        markers[r, c] = i

    labels = watershed(-dist, markers, mask=binary.astype(bool))
    return labels.astype(np.int32)


def postprocess_building_masks_raster_watershed(
    src_img,
    model,
    mask_threshold: float,
    patch_size: int,
    overlap_ratio: float,
    min_area: Optional[float] = None,
    blend_mode: str = "max",
    final_threshold: Optional[float] = None,
    opening_kernel: int = 0,
    use_center_weight: bool = True,
    center_weight_power: float = 1.5,
    watershed_min_distance: int = 7,
    watershed_footprint_size: int = 9,
    watershed_distance_sigma: float = 1.0,
    watershed_erode_kernel: int = 0,
) -> gpd.GeoDataFrame:
    """
    Raster-based postprocessing with watershed instance separation.

    Pipeline
    --------
    1. Run inference patch-by-patch
    2. Write each instance probability mask into a full-size raster mosaic
    3. Blend overlaps ('max' or weighted 'mean')
    4. Threshold once on the full mosaic
    5. Split touching buildings by watershed on the distance map
    6. Polygonize each separated label

    Notes
    -----
    - 'max' usually preserves building edges better.
    - 'mean' can smooth seams, especially with center weighting.
    - watershed_* parameters control how aggressively dense blocks are split.
    """
    if final_threshold is None:
        final_threshold = mask_threshold

    if blend_mode not in {"max", "mean"}:
        raise ValueError("blend_mode must be 'max' or 'mean'.")

    start_time = datetime.now()

    with rasterio.open(src_img) as src:
        full_height = src.height
        full_width = src.width
        full_transform = src.transform
        crs = src.crs

    if crs is None:
        raise ValueError("Source raster has no CRS.")

    mosaic = np.zeros((full_height, full_width), dtype=np.float32)
    weight_sum = np.zeros((full_height, full_width), dtype=np.float32)

    patches = split_geotiff_to_patches(src_img, patch_size, overlap_ratio)

    for idx, (image, patch_transform) in enumerate(patches):
        print_progress_bar(idx + 1, len(patches), prefix=f'Patch: {idx + 1}')
        img = load_image(image)
        if hasattr(img, 'to'):
            img = img.to(next(model.parameters()).device)

        with torch.no_grad():
            prediction = model(img)

        n_det = len(prediction[0]['scores'])
        for i in range(n_det):
            score = float(prediction[0]['scores'][i].item())
            if score <= 0:
                continue

            mask_prob = prediction[0]['masks'][i, 0].detach().cpu().numpy().astype(np.float32)

            win, mask_fullres = _mask_to_full_window(
                mask_prob,
                patch_transform,
                full_transform,
                full_width,
                full_height,
            )
            if win is None:
                continue

            row0, row1, col0, col1 = win
            out_h = row1 - row0
            out_w = col1 - col0

            if use_center_weight:
                center_weight = _make_center_weight(
                    out_h,
                    out_w,
                    power=center_weight_power,
                )
            else:
                center_weight = np.ones((out_h, out_w), dtype=np.float32)

            weighted_mask = mask_fullres * score * center_weight

            if blend_mode == 'max':
                mosaic[row0:row1, col0:col1] = np.maximum(
                    mosaic[row0:row1, col0:col1],
                    weighted_mask
                )
            else:
                mosaic[row0:row1, col0:col1] += weighted_mask
                weight_sum[row0:row1, col0:col1] += center_weight * (mask_fullres > 0).astype(np.float32)

    if blend_mode == 'mean':
        valid = weight_sum > 0
        mosaic[valid] = mosaic[valid] / weight_sum[valid]

    binary = (mosaic >= final_threshold).astype(np.uint8)

    if opening_kernel and opening_kernel > 1:
        kernel = np.ones((opening_kernel, opening_kernel), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    labels = _separate_instances_watershed(
        binary,
        min_distance=watershed_min_distance,
        footprint_size=watershed_footprint_size,
        distance_sigma=watershed_distance_sigma,
        erode_kernel=watershed_erode_kernel,
    )

    features = []
    for shp, value in shapes(labels.astype(np.int32), mask=(labels > 0), transform=full_transform):
        if int(value) <= 0:
            continue

        geom = geometry.shape(shp)
        if geom.is_empty:
            continue

        geom = geom.buffer(0)
        if geom.is_empty:
            continue

        if min_area is not None and geom.area < min_area:
            continue

        features.append({
            'label_id': int(value),
            'score': 1.0,
            'geometry': geom,
        })

    results = gpd.GeoDataFrame(features, geometry='geometry', crs=crs)
    elapsed = datetime.now() - start_time
    print(f"Raster watershed postprocessing finished in {elapsed}.")
    return results
