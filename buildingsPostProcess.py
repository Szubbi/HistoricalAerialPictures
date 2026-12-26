from __future__ import annotations
from typing import Optional

import geopandas as gpd
import pandas as pd
import cv2
import torch

import numpy as np
import rasterio
from datetime import datetime
from rasterio.features import shapes
from rasterio.transform import array_bounds
from rasterio.windows import from_bounds
from shapely import geometry
from shapely.ops import unary_union
from util import split_geotiff_to_patches, print_progress_bar, load_image


def _clip_window(win, width: int, height: int):
    row_off = max(0, int(round(win.row_off)))
    col_off = max(0, int(round(win.col_off)))
    row_end = min(height, int(round(win.row_off + win.height)))
    col_end = min(width, int(round(win.col_off + win.width)))
    return row_off, row_end, col_off, col_end


def _mask_to_full_window(mask: np.ndarray, patch_transform, full_transform, full_width: int, full_height: int):
    """
    Computes the pixel window in the full raster where a patch-sized mask should be written.
    Returns clipped (row0, row1, col0, col1) and a resized mask that matches that window.
    """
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


def postprocess_building_masks_raster(
    src_img,
    model,
    mask_threshold: float,
    patch_size: int,
    overlap_ratio: float,
    min_area: Optional[float] = None,
    blend_mode: str = "max",
    final_threshold: Optional[float] = None,
    opening_kernel: int = 0,
):
    """
    Simple raster-based postprocessing for patch-based building instance masks.

    Idea:
    1. Run inference patch-by-patch.
    2. Project each instance probability mask back into the full raster.
    3. Blend overlapping patch masks in raster space (max/mean).
    4. Threshold only once on the full mosaic.
    5. Polygonize the final raster mask.

    This usually reduces:
    - cut buildings on patch borders,
    - duplicated polygons in overlap areas.

    Requirements:
    - split_geotiff_to_patches
    - load_image
    - print_progress_bar
    must already exist in the runtime.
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
    if blend_mode == "mean":
        counter = np.zeros((full_height, full_width), dtype=np.float32)
    else:
        counter = None

    patches = split_geotiff_to_patches(src_img, patch_size, overlap_ratio)

    for idx, (image, patch_transform) in enumerate(patches):
        print_progress_bar(idx + 1, len(patches), prefix=f'Patch: {idx + 1}')
        img = load_image(image)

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
            region = mosaic[row0:row1, col0:col1]

            # Weight mask by detection confidence so weak duplicates have less effect.
            weighted_mask = mask_fullres * score

            if blend_mode == "max":
                mosaic[row0:row1, col0:col1] = np.maximum(region, weighted_mask)
            else:
                mosaic[row0:row1, col0:col1] += weighted_mask
                counter[row0:row1, col0:col1] += (mask_fullres > 0).astype(np.float32)

    if blend_mode == "mean":
        valid = counter > 0
        mosaic[valid] = mosaic[valid] / counter[valid]

    binary = (mosaic >= final_threshold).astype(np.uint8)

    if opening_kernel and opening_kernel > 1:
        kernel = np.ones((opening_kernel, opening_kernel), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    features = []
    for shp, value in shapes(binary, mask=binary.astype(bool), transform=full_transform):
        if value != 1:
            continue
        geom = geometry.shape(shp)
        if geom.is_empty:
            continue
        geom = geom.buffer(0)
        if geom.is_empty:
            continue
        if min_area is not None and geom.area < min_area:
            continue
        features.append({"score": 1.0, "geometry": geom})

    results = gpd.GeoDataFrame(features, geometry='geometry', crs=crs)
    elapsed = datetime.now() - start_time
    print(f"Raster postprocessing finished in {elapsed}.")
    return results


# Check if the geometry is valid first
def _safe_make_valid(geom):
    if geom is None or geom.is_empty:
        return geom
    try:
        return geom.buffer(0)
    except Exception:
        return geom


def _greedy_iou_nms(gdf: gpd.GeoDataFrame, iou_threshold: float = 0.3) -> gpd.GeoDataFrame:
    """
    Removes duplicated/overlapping detections caused by patch overlap.
    Keeps the geometry with the highest score when IoU > iou_threshold.

    Expected input columns:
      - geometry
      - score
    """
    if gdf.empty:
        return gdf.copy()

    gdf = gdf.sort_values('score', ascending=False).copy()
    sindex = gdf.sindex
    kept_idx = []
    suppressed = set()

    for idx, row in gdf.iterrows():
        if idx in suppressed:
            continue

        kept_idx.append(idx)
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue

        candidate_ids = list(sindex.intersection(geom.bounds))
        candidate_ids = [cid for cid in candidate_ids if cid != idx and cid not in suppressed]

        for cid in candidate_ids:
            other = gdf.loc[cid, 'geometry']
            if other is None or other.is_empty:
                continue

            inter_area = geom.intersection(other).area
            if inter_area <= 0:
                continue

            union_area = geom.union(other).area
            if union_area <= 0:
                continue

            iou = inter_area / union_area
            if iou >= iou_threshold:
                suppressed.add(cid)

    return gdf.loc[kept_idx].sort_index().copy()


def postprocess_building_masks(
    detections_gdf: gpd.GeoDataFrame,
    min_area: Optional[float] = None,
    iou_threshold: float = 0.3,
    dissolve_overlaps: bool = False,
    simplify_tolerance: Optional[float] = None,
    keep_largest_part: bool = True,
) -> gpd.GeoDataFrame:
    """
    Postprocessing rewritten to match the output of `detect_georeferenced_buildings`.

    Input:
        GeoDataFrame returned by `detect_georeferenced_buildings`, with columns:
          - score
          - geometry

    Steps:
      1. removes empty / invalid geometries
      2. explodes multipart polygons
      3. optionally removes tiny polygons (min_area)
      4. removes duplicate detections from overlapping patches using IoU NMS
      5. optionally dissolves touching/overlapping polygons into single footprints
      6. optionally simplifies geometry
    """
    if detections_gdf is None or len(detections_gdf) == 0:
        return gpd.GeoDataFrame(columns=['score', 'geometry'], geometry='geometry', crs=getattr(detections_gdf, 'crs', None))

    if 'geometry' not in detections_gdf.columns:
        raise ValueError("Input GeoDataFrame must contain a 'geometry' column.")

    if 'score' not in detections_gdf.columns:
        raise ValueError("Input GeoDataFrame must contain a 'score' column.")

    gdf = detections_gdf.copy()
    gdf = gdf[~gdf.geometry.isna()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()
    gdf['geometry'] = gdf.geometry.apply(_safe_make_valid)
    gdf = gdf[~gdf.geometry.is_empty].copy()

    # Split MultiPolygons into separate rows so each footprint is handled individually.
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)

    if keep_largest_part:
        gdf['geometry'] = gdf.geometry.apply(
            lambda geom: max(geom.geoms, key=lambda g: g.area) if hasattr(geom, 'geoms') else geom
        )

    if min_area is not None:
        gdf = gdf[gdf.geometry.area >= min_area].copy()
        
    gdf = gdf.reset_index(drop=True)
    gdf = _greedy_iou_nms(gdf, iou_threshold=iou_threshold)

    if dissolve_overlaps and not gdf.empty:
        merged = unary_union(gdf.geometry.tolist())
        dissolved = gpd.GeoDataFrame(geometry=[merged], crs=gdf.crs).explode(index_parts=False).reset_index(drop=True)
        dissolved['geometry'] = dissolved.geometry.apply(_safe_make_valid)

        # assign score as max score of all original detections intersecting dissolved footprint
        scores = []
        for geom in dissolved.geometry:
            overlaps = gdf[gdf.intersects(geom)]
            scores.append(overlaps['score'].max() if not overlaps.empty else None)

        gdf = dissolved
        gdf['score'] = scores
        gdf = gdf[['score', 'geometry']]

    if simplify_tolerance is not None and simplify_tolerance > 0:
        gdf['geometry'] = gdf.geometry.simplify(simplify_tolerance, preserve_topology=True)
        gdf['geometry'] = gdf.geometry.apply(_safe_make_valid)
        gdf = gdf[~gdf.geometry.is_empty].copy()

    return gdf.reset_index(drop=True)


if __name__ == "__main__":
    pass
