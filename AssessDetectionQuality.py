import argparse
import json

import geopandas as gpd
import pandas as pd
from shapely.ops import unary_union


def evaluate_detections(
    detections: gpd.GeoDataFrame,
    ground_truth: gpd.GeoDataFrame,
    minimum_gt_coverage: float = 0.65,
    gt_id_column: str | None = None,
) -> gpd.GeoDataFrame:
    """Add TP status, intersecting GT IDs and coverage percentages, and IoU.

    ``gt_ids`` and ``overlap_pct`` are JSON arrays aligned by position. Coverage
    is the percentage of each individual GT polygon covered by the detection.
    IoU compares each detection with the union of all GT polygons it intersects.
    """
    if not 0 <= minimum_gt_coverage <= 1:
        raise ValueError("minimum_gt_coverage must be between 0 and 1.")
    if detections.crs is None or ground_truth.crs is None:
        raise ValueError("Both input layers must have a defined CRS.")
    if "geometry" not in detections or "geometry" not in ground_truth:
        raise ValueError("Both input layers must have a geometry column.")

    results = detections.copy()
    if ground_truth.crs != detections.crs:
        ground_truth = ground_truth.to_crs(detections.crs)
    if not results.crs.is_projected:
        raise ValueError("Input layers must use a projected CRS for area calculations.")
    if gt_id_column is not None and gt_id_column not in ground_truth.columns:
        raise ValueError(f"Ground-truth ID column {gt_id_column!r} does not exist.")

    gt_geometries = ground_truth.geometry.tolist()
    gt_areas = []
    for position, geom in enumerate(gt_geometries):
        if geom is None or geom.is_empty or not geom.is_valid:
            raise ValueError(f"Ground-truth geometry at row {position} is empty or invalid.")
        if geom.geom_type not in ("Polygon", "MultiPolygon") or geom.area <= 0:
            raise ValueError(f"Ground-truth geometry at row {position} must have positive polygon area.")
        gt_areas.append(geom.area)

    detection_geometries = results.geometry.tolist()
    for position, geom in enumerate(detection_geometries):
        if geom is not None and not geom.is_empty and not geom.is_valid:
            raise ValueError(f"Detection geometry at row {position} is invalid.")
        if geom is not None and not geom.is_empty and (
            geom.geom_type not in ("Polygon", "MultiPolygon") or geom.area <= 0
        ):
            raise ValueError(f"Detection geometry at row {position} must have positive polygon area.")

    spatial_index = ground_truth.sindex if gt_geometries else None
    gt_ids = ground_truth.index.tolist()
    if gt_id_column is not None:
        gt_ids = [
            value if pd.notna(value) else ground_truth.index[position]
            for position, value in enumerate(ground_truth[gt_id_column].tolist())
        ]
    true_positives = []
    matched_gt_ids = []
    overlap_percentages = []
    iou_scores = []

    for detection in detection_geometries:
        intersections = []
        if detection is not None and not detection.is_empty and spatial_index is not None:
            candidate_positions = sorted(spatial_index.intersection(detection.bounds))
            for position in candidate_positions:
                gt_geometry = gt_geometries[position]
                if not detection.intersects(gt_geometry):
                    continue
                overlap_area = detection.intersection(gt_geometry).area
                if overlap_area > 0:
                    intersections.append((position, overlap_area))

        coverages = [
            overlap_area / gt_areas[position]
            for position, overlap_area in intersections
        ]
        true_positives.append(any(value >= minimum_gt_coverage for value in coverages))
        matched_gt_ids.append(
            json.dumps([str(gt_ids[position]) for position, _ in intersections])
        )
        overlap_percentages.append(
            json.dumps([round(value * 100, 6) for value in coverages])
        )

        if not intersections or detection is None or detection.is_empty:
            iou_scores.append(0.0)
            continue

        merged_gt = unary_union(
            [gt_geometries[position] for position, _ in intersections]
        )
        intersection_area = detection.intersection(merged_gt).area
        union_area = detection.union(merged_gt).area
        iou_scores.append(intersection_area / union_area if union_area > 0 else 0.0)

    results["true_positive"] = true_positives
    results["gt_ids"] = matched_gt_ids
    results["overlap_pct"] = overlap_percentages
    results["iou"] = iou_scores
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate polygon detections against ground-truth polygons."
    )
    parser.add_argument("detections", help="Input detections GeoPackage path.")
    parser.add_argument("detections_layer", help="Detections layer name.")
    parser.add_argument("ground_truth", help="Input ground-truth GeoPackage path.")
    parser.add_argument("ground_truth_layer", help="Ground-truth layer name.")
    parser.add_argument("output", help="Output GeoPackage path.")
    parser.add_argument("--output-layer", default="detection_quality")
    parser.add_argument(
        "--minimum-gt-coverage",
        type=float,
        default=0.65,
        help="Minimum fraction of an individual GT polygon covered (default: 0.65).",
    )
    parser.add_argument(
        "--gt-id-column",
        help="Ground-truth ID field; defaults to the feature index.",
    )
    args = parser.parse_args()

    detections = gpd.read_file(args.detections, layer=args.detections_layer)
    ground_truth = gpd.read_file(args.ground_truth, layer=args.ground_truth_layer)
    results = evaluate_detections(
        detections,
        ground_truth,
        minimum_gt_coverage=args.minimum_gt_coverage,
        gt_id_column=args.gt_id_column,
    )
    results.to_file(
        args.output,
        layer=args.output_layer,
        driver="GPKG",
        index=False,
    )


if __name__ == "__main__":
    main()
