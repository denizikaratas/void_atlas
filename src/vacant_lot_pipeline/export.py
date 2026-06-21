from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from .grid import GridCell, load_grid_cells


def _load_results(results_csv: Path) -> dict[int, dict[str, str]]:
    with results_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return {int(float(row["id"])): row for row in reader if row.get("id")}


def _parse_json_list(raw_value: str | None) -> list[str]:
    if not raw_value:
        return []
    try:
        value = json.loads(raw_value)
    except json.JSONDecodeError:
        return [raw_value]
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def _parse_json_object_list(raw_value: str | None) -> list[dict[str, object]]:
    if not raw_value:
        return []
    try:
        value = json.loads(raw_value)
    except json.JSONDecodeError:
        return []
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _safe_float(raw_value: str | None) -> float | None:
    if raw_value is None or raw_value == "":
        return None
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value):
        return None
    return value


def _safe_int(raw_value: str | None) -> int | None:
    parsed = _safe_float(raw_value)
    if parsed is None:
        return None
    return int(round(parsed))


def _resolve_point_geometry(cell: GridCell, result: dict[str, str]) -> tuple[float, float, str, str]:
    lon = _safe_float(result.get("detected_point_lon"))
    lat = _safe_float(result.get("detected_point_lat"))
    source = str(result.get("detected_point_source", "")).strip() or "bbox_center_fallback"
    note = str(result.get("detected_point_note", "")).strip()

    if lon is not None and lat is not None:
        return lon, lat, source, note

    x_px = _safe_float(result.get("detected_point_x_px"))
    y_px = _safe_float(result.get("detected_point_y_px"))
    image_width = _safe_int(result.get("image_width_px"))
    image_height = _safe_int(result.get("image_height_px"))
    if x_px is not None and y_px is not None and image_width and image_height:
        lon, lat = cell.bbox.pixel_to_lon_lat(x_px, y_px, image_width, image_height)
        note = note or "Point coordinates were reconstructed from AI pixel coordinates during export."
        return lon, lat, source or "ai_detected_pixel", note

    return (
        cell.bbox.center_lon,
        cell.bbox.center_lat,
        "bbox_center_fallback",
        note or "AI point was unavailable, so bbox center was exported.",
    )


def _cell_properties(cell: GridCell, result: dict[str, str] | None) -> dict[str, object]:
    properties: dict[str, object] = {
        "id": cell.cell_id,
        "fid": cell.fid,
        "row_index": cell.row_index,
        "col_index": cell.col_index,
    }

    if result is None:
        properties.update(
            {
                "classification": None,
                "is_void": None,
                "detection_count": None,
                "detections_json": [],
                "permeability": None,
                "confidence": None,
                "description": None,
                "void_subclasses": [],
                "detected_point_x_px": None,
                "detected_point_y_px": None,
                "detected_point_lon": None,
                "detected_point_lat": None,
                "detected_point_source": None,
                "detected_point_note": None,
            }
        )
        return properties

    point_lon = _safe_float(result.get("detected_point_lon"))
    point_lat = _safe_float(result.get("detected_point_lat"))
    properties.update(
        {
            "classification": result.get("classification"),
            "is_void": result.get("is_void"),
            "detection_count": _safe_int(result.get("detection_count")),
            "detections_json": _parse_json_object_list(result.get("detections_json")),
            "permeability": float(result["permeability"]) if result.get("permeability") else None,
            "confidence": float(result["confidence"]) if result.get("confidence") else None,
            "description": result.get("description"),
            "void_subclasses": _parse_json_list(result.get("void_subclasses")),
            "detected_point_x_px": _safe_float(result.get("detected_point_x_px")),
            "detected_point_y_px": _safe_float(result.get("detected_point_y_px")),
            "detected_point_lon": point_lon,
            "detected_point_lat": point_lat,
            "detected_point_source": result.get("detected_point_source"),
            "detected_point_note": result.get("detected_point_note"),
        }
    )
    return properties


def _polygon_feature(cell: GridCell, result: dict[str, str] | None) -> dict[str, object]:
    return {
        "type": "Feature",
        "properties": _cell_properties(cell, result),
        "geometry": {
            "type": "Polygon",
            "coordinates": [cell.bbox.as_polygon_ring()],
        },
    }


def _void_point_feature(cell: GridCell, result: dict[str, str]) -> dict[str, object]:
    properties = _cell_properties(cell, result)
    lon, lat, source, note = _resolve_point_geometry(cell, result)
    properties["feature_type"] = "void_point"
    properties["detected_point_lon"] = lon
    properties["detected_point_lat"] = lat
    properties["detected_point_source"] = source
    properties["detected_point_note"] = note
    return {
        "type": "Feature",
        "properties": properties,
        "geometry": {
            "type": "Point",
            "coordinates": [lon, lat],
        },
    }


def _void_detection_point_features(cell: GridCell, result: dict[str, str]) -> list[dict[str, object]]:
    features: list[dict[str, object]] = []
    detections = _parse_json_object_list(result.get("detections_json"))

    for detection in detections:
        lon = _safe_float(str(detection.get("detected_point_lon", "")) if detection.get("detected_point_lon") is not None else None)
        lat = _safe_float(str(detection.get("detected_point_lat", "")) if detection.get("detected_point_lat") is not None else None)

        if lon is None or lat is None:
            x_px = _safe_float(str(detection.get("detected_point_x_px", "")) if detection.get("detected_point_x_px") is not None else None)
            y_px = _safe_float(str(detection.get("detected_point_y_px", "")) if detection.get("detected_point_y_px") is not None else None)
            image_width = _safe_int(result.get("image_width_px"))
            image_height = _safe_int(result.get("image_height_px"))
            if x_px is None or y_px is None or not image_width or not image_height:
                continue
            lon, lat = cell.bbox.pixel_to_lon_lat(x_px, y_px, image_width, image_height)

        properties = _cell_properties(cell, result)
        properties.update(
            {
                "feature_type": "void_detection_point",
                "detection_index": _safe_int(str(detection.get("detection_index", "")) if detection.get("detection_index") is not None else None),
                "detection_classification": detection.get("classification"),
                "detection_void_subclasses": detection.get("void_subclasses", []),
                "detection_permeability": _safe_float(str(detection.get("permeability", "")) if detection.get("permeability") is not None else None),
                "detection_confidence": _safe_float(str(detection.get("confidence", "")) if detection.get("confidence") is not None else None),
                "detection_description": detection.get("description"),
                "detected_point_x_px": _safe_float(str(detection.get("detected_point_x_px", "")) if detection.get("detected_point_x_px") is not None else None),
                "detected_point_y_px": _safe_float(str(detection.get("detected_point_y_px", "")) if detection.get("detected_point_y_px") is not None else None),
                "detected_point_lon": lon,
                "detected_point_lat": lat,
                "detected_point_source": detection.get("detected_point_source"),
                "detected_point_note": detection.get("detected_point_note"),
            }
        )
        features.append(
            {
                "type": "Feature",
                "properties": properties,
                "geometry": {
                    "type": "Point",
                    "coordinates": [lon, lat],
                },
            }
        )

    return features


def _write_feature_collection(path: Path, features: list[dict[str, object]]) -> None:
    payload = {"type": "FeatureCollection", "features": features}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def export_geojson(grid_csv: Path, results_csv: Path, output_dir: Path) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    cells = load_grid_cells(grid_csv)
    results = _load_results(results_csv)

    all_cells: list[dict[str, object]] = []
    void_cells: list[dict[str, object]] = []
    void_points: list[dict[str, object]] = []
    void_detection_points: list[dict[str, object]] = []

    for cell in cells:
        result = results.get(cell.cell_id)
        polygon_feature = _polygon_feature(cell, result)
        all_cells.append(polygon_feature)

        if result and str(result.get("is_void", "")).strip().lower() == "yes":
            void_cells.append(polygon_feature)
            void_points.append(_void_point_feature(cell, result))
            void_detection_points.extend(_void_detection_point_features(cell, result))

    _write_feature_collection(output_dir / "all_cells.geojson", all_cells)
    _write_feature_collection(output_dir / "void_cells.geojson", void_cells)
    _write_feature_collection(output_dir / "void_points.geojson", void_points)
    _write_feature_collection(output_dir / "void_detection_points.geojson", void_detection_points)

    print(f"Exported {len(all_cells)} cell polygons")
    print(f"Exported {len(void_cells)} void polygons")
    print(f"Exported {len(void_points)} void points")
    print(f"Exported {len(void_detection_points)} per-detection void points")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export exact grid cells and AI results to GeoJSON.")
    parser.add_argument("--grid-csv", default="grid_3.csv", help="Path to the input grid CSV.")
    parser.add_argument("--results-csv", required=True, help="Path to the AI analysis CSV.")
    parser.add_argument("--output-dir", default="output/geojson", help="Where GeoJSON files will be written.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return export_geojson(
        grid_csv=Path(args.grid_csv).resolve(),
        results_csv=Path(args.results_csv).resolve(),
        output_dir=Path(args.output_dir).resolve(),
    )


if __name__ == "__main__":
    raise SystemExit(main())
