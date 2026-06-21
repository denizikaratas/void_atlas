from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import rasterio
from pyproj import CRS, Transformer
from rasterio.windows import Window, bounds as window_bounds, from_bounds
from shapely.geometry import box, mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform

from .grid import BBox, load_grid_cells, overall_bbox
from .spatial import utm_crs_for_lon_lat

ACTIVITY_DATA_SOURCE = "overture_place"
ACTIVITY_BUCKET_ASSIGNMENT = "single_bucket_priority"
ACTIVITY_BUCKET_PRIORITY = ("transit", "education", "health", "civic", "food", "shops")
ACTIVITY_BUCKET_LABELS: dict[str, set[str]] = {
    "food": {
        "eat_and_drink",
        "food_and_drink",
        "restaurant",
        "restaurant_chain",
        "casual_eatery",
        "cafe",
        "coffee_shop",
        "cafeteria",
        "tea_room",
        "bakery",
        "dessert_shop",
        "food_court",
        "food_stand",
        "food_truck",
        "bar",
        "pub",
        "ice_cream_shop",
        "gelato",
    },
    "shops": {
        "retail",
        "shopping",
        "store",
        "grocery_store",
        "specialty_grocery_store",
        "supermarket",
        "convenience_store",
        "department_store",
        "hardware_store",
        "home_improvement_store",
        "clothing_store",
        "shoe_store",
        "book_store",
        "electronics_store",
        "furniture_store",
        "gift_shop",
        "market_stall",
    },
    "education": {
        "education",
        "school",
        "preschool",
        "kindergarten",
        "childcare",
        "daycare",
        "elementary_school",
        "middle_school",
        "high_school",
        "charter_school",
        "public_school",
        "private_school",
        "religious_school",
        "montessori_school",
        "specialty_school",
        "school_district_offices",
        "college",
        "university",
        "community_college",
        "training_center",
        "art_school",
        "music_school",
        "language_school",
    },
    "civic": {
        "civic",
        "civic_and_social_organization",
        "community",
        "community_center",
        "library",
        "mosque",
        "religious_organization",
        "place_of_worship",
        "church",
        "synagogue",
        "temple",
        "public_market",
        "farmers_market",
        "flea_market",
        "holiday_market",
        "night_market",
        "market",
        "government_office",
        "post_office",
        "courthouse",
        "town_hall",
        "social_services_organization",
        "non_profit_organization",
    },
    "health": {
        "health_and_medical",
        "healthcare",
        "hospital",
        "childrens_hospital",
        "clinic",
        "walk_in_clinic",
        "urgent_care_clinic",
        "public_health_clinic",
        "community_health_center",
        "dialysis_clinic",
        "doctor",
        "dentist",
        "eye_care_clinic",
        "pharmacy",
        "drugstore",
        "clinical_laboratories",
        "medical_lab",
        "mental_health_service",
        "womens_health_clinic",
    },
    "transit": {
        "public_transport",
        "transportation",
        "station",
        "transit_station",
        "bus_station",
        "train_station",
        "metro_station",
        "subway_station",
        "light_rail_station",
        "light_rail_and_subway_stations",
        "tram_station",
        "ferry_terminal",
        "rail_station",
        "commuter_rail_station",
    },
}


def _load_points_layer(points_geojson: Path) -> gpd.GeoDataFrame:
    if not points_geojson.exists():
        raise RuntimeError(f"Points GeoJSON does not exist: {points_geojson}")

    if points_geojson.suffix.lower() in {".geojson", ".json"}:
        payload = json.loads(points_geojson.read_text(encoding="utf-8-sig"))
        if payload.get("type") != "FeatureCollection":
            raise RuntimeError(f"Points GeoJSON must be a FeatureCollection: {points_geojson}")

        records: list[dict[str, Any]] = []
        geometries: list[BaseGeometry | None] = []
        for feature in payload.get("features", []):
            records.append(dict(feature.get("properties") or {}))
            geometry_payload = feature.get("geometry")
            geometries.append(None if not geometry_payload else shape(geometry_payload))

        points = gpd.GeoDataFrame(records, geometry=geometries, crs="EPSG:4326")
    else:
        points = gpd.read_file(points_geojson)
        if points.crs is None:
            points = points.set_crs("EPSG:4326", allow_override=True)
        else:
            points = points.to_crs("EPSG:4326")

    if not points.empty:
        geom_types = {str(value) for value in points.geometry.geom_type if value}
        invalid = sorted(geom_type for geom_type in geom_types if geom_type != "Point")
        if invalid:
            raise RuntimeError(
                f"Points layer must contain only Point geometries. Found: {', '.join(invalid)}"
            )

    return points


def _network_cache_dir(output_dir: Path) -> Path:
    return output_dir / "cache" / "osmnx"


def _population_raster_name(path: Path) -> str:
    return path.name


def _population_weighting_method() -> str:
    return "area_weighted_overlap"


def _activity_data_source() -> str:
    return ACTIVITY_DATA_SOURCE


def _activity_bucket_assignment() -> str:
    return ACTIVITY_BUCKET_ASSIGNMENT


def _build_network_graph(
    study_bbox: BBox,
    *,
    network_buffer_m: float,
    cache_dir: Path,
) -> tuple[nx.MultiGraph, BBox]:
    expanded_bbox = study_bbox.expand_by_meters(network_buffer_m)

    ox.settings.use_cache = True
    ox.settings.cache_folder = str(cache_dir)
    ox.settings.log_console = False

    graph_directed = ox.graph_from_bbox(
        (expanded_bbox.west, expanded_bbox.south, expanded_bbox.east, expanded_bbox.north),
        network_type="walk",
        retain_all=True,
        truncate_by_edge=True,
    )
    ox.distance.add_edge_lengths(graph_directed)

    street_counts = ox.stats.count_streets_per_node(graph_directed)
    graph = ox.convert.to_undirected(graph_directed)
    ox.distance.add_edge_lengths(graph)

    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        raise RuntimeError("Walking network download returned an empty graph.")

    print(
        f"Walking network : {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges "
        f"within grid bbox + {network_buffer_m:g}m"
    )
    print("Betweenness     : computing exact edge betweenness centrality")
    betweenness = nx.edge_betweenness_centrality(graph, normalized=True, weight="length")

    nx.set_node_attributes(graph, dict(graph.degree()), "degree")
    nx.set_node_attributes(graph, street_counts, "street_count")
    for edge_key, score in betweenness.items():
        graph.edges[edge_key]["edge_betweenness"] = float(score)

    return graph, expanded_bbox


def _graph_to_gdfs(
    graph: nx.MultiGraph,
    *,
    projected_crs: str,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    nodes_wgs84, edges_wgs84 = ox.graph_to_gdfs(graph, nodes=True, edges=True)

    nodes_wgs84 = nodes_wgs84.reset_index()
    if "osmid" in nodes_wgs84.columns and "node_id" not in nodes_wgs84.columns:
        nodes_wgs84 = nodes_wgs84.rename(columns={"osmid": "node_id"})
    elif "index" in nodes_wgs84.columns and "node_id" not in nodes_wgs84.columns:
        nodes_wgs84 = nodes_wgs84.rename(columns={"index": "node_id"})

    edges_wgs84 = edges_wgs84.reset_index().rename(columns={"length": "length_m"})
    if "edge_betweenness" not in edges_wgs84.columns:
        edges_wgs84["edge_betweenness"] = 0.0
    else:
        edges_wgs84["edge_betweenness"] = edges_wgs84["edge_betweenness"].fillna(0.0).astype(float)

    nodes_projected = nodes_wgs84.to_crs(projected_crs)
    edges_projected = edges_wgs84.to_crs(projected_crs)
    return nodes_wgs84, edges_wgs84, nodes_projected, edges_projected


def _normalize_min_max(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.Series(dtype=float, index=series.index)

    values = series.astype(float)
    minimum = float(values.min())
    maximum = float(values.max())
    if math.isclose(minimum, maximum):
        return pd.Series(0.5, index=values.index, dtype=float)
    return (values - minimum) / (maximum - minimum)


def _buffer_file_label(buffer_m: float) -> str:
    if float(buffer_m).is_integer():
        return f"{int(buffer_m)}m"
    return f"{str(buffer_m).replace('.', '_')}m"


def _project_geometry(
    geometry: BaseGeometry,
    *,
    from_crs: Any,
    to_crs: Any,
) -> BaseGeometry:
    transformer = Transformer.from_crs(from_crs, to_crs, always_xy=True)
    return transform(transformer.transform, geometry)


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, pd.Series):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if pd.isna(value):
        return None
    return str(value)


def _csv_safe(value: Any) -> str | int | float | bool | None:
    cleaned = _json_safe(value)
    if cleaned is None or isinstance(cleaned, (str, int, float, bool)):
        return cleaned
    return json.dumps(cleaned, ensure_ascii=False)


def _write_geojson(path: Path, gdf: gpd.GeoDataFrame) -> None:
    features: list[dict[str, Any]] = []
    geometry_column = gdf.geometry.name
    for _, row in gdf.iterrows():
        geometry = row[geometry_column]
        properties = {
            column: _json_safe(row[column])
            for column in gdf.columns
            if column != geometry_column
        }
        features.append(
            {
                "type": "Feature",
                "properties": properties,
                "geometry": mapping(geometry) if geometry is not None and not geometry.is_empty else None,
            }
        )

    payload = {"type": "FeatureCollection", "features": features}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_csv(path: Path, points: gpd.GeoDataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    geometry_column = points.geometry.name

    for _, row in points.iterrows():
        record: dict[str, Any] = {
            column: _csv_safe(row[column])
            for column in points.columns
            if column != geometry_column
        }
        geometry = row[geometry_column]
        record["point_lon"] = None if geometry is None or geometry.is_empty else float(geometry.x)
        record["point_lat"] = None if geometry is None or geometry.is_empty else float(geometry.y)
        records.append(record)

    fieldnames = list(records[0].keys()) if records else [
        column for column in points.columns if column != geometry_column
    ] + ["point_lon", "point_lat"]

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)


def _score_buffers(
    points_wgs84: gpd.GeoDataFrame,
    nodes_projected: gpd.GeoDataFrame,
    edges_projected: gpd.GeoDataFrame,
    *,
    projected_crs: str,
    buffer_m: float,
    weight_density: float,
    weight_betweenness: float,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.DataFrame]:
    points_projected = points_wgs84.to_crs(projected_crs).copy()
    buffers_projected = points_projected.copy()
    buffers_projected["geometry"] = points_projected.geometry.buffer(buffer_m)

    buffer_area_m2 = buffers_projected.geometry.area.astype(float)
    buffer_area_ha = buffer_area_m2 / 10_000.0

    node_sindex = nodes_projected.sindex
    edge_sindex = edges_projected.sindex

    intersection_counts: list[int] = []
    intersection_density_per_ha: list[float] = []
    edges_in_buffer_count: list[int] = []
    mean_edge_betweenness: list[float] = []

    for buffer_geom, area_ha in zip(buffers_projected.geometry, buffer_area_ha, strict=True):
        if buffer_geom is None or buffer_geom.is_empty:
            intersection_counts.append(0)
            intersection_density_per_ha.append(0.0)
            edges_in_buffer_count.append(0)
            mean_edge_betweenness.append(0.0)
            continue

        node_hits = list(node_sindex.query(buffer_geom, predicate="intersects"))
        edge_hits = list(edge_sindex.query(buffer_geom, predicate="intersects"))

        intersection_count = len(node_hits)
        edge_count = len(edge_hits)
        mean_betweenness = 0.0 if edge_count == 0 else float(edges_projected.iloc[edge_hits]["edge_betweenness"].mean())

        intersection_counts.append(intersection_count)
        intersection_density_per_ha.append(0.0 if area_ha <= 0 else float(intersection_count) / float(area_ha))
        edges_in_buffer_count.append(edge_count)
        mean_edge_betweenness.append(mean_betweenness)

    metrics = pd.DataFrame(
        {
            "buffer_radius_m": float(buffer_m),
            "buffer_area_m2": buffer_area_m2,
            "buffer_area_ha": buffer_area_ha,
            "intersection_count": intersection_counts,
            "intersection_density_per_ha": intersection_density_per_ha,
            "edges_in_buffer_count": edges_in_buffer_count,
            "mean_edge_betweenness": mean_edge_betweenness,
        },
        index=points_wgs84.index,
    )

    metrics["intersection_density_score"] = _normalize_min_max(metrics["intersection_density_per_ha"])
    metrics["betweenness_score"] = _normalize_min_max(metrics["mean_edge_betweenness"])
    total_weight = weight_density + weight_betweenness
    metrics["weight_density"] = float(weight_density)
    metrics["weight_betweenness"] = float(weight_betweenness)
    metrics["accessibility_score"] = (
        (weight_density * metrics["intersection_density_score"])
        + (weight_betweenness * metrics["betweenness_score"])
    ) / total_weight

    points_scored = points_wgs84.copy()
    buffers_scored = buffers_projected.copy()
    for column in metrics.columns:
        points_scored[column] = metrics[column]
        buffers_scored[column] = metrics[column]

    return points_scored, buffers_scored.to_crs("EPSG:4326"), metrics


def _load_population_raster(path: Path) -> rasterio.io.DatasetReader:
    if not path.exists():
        raise RuntimeError(f"Population raster does not exist: {path}")

    raster = rasterio.open(path)
    if raster.crs is None:
        raster.close()
        raise RuntimeError(f"Population raster has no CRS: {path}")
    return raster


def _iter_raster_cell_contributions(
    *,
    raster: rasterio.io.DatasetReader,
    buffer_projected: BaseGeometry,
    projected_crs: str,
) -> tuple[float, int]:
    raster_crs = raster.crs
    raster_is_projected = CRS.from_user_input(raster_crs).is_projected

    if raster_is_projected:
        buffer_in_raster = _project_geometry(
            buffer_projected,
            from_crs=projected_crs,
            to_crs=raster_crs,
        )
        area_buffer = buffer_in_raster
    else:
        buffer_in_raster = _project_geometry(
            buffer_projected,
            from_crs=projected_crs,
            to_crs=raster_crs,
        )
        area_buffer = buffer_projected

    if buffer_in_raster.is_empty:
        return 0.0, 0

    min_x, min_y, max_x, max_y = buffer_in_raster.bounds
    window = from_bounds(min_x, min_y, max_x, max_y, raster.transform)
    row_start = max(0, int(math.floor(window.row_off)))
    col_start = max(0, int(math.floor(window.col_off)))
    row_stop = min(raster.height, int(math.ceil(window.row_off + window.height)))
    col_stop = min(raster.width, int(math.ceil(window.col_off + window.width)))

    if row_start >= row_stop or col_start >= col_stop:
        return 0.0, 0

    read_window = ((row_start, row_stop), (col_start, col_stop))
    data = raster.read(1, window=read_window, masked=True)

    total_population = 0.0
    contributing_cells = 0
    nodata_value = raster.nodata

    for local_row in range(data.shape[0]):
        for local_col in range(data.shape[1]):
            cell_value = data[local_row, local_col]
            if np.ma.is_masked(cell_value):
                continue
            value = float(cell_value)
            if not math.isfinite(value):
                continue
            if nodata_value is not None and math.isclose(value, float(nodata_value)):
                continue

            row_index = row_start + local_row
            col_index = col_start + local_col
            cell_bounds = window_bounds(Window(col_index, row_index, 1, 1), raster.transform)
            cell_geom_raster = box(cell_bounds[0], cell_bounds[1], cell_bounds[2], cell_bounds[3])
            if not cell_geom_raster.intersects(buffer_in_raster):
                continue

            if raster_is_projected:
                cell_geom_area = cell_geom_raster
                buffer_area_geom = area_buffer
            else:
                cell_geom_area = _project_geometry(
                    cell_geom_raster,
                    from_crs=raster_crs,
                    to_crs=projected_crs,
                )
                buffer_area_geom = area_buffer

            if cell_geom_area.is_empty or not cell_geom_area.intersects(buffer_area_geom):
                continue

            intersection = cell_geom_area.intersection(buffer_area_geom)
            if intersection.is_empty:
                continue

            pixel_area = float(cell_geom_area.area)
            if pixel_area <= 0:
                continue

            overlap_fraction = float(intersection.area) / pixel_area
            if overlap_fraction <= 0:
                continue

            total_population += value * overlap_fraction
            contributing_cells += 1

    return total_population, contributing_cells


def _score_population(
    buffers_wgs84: gpd.GeoDataFrame,
    *,
    projected_crs: str,
    raster: rasterio.io.DatasetReader,
    raster_path: Path,
) -> pd.DataFrame:
    buffers_projected = buffers_wgs84.to_crs(projected_crs)
    population_sums: list[float] = []
    population_density_per_ha: list[float] = []
    population_cells_count: list[int] = []

    for _, row in buffers_projected.iterrows():
        geometry = row.geometry
        if geometry is None or geometry.is_empty:
            population_sums.append(0.0)
            population_density_per_ha.append(0.0)
            population_cells_count.append(0)
            continue

        population_sum, contributing_cells = _iter_raster_cell_contributions(
            raster=raster,
            buffer_projected=geometry,
            projected_crs=projected_crs,
        )
        buffer_area_ha = float(row["buffer_area_ha"]) if row.get("buffer_area_ha") not in {None, ""} else 0.0
        density = 0.0 if buffer_area_ha <= 0 else population_sum / buffer_area_ha

        population_sums.append(population_sum)
        population_density_per_ha.append(density)
        population_cells_count.append(contributing_cells)

    metrics = pd.DataFrame(
        {
            "population_sum_buffer": population_sums,
            "population_density_per_ha": population_density_per_ha,
            "population_cells_count": population_cells_count,
            "population_raster_name": _population_raster_name(raster_path),
            "population_weighting_method": _population_weighting_method(),
        },
        index=buffers_wgs84.index,
    )
    metrics["demographics_score"] = _normalize_min_max(metrics["population_density_per_ha"])
    return metrics


def _overture_cache_path(cache_dir: Path, study_bbox: BBox, *, buffer_m: float) -> Path:
    expanded_bbox = study_bbox.expand_by_meters(buffer_m)
    key = (
        f"{expanded_bbox.west:.6f},{expanded_bbox.south:.6f},"
        f"{expanded_bbox.east:.6f},{expanded_bbox.north:.6f},buffer={buffer_m:g}"
    )
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"places_{digest}_{_buffer_file_label(buffer_m)}.geojson"


def _overture_command() -> list[str]:
    overture_cli = shutil.which("overturemaps")
    if overture_cli:
        return [overture_cli]
    if shutil.which(sys.executable):
        return [sys.executable, "-m", "overturemaps"]
    raise RuntimeError(
        "The overturemaps CLI is not available. Install it with `pip install overturemaps`."
    )


def _download_overture_places(
    study_bbox: BBox,
    *,
    buffer_m: float,
    cache_dir: Path,
    refresh: bool,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _overture_cache_path(cache_dir, study_bbox, buffer_m=buffer_m)
    if cache_path.exists() and not refresh:
        print(f"Overture places : reusing cache {cache_path}")
        return cache_path

    expanded_bbox = study_bbox.expand_by_meters(buffer_m)
    bbox_text = (
        f"{expanded_bbox.west:.6f},{expanded_bbox.south:.6f},"
        f"{expanded_bbox.east:.6f},{expanded_bbox.north:.6f}"
    )
    command = [
        *_overture_command(),
        "download",
        f"--bbox={bbox_text}",
        "-f",
        "geojson",
        "--type=place",
        "-o",
        str(cache_path),
    ]
    env = os.environ.copy()
    # Overture's GeoJSON writer uses Python's default text encoding.
    # Force UTF-8 so Windows locale encodings like cp1254 do not crash on place names.
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")

    print(f"Overture places : downloading bbox {bbox_text}")
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "The overturemaps CLI is not available. Install it with `pip install overturemaps`."
        ) from exc
    except subprocess.CalledProcessError as exc:
        if cache_path.exists():
            cache_path.unlink(missing_ok=True)
        stderr = exc.stderr.strip() if exc.stderr else ""
        stdout = exc.stdout.strip() if exc.stdout else ""
        details = stderr or stdout or str(exc)
        raise RuntimeError(f"Overture download failed: {details}") from exc

    if completed.stderr.strip():
        print(completed.stderr.strip())
    return cache_path


def _normalize_category_label(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        label = value.strip().lower().replace("-", "_").replace(" ", "_")
        return label or None
    return None


def _coerce_json_like(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or text[0] not in "[{":
        return value
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return value


def _as_string_list(value: Any) -> list[str]:
    value = _coerce_json_like(value)
    if value is None:
        return []
    if isinstance(value, str):
        normalized = _normalize_category_label(value)
        return [] if normalized is None else [normalized]
    if isinstance(value, (list, tuple, set)):
        labels: list[str] = []
        for item in value:
            labels.extend(_as_string_list(item))
        return labels
    return []


def _extract_overture_category_labels(row: pd.Series) -> list[str]:
    labels: list[str] = []
    seen: set[str] = set()

    def add_many(values: Iterable[str]) -> None:
        for label in values:
            normalized = _normalize_category_label(label)
            if normalized and normalized not in seen:
                labels.append(normalized)
                seen.add(normalized)

    taxonomy = _coerce_json_like(row.get("taxonomy"))
    if isinstance(taxonomy, dict):
        add_many(_as_string_list(taxonomy.get("hierarchy")))
        add_many(_as_string_list(taxonomy.get("primary")))
        add_many(_as_string_list(taxonomy.get("alternate")))

    add_many(_as_string_list(row.get("basic_category")))

    categories = _coerce_json_like(row.get("categories"))
    if isinstance(categories, dict):
        add_many(_as_string_list(categories.get("primary")))
        add_many(_as_string_list(categories.get("alternate")))

    return labels


def _classify_activity_bucket(labels: Iterable[str]) -> str | None:
    label_set = {label for label in labels if label}
    for bucket in ACTIVITY_BUCKET_PRIORITY:
        if label_set & ACTIVITY_BUCKET_LABELS[bucket]:
            return bucket
    return None


def _load_overture_places(path: Path) -> gpd.GeoDataFrame:
    if not path.exists():
        raise RuntimeError(f"Overture places file does not exist: {path}")

    places = gpd.read_file(path)
    if places.crs is None:
        places = places.set_crs("EPSG:4326", allow_override=True)
    else:
        places = places.to_crs("EPSG:4326")

    if not places.empty:
        geom_types = {str(value) for value in places.geometry.geom_type if value}
        invalid = sorted(geom_type for geom_type in geom_types if geom_type != "Point")
        if invalid:
            raise RuntimeError(
                f"Overture places must contain only Point geometries. Found: {', '.join(invalid)}"
            )

    return places


def _prepare_activity_places(
    study_bbox: BBox,
    *,
    projected_crs: str,
    buffer_m: float,
    cache_dir: Path,
    refresh: bool,
) -> tuple[gpd.GeoDataFrame, Path]:
    cache_path = _download_overture_places(
        study_bbox,
        buffer_m=buffer_m,
        cache_dir=cache_dir,
        refresh=refresh,
    )
    places_wgs84 = _load_overture_places(cache_path)
    if places_wgs84.empty:
        places_wgs84["activity_bucket"] = pd.Series(dtype="object")
        print("Overture places : 0 total, 0 classified")
        return places_wgs84.to_crs(projected_crs), cache_path

    places_wgs84 = places_wgs84.copy()
    places_wgs84["activity_bucket"] = places_wgs84.apply(
        lambda row: _classify_activity_bucket(_extract_overture_category_labels(row)),
        axis=1,
    )
    classified = places_wgs84[places_wgs84["activity_bucket"].notna()].copy()
    print(f"Overture places : {len(places_wgs84)} total, {len(classified)} classified")
    if classified.empty:
        return classified.set_crs("EPSG:4326", allow_override=True).to_crs(projected_crs), cache_path
    return classified.to_crs(projected_crs), cache_path


def _shannon_diversity(counts: Iterable[int]) -> float:
    total = float(sum(counts))
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counts:
        if count <= 0:
            continue
        share = float(count) / total
        entropy -= share * math.log(share)
    return float(entropy)


def _score_activity(
    buffers_wgs84: gpd.GeoDataFrame,
    *,
    projected_crs: str,
    places_projected: gpd.GeoDataFrame,
) -> pd.DataFrame:
    buffers_projected = buffers_wgs84.to_crs(projected_crs)
    if places_projected.empty:
        metrics = pd.DataFrame(
            {
                "poi_count": pd.Series(0, index=buffers_wgs84.index, dtype=int),
                "food_poi_count": pd.Series(0, index=buffers_wgs84.index, dtype=int),
                "shops_poi_count": pd.Series(0, index=buffers_wgs84.index, dtype=int),
                "education_poi_count": pd.Series(0, index=buffers_wgs84.index, dtype=int),
                "civic_poi_count": pd.Series(0, index=buffers_wgs84.index, dtype=int),
                "health_poi_count": pd.Series(0, index=buffers_wgs84.index, dtype=int),
                "transit_poi_count": pd.Series(0, index=buffers_wgs84.index, dtype=int),
                "shannon_diversity": pd.Series(0.0, index=buffers_wgs84.index, dtype=float),
                "activity_data_source": _activity_data_source(),
                "activity_bucket_assignment": _activity_bucket_assignment(),
            },
            index=buffers_wgs84.index,
        )
        metrics["poi_count_score"] = _normalize_min_max(metrics["poi_count"])
        metrics["shannon_diversity_score"] = _normalize_min_max(metrics["shannon_diversity"])
        metrics["activity_score"] = (
            metrics["poi_count_score"] + metrics["shannon_diversity_score"]
        ) / 2.0
        return metrics

    place_sindex = places_projected.sindex
    poi_count: list[int] = []
    food_poi_count: list[int] = []
    shops_poi_count: list[int] = []
    education_poi_count: list[int] = []
    civic_poi_count: list[int] = []
    health_poi_count: list[int] = []
    transit_poi_count: list[int] = []
    shannon_values: list[float] = []

    bucket_column = "activity_bucket"
    bucket_names = ("food", "shops", "education", "civic", "health", "transit")

    for buffer_geom in buffers_projected.geometry:
        if buffer_geom is None or buffer_geom.is_empty:
            counts = {bucket: 0 for bucket in bucket_names}
        else:
            hits = list(place_sindex.query(buffer_geom, predicate="intersects"))
            if hits:
                bucket_counts = places_projected.iloc[hits][bucket_column].value_counts()
                counts = {bucket: int(bucket_counts.get(bucket, 0)) for bucket in bucket_names}
            else:
                counts = {bucket: 0 for bucket in bucket_names}

        total = sum(counts.values())
        poi_count.append(total)
        food_poi_count.append(counts["food"])
        shops_poi_count.append(counts["shops"])
        education_poi_count.append(counts["education"])
        civic_poi_count.append(counts["civic"])
        health_poi_count.append(counts["health"])
        transit_poi_count.append(counts["transit"])
        shannon_values.append(_shannon_diversity(counts.values()))

    metrics = pd.DataFrame(
        {
            "poi_count": poi_count,
            "food_poi_count": food_poi_count,
            "shops_poi_count": shops_poi_count,
            "education_poi_count": education_poi_count,
            "civic_poi_count": civic_poi_count,
            "health_poi_count": health_poi_count,
            "transit_poi_count": transit_poi_count,
            "shannon_diversity": shannon_values,
            "activity_data_source": _activity_data_source(),
            "activity_bucket_assignment": _activity_bucket_assignment(),
        },
        index=buffers_wgs84.index,
    )
    metrics["poi_count_score"] = _normalize_min_max(metrics["poi_count"])
    metrics["shannon_diversity_score"] = _normalize_min_max(metrics["shannon_diversity"])
    metrics["activity_score"] = (
        metrics["poi_count_score"] + metrics["shannon_diversity_score"]
    ) / 2.0
    return metrics


def run_accessibility(args: argparse.Namespace) -> int:
    points_geojson = Path(args.points_geojson).resolve()
    grid_csv = Path(args.grid_csv).resolve()
    output_dir = Path(args.output_dir).resolve()
    population_raster_path = Path(args.population_raster).resolve()
    overture_cache_dir = Path(args.overture_cache_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _network_cache_dir(output_dir).mkdir(parents=True, exist_ok=True)
    overture_cache_dir.mkdir(parents=True, exist_ok=True)

    if args.buffer_m <= 0:
        raise RuntimeError("--buffer-m must be greater than 0.")
    if args.network_buffer_m < 0:
        raise RuntimeError("--network-buffer-m must be 0 or greater.")
    if args.weight_density < 0 or args.weight_betweenness < 0:
        raise RuntimeError("Weights must be 0 or greater.")
    if (args.weight_density + args.weight_betweenness) <= 0:
        raise RuntimeError("The sum of --weight-density and --weight-betweenness must be greater than 0.")

    cells = load_grid_cells(grid_csv)
    study_bbox = overall_bbox(cells)
    projected_crs = utm_crs_for_lon_lat(study_bbox.center_lon, study_bbox.center_lat)
    points_wgs84 = _load_points_layer(points_geojson)

    print(f"Points GeoJSON   : {points_geojson}")
    print(f"Grid CSV         : {grid_csv}")
    print(f"Output dir       : {output_dir}")
    print(f"Study bbox       : {study_bbox}")
    print(f"Local CRS        : {projected_crs}")
    print(f"Population raster: {population_raster_path}")
    print(f"Overture cache   : {overture_cache_dir}")
    print(f"Void points      : {len(points_wgs84)}")
    print(f"Buffer radius    : {args.buffer_m:g}m")
    print(f"Network context  : {args.network_buffer_m:g}m")
    print(f"Weights          : density={args.weight_density:g}, betweenness={args.weight_betweenness:g}")

    with _load_population_raster(population_raster_path) as population_raster:
        graph, _ = _build_network_graph(
            study_bbox,
            network_buffer_m=args.network_buffer_m,
            cache_dir=_network_cache_dir(output_dir),
        )
        nodes_wgs84, edges_wgs84, nodes_projected, edges_projected = _graph_to_gdfs(
            graph,
            projected_crs=projected_crs,
        )

        points_scored_wgs84, buffers_scored_wgs84, _ = _score_buffers(
            points_wgs84,
            nodes_projected,
            edges_projected,
            projected_crs=projected_crs,
            buffer_m=args.buffer_m,
            weight_density=args.weight_density,
            weight_betweenness=args.weight_betweenness,
        )
        population_metrics = _score_population(
            buffers_scored_wgs84,
            projected_crs=projected_crs,
            raster=population_raster,
            raster_path=population_raster_path,
        )

    activity_places_projected, overture_cache_path = _prepare_activity_places(
        study_bbox,
        projected_crs=projected_crs,
        buffer_m=args.buffer_m,
        cache_dir=overture_cache_dir,
        refresh=args.refresh_overture_cache,
    )
    print(f"Overture file    : {overture_cache_path}")
    activity_metrics = _score_activity(
        buffers_scored_wgs84,
        projected_crs=projected_crs,
        places_projected=activity_places_projected,
    )

    for column in population_metrics.columns:
        points_scored_wgs84[column] = population_metrics[column]
        buffers_scored_wgs84[column] = population_metrics[column]

    for column in activity_metrics.columns:
        points_scored_wgs84[column] = activity_metrics[column]
        buffers_scored_wgs84[column] = activity_metrics[column]

    buffer_label = _buffer_file_label(args.buffer_m)
    points_path = output_dir / "void_accessibility_points.geojson"
    buffers_path = output_dir / f"void_accessibility_buffers_{buffer_label}.geojson"
    scores_csv_path = output_dir / "void_accessibility_scores.csv"
    edges_path = output_dir / "walking_network_edges_betweenness.geojson"
    nodes_path = output_dir / "walking_network_nodes.geojson"

    _write_geojson(points_path, points_scored_wgs84)
    _write_geojson(buffers_path, buffers_scored_wgs84)
    _write_csv(scores_csv_path, points_scored_wgs84)
    _write_geojson(edges_path, edges_wgs84)
    _write_geojson(nodes_path, nodes_wgs84)

    print(f"Wrote points     : {points_path}")
    print(f"Wrote buffers    : {buffers_path}")
    print(f"Wrote CSV        : {scores_csv_path}")
    print(f"Wrote edges      : {edges_path}")
    print(f"Wrote nodes      : {nodes_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Score void points using walking-network accessibility, WorldPop demographics, "
            "and Overture place activity metrics."
        ),
    )
    parser.add_argument(
        "--points-geojson",
        default="output/geojson/void_detection_points.geojson",
        help="GeoJSON point layer to score. Defaults to one point per detected void patch.",
    )
    parser.add_argument(
        "--grid-csv",
        default="grid_3.csv",
        help="Grid CSV used to derive the study-area bbox for network and activity downloads.",
    )
    parser.add_argument(
        "--output-dir",
        default="output/accessibility",
        help="Directory for scored points, buffers, CSV, and network layers.",
    )
    parser.add_argument(
        "--buffer-m",
        type=float,
        default=300.0,
        help="Accessibility, demographics, and activity buffer radius around each void point, in meters.",
    )
    parser.add_argument(
        "--network-buffer-m",
        type=float,
        default=500.0,
        help="Extra context added around the full grid bbox before downloading the walking network, in meters.",
    )
    parser.add_argument(
        "--weight-density",
        type=float,
        default=0.5,
        help="Weight for normalized intersection density in the final accessibility score.",
    )
    parser.add_argument(
        "--weight-betweenness",
        type=float,
        default=0.5,
        help="Weight for normalized mean edge betweenness in the final accessibility score.",
    )
    parser.add_argument(
        "--population-raster",
        default="data/tur_pop_2026_CN_100m_R2025A_v1.tif",
        help="WorldPop population raster used to calculate population within each void buffer.",
    )
    parser.add_argument(
        "--overture-cache-dir",
        default="output/cache/overturemaps",
        help="Directory used to cache Overture Places downloads for activity scoring.",
    )
    parser.add_argument(
        "--refresh-overture-cache",
        action="store_true",
        help="Redownload Overture Places even when a matching cached bbox file already exists.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return run_accessibility(args)


if __name__ == "__main__":
    raise SystemExit(main())
