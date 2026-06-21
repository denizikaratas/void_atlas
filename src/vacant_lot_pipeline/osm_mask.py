from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import osmnx as ox
from PIL import Image, ImageDraw
from pyproj import Transformer
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box, mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform, unary_union
from shapely.strtree import STRtree

from .grid import BBox
from .mercator import bbox_to_web_mercator
from .spatial import utm_epsg_for_lon_lat


ROAD_WIDTHS_METERS = {
    "motorway": 24.0,
    "motorway_link": 12.0,
    "trunk": 20.0,
    "trunk_link": 10.0,
    "primary": 18.0,
    "primary_link": 9.0,
    "secondary": 14.0,
    "secondary_link": 7.0,
    "tertiary": 12.0,
    "tertiary_link": 6.0,
    "unclassified": 8.0,
    "residential": 8.0,
    "living_street": 6.0,
    "service": 6.0,
    "road": 8.0,
    "default": 8.0,
}

SKIP_HIGHWAYS = {
    "footway",
    "path",
    "steps",
    "pedestrian",
    "cycleway",
    "track",
    "bridleway",
    "corridor",
    "proposed",
    "construction",
}

DEFAULT_OSM_TAGS = {
    "building": True,
    "highway": True,
    "leisure": ["park", "garden", "playground", "sports_centre", "pitch", "stadium", "track"],
    "landuse": [
        "recreation_ground",
        "grass",
        "cemetery",
        "industrial",
        "commercial",
        "retail",
        "construction",
        "brownfield",
        "greenfield",
    ],
}


@dataclass(frozen=True)
class MaskLoadSummary:
    raw_feature_count: int
    polygon_feature_count: int
    road_feature_count: int
    external_feature_count: int
    external_source_count: int
    exclusion_geometry_count: int
    utm_epsg: int


@dataclass(frozen=True)
class CellMaskSummary:
    candidate_geometry_count: int
    black_pixel_ratio: float


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _normalize_highway_types(value: Any) -> list[str]:
    if _is_missing(value):
        return []

    if isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = [value]

    normalized: list[str] = []
    for item in values:
        for part in str(item).split(";"):
            name = part.strip()
            if name:
                normalized.append(name)
    return normalized


def _road_width_for_highway(value: Any) -> float | None:
    highway_types = _normalize_highway_types(value)
    widths: list[float] = []

    for highway_type in highway_types:
        if highway_type in SKIP_HIGHWAYS:
            continue
        widths.append(ROAD_WIDTHS_METERS.get(highway_type, ROAD_WIDTHS_METERS["default"]))

    if widths:
        return max(widths)

    if highway_types:
        return None

    return None


def _iter_polygon_geometries(geometry: Polygon | MultiPolygon | GeometryCollection) -> list[Polygon]:
    if geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, MultiPolygon):
        return [geom for geom in geometry.geoms if not geom.is_empty]
    if isinstance(geometry, GeometryCollection):
        polygons: list[Polygon] = []
        for geom in geometry.geoms:
            polygons.extend(_iter_polygon_geometries(geom))
        return polygons
    return []


class OSMMaskBuilder:
    def __init__(self, exclusion_geometries_3857: list[Polygon | MultiPolygon], load_summary: MaskLoadSummary) -> None:
        self.exclusion_geometries = exclusion_geometries_3857
        self.tree = STRtree(exclusion_geometries_3857) if exclusion_geometries_3857 else None
        self.load_summary = load_summary

    @classmethod
    def from_grid_bbox(
        cls,
        bbox: BBox,
        cache_dir: str | Path,
        fetch_margin_meters: float = 40.0,
        tags: dict[str, Any] | None = None,
        extra_mask_files: list[str | Path] | None = None,
    ) -> "OSMMaskBuilder":
        tags = tags or DEFAULT_OSM_TAGS
        expanded_bbox = bbox.expand_by_meters(fetch_margin_meters)

        ox.settings.use_cache = True
        ox.settings.cache_folder = str(Path(cache_dir))
        ox.settings.log_console = False

        query_polygon = box(expanded_bbox.west, expanded_bbox.south, expanded_bbox.east, expanded_bbox.north)
        gdf = ox.features_from_polygon(query_polygon, tags=tags)

        raw_feature_count = len(gdf)
        polygon_feature_count = 0
        road_feature_count = 0
        external_feature_count = 0
        exclusion_geometries: list[Polygon | MultiPolygon] = []

        utm_epsg = utm_epsg_for_lon_lat(expanded_bbox.center_lon, expanded_bbox.center_lat)
        to_metric = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True).transform
        metric_to_mercator = Transformer.from_crs(f"EPSG:{utm_epsg}", "EPSG:3857", always_xy=True).transform
        to_mercator = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform

        for _, row in gdf.iterrows():
            geometry = row.geometry
            if geometry is None or geometry.is_empty:
                continue

            road_width = _road_width_for_highway(row.get("highway"))
            if road_width is not None:
                road_geometry = cls._road_geometry_to_mercator_polygon(
                    geometry=geometry,
                    road_width_meters=road_width,
                    to_metric=to_metric,
                    metric_to_mercator=metric_to_mercator,
                    to_mercator=to_mercator,
                )
                if road_geometry is not None and not road_geometry.is_empty:
                    road_feature_count += 1
                    exclusion_geometries.append(road_geometry)
                continue

            polygon_geometry = cls._polygonal_geometry_to_mercator(geometry=geometry, to_mercator=to_mercator)
            if polygon_geometry is not None and not polygon_geometry.is_empty:
                polygon_feature_count += 1
                exclusion_geometries.append(polygon_geometry)

        resolved_extra_mask_files = [Path(path).expanduser().resolve() for path in (extra_mask_files or [])]
        for source_path in resolved_extra_mask_files:
            extra_geometries = cls._load_external_polygon_geometries(
                source_path=source_path,
                query_polygon=query_polygon,
                to_mercator=to_mercator,
            )
            external_feature_count += len(extra_geometries)
            exclusion_geometries.extend(extra_geometries)

        load_summary = MaskLoadSummary(
            raw_feature_count=raw_feature_count,
            polygon_feature_count=polygon_feature_count,
            road_feature_count=road_feature_count,
            external_feature_count=external_feature_count,
            external_source_count=len(resolved_extra_mask_files),
            exclusion_geometry_count=len(exclusion_geometries),
            utm_epsg=utm_epsg,
        )
        return cls(exclusion_geometries_3857=exclusion_geometries, load_summary=load_summary)

    @classmethod
    def _load_external_polygon_geometries(
        cls,
        source_path: Path,
        query_polygon: Polygon,
        to_mercator: Any,
    ) -> list[Polygon | MultiPolygon]:
        if not source_path.exists():
            raise RuntimeError(f"Extra mask file does not exist: {source_path}")

        try:
            payload = json.loads(source_path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Extra mask file is not valid JSON/GeoJSON: {source_path}") from exc

        if payload.get("type") != "FeatureCollection":
            raise RuntimeError(
                f"Extra mask file must be a GeoJSON FeatureCollection: {source_path}"
            )

        geometries: list[Polygon | MultiPolygon] = []
        for feature in payload.get("features", []):
            geometry_mapping = feature.get("geometry")
            if not geometry_mapping:
                continue

            geometry = shape(geometry_mapping)
            if geometry.is_empty or not geometry.intersects(query_polygon):
                continue

            polygon_geometry = cls._polygonal_geometry_to_mercator(geometry=geometry, to_mercator=to_mercator)
            if polygon_geometry is not None and not polygon_geometry.is_empty:
                geometries.append(polygon_geometry)

        return geometries

    @staticmethod
    def _road_geometry_to_mercator_polygon(
        geometry: Any,
        road_width_meters: float,
        to_metric: Any,
        metric_to_mercator: Any,
        to_mercator: Any,
    ) -> Polygon | MultiPolygon | None:
        if geometry.is_empty:
            return None

        geometry_type = geometry.geom_type
        if geometry_type in {"Polygon", "MultiPolygon"}:
            return transform(to_mercator, geometry)

        if geometry_type not in {"LineString", "MultiLineString"}:
            return None

        buffered_metric = transform(to_metric, geometry).buffer(road_width_meters / 2.0, cap_style=1, join_style=1)
        if buffered_metric.is_empty:
            return None
        return transform(metric_to_mercator, buffered_metric)

    @staticmethod
    def _polygonal_geometry_to_mercator(geometry: Any, to_mercator: Any) -> Polygon | MultiPolygon | None:
        if geometry.is_empty:
            return None
        if geometry.geom_type not in {"Polygon", "MultiPolygon"}:
            return None
        return transform(to_mercator, geometry)

    def render_mask(self, bbox: BBox, output_size_px: int) -> tuple[Image.Image, CellMaskSummary]:
        mask = Image.new("L", (output_size_px, output_size_px), 255)
        draw = ImageDraw.Draw(mask)

        left, bottom, right, top = bbox_to_web_mercator(bbox)
        mercator_bbox = box(left, bottom, right, top)
        candidates = self._query_geometries(mercator_bbox)

        for geometry in candidates:
            clipped = geometry.intersection(mercator_bbox)
            if clipped.is_empty:
                continue
            self._draw_geometry(draw=draw, geometry=clipped, left=left, bottom=bottom, right=right, top=top, size=output_size_px)

        black_pixel_ratio = mask.histogram()[0] / float(output_size_px * output_size_px)
        summary = CellMaskSummary(
            candidate_geometry_count=len(candidates),
            black_pixel_ratio=black_pixel_ratio,
        )
        return mask, summary

    def export_geojson(self, path: str | Path, bbox: BBox, *, dissolve: bool = True) -> int:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        left, bottom, right, top = bbox_to_web_mercator(bbox)
        mercator_bbox = box(left, bottom, right, top)
        candidates = self._query_geometries(mercator_bbox)

        clipped_geometries: list[BaseGeometry] = []
        for geometry in candidates:
            clipped = geometry.intersection(mercator_bbox)
            if not clipped.is_empty:
                clipped_geometries.append(clipped)

        feature_geometries: list[Polygon] = []
        if clipped_geometries:
            if dissolve:
                merged = unary_union(clipped_geometries)
                feature_geometries = _iter_polygon_geometries(merged)
            else:
                for geometry in clipped_geometries:
                    feature_geometries.extend(_iter_polygon_geometries(geometry))

        to_wgs84 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True).transform
        features: list[dict[str, Any]] = []
        for index, geometry in enumerate(feature_geometries, start=1):
            geometry_wgs84 = transform(to_wgs84, geometry)
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "mask_feature_id": index,
                        "source": "combined_mask_exclusion",
                    },
                    "geometry": mapping(geometry_wgs84),
                }
            )

        payload = {
            "type": "FeatureCollection",
            "features": features,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return len(features)

    def _query_geometries(self, mercator_bbox: BaseGeometry) -> list[BaseGeometry]:
        if self.tree is None:
            return []

        raw_candidates = list(self.tree.query(mercator_bbox))
        if not raw_candidates:
            return []

        first = raw_candidates[0]
        if isinstance(first, BaseGeometry):
            return raw_candidates

        return [self.exclusion_geometries[int(index)] for index in raw_candidates]

    def _draw_geometry(
        self,
        draw: ImageDraw.ImageDraw,
        geometry: Any,
        left: float,
        bottom: float,
        right: float,
        top: float,
        size: int,
    ) -> None:
        polygons = _iter_polygon_geometries(geometry)
        if not polygons:
            return

        x_span = max(right - left, 1e-9)
        y_span = max(top - bottom, 1e-9)

        def to_pixel(x: float, y: float) -> tuple[float, float]:
            px = ((x - left) / x_span) * (size - 1)
            py = ((top - y) / y_span) * (size - 1)
            return px, py

        for polygon in polygons:
            exterior = [to_pixel(x, y) for x, y in polygon.exterior.coords]
            if len(exterior) >= 3:
                draw.polygon(exterior, fill=0)
            for interior in polygon.interiors:
                hole = [to_pixel(x, y) for x, y in interior.coords]
                if len(hole) >= 3:
                    draw.polygon(hole, fill=255)
