from __future__ import annotations

import math
from dataclasses import dataclass

from .grid import BBox


TILE_SIZE = 256
MAX_LATITUDE = 85.05112878
EARTH_RADIUS_METERS = 6_378_137.0


@dataclass(frozen=True)
class WorldPixelBounds:
    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.bottom - self.top


def clamp_latitude(latitude: float) -> float:
    return max(min(latitude, MAX_LATITUDE), -MAX_LATITUDE)


def lon_lat_to_world_pixels(lon: float, lat: float, zoom: int, tile_size: int = TILE_SIZE) -> tuple[float, float]:
    lat = clamp_latitude(lat)
    scale = tile_size * (2**zoom)
    x = ((lon + 180.0) / 360.0) * scale
    sin_lat = math.sin(math.radians(lat))
    y = (0.5 - math.log((1.0 + sin_lat) / (1.0 - sin_lat)) / (4.0 * math.pi)) * scale
    return x, y


def bbox_to_world_pixels(bbox: BBox, zoom: int, tile_size: int = TILE_SIZE) -> WorldPixelBounds:
    left, top = lon_lat_to_world_pixels(bbox.west, bbox.north, zoom=zoom, tile_size=tile_size)
    right, bottom = lon_lat_to_world_pixels(bbox.east, bbox.south, zoom=zoom, tile_size=tile_size)
    return WorldPixelBounds(left=left, top=top, right=right, bottom=bottom)


def lon_lat_to_web_mercator(lon: float, lat: float) -> tuple[float, float]:
    lat = clamp_latitude(lat)
    x = EARTH_RADIUS_METERS * math.radians(lon)
    y = EARTH_RADIUS_METERS * math.log(math.tan((math.pi / 4.0) + (math.radians(lat) / 2.0)))
    return x, y


def bbox_to_web_mercator(bbox: BBox) -> tuple[float, float, float, float]:
    left, bottom = lon_lat_to_web_mercator(bbox.west, bbox.south)
    right, top = lon_lat_to_web_mercator(bbox.east, bbox.north)
    return left, bottom, right, top
