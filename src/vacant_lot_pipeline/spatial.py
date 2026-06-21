from __future__ import annotations


def utm_epsg_for_lon_lat(lon: float, lat: float) -> int:
    zone = int((lon + 180.0) / 6.0) + 1
    if lat >= 0:
        return 32600 + zone
    return 32700 + zone


def utm_crs_for_lon_lat(lon: float, lat: float) -> str:
    return f"EPSG:{utm_epsg_for_lon_lat(lon, lat)}"
