from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class BBox:
    west: float
    south: float
    east: float
    north: float

    @property
    def center_lat(self) -> float:
        return (self.south + self.north) / 2.0

    @property
    def center_lon(self) -> float:
        return (self.west + self.east) / 2.0

    def expand_by_meters(self, meters: float) -> "BBox":
        lat_delta = meters / 111_320.0
        cos_lat = max(math.cos(math.radians(self.center_lat)), 1e-9)
        lon_delta = meters / (111_320.0 * cos_lat)
        return BBox(
            west=self.west - lon_delta,
            south=self.south - lat_delta,
            east=self.east + lon_delta,
            north=self.north + lat_delta,
        )

    def as_polygon_ring(self) -> list[list[float]]:
        return [
            [self.west, self.north],
            [self.east, self.north],
            [self.east, self.south],
            [self.west, self.south],
            [self.west, self.north],
        ]

    def pixel_to_lon_lat(
        self,
        x_px: float,
        y_px: float,
        image_width_px: int,
        image_height_px: int,
    ) -> tuple[float, float]:
        if image_width_px <= 1 or image_height_px <= 1:
            return self.center_lon, self.center_lat

        x_ratio = x_px / float(image_width_px - 1)
        y_ratio = y_px / float(image_height_px - 1)

        lon = self.west + (self.east - self.west) * x_ratio
        lat = self.north - (self.north - self.south) * y_ratio
        return lon, lat


@dataclass(frozen=True)
class GridCell:
    cell_id: int
    fid: str | None
    bbox: BBox
    row_index: int | None = None
    col_index: int | None = None
    x: float | None = None
    y: float | None = None


def _to_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    return int(float(value))


def _to_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def load_grid_cells(csv_path: str | Path) -> list[GridCell]:
    path = Path(csv_path)
    cells: list[GridCell] = []

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"id", "left", "top", "right", "bottom"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            missing_str = ", ".join(sorted(missing))
            raise ValueError(f"Grid CSV is missing required columns: {missing_str}")

        for row in reader:
            left = float(row["left"])
            right = float(row["right"])
            top = float(row["top"])
            bottom = float(row["bottom"])

            west = min(left, right)
            east = max(left, right)
            south = min(top, bottom)
            north = max(top, bottom)

            cells.append(
                GridCell(
                    cell_id=int(float(row["id"])),
                    fid=row.get("fid"),
                    bbox=BBox(west=west, south=south, east=east, north=north),
                    row_index=_to_int(row.get("row_index")),
                    col_index=_to_int(row.get("col_index")),
                    x=_to_float(row.get("X")),
                    y=_to_float(row.get("Y")),
                )
            )

    cells.sort(key=lambda cell: cell.cell_id)
    return cells


def filter_cells(
    cells: Iterable[GridCell],
    include_ids: set[int] | None = None,
    limit: int | None = None,
) -> list[GridCell]:
    filtered: list[GridCell] = []
    for cell in cells:
        if include_ids is not None and cell.cell_id not in include_ids:
            continue
        filtered.append(cell)
        if limit is not None and len(filtered) >= limit:
            break
    return filtered


def overall_bbox(cells: Iterable[GridCell]) -> BBox:
    cells = list(cells)
    if not cells:
        raise ValueError("No grid cells were loaded.")

    west = min(cell.bbox.west for cell in cells)
    south = min(cell.bbox.south for cell in cells)
    east = max(cell.bbox.east for cell in cells)
    north = max(cell.bbox.north for cell in cells)
    return BBox(west=west, south=south, east=east, north=north)
