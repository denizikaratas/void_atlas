from __future__ import annotations

import argparse
import re
from pathlib import Path

from PIL import Image

from .grid import GridCell, load_grid_cells


IMAGE_ID_RE = re.compile(r"id_(\d+)", re.IGNORECASE)


def _extract_cell_id(path: Path) -> int | None:
    match = IMAGE_ID_RE.search(path.stem)
    if not match:
        return None
    return int(match.group(1))


def _default_output_path(image_dir: Path) -> Path:
    return image_dir / f"{image_dir.name}_combined_map.png"


def _resolve_cells_by_id(grid_csv: Path) -> dict[int, GridCell]:
    return {cell.cell_id: cell for cell in load_grid_cells(grid_csv)}


def _available_images(image_dir: Path) -> list[tuple[int, Path]]:
    supported = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
    pairs: list[tuple[int, Path]] = []
    for path in sorted(image_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in supported:
            continue
        cell_id = _extract_cell_id(path)
        if cell_id is None:
            continue
        pairs.append((cell_id, path))
    return pairs


def _resolve_canvas_mode(
    image_dir: Path,
    background: str,
) -> tuple[str, int | tuple[int, ...]]:
    folder_name = image_dir.name.lower()
    if folder_name == "masks":
        return "L", 0
    if background == "white":
        return "RGB", (255, 255, 255)
    if background == "black":
        return "RGB", (0, 0, 0)
    if "visualized_voids" in folder_name:
        return "RGB", (255, 255, 255)
    return "RGB", (0, 0, 0)


def _normalize_tile(image: Image.Image, canvas_mode: str, size: tuple[int, int]) -> Image.Image:
    if canvas_mode == "L":
        converted = image.convert("L")
        if converted.size != size:
            converted = converted.resize(size, Image.Resampling.NEAREST)
        return converted

    converted = image.convert("RGB")
    if converted.size != size:
        converted = converted.resize(size, Image.Resampling.LANCZOS)
    return converted


def stitch_folder(
    *,
    grid_csv: Path,
    image_dir: Path,
    output_path: Path | None = None,
    full_grid: bool = False,
    background: str = "auto",
    tile_scale: float = 1.0,
) -> Path:
    if not image_dir.exists():
        raise RuntimeError(f"Image folder not found: {image_dir}")
    if tile_scale <= 0:
        raise RuntimeError("--tile-scale must be greater than 0.")

    image_pairs = _available_images(image_dir)
    if not image_pairs:
        raise RuntimeError(f"No grid images were found in: {image_dir}")

    cells_by_id = _resolve_cells_by_id(grid_csv)
    placed: list[tuple[GridCell, Path]] = []
    missing_grid_ids: list[int] = []
    for cell_id, image_path in image_pairs:
        cell = cells_by_id.get(cell_id)
        if cell is None:
            missing_grid_ids.append(cell_id)
            continue
        if cell.row_index is None or cell.col_index is None:
            raise RuntimeError(
                f"Grid cell {cell_id} is missing row_index/col_index in {grid_csv}."
            )
        placed.append((cell, image_path))

    if missing_grid_ids:
        missing_preview = ", ".join(str(cell_id) for cell_id in sorted(missing_grid_ids)[:10])
        raise RuntimeError(
            f"Some image IDs do not exist in the grid CSV: {missing_preview}"
        )

    if not placed:
        raise RuntimeError("No stitchable images matched the grid CSV.")

    placed.sort(key=lambda item: (item[0].row_index, item[0].col_index, item[0].cell_id))

    with Image.open(placed[0][1]) as first_image:
        tile_size = (
            max(1, int(round(first_image.size[0] * tile_scale))),
            max(1, int(round(first_image.size[1] * tile_scale))),
        )

    if full_grid:
        grid_cells = list(cells_by_id.values())
        rows = [cell.row_index for cell in grid_cells if cell.row_index is not None]
        cols = [cell.col_index for cell in grid_cells if cell.col_index is not None]
    else:
        rows = [cell.row_index for cell, _ in placed if cell.row_index is not None]
        cols = [cell.col_index for cell, _ in placed if cell.col_index is not None]

    if not rows or not cols:
        raise RuntimeError("Could not determine row/column extents from the grid.")

    min_row = min(rows)
    max_row = max(rows)
    min_col = min(cols)
    max_col = max(cols)

    row_count = max_row - min_row + 1
    col_count = max_col - min_col + 1

    canvas_mode, background_color = _resolve_canvas_mode(image_dir, background=background)
    mosaic = Image.new(
        canvas_mode,
        (col_count * tile_size[0], row_count * tile_size[1]),
        color=background_color,
    )

    for cell, image_path in placed:
        with Image.open(image_path) as image:
            tile = _normalize_tile(image, canvas_mode=canvas_mode, size=tile_size)
        paste_x = (cell.col_index - min_col) * tile_size[0]
        paste_y = (cell.row_index - min_row) * tile_size[1]
        mosaic.paste(tile, (paste_x, paste_y))

    resolved_output = output_path.resolve() if output_path else _default_output_path(image_dir)
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    mosaic.save(resolved_output)

    print(f"Image folder    : {image_dir}")
    print(f"Grid CSV        : {grid_csv}")
    print(f"Tiles placed    : {len(placed)}")
    print(f"Grid extent     : rows {min_row}-{max_row}, cols {min_col}-{max_col}")
    print(f"Tile size       : {tile_size[0]}x{tile_size[1]}")
    print(f"Canvas size     : {mosaic.size[0]}x{mosaic.size[1]}")
    print(f"Saved mosaic    : {resolved_output}")
    return resolved_output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stitch per-cell grid outputs back into a single map image."
    )
    parser.add_argument(
        "--grid-csv",
        default="grid_3.csv",
        help="Grid CSV containing row_index and col_index.",
    )
    parser.add_argument(
        "--image-dir",
        required=True,
        help="Folder containing per-cell images such as masked/ or masks/.",
    )
    parser.add_argument(
        "--output",
        help="Optional output path. Defaults to <image-dir>/<folder>_combined_map.png",
    )
    parser.add_argument(
        "--full-grid",
        action="store_true",
        help="Render against the full grid extent instead of cropping to the available tiles.",
    )
    parser.add_argument(
        "--background",
        choices=["auto", "black", "white"],
        default="auto",
        help="Background for missing cells. auto uses black for masked/, white for visualized_voids/, and black for others.",
    )
    parser.add_argument(
        "--tile-scale",
        type=float,
        default=1.0,
        help="Optional scale factor applied to each tile before stitching, for example 0.25.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    stitch_folder(
        grid_csv=Path(args.grid_csv).resolve(),
        image_dir=Path(args.image_dir).resolve(),
        output_path=Path(args.output).resolve() if args.output else None,
        full_grid=args.full_grid,
        background=args.background,
        tile_scale=args.tile_scale,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
