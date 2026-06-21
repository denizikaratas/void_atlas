from __future__ import annotations

import argparse
import csv
import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from PIL import Image, ImageColor, ImageFilter, ImageOps

from .google_tiles import GoogleSatelliteTileClient, recommend_zoom
from .grid import GridCell, filter_cells, load_grid_cells, overall_bbox
from .osm_mask import CellMaskSummary, OSMMaskBuilder


REMASK_DIR_RE = re.compile(r"remasked_v(\d+)$", re.IGNORECASE)


def _parse_ids(value: str | None) -> set[int] | None:
    if not value:
        return None
    ids: set[int] = set()
    for part in value.split(","):
        token = part.strip()
        if token:
            ids.add(int(token))
    return ids


def _resolve_extra_mask_files(values: list[str] | None) -> list[Path]:
    if not values:
        return []
    return [Path(value).expanduser().resolve() for value in values]


def _resolve_google_api_key() -> str:
    load_dotenv()
    api_key = os.getenv("GOOGLE_MAPS_API_KEY") or os.getenv("API_KEY")
    if not api_key:
        raise RuntimeError("Missing GOOGLE_MAPS_API_KEY (or API_KEY) in the environment.")
    return api_key


def _parse_mask_fill_color(value: str) -> tuple[int, int, int]:
    token = value.strip()
    if not token:
        raise RuntimeError("Mask fill color cannot be empty.")

    if "," in token:
        parts = [part.strip() for part in token.split(",")]
        if len(parts) != 3:
            raise RuntimeError(
                "Mask fill color must be a named color, hex color, or R,G,B triple such as 255,105,180."
            )
        try:
            rgb = tuple(int(part) for part in parts)
        except ValueError as exc:
            raise RuntimeError(f"Invalid mask fill color: {value}") from exc
        if any(channel < 0 or channel > 255 for channel in rgb):
            raise RuntimeError(f"Mask fill color channels must be between 0 and 255: {value}")
        return rgb

    try:
        return ImageColor.getrgb(token)
    except ValueError as exc:
        raise RuntimeError(f"Invalid mask fill color: {value}") from exc


def _expand_mask(mask: Image.Image, expand_px: int) -> Image.Image:
    if expand_px <= 0:
        return mask

    binary_mask = mask.convert("L")
    inverted = ImageOps.invert(binary_mask)
    kernel_size = (expand_px * 2) + 1
    expanded = inverted.filter(ImageFilter.MaxFilter(kernel_size))
    return ImageOps.invert(expanded)


def _mask_black_pixel_ratio(mask: Image.Image) -> float:
    histogram = mask.convert("L").histogram()
    total_pixels = mask.width * mask.height
    if total_pixels <= 0:
        return 0.0
    return float(histogram[0]) / float(total_pixels)


def _mask_satellite_image(
    satellite: Image.Image,
    mask: Image.Image,
    *,
    fill_color: tuple[int, int, int],
) -> Image.Image:
    return Image.composite(
        satellite.convert("RGB"),
        Image.new("RGB", satellite.size, fill_color),
        mask,
    )


def _output_paths(output_dir: Path, cell: GridCell, include_satellite: bool = True) -> dict[str, Path]:
    stem = f"id_{cell.cell_id}"
    paths = {
        "mask": output_dir / "masks" / f"{stem}_mask.png",
        "masked": output_dir / "masked" / f"{stem}_masked.jpg",
        "metadata": output_dir / "metadata" / f"{stem}.json",
    }
    if include_satellite:
        paths["satellite"] = output_dir / "satellite" / f"{stem}.jpg"
    return paths


def _ensure_directories(
    output_dir: Path,
    *,
    include_satellite: bool = True,
    include_cache: bool = True,
) -> None:
    names = ["masks", "masked", "metadata"]
    if include_satellite:
        names.insert(0, "satellite")
    if include_cache:
        names.extend(["cache/google_tiles", "cache/osmnx"])

    for name in names:
        (output_dir / name).mkdir(parents=True, exist_ok=True)


def _next_remask_output_dir(base_output_dir: Path) -> Path:
    max_version = 0
    if base_output_dir.exists():
        for path in base_output_dir.iterdir():
            if not path.is_dir():
                continue
            match = REMASK_DIR_RE.fullmatch(path.name)
            if match:
                max_version = max(max_version, int(match.group(1)))
    return base_output_dir / f"remasked_v{max_version + 1}"


def _append_manifest_row(manifest_path: Path, row: dict[str, object]) -> None:
    existing_rows: dict[str, dict[str, object]] = {}
    fieldnames: list[str] = list(row.keys())

    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames:
                fieldnames = list(reader.fieldnames)
            for existing_row in reader:
                existing_id = str(existing_row.get("id", "")).strip()
                if existing_id:
                    existing_rows[existing_id] = dict(existing_row)

    for key in row.keys():
        if key not in fieldnames:
            fieldnames.append(key)

    existing_rows[str(row["id"])] = row
    ordered_ids = sorted(existing_rows.keys(), key=lambda value: int(float(value)))

    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item_id in ordered_ids:
            writer.writerow(existing_rows[item_id])


def _load_existing_metadata(metadata_path: Path) -> dict[str, Any] | None:
    if not metadata_path.exists():
        return None
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _metadata_fetch_fields(metadata: dict[str, Any] | None) -> tuple[Any, Any, Any, Any, Any]:
    if not metadata:
        return None, None, None, None, None

    fetch_summary = metadata.get("fetch_summary")
    if not isinstance(fetch_summary, dict):
        return metadata.get("zoom"), None, None, None, None

    return (
        metadata.get("zoom"),
        fetch_summary.get("source_pixel_width"),
        fetch_summary.get("source_pixel_height"),
        fetch_summary.get("tile_columns"),
        fetch_summary.get("tile_rows"),
    )


def run_pipeline(args: argparse.Namespace) -> int:
    if args.mask_expand_px < 0:
        raise RuntimeError("--mask-expand-px must be 0 or greater.")

    grid_path = Path(args.grid_csv).resolve()
    base_output_dir = Path(args.output_dir).resolve()
    run_output_dir = _next_remask_output_dir(base_output_dir) if args.remask_only else base_output_dir
    extra_mask_files = _resolve_extra_mask_files(args.extra_mask_file)
    mask_fill_rgb = _parse_mask_fill_color(args.mask_fill_color)

    cells = load_grid_cells(grid_path)
    selected_cells = filter_cells(cells, include_ids=_parse_ids(args.ids), limit=args.limit)
    if not selected_cells:
        raise RuntimeError("No grid cells matched the provided filters.")

    skipped_missing_satellite_ids: list[int] = []
    if args.remask_only:
        existing_satellite_cells: list[GridCell] = []
        for cell in selected_cells:
            satellite_path = _output_paths(base_output_dir, cell)["satellite"]
            if satellite_path.exists():
                existing_satellite_cells.append(cell)
            else:
                skipped_missing_satellite_ids.append(cell.cell_id)

        selected_cells = existing_satellite_cells
        if not selected_cells:
            raise RuntimeError(
                "Remask-only mode found no existing satellite images in output_dir/satellite for the selected cells."
            )

    _ensure_directories(
        run_output_dir,
        include_satellite=not args.remask_only,
        include_cache=not args.remask_only,
    )
    if args.remask_only:
        (base_output_dir / "cache" / "osmnx").mkdir(parents=True, exist_ok=True)

    image_client: GoogleSatelliteTileClient | None = None
    selected_zoom: int | None = None
    if not args.remask_only:
        api_key = _resolve_google_api_key()
        selected_zoom = args.zoom
        if selected_zoom == "auto":
            selected_zoom = recommend_zoom(
                bbox=selected_cells[0].bbox,
                target_size_px=args.output_size,
                min_zoom=args.min_auto_zoom,
                max_zoom=args.max_auto_zoom,
            )
        selected_zoom = int(selected_zoom)

    print(f"Grid CSV        : {grid_path}")
    print(f"Selected cells  : {len(selected_cells)} / {len(cells)}")
    print(f"Mask fill color : {args.mask_fill_color} -> {mask_fill_rgb}")
    print(f"Mask expand px  : {args.mask_expand_px}")
    if args.remask_only:
        print("Fetch mode      : remask-only (reuse existing satellite images)")
        print(f"Source folder   : {base_output_dir}")
        print(f"Remask output   : {run_output_dir}")
        if skipped_missing_satellite_ids:
            preview = ", ".join(str(cell_id) for cell_id in skipped_missing_satellite_ids[:10])
            suffix = " ..." if len(skipped_missing_satellite_ids) > 10 else ""
            print(
                "Skipped cells   : "
                f"{len(skipped_missing_satellite_ids)} without existing satellite images "
                f"({preview}{suffix})"
            )
    else:
        print(f"Output folder   : {run_output_dir}")
        print("Fetch mode      : fetch-and-mask")
        print(f"Google zoom     : {selected_zoom}")
        print(f"Output size     : {args.output_size}x{args.output_size}")
        image_client = GoogleSatelliteTileClient(
            api_key=api_key,
            cache_dir=run_output_dir / "cache" / "google_tiles",
            language=args.google_language,
            region=args.google_region,
            timeout_seconds=args.google_timeout_seconds,
            request_retries=args.google_request_retries,
            retry_backoff_seconds=args.google_retry_backoff_seconds,
        )
    selected_bbox = overall_bbox(selected_cells)
    mask_builder = OSMMaskBuilder.from_grid_bbox(
        bbox=selected_bbox,
        cache_dir=(base_output_dir if args.remask_only else run_output_dir) / "cache" / "osmnx",
        fetch_margin_meters=args.osm_fetch_margin_m,
        extra_mask_files=extra_mask_files,
    )

    print(
        "Mask exclusions : "
        f"{mask_builder.load_summary.exclusion_geometry_count} geometries "
        f"({mask_builder.load_summary.polygon_feature_count} polygons, "
        f"{mask_builder.load_summary.road_feature_count} buffered roads, "
        f"{mask_builder.load_summary.external_feature_count} external polygons"
        f"{f' from {mask_builder.load_summary.external_source_count} file(s)' if mask_builder.load_summary.external_source_count else ''})"
    )
    if extra_mask_files:
        print("Extra masks     : " + ", ".join(str(path) for path in extra_mask_files))

    mask_geojson_path = run_output_dir / "mask_exclusions.geojson"
    mask_feature_count = mask_builder.export_geojson(mask_geojson_path, selected_bbox, dissolve=True)
    print(f"Mask GeoJSON    : {mask_geojson_path} ({mask_feature_count} feature(s))")

    manifest_path = run_output_dir / "manifest.csv"
    processed_count = 0

    for index, cell in enumerate(selected_cells, start=1):
        source_paths = _output_paths(base_output_dir, cell)
        target_paths = _output_paths(run_output_dir, cell, include_satellite=not args.remask_only)
        target_existing_paths = list(target_paths.values())
        if args.skip_existing and all(path.exists() for path in target_existing_paths):
            print(f"[{index}/{len(selected_cells)}] Skip ID {cell.cell_id}: outputs already exist")
            continue

        print(f"[{index}/{len(selected_cells)}] Processing ID {cell.cell_id}")
        try:
            existing_metadata = _load_existing_metadata(source_paths["metadata"])

            if args.remask_only:
                if not source_paths["satellite"].exists():
                    raise RuntimeError(
                        f"Missing existing satellite image for ID {cell.cell_id}: {source_paths['satellite']}"
                    )
                with Image.open(source_paths["satellite"]) as existing_satellite:
                    satellite = existing_satellite.convert("RGB")
                if satellite.width != satellite.height:
                    raise RuntimeError(
                        f"Existing satellite image for ID {cell.cell_id} is not square: "
                        f"{satellite.width}x{satellite.height}"
                    )
                output_size_px = satellite.width
                fetch_summary = None
            else:
                assert image_client is not None
                satellite, fetch_summary = image_client.render_bbox(
                    bbox=cell.bbox,
                    zoom=selected_zoom,
                    output_size_px=args.output_size,
                )
                output_size_px = args.output_size

            mask, mask_summary = mask_builder.render_mask(
                bbox=cell.bbox,
                output_size_px=output_size_px,
            )
            if args.mask_expand_px > 0:
                mask = _expand_mask(mask=mask, expand_px=args.mask_expand_px)
                mask_summary = CellMaskSummary(
                    candidate_geometry_count=mask_summary.candidate_geometry_count,
                    black_pixel_ratio=_mask_black_pixel_ratio(mask),
                )
            masked = _mask_satellite_image(
                satellite=satellite,
                mask=mask,
                fill_color=mask_fill_rgb,
            )

            if not args.remask_only:
                satellite.save(target_paths["satellite"], format="JPEG", quality=95, subsampling=0)
            mask.save(target_paths["mask"], format="PNG")
            masked.save(target_paths["masked"], format="JPEG", quality=95, subsampling=0)

            metadata: dict[str, Any] = existing_metadata.copy() if existing_metadata else {}
            metadata.update({
                "cell_id": cell.cell_id,
                "grid_bbox_wgs84": asdict(cell.bbox),
                "zoom": (
                    metadata.get("zoom")
                    if args.remask_only
                    else selected_zoom
                ),
                "output_size_px": output_size_px,
                "mask_summary": asdict(mask_summary),
                "row_index": cell.row_index,
                "col_index": cell.col_index,
                "fid": cell.fid,
                "processing_mode": "remask_only" if args.remask_only else "fetch_and_mask",
                "satellite_reused": bool(args.remask_only),
                "source_output_dir": str(base_output_dir),
                "output_dir": str(run_output_dir),
                "extra_mask_files": [str(path) for path in extra_mask_files],
                "mask_fill_color": args.mask_fill_color,
                "mask_fill_rgb": list(mask_fill_rgb),
                "mask_expand_px": args.mask_expand_px,
            })
            if fetch_summary is not None:
                metadata["fetch_summary"] = asdict(fetch_summary)
            if args.remask_only:
                metadata["source_satellite_path"] = str(source_paths["satellite"])
            target_paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")

            zoom_value, source_pixel_width, source_pixel_height, tile_columns, tile_rows = _metadata_fetch_fields(metadata)
            manifest_row = {
                "id": cell.cell_id,
                "row_index": cell.row_index,
                "col_index": cell.col_index,
                "west": cell.bbox.west,
                "south": cell.bbox.south,
                "east": cell.bbox.east,
                "north": cell.bbox.north,
                "zoom": zoom_value,
                "source_pixel_width": round(float(source_pixel_width), 3) if source_pixel_width is not None else "",
                "source_pixel_height": round(float(source_pixel_height), 3) if source_pixel_height is not None else "",
                "tile_columns": tile_columns if tile_columns is not None else "",
                "tile_rows": tile_rows if tile_rows is not None else "",
                "mask_black_ratio": round(mask_summary.black_pixel_ratio, 6),
                "satellite_path": str(source_paths["satellite"] if args.remask_only else target_paths["satellite"]),
                "mask_path": str(target_paths["mask"]),
                "masked_path": str(target_paths["masked"]),
                "processing_mode": "remask_only" if args.remask_only else "fetch_and_mask",
                "mask_fill_color": args.mask_fill_color,
                "mask_expand_px": args.mask_expand_px,
            }
            _append_manifest_row(manifest_path, manifest_row)
            processed_count += 1
        except Exception as exc:
            print(f"[{index}/{len(selected_cells)}] FAILED ID {cell.cell_id}: {exc}")
            continue

    print(f"Finished. New outputs written for {processed_count} cell(s).")
    if args.remask_only:
        print(f"Remask dataset  : {run_output_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch exact-bounds Google satellite imagery and aligned OSM masks for each grid cell.",
    )
    parser.add_argument("--grid-csv", default="grid_3.csv", help="Path to the input grid CSV.")
    parser.add_argument("--output-dir", default="output/exact_bounds_dataset", help="Where outputs will be written.")
    parser.add_argument("--output-size", type=int, default=640, help="Square output size in pixels.")
    parser.add_argument(
        "--zoom",
        default="auto",
        help='Google tile zoom level. Use an integer such as "20" or "auto".',
    )
    parser.add_argument("--min-auto-zoom", type=int, default=18, help="Lower bound when --zoom=auto.")
    parser.add_argument("--max-auto-zoom", type=int, default=21, help="Upper bound when --zoom=auto.")
    parser.add_argument("--osm-fetch-margin-m", type=float, default=40.0, help="Extra OSM fetch margin around the whole grid.")
    parser.add_argument(
        "--mask-fill-color",
        default="black",
        help=(
            "Masked-out fill color for the RGB images in masked/. "
            'Examples: "black", "pink", "#ff69b4", or "255,105,180".'
        ),
    )
    parser.add_argument(
        "--mask-expand-px",
        type=int,
        default=0,
        help="Expand the raster mask outward by this many pixels before saving masks/ and masked/.",
    )
    parser.add_argument("--ids", help="Optional comma-separated list of cell IDs to process.")
    parser.add_argument("--limit", type=int, help="Optional maximum number of cells to process.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip cells whose outputs already exist.")
    parser.add_argument(
        "--extra-mask-file",
        action="append",
        help=(
            "Optional local GeoJSON mask dataset to merge with the OSM exclusions. "
            "Repeat the flag to include multiple files."
        ),
    )
    parser.add_argument(
        "--remask-only",
        action="store_true",
        help=(
            "Reuse existing satellite images from output_dir/satellite and rebuild only masks, masked outputs, "
            "metadata, and manifest rows into a new output_dir/remasked_vN dataset."
        ),
    )
    parser.add_argument("--google-language", default="en-US", help="Language used when creating the Google tile session.")
    parser.add_argument("--google-region", default="US", help="Region used when creating the Google tile session.")
    parser.add_argument("--google-timeout-seconds", type=int, default=60, help="HTTP timeout for Google tile requests.")
    parser.add_argument("--google-request-retries", type=int, default=5, help="Retry count for transient Google tile failures.")
    parser.add_argument("--google-retry-backoff-seconds", type=float, default=2.0, help="Base backoff in seconds between Google tile retries.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
