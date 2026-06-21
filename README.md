# Exact Bounds Vacant-Lot Dataset Pipeline

This replaces the old center-based scripts with an exact-bounds workflow:

- Every cell is read directly from `grid_3.csv`.
- `top`, `bottom`, `left`, and `right` are normalized before use, because the CSV is not consistently north-up.
- Google imagery is cropped from the exact cell bbox in Web Mercator.
- OSM exclusions are fetched once for the whole grid, then clipped per cell.
- Road masking is buffered in meters before rasterization, so thickness does not depend on pixel guesswork.

Important geometry note:

- The cells in `grid_3.csv` are exact WGS84 rectangles, but they are not square in ground meters.
- This pipeline preserves the exact bbox and then rescales each cell to a square output image for AI use.
- If you need meter-true square chips instead of exact geographic bounds, regenerate the grid in a projected CRS in QGIS first.

## Output layout

Running the pipeline writes:

- `output/exact_bounds_dataset/satellite/`
- `output/exact_bounds_dataset/masks/`
- `output/exact_bounds_dataset/masked/`
- `output/exact_bounds_dataset/metadata/`
- `output/exact_bounds_dataset/manifest.csv`
- `output/exact_bounds_dataset/mask_exclusions.geojson`

## Environment

The code reads `GOOGLE_MAPS_API_KEY` from `.env`. For backward compatibility it also accepts the old `API_KEY` name.

For AI analysis:

- Pixtral mode reads `MISTRAL_API_KEY`
- Gemini mode reads `GEMINI_API_KEY` or `GOOGLE_API_KEY`
- OpenAI mode reads `OPENAI_API_KEY`
- If `--model` is omitted, Pixtral mode reads `PIXTRAL_MODEL` (or `MISTRAL_MODEL`), Gemini mode reads `GEMINI_MODEL`, and OpenAI mode reads `OPENAI_MODEL`
- You can start from `.env_example`

Google requirement:

- Enable the Google Map Tiles API for the key.

## Create the virtual environment

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install .
```

Windows PowerShell:

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install .
```

## Run the dataset builder

Process the whole CSV:

```bash
python scripts/fetch_and_mask.py --grid-csv grid_3.csv --output-dir output/exact_bounds_dataset --skip-existing
```

After `pip install .`, the same command is also available as:

```bash
fetch-and-mask --grid-csv grid_3.csv --output-dir output/exact_bounds_dataset --skip-existing
```

Process a small test batch first:

```bash
python scripts/fetch_and_mask.py --grid-csv grid_3.csv --ids 1,2,3 --output-dir output/test_run
```

Useful options:

- `--zoom auto` chooses the first zoom whose shorter bbox dimension is at least the output size.
- `--zoom 20` forces a fixed Google zoom.
- `--output-size 640` controls final image size.
- `--limit 10` is useful for smoke tests.
- `--skip-existing` lets you rerun safely after a network failure.
- `--mask-fill-color pink` changes the masked-out color in `masked/`. It accepts named colors, hex colors, or `R,G,B` triples such as `255,105,180`.
- `--mask-expand-px 4` expands the raster mask outward by 4 pixels before saving both `masks/` and `masked/`.
- `--extra-mask-file /path/to/file.geojson` merges one or more local GeoJSON polygon datasets into the exclusion mask alongside OSM.
- `--google-request-retries 5` and `--google-retry-backoff-seconds 2` control retry behavior for transient Google tile errors.

Important mask behavior:

- `masks/` stays a binary PNG mask even if you set `--mask-fill-color`
- `--mask-fill-color` only affects the RGB images written into `masked/`
- `--mask-expand-px` affects both the saved binary mask and the masked RGB output
- these options work in both normal fetch mode and `--remask-only`

Automatic vector export:

- every fetch or remask run also writes `mask_exclusions.geojson`
- this GeoJSON is the combined exclusion mask polygon layer clipped to the processed grid extent
- load it directly in QGIS to inspect the mask coverage as vectors instead of raster mask images

Current OSM exclusions:

- `building=*`
- `highway=*` with buffered road widths, excluding pedestrian-only path types
- `leisure`: `park`, `garden`, `playground`, `sports_centre`, `pitch`, `stadium`, `track`
- `landuse`: `recreation_ground`, `grass`, `cemetery`, `industrial`, `commercial`, `retail`, `construction`, `brownfield`, `greenfield`

Merge your Istanbul green/open-space file with OSM during fetch:

```bash
fetch-and-mask \
  --grid-csv grid_3.csv \
  --output-dir output/exact_bounds_dataset \
  --extra-mask-file "/Users/kayakapagan/Downloads/İstanbul Kentsel Açık ve Yeşil Alan Koordinatları"
```

Fetch with pink masked-out areas and slightly larger masks:

```bash
fetch-and-mask \
  --grid-csv grid_3.csv \
  --output-dir output/exact_bounds_dataset \
  --mask-fill-color pink \
  --mask-expand-px 4
```

### Remask existing satellite images without Google

If you want to keep the already fetched satellite images and only refresh the OSM-derived masks, use `--remask-only`.

This mode:

- reads existing images from `output_dir/satellite/`
- fetches current OSM features again
- writes a new versioned dataset such as `output_dir/remasked_v1/`, `output_dir/remasked_v2/`, and so on
- rebuilds `masks/`, `masked/`, `metadata/`, and `manifest.csv` inside that new version folder
- writes `mask_exclusions.geojson` inside that new version folder
- does **not** call Google image fetching for those cells

Update all currently available fetched cells:

```bash
fetch-and-mask --grid-csv grid_3.csv --output-dir output/exact_bounds_dataset --remask-only
```

Update only a few cells:

```bash
fetch-and-mask --grid-csv grid_3.csv --output-dir output/exact_bounds_dataset --remask-only --ids 1,2,3
```

Refresh masks with the Istanbul green/open-space dataset merged in:

```bash
fetch-and-mask \
  --grid-csv grid_3.csv \
  --output-dir output/exact_bounds_dataset \
  --remask-only \
  --extra-mask-file "/Users/kayakapagan/Downloads/İstanbul Kentsel Açık ve Yeşil Alan Koordinatları"
```

Refresh masks with a larger exclusion offset and a custom masked color:

```bash
fetch-and-mask \
  --grid-csv grid_3.csv \
  --output-dir output/exact_bounds_dataset \
  --remask-only \
  --mask-fill-color "#ff69b4" \
  --mask-expand-px 4
```

Important behavior:

- `--remask-only` automatically processes only cells that already have a satellite image in `output_dir/satellite/`
- cells without an existing satellite image are skipped automatically
- the original `output_dir/satellite/` folder remains the source; remask runs do not duplicate satellite images
- each remask run creates the next available folder name under the base output directory
- `--extra-mask-file` works in both normal fetch mode and remask-only mode
- do **not** combine `--remask-only` with `--skip-existing` if your goal is to refresh masks, because `--skip-existing` will skip cells whose current outputs already exist inside the new remask dataset

Example resulting structure:

```text
output/exact_bounds_dataset/
  satellite/
  masks/
  masked/
  metadata/
  manifest.csv
  remasked_v1/
    mask_exclusions.geojson
    masks/
    masked/
    metadata/
    manifest.csv
  remasked_v2/
    mask_exclusions.geojson
    masks/
    masked/
    metadata/
    manifest.csv
```

If you want to run AI analysis on a remasked dataset, point `analyze-masked-images --image-dir` to the corresponding `remasked_vN/masked/` folder.

## Run the AI analysis

The analysis command reads images from `output/exact_bounds_dataset/masked/` and writes one CSV row per image.

Important defaults:

- `--mode pixtral` is the default if `--mode` is not passed
- `--image-kind masked` is the default if `--image-kind` is not passed
- `--grid-csv` defaults to `grid_3.csv`
- `--output-csv` is where the analysis rows are written
- `--visual-dir` is optional; if you omit it, the folder is derived from `--output-csv`
- `--skip-existing` lets you resume safely without rewriting rows already present in the CSV

### Analysis modes

`analyze-masked-images` currently supports three backends:

- `--mode pixtral`
  - Uses Mistral
  - Default model fallback: `pixtral-12b-2409`
  - API key: `MISTRAL_API_KEY`
- `--mode gemini`
  - Uses Google's Gemini API
  - Default model fallback: `gemini-2.5-flash`
  - API key: `GEMINI_API_KEY` or `GOOGLE_API_KEY`
- `--mode openai`
  - Uses OpenAI vision-capable chat models
  - Default model fallback: `gpt-5.2`
  - API key: `OPENAI_API_KEY`
  - Uses OpenAI Structured Outputs with a strict JSON Schema for the detections list

If you do not pass `--model`, the command first looks for the mode-specific model in `.env`:

- Pixtral: `PIXTRAL_MODEL` or `MISTRAL_MODEL`
- Gemini: `GEMINI_MODEL`
- OpenAI: `OPENAI_MODEL`

Use Pixtral on the masked images:

```bash
python scripts/analyze_masked_images.py --mode pixtral --image-kind masked --grid-csv grid_3.csv --image-dir output/exact_bounds_dataset/masked --output-csv output/exact_bounds_dataset/mistral_analysis.csv --save-visuals --skip-existing
```

After `pip install .`, you can also run:

```bash
analyze-masked-images --mode pixtral --image-kind masked --grid-csv grid_3.csv --image-dir output/exact_bounds_dataset/masked --output-csv output/exact_bounds_dataset/mistral_analysis.csv --save-visuals --skip-existing
```

Use Gemini on the masked images:

```bash
analyze-masked-images --mode gemini --image-kind masked --image-dir output/exact_bounds_dataset/masked --output-csv output/exact_bounds_dataset/gemini_analysis.csv --save-visuals --skip-existing
```

Use OpenAI on the masked images:

```bash
analyze-masked-images --mode openai --image-kind masked --image-dir output/exact_bounds_dataset/masked --output-csv output/exact_bounds_dataset/openai_analysis.csv --save-visuals --skip-existing
```

Use OpenAI on the plain unmasked satellite tiles:

```bash
analyze-masked-images --mode openai --image-kind plain --image-dir output/exact_bounds_dataset/satellite --output-csv output/exact_bounds_dataset/openai_plain_analysis.csv --save-visuals --skip-existing
```

Run a small test subset first:

```bash
analyze-masked-images --mode pixtral --image-kind masked --image-dir output/exact_bounds_dataset/masked --output-csv output/exact_bounds_dataset/mistral_analysis.csv --ids 1,2,3 --save-visuals
```

Use a custom model explicitly:

```bash
analyze-masked-images --mode gemini --image-kind masked --model gemini-2.5-flash --image-dir output/exact_bounds_dataset/masked --output-csv output/exact_bounds_dataset/gemini_analysis.csv --ids 1,2,3
```

Or try OpenAI `gpt-5.2` explicitly:

```bash
analyze-masked-images --mode openai --image-kind masked --model gpt-5.2 --image-dir output/exact_bounds_dataset/masked --output-csv output/exact_bounds_dataset/openai_analysis.csv --ids 1,2,3
```

### Gemini batch mode

Gemini also supports asynchronous batch processing for lower-cost runs.

Submit and wait in one command:

```bash
analyze-masked-images --mode gemini --image-kind masked --gemini-batch --image-dir output/exact_bounds_dataset/masked --output-csv output/exact_bounds_dataset/gemini_analysis.csv --save-visuals --skip-existing
```

Submit Gemini batch jobs without waiting:

```bash
analyze-masked-images --mode gemini --image-kind masked --gemini-batch --gemini-batch-submit-only --image-dir output/exact_bounds_dataset/masked --output-csv output/exact_bounds_dataset/gemini_analysis.csv --save-visuals --skip-existing
```

Resume a previously submitted Gemini batch run:

```bash
analyze-masked-images --mode gemini --image-kind masked --gemini-batch --gemini-batch-resume --image-dir output/exact_bounds_dataset/masked --output-csv output/exact_bounds_dataset/gemini_analysis.csv --save-visuals --skip-existing
```

How batch mode works:

- `--gemini-batch` switches Gemini from per-image requests to batch jobs
- `--gemini-batch-submit-only` creates the jobs and exits immediately
- `--gemini-batch-resume` loads the saved manifest and continues polling later
- if `--gemini-batch-manifest` is omitted, the manifest path is derived from `--output-csv`
- the batch manifest stores the submitted job names and prevents already-written jobs from being duplicated on resume

Key analysis flags:

- `--mode pixtral` uses Mistral and defaults to `pixtral-12b-2409`
- `--mode gemini` uses Gemini and defaults to `gemini-2.5-flash`
- `--mode openai` uses OpenAI and defaults to `gpt-5.2`
- `--image-kind masked` expects files like `id_123_masked.jpg`
- `--image-kind plain` expects plain tiles like `id_123.jpg` in a folder such as `output/exact_bounds_dataset/satellite`
- strict schema enforcement currently applies only to `--mode openai`; Pixtral and Gemini still rely on prompt-constrained JSON
- `--gemini-batch` uses Gemini Batch API for asynchronous lower-cost processing
- `--gemini-batch-max-requests` and `--gemini-batch-max-bytes` control how inline Gemini batch jobs are chunked
- `--gemini-batch-submit-only` submits jobs and exits, while `--gemini-batch-resume` polls an existing manifest later
- `--model` overrides the provider-specific model name
- `--system-prompt-file` lets you override the built-in system prompt without editing the code
- `--ids 1,2,3` analyzes only the listed grid IDs
- `--limit 10` analyzes only the first matching images after sorting by numeric ID
- `--temperature` controls model randomness
- `--max-retries` and `--retry-sleep-seconds` control API retry behavior
- `--sleep-seconds` adds a pause between successful non-batch requests
- If `--model` is omitted, the provider-specific default is read from `.env` first and only falls back to the built-in default if the env variable is missing
- If `--visual-dir` is omitted, labeled preview images go into a folder derived from `--output-csv`
- If `--gemini-batch-manifest` is omitted, the batch manifest path is derived from `--output-csv`

Analysis outputs:

- `output/exact_bounds_dataset/mistral_analysis.csv`
- `output/exact_bounds_dataset/gemini_analysis.csv`
- `output/exact_bounds_dataset/openai_analysis.csv`
- a visual folder derived from the CSV name, for example `output/exact_bounds_dataset/mistral_analysis_visualized_voids/`
- for Gemini batch mode, a manifest file derived from the CSV name, for example `output/exact_bounds_dataset/gemini_analysis_gemini_batch_manifest.json`

The CSV contains:

- `id`
- `classification`
- `void_subclasses`
- `is_void`
- `detection_count`
- `detections_json`
- `permeability`
- `confidence`
- `description`
- `image_width_px`
- `image_height_px`
- `detected_point_x_px`
- `detected_point_y_px`
- `detected_point_lon`
- `detected_point_lat`
- `detected_point_source`
- `detected_point_note`
- `image_path`
- `visual_path`

Point behavior:

- The model is now asked to return only a `detections` list, not a separate tile-level summary object.
- Each tile still writes one summary row for backward compatibility.
- `detections_json` stores the full list of detected vacant patches in that tile, each with its own class, confidence, permeability, description, and center-like interior point inside the detected void area.
- `detection_count` stores how many detections were returned in that tile.
- The summary fields still exist and are derived from the strongest detection so older downstream steps keep working.
- If the detections list is empty, the summary fields resolve to `NoVoid`.
- The prompt now tells the model not to treat isolated trees, single cars, or thin leftover gaps directly in front of masked buildings and roads as valid voids.
- The analysis prompt is color-aware: it reads `mask_fill_rgb` from the sibling `metadata/` file when available, so remasked datasets with pink or other custom fill colors are described correctly to the model.
- For plain `--image-kind plain` runs, the analyzer uses a separate unmasked-image prompt and disables mask-fill-based point refinement.
- Every returned pixel point is converted to WGS84 coordinates from the exact grid bbox.
- Before export, AI points are validated against the masked image and can be refined toward the local center of the nearest visible non-mask void area.
- If the AI cannot provide a reliable point, the pipeline falls back to the bbox center and records that in `detected_point_source` and `detected_point_note`.

Compatibility note:

- Old analysis CSVs without `detection_count` and `detections_json` do not match the current schema.
- Rename or remove older results CSVs before rerunning a full analysis with the updated code.

## Stitch a folder back into one map image

You can reconstruct the processed grid tiles back into one large image.

This is useful for:

- seeing the stitched masked satellite map from `masked/`
- seeing the stitched binary mask-only map from `masks/`
- seeing the stitched void-preview map from `visualized_voids/`

Use the Python wrapper:

```bash
python scripts/stitch_grid_folder.py --grid-csv grid_3.csv --image-dir output/exact_bounds_dataset/masked
python scripts/stitch_grid_folder.py --grid-csv grid_3.csv --image-dir output/exact_bounds_dataset/masks
python scripts/stitch_grid_folder.py --grid-csv grid_3.csv --image-dir output/exact_bounds_dataset/visualized_voids --full-grid --tile-scale 0.25
```

After `pip install .`, the CLI is also available as:

```bash
stitch-grid-map --grid-csv grid_3.csv --image-dir output/exact_bounds_dataset/masked
stitch-grid-map --grid-csv grid_3.csv --image-dir output/exact_bounds_dataset/masks
stitch-grid-map --grid-csv grid_3.csv --image-dir output/exact_bounds_dataset/visualized_voids --full-grid --tile-scale 0.25
```

Default outputs:

- `output/exact_bounds_dataset/masked/masked_combined_map.png`
- `output/exact_bounds_dataset/masks/masks_combined_map.png`
- `output/exact_bounds_dataset/visualized_voids/visualized_voids_combined_map.png`

Behavior:

- If you stitch `masked/`, the output is the combined masked satellite map
- If you stitch `masks/`, the output is the combined binary mask map
- If you stitch `visualized_voids/`, existing preview tiles are placed on the grid and missing cells are white when you use `--full-grid`
- The stitcher uses `row_index` and `col_index` from `grid_3.csv`
- By default it crops to the extent of the available tiles only
- Use `--full-grid` if you want the full grid extent with blank areas for missing tiles
- Use `--background white` or `--background black` to override the missing-cell color manually
- `--background auto` is the default; it uses black for `masked/`, black for `masks/`, and white for folders whose name contains `visualized_voids`
- Use `--tile-scale 0.25` or similar if the full stitched image would otherwise be very large
- Use `--output path/to/file.png` to override the default output location

## Export AI results to GeoJSON

```bash
python scripts/export_results_geojson.py --grid-csv grid_3.csv --results-csv path/to/analysis.csv --output-dir output/geojson
```

After `pip install .`, you can also run:

```bash
export-results-geojson --grid-csv grid_3.csv --results-csv path/to/analysis.csv --output-dir output/geojson
```

This writes:

- `output/geojson/all_cells.geojson`
- `output/geojson/void_cells.geojson`
- `output/geojson/void_points.geojson`
- `output/geojson/void_detection_points.geojson`

What each file contains:

- `all_cells.geojson` contains every grid cell polygon.
- `void_cells.geojson` contains only the cells where the summary result is void-positive.
- `void_points.geojson` contains one summary point per positive cell.
- `void_detection_points.geojson` contains one point per detection from `detections_json`, so a single tile can contribute multiple points.

## Score void accessibility

Use the exported void points together with the walking street network to calculate:

- intersection density inside a `300 m` buffer
- mean edge betweenness inside that same buffer
- WorldPop population inside that same buffer
- Overture place activity around that same buffer
- normalized `0-1` scores across the processed point layer
- a final weighted accessibility score

The command derives the study area from `grid_3.csv`, expands that bbox by `500 m` for the street network, downloads the walking network with OSMnx, computes exact edge betweenness centrality, reads the WorldPop raster for demographics, downloads Overture Places for activity, and writes both scored void outputs and scored network layers for QGIS.

Default workflow, one score per detected void patch:

```bash
score-void-accessibility \
  --points-geojson output/geojson/void_detection_points.geojson \
  --grid-csv grid_3.csv \
  --output-dir output/accessibility
```

If you want one score per tile-summary point instead:

```bash
score-void-accessibility \
  --points-geojson output/geojson/void_points.geojson \
  --grid-csv grid_3.csv \
  --output-dir output/accessibility_summary_points
```

Useful options:

- `--buffer-m 300` sets the local accessibility buffer radius around each void point
- `--network-buffer-m 500` adds extra context around the full grid before the walking network is downloaded
- `--population-raster data/tur_pop_2026_CN_100m_R2025A_v1.tif` sets the WorldPop raster used to measure local population inside each void buffer
- `--overture-cache-dir output/cache/overturemaps` sets where Overture Places downloads are cached for reuse
- `--refresh-overture-cache` forces a fresh Overture Places download even if a matching bbox cache file already exists
- `--weight-density 0.5`
- `--weight-betweenness 0.5`

Outputs:

- `output/accessibility/void_accessibility_points.geojson`
- `output/accessibility/void_accessibility_buffers_300m.geojson`
- `output/accessibility/void_accessibility_scores.csv`
- `output/accessibility/walking_network_edges_betweenness.geojson`
- `output/accessibility/walking_network_nodes.geojson`

Important notes:

- run `export-results-geojson` first so the input point layers exist
- the default scoring layer is `void_detection_points.geojson`, which requires a results CSV created with the current multi-detection analysis schema
- the command also computes `population_sum_buffer`, `population_density_per_ha`, and a separate normalized `demographics_score` from the WorldPop raster
- the command also computes `poi_count`, six per-category POI counts, `shannon_diversity`, and a separate normalized `activity_score` from Overture Places
- `accessibility_score` stays street-only; `demographics_score` and `activity_score` are reported in parallel and are not folded into that final street score
- population is summed with area-weighted raster overlap inside the same `300 m` buffer used for the street metrics
- activity uses Overture `place` features only in v1 and assigns each POI to exactly one bucket using this priority: transit, education, health, civic, food, shops
- the six activity buckets are: food, shops, education, civic, health, and transit
- the transit bucket is intentionally station-focused in v1 because ordinary stop coverage in Overture Places can be sparse
- Overture Places downloads are cached locally by study-area bbox plus buffer radius and reused on reruns unless `--refresh-overture-cache` is set
- edge betweenness is computed exactly for the full study-area walking graph, so district-scale runs can take a while
- if all void points have the same raw density or the same raw mean betweenness, that normalized metric resolves to `0.5` for all of them
- if all void points have the same `population_density_per_ha`, `demographics_score` resolves to `0.5` for all of them
- if all void points have the same `poi_count` or the same `shannon_diversity`, that normalized activity sub-score resolves to `0.5` for all of them

## Why the old code was wrong

The old scripts computed a new square around the cell center from `zoom` and `size`. That means the downloaded image bounds were not the same as the CSV cell bounds, so the OSM mask and the exported polygons were shifted relative to the real grid.
