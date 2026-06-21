from __future__ import annotations

import argparse
import base64
from collections import deque
import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mistralai.client import Mistral
import numpy as np
from PIL import Image, ImageDraw
import requests

from .grid import GridCell, load_grid_cells


DEFAULT_MODELS = {
    "pixtral": "pixtral-12b-2409",
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-5.2",
}
ENV_MODEL_KEYS = {
    "pixtral": ("PIXTRAL_MODEL", "MISTRAL_MODEL"),
    "gemini": ("GEMINI_MODEL", "NANOBANANA_MODEL"),
    "openai": ("OPENAI_MODEL",),
}
IMAGE_NAME_RE = re.compile(r"^id_(?P<cell_id>.+?)(?:_masked)?\.(?:jpg|jpeg|png)$", re.IGNORECASE)
GEMINI_API_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_BATCH_API_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchGenerateContent"
GEMINI_BATCH_STATUS_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/{name}"
OPENAI_CHAT_COMPLETIONS_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_GEMINI_BATCH_MAX_REQUESTS = 25
DEFAULT_GEMINI_BATCH_MAX_BYTES = 18_000_000
TERMINAL_BATCH_STATES = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
    "BATCH_STATE_SUCCEEDED",
    "BATCH_STATE_FAILED",
    "BATCH_STATE_CANCELLED",
    "BATCH_STATE_EXPIRED",
}
SUCCESS_BATCH_STATES = {
    "JOB_STATE_SUCCEEDED",
    "BATCH_STATE_SUCCEEDED",
}

MASKED_SYSTEM_PROMPT = """
You are an expert Urban Morphologist analyzing pre-masked satellite images for vacant-lot detection.

Image rules:
- Uniform flat-color exclusion regions represent already-masked buildings, roads, or excluded infrastructure. Ignore those exclusion-fill regions completely.
- Analyze only the visible satellite-image content outside the exclusion-fill regions.
- Do not confuse ordinary shadows with the exclusion fill. Shadows may be dark, but they still belong to real image content and should be judged by surrounding texture and context. The exclusion fill is intentionally flat and visually uniform.

Classes:
1. UnusedGreenVoid
   - Overgrown vegetation, weeds, scrubland, unmanaged greenery
2. NonVegetatedVoid
   - Bare soil, dirt, gravel, rubble, demolition ground, empty concrete slab
3. InformalParking
   - Disorganized parking on unpaved or semi-paved open ground
4. NoVoid
   - Use only if all visible non-masked areas are clearly not vacant lots

Instructions:
- Check all four corners and the center before deciding.
- Do not classify based on brightness alone. Judge texture and land-cover appearance.
- A small visible non-masked patch can still be a valid void.
- Do not count isolated tree crowns, single vehicles, or tiny leftover strips immediately adjacent to masked buildings, walls, or roads as voids.
- A valid void should read as an actual open-area patch with visible spatial extent, not just a narrow edge remnant or a thin gap in front of masked structures.
- Detect up to 5 distinct vacant patches when they are clearly separate from each other.
- Here, "vacant patch" means the detected void area itself, not the whole image tile.
- For each detected vacant patch, return one center-like interior point near the visual middle of that detected void area, not just any point inside it.
- Prefer a point that is as central as possible relative to the detected void shape and clearly away from the void edges when the image allows that judgment.
- Every point must use image pixel coordinates: x increases from left to right, y increases from top to bottom.
- Do not use the image center unless the image center is actually near the middle of a detected vacant patch.
- If you cannot identify a reliable internal point for a detection, return null for that point and explain why.
- If there are no valid vacant patches, return an empty detections list.

Return strictly valid JSON with this shape:
{
  "detections": [
    {
      "classification": "UnusedGreenVoid | NonVegetatedVoid | InformalParking",
      "void_subclasses": [],
      "permeability_index": 0.0,
      "confidence_score": 0.0,
      "description": "short explanation for this specific patch",
      "detected_point_px": {"x": 0, "y": 0} or null,
      "detected_point_note": "brief note about how central the point is within the detected void area, or why no reliable center-like point was returned"
    }
  ]
}
""".strip()

PLAIN_SYSTEM_PROMPT = """
You are an expert Urban Morphologist analyzing unmasked satellite images for vacant-lot detection.

Image rules:
- This is a plain satellite image with no exclusion mask applied.
- Analyze the full visible image area.
- Do not confuse dark shadows with empty land. Judge dark regions using surrounding texture, context, boundaries, and urban context.

Classes:
1. UnusedGreenVoid
   - Overgrown vegetation, weeds, scrubland, unmanaged greenery on clearly unused land
2. NonVegetatedVoid
   - Bare soil, dirt, gravel, rubble, demolition ground, empty concrete slab, or visibly unused open ground
3. InformalParking
   - Disorganized parking on unpaved or semi-paved open ground
4. NoVoid
   - Use only if there are no clearly valid vacant patches in the image

Instructions:
- Check all four corners and the center before deciding.
- Do not classify based on brightness alone. Judge texture, land-cover appearance, boundaries, and surrounding urban context.
- A valid void must read as a real open-area patch with visible spatial extent.
- Do not count isolated tree crowns, single vehicles, narrow strips along roads, tiny edge gaps beside buildings, medians, or leftover fragments immediately in front of buildings as voids.
- Do not count clearly active formal uses such as maintained parks, sports fields, organized parking lots, occupied courtyards, standard roads, or building roofs as voids.
- Prefer patches that appear spatially legible as unused or underused land rather than simply open surfaces.
- Detect up to 5 distinct vacant patches when they are clearly separate from each other.
- Here, "vacant patch" means the detected void area itself, not the whole image tile.
- For each detected vacant patch, return one center-like interior point near the visual middle of that detected void area.
- Prefer a point that is as central as possible relative to the detected void shape and clearly away from the void edges when the image allows that judgment.
- Every point must use image pixel coordinates: x increases from left to right, y increases from top to bottom.
- Do not use the image center unless the image center is actually near the middle of a detected vacant patch.
- If you cannot identify a reliable internal point for a detection, return null for that point and explain why.
- If there are no valid vacant patches, return an empty detections list.

Return strictly valid JSON with this shape:
{
  "detections": [
    {
      "classification": "UnusedGreenVoid | NonVegetatedVoid | InformalParking",
      "void_subclasses": [],
      "permeability_index": 0.0,
      "confidence_score": 0.0,
      "description": "short explanation for this specific patch",
      "detected_point_px": {"x": 0, "y": 0} or null,
      "detected_point_note": "brief note about how central the point is within the detected void area, or why no reliable center-like point was returned"
    }
  ]
}
""".strip()


COLOR_MAP = {
    "UnusedGreenVoid": (0, 170, 0),
    "NonVegetatedVoid": (230, 140, 20),
    "InformalParking": (210, 0, 0),
    "NoVoid": (90, 90, 90),
}
MASK_FILL_COLOR_THRESHOLD = 28
POINT_REFINEMENT_WINDOW_RADIUS = 96


def _openai_detection_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "vacant_lot_detections",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "detections": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "classification": {
                                    "type": "string",
                                    "enum": [
                                        "UnusedGreenVoid",
                                        "NonVegetatedVoid",
                                        "InformalParking",
                                    ],
                                },
                                "void_subclasses": {
                                    "type": "array",
                                    "items": {
                                        "type": "string",
                                    },
                                },
                                "permeability_index": {
                                    "type": "number",
                                },
                                "confidence_score": {
                                    "type": "number",
                                },
                                "description": {
                                    "type": "string",
                                },
                                "detected_point_px": {
                                    "type": ["object", "null"],
                                    "additionalProperties": False,
                                    "properties": {
                                        "x": {
                                            "type": "number",
                                        },
                                        "y": {
                                            "type": "number",
                                        },
                                    },
                                    "required": ["x", "y"],
                                },
                                "detected_point_note": {
                                    "type": "string",
                                },
                            },
                            "required": [
                                "classification",
                                "void_subclasses",
                                "permeability_index",
                                "confidence_score",
                                "description",
                                "detected_point_px",
                                "detected_point_note",
                            ],
                        },
                    },
                },
                "required": ["detections"],
            },
        },
    }


def _load_mistral_api_key() -> str:
    load_dotenv()
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise RuntimeError("Missing MISTRAL_API_KEY in .env or environment.")
    return api_key


def _load_gemini_api_key() -> str:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) in .env or environment.")
    return api_key


def _load_openai_api_key() -> str:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY in .env or environment.")
    return api_key


def _image_to_data_url(image_path: Path) -> str:
    mime = "image/jpeg" if image_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def _extract_response_text(content: Any) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue

            if isinstance(item, dict):
                if item.get("type") == "text" and item.get("text"):
                    parts.append(str(item["text"]))
                continue

            text = getattr(item, "text", None)
            if text:
                parts.append(str(text))

        return "".join(parts)

    return str(content)


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return text.strip()


def _normalize_label(value: Any) -> str:
    if isinstance(value, list):
        value = value[0] if value else "NoVoid"
    label = str(value).strip().replace(" ", "")
    if label not in {"UnusedGreenVoid", "NonVegetatedVoid", "InformalParking", "NoVoid"}:
        return "NoVoid"
    return label


def _normalize_subclasses(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return []
        return [cleaned]
    return [str(value).strip()]


def _normalize_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_int(value: Any) -> int | None:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def _normalize_detection_object(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        value = {}
    return {
        "classification": _normalize_label(value.get("classification")),
        "void_subclasses": _normalize_subclasses(value.get("void_subclasses")),
        "permeability_index": _normalize_float(value.get("permeability_index"), default=0.0),
        "confidence_score": _normalize_float(value.get("confidence_score"), default=0.0),
        "description": str(value.get("description", "")).strip(),
        "detected_point_px": value.get("detected_point_px"),
        "detected_point_note": str(value.get("detected_point_note", "")).strip(),
    }


def _normalize_detection_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []

    detections: list[dict[str, Any]] = []
    for item in value:
        detection = _normalize_detection_object(item)
        if detection["classification"] == "NoVoid":
            continue
        detections.append(detection)
    return detections


def _normalize_image_kind(raw_value: str) -> str:
    image_kind = raw_value.strip().lower()
    if image_kind not in {"masked", "plain"}:
        raise RuntimeError(f"Unsupported image kind: {raw_value}")
    return image_kind


def _load_system_prompt_override(prompt_file: str | None) -> str | None:
    if not prompt_file:
        return None
    path = Path(prompt_file).resolve()
    if not path.exists():
        raise RuntimeError(f"System prompt file not found: {path}")
    prompt = path.read_text(encoding="utf-8").strip()
    if not prompt:
        raise RuntimeError(f"System prompt file is empty: {path}")
    return prompt


def _system_prompt_for_image_kind(image_kind: str, override_text: str | None) -> str:
    if override_text:
        return override_text
    if image_kind == "plain":
        return PLAIN_SYSTEM_PROMPT
    return MASKED_SYSTEM_PROMPT


def _mask_fill_description(mask_fill_rgb: tuple[int, int, int]) -> str:
    r, g, b = mask_fill_rgb
    return f"RGB({r}, {g}, {b})"


def _metadata_path_for_image(image_path: Path) -> Path:
    stem = _image_cell_id(image_path)
    return image_path.parent.parent / "metadata" / f"id_{stem}.json"


def _load_mask_fill_rgb(image_path: Path) -> tuple[int, int, int]:
    metadata_path = _metadata_path_for_image(image_path)
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            raw_rgb = metadata.get("mask_fill_rgb")
            if (
                isinstance(raw_rgb, list)
                and len(raw_rgb) == 3
                and all(isinstance(value, (int, float)) for value in raw_rgb)
            ):
                rgb = tuple(int(round(float(value))) for value in raw_rgb)
                if all(0 <= value <= 255 for value in rgb):
                    return rgb
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    return (0, 0, 0)


def _build_user_prompt(
    image_width: int,
    image_height: int,
    image_kind: str,
    mask_fill_rgb: tuple[int, int, int] | None,
) -> str:
    if image_kind == "plain":
        return (
            "Analyze this plain satellite image for vacant-lot detection. "
            "The whole image is valid content; there is no exclusion mask in this version. "
            "Scan all four corners and the center. "
            f"The image size is {image_width}x{image_height} pixels. "
            f"Pixel coordinates must use x from 0 to {image_width - 1} and y from 0 to {image_height - 1}. "
            "Return only a detections list with up to 5 distinct vacant patches. "
            "For each detection, return a center-like interior point near the middle of the detected void area, not the middle of the image tile. "
            "If no valid voids are present, return an empty detections list. "
            "Return only valid JSON."
        )

    assert mask_fill_rgb is not None
    return (
        "Analyze this masked satellite image for vacant-lot detection. "
        f"Ignore the uniform exclusion-fill regions completely. In this image, that exclusion fill is approximately {_mask_fill_description(mask_fill_rgb)}. "
        "Scan all four corners and the center. "
        f"The image size is {image_width}x{image_height} pixels. "
        f"Pixel coordinates must use x from 0 to {image_width - 1} and y from 0 to {image_height - 1}. "
        "Return only a detections list with up to 5 distinct vacant patches. "
        "For each detection, return a center-like interior point near the middle of the detected void area, not the middle of the image tile. "
        "If no valid voids are present, return an empty detections list. "
        "Return only valid JSON."
    )


def _image_mime_type(image_path: Path) -> str:
    return "image/jpeg" if image_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"


def _image_to_base64(image_path: Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")


def _visible_content_mask(image_path: Path, mask_fill_rgb: tuple[int, int, int]) -> np.ndarray:
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    fill = np.asarray(mask_fill_rgb, dtype=np.int16)
    rgb_int = rgb.astype(np.int16)
    return np.max(np.abs(rgb_int - fill), axis=2) > MASK_FILL_COLOR_THRESHOLD


def _mask_fill_for_image(image_path: Path, image_kind: str) -> tuple[int, int, int] | None:
    if image_kind == "plain":
        return None
    return _load_mask_fill_rgb(image_path)


def _prompts_for_image(
    *,
    image_kind: str,
    image_width: int,
    image_height: int,
    mask_fill_rgb: tuple[int, int, int] | None,
    system_prompt_override: str | None,
) -> tuple[str, str]:
    system_prompt = _system_prompt_for_image_kind(image_kind, system_prompt_override)
    user_prompt = _build_user_prompt(
        image_width=image_width,
        image_height=image_height,
        image_kind=image_kind,
        mask_fill_rgb=mask_fill_rgb,
    )
    return system_prompt, user_prompt


def _gemini_headers(api_key: str) -> dict[str, str]:
    return {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }


def _openai_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def _build_gemini_request_payload(
    image_path: Path,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
) -> dict[str, Any]:
    return {
        "systemInstruction": {
            "parts": [
                {"text": system_prompt},
            ],
        },
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": user_prompt},
                    {
                        "inlineData": {
                            "mimeType": _image_mime_type(image_path),
                            "data": _image_to_base64(image_path),
                        }
                    },
                ],
            }
        ],
        "generationConfig": {
            "temperature": temperature,
            "responseMimeType": "application/json",
        },
    }


def _extract_detected_point(value: Any) -> tuple[float, float] | None:
    if value is None:
        return None

    if isinstance(value, dict):
        x = value.get("x", value.get("pixel_x"))
        y = value.get("y", value.get("pixel_y"))
        try:
            return float(x), float(y)
        except (TypeError, ValueError):
            return None

    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None

    return None


def _nearest_visible_pixel(
    visible_mask: np.ndarray,
    x_px: int,
    y_px: int,
    radius: int,
) -> tuple[int, int] | None:
    height, width = visible_mask.shape
    left = max(0, x_px - radius)
    right = min(width, x_px + radius + 1)
    top = max(0, y_px - radius)
    bottom = min(height, y_px + radius + 1)

    window = visible_mask[top:bottom, left:right]
    coordinates = np.argwhere(window)
    if coordinates.size == 0:
        return None

    ys = coordinates[:, 0] + top
    xs = coordinates[:, 1] + left
    distances = (xs - x_px) ** 2 + (ys - y_px) ** 2
    best_index = int(np.argmin(distances))
    return int(xs[best_index]), int(ys[best_index])


def _local_visible_component(
    visible_mask: np.ndarray,
    seed_x_px: int,
    seed_y_px: int,
    radius: int,
) -> list[tuple[int, int]]:
    height, width = visible_mask.shape
    left = max(0, seed_x_px - radius)
    right = min(width, seed_x_px + radius + 1)
    top = max(0, seed_y_px - radius)
    bottom = min(height, seed_y_px + radius + 1)

    local = visible_mask[top:bottom, left:right]
    local_seed_x = seed_x_px - left
    local_seed_y = seed_y_px - top
    if not local[local_seed_y, local_seed_x]:
        return []

    visited = np.zeros(local.shape, dtype=bool)
    queue: deque[tuple[int, int]] = deque([(local_seed_x, local_seed_y)])
    visited[local_seed_y, local_seed_x] = True
    component: list[tuple[int, int]] = []

    while queue:
        current_x, current_y = queue.popleft()
        component.append((current_x + left, current_y + top))

        for step_y in (-1, 0, 1):
            for step_x in (-1, 0, 1):
                if step_x == 0 and step_y == 0:
                    continue
                next_x = current_x + step_x
                next_y = current_y + step_y
                if next_x < 0 or next_y < 0 or next_x >= local.shape[1] or next_y >= local.shape[0]:
                    continue
                if visited[next_y, next_x] or not local[next_y, next_x]:
                    continue
                visited[next_y, next_x] = True
                queue.append((next_x, next_y))

    return component


def _refine_point_to_local_center(
    visible_mask: np.ndarray,
    x_px: float,
    y_px: float,
) -> tuple[float, float] | None:
    height, width = visible_mask.shape
    raw_x = int(round(x_px))
    raw_y = int(round(y_px))
    clamped_x = min(max(raw_x, 0), width - 1)
    clamped_y = min(max(raw_y, 0), height - 1)

    if visible_mask[clamped_y, clamped_x]:
        seed = (clamped_x, clamped_y)
    else:
        seed = _nearest_visible_pixel(
            visible_mask=visible_mask,
            x_px=clamped_x,
            y_px=clamped_y,
            radius=POINT_REFINEMENT_WINDOW_RADIUS,
        )
        if seed is None:
            seed = _nearest_visible_pixel(
                visible_mask=visible_mask,
                x_px=clamped_x,
                y_px=clamped_y,
                radius=max(width, height),
            )
        if seed is None:
            return None

    component = _local_visible_component(
        visible_mask=visible_mask,
        seed_x_px=seed[0],
        seed_y_px=seed[1],
        radius=POINT_REFINEMENT_WINDOW_RADIUS,
    )
    if not component:
        return float(seed[0]), float(seed[1])

    coords = np.asarray(component, dtype=float)
    centroid_x = float(np.mean(coords[:, 0]))
    centroid_y = float(np.mean(coords[:, 1]))
    distance_to_centroid = (coords[:, 0] - centroid_x) ** 2 + (coords[:, 1] - centroid_y) ** 2
    distance_to_raw = (coords[:, 0] - x_px) ** 2 + (coords[:, 1] - y_px) ** 2
    best_index = int(np.argmin(distance_to_centroid * 4.0 + distance_to_raw))
    return float(coords[best_index, 0]), float(coords[best_index, 1])


def _resolve_detected_point(
    result: dict[str, Any],
    label: str,
    cell: GridCell,
    image_width: int,
    image_height: int,
    visible_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    note = str(result.get("detected_point_note", "")).strip()

    if label == "NoVoid":
        return {
            "detected_point_x_px": None,
            "detected_point_y_px": None,
            "detected_point_lon": None,
            "detected_point_lat": None,
            "detected_point_source": "no_void",
            "detected_point_note": note or "No void detected, so no point was generated.",
        }

    raw_point = _extract_detected_point(result.get("detected_point_px"))
    if raw_point is None:
        fallback_x = (image_width - 1) / 2.0
        fallback_y = (image_height - 1) / 2.0
        fallback_lon, fallback_lat = cell.bbox.pixel_to_lon_lat(
            fallback_x,
            fallback_y,
            image_width,
            image_height,
        )
        return {
            "detected_point_x_px": round(fallback_x, 2),
            "detected_point_y_px": round(fallback_y, 2),
            "detected_point_lon": fallback_lon,
            "detected_point_lat": fallback_lat,
            "detected_point_source": "bbox_center_fallback",
            "detected_point_note": note or "AI did not return a reliable point; bbox center was used as fallback.",
        }

    x_px, y_px = raw_point
    clamped_x = min(max(x_px, 0.0), float(image_width - 1))
    clamped_y = min(max(y_px, 0.0), float(image_height - 1))

    note_parts: list[str] = []
    source = "ai_detected_pixel"
    if clamped_x != x_px or clamped_y != y_px:
        source = "ai_detected_pixel_clamped"
        note_parts.append("AI point was outside image bounds and was clamped.")

    if visible_mask is not None:
        refined_point = _refine_point_to_local_center(visible_mask, clamped_x, clamped_y)
        if refined_point is not None:
            refined_x, refined_y = refined_point
            if abs(refined_x - clamped_x) > 0.5 or abs(refined_y - clamped_y) > 0.5:
                clamped_x = refined_x
                clamped_y = refined_y
                source = (
                    "ai_detected_pixel_clamped_refined_local_center"
                    if source == "ai_detected_pixel_clamped"
                    else "ai_detected_pixel_refined_local_center"
                )
                note_parts.append("AI point was refined toward the local center of the nearest visible non-mask void area.")
        else:
            note_parts.append("AI point could not be validated against a nearby visible non-mask area.")

    lon, lat = cell.bbox.pixel_to_lon_lat(
        clamped_x,
        clamped_y,
        image_width,
        image_height,
    )
    final_note = " ".join(part for part in [note, *note_parts] if part).strip() or "Representative point returned by AI."
    return {
        "detected_point_x_px": round(clamped_x, 2),
        "detected_point_y_px": round(clamped_y, 2),
        "detected_point_lon": lon,
        "detected_point_lat": lat,
        "detected_point_source": source,
        "detected_point_note": final_note,
    }


def _resolve_detection_rows(
    *,
    detections: list[dict[str, Any]],
    cell: GridCell,
    image_width: int,
    image_height: int,
    visible_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    resolved: list[dict[str, Any]] = []
    for index, detection in enumerate(detections, start=1):
        label = _normalize_label(detection.get("classification"))
        if label == "NoVoid":
            continue

        point = _resolve_detected_point(
            result=detection,
            label=label,
            cell=cell,
            image_width=image_width,
            image_height=image_height,
            visible_mask=visible_mask,
        )
        resolved.append(
            {
                "detection_index": index,
                "classification": label,
                "void_subclasses": _normalize_subclasses(detection.get("void_subclasses")),
                "permeability": _normalize_float(detection.get("permeability_index"), default=0.0),
                "confidence": _normalize_float(detection.get("confidence_score"), default=0.0),
                "description": str(detection.get("description", "")).strip(),
                **point,
            }
        )
    return resolved


def _choose_primary_detection(
    resolved_detections: list[dict[str, Any]],
    cell: GridCell,
    image_width: int,
    image_height: int,
) -> tuple[str, list[str], str, float, float, str, dict[str, Any]]:
    if resolved_detections:
        primary = max(
            resolved_detections,
            key=lambda detection: (
                float(detection["confidence"]),
                float(detection["permeability"]),
                -int(detection["detection_index"]),
            ),
        )
        return (
            str(primary["classification"]),
            list(primary["void_subclasses"]),
            "Yes",
            float(primary["permeability"]),
            float(primary["confidence"]),
            str(primary["description"]),
            {
                "detected_point_x_px": primary["detected_point_x_px"],
                "detected_point_y_px": primary["detected_point_y_px"],
                "detected_point_lon": primary["detected_point_lon"],
                "detected_point_lat": primary["detected_point_lat"],
                "detected_point_source": primary["detected_point_source"],
                "detected_point_note": primary["detected_point_note"] or "Primary detection selected from detections list.",
            },
        )

    return (
        "NoVoid",
        [],
        "No",
        0.0,
        0.0,
        "",
        _resolve_detected_point(
            result={},
            label="NoVoid",
            cell=cell,
            image_width=image_width,
            image_height=image_height,
        ),
    )


def _annotate_image(
    image_path: Path,
    label: str,
    output_path: Path,
    points: list[dict[str, Any]] | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as image:
        canvas = image.convert("RGB")

    draw = ImageDraw.Draw(canvas)
    text = label
    color = COLOR_MAP.get(label, (255, 255, 0))
    box_width = max(140, 10 + (len(text) * 8))
    draw.rectangle((0, 0, box_width, 24), fill=(0, 0, 0))
    draw.text((6, 5), text, fill=color)

    for point in points or []:
        point_x_px = _normalize_int(point.get("detected_point_x_px"))
        point_y_px = _normalize_int(point.get("detected_point_y_px"))
        if point_x_px is None or point_y_px is None:
            continue

        cross_color = (255, 255, 0)
        radius = 7
        draw.ellipse(
            (
                point_x_px - radius,
                point_y_px - radius,
                point_x_px + radius,
                point_y_px + radius,
            ),
            outline=cross_color,
            width=2,
        )
        draw.line((point_x_px - 12, point_y_px, point_x_px + 12, point_y_px), fill=cross_color, width=2)
        draw.line((point_x_px, point_y_px - 12, point_x_px, point_y_px + 12), fill=cross_color, width=2)

    canvas.save(output_path, format="JPEG", quality=95, subsampling=0)


def _call_mistral(
    client: Mistral,
    model: str,
    image_path: Path,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_retries: int,
    retry_sleep_seconds: float,
) -> dict[str, Any] | None:
    data_url = _image_to_data_url(image_path)

    for attempt in range(max_retries):
        try:
            response = client.chat.complete(
                model=model,
                temperature=temperature,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    },
                ],
            )

            raw_content = _extract_response_text(response.choices[0].message.content)
            clean_content = _strip_code_fences(raw_content)
            parsed = json.loads(clean_content)
            if isinstance(parsed, list):
                return parsed[0] if parsed else None
            if isinstance(parsed, dict):
                return parsed
            return None

        except Exception as exc:
            if attempt == max_retries - 1:
                print(f"   API error: {exc}")
                return None

            print(f"   API retry {attempt + 1}/{max_retries - 1}: {exc}")
            time.sleep(retry_sleep_seconds * (attempt + 1))

    return None


def _parse_json_response_object(raw_text: str) -> dict[str, Any] | None:
    clean_content = _strip_code_fences(raw_text)
    parsed = json.loads(clean_content)
    if isinstance(parsed, list):
        return parsed[0] if parsed else None
    if isinstance(parsed, dict):
        return parsed
    return None


def _extract_gemini_response_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        return ""

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue

        content = candidate.get("content")
        if not isinstance(content, dict):
            continue

        parts = content.get("parts")
        if not isinstance(parts, list):
            continue

        text_parts: list[str] = []
        for part in parts:
            if isinstance(part, dict) and part.get("text"):
                text_parts.append(str(part["text"]))

        if text_parts:
            return "".join(text_parts)

    return ""


def _parse_gemini_response_object(payload: dict[str, Any]) -> dict[str, Any] | None:
    raw_content = _extract_gemini_response_text(payload)
    if not raw_content.strip():
        return None
    return _parse_json_response_object(raw_content)


def _call_gemini(
    api_key: str,
    model: str,
    image_path: Path,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_retries: int,
    retry_sleep_seconds: float,
) -> dict[str, Any] | None:
    payload = _build_gemini_request_payload(
        image_path=image_path,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
    )
    last_error: Exception | None = None

    for attempt in range(max_retries):
        try:
            response = requests.post(
                GEMINI_API_URL_TEMPLATE.format(model=model),
                headers=_gemini_headers(api_key),
                json=payload,
                timeout=120,
            )
            response.raise_for_status()
            return _parse_gemini_response_object(response.json())
        except Exception as exc:
            last_error = exc
            if attempt == max_retries - 1:
                print(f"   API error: {exc}")
                if isinstance(exc, requests.HTTPError) and exc.response is not None:
                    print(f"   Gemini response: {exc.response.text}")
                return None

            print(f"   API retry {attempt + 1}/{max_retries - 1}: {exc}")
            if isinstance(exc, requests.HTTPError) and exc.response is not None:
                print(f"   Gemini response: {exc.response.text}")
            time.sleep(retry_sleep_seconds * (attempt + 1))

    if last_error is not None:
        print(f"   API error: {last_error}")
    return None


def _parse_openai_response_object(payload: dict[str, Any]) -> dict[str, Any] | None:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return None

    message = first_choice.get("message")
    if not isinstance(message, dict):
        return None

    refusal = message.get("refusal")
    if isinstance(refusal, str) and refusal.strip():
        raise RuntimeError(f"OpenAI refusal: {refusal.strip()}")

    raw_content = _extract_response_text(message.get("content", ""))
    if not raw_content.strip():
        return None
    return _parse_json_response_object(raw_content)


def _call_openai(
    api_key: str,
    model: str,
    image_path: Path,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_retries: int,
    retry_sleep_seconds: float,
) -> dict[str, Any] | None:
    data_url = _image_to_data_url(image_path)
    payload = {
        "model": model,
        "temperature": temperature,
        "response_format": _openai_detection_response_format(),
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
    }
    last_error: Exception | None = None

    for attempt in range(max_retries):
        try:
            response = requests.post(
                OPENAI_CHAT_COMPLETIONS_URL,
                headers=_openai_headers(api_key),
                json=payload,
                timeout=120,
            )
            response.raise_for_status()
            return _parse_openai_response_object(response.json())
        except Exception as exc:
            last_error = exc
            if attempt == max_retries - 1:
                print(f"   API error: {exc}")
                if isinstance(exc, requests.HTTPError) and exc.response is not None:
                    print(f"   OpenAI response: {exc.response.text}")
                return None

            print(f"   API retry {attempt + 1}/{max_retries - 1}: {exc}")
            if isinstance(exc, requests.HTTPError) and exc.response is not None:
                print(f"   OpenAI response: {exc.response.text}")
            time.sleep(retry_sleep_seconds * (attempt + 1))

    if last_error is not None:
        print(f"   API error: {last_error}")
    return None


def _analysis_fieldnames() -> list[str]:
    return [
        "id",
        "classification",
        "void_subclasses",
        "is_void",
        "detection_count",
        "detections_json",
        "permeability",
        "confidence",
        "description",
        "image_width_px",
        "image_height_px",
        "detected_point_x_px",
        "detected_point_y_px",
        "detected_point_lon",
        "detected_point_lat",
        "detected_point_source",
        "detected_point_note",
        "image_path",
        "visual_path",
    ]


def _write_visual_if_needed(
    *,
    save_visuals: bool,
    is_void: str,
    visual_dir: Path,
    image_path: Path,
    label: str,
    detected_point: dict[str, Any],
) -> str:
    if is_void != "Yes" or not save_visuals:
        return ""

    visual_file = visual_dir / image_path.name
    _annotate_image(
        image_path=image_path,
        label=label,
        output_path=visual_file,
        points=([detected_point] if detected_point.get("detected_point_x_px") is not None and detected_point.get("detected_point_y_px") is not None else []),
    )
    return str(visual_file)


def _write_visual_with_detections_if_needed(
    *,
    save_visuals: bool,
    is_void: str,
    visual_dir: Path,
    image_path: Path,
    label: str,
    resolved_detections: list[dict[str, Any]],
    fallback_point: dict[str, Any],
) -> str:
    if is_void != "Yes" or not save_visuals:
        return ""

    points = resolved_detections or [fallback_point]
    visual_file = visual_dir / image_path.name
    _annotate_image(
        image_path=image_path,
        label=label,
        output_path=visual_file,
        points=points,
    )
    return str(visual_file)


def _build_result_row(
    *,
    cell_id: str,
    image_path: Path,
    image_width: int,
    image_height: int,
    label: str,
    subclasses: list[str],
    is_void: str,
    permeability: float,
    confidence: float,
    description: str,
    detected_point: dict[str, Any],
    detections_json: str,
    detection_count: int,
    visual_path: str,
) -> dict[str, Any]:
    return {
        "id": cell_id,
        "classification": label,
        "void_subclasses": json.dumps(subclasses),
        "is_void": is_void,
        "detection_count": detection_count,
        "detections_json": detections_json,
        "permeability": permeability,
        "confidence": confidence,
        "description": description,
        "image_width_px": image_width,
        "image_height_px": image_height,
        "detected_point_x_px": detected_point["detected_point_x_px"],
        "detected_point_y_px": detected_point["detected_point_y_px"],
        "detected_point_lon": detected_point["detected_point_lon"],
        "detected_point_lat": detected_point["detected_point_lat"],
        "detected_point_source": detected_point["detected_point_source"],
        "detected_point_note": detected_point["detected_point_note"],
        "image_path": str(image_path),
        "visual_path": visual_path,
    }


def _existing_ids(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["id"] for row in csv.DictReader(handle) if row.get("id")}


def _image_cell_id(image_path: Path) -> str:
    match = IMAGE_NAME_RE.fullmatch(image_path.name)
    if not match:
        raise RuntimeError(
            f"Unsupported image filename format: {image_path.name}. "
            "Expected names like id_123_masked.jpg or id_123.jpg."
        )
    return match.group("cell_id")


def _image_cell_sort_key(image_path: Path) -> tuple[int, str]:
    cell_id = _image_cell_id(image_path)
    try:
        return int(cell_id), image_path.name
    except ValueError:
        return float("inf"), image_path.name


def _analysis_images(image_dir: Path, image_kind: str) -> list[Path]:
    if image_kind == "plain":
        candidates = [
            path for path in image_dir.iterdir()
            if path.is_file()
            and IMAGE_NAME_RE.fullmatch(path.name)
            and "_masked" not in path.stem.lower()
        ]
    else:
        candidates = list(image_dir.glob("id_*_masked.jpg"))
    return sorted(candidates, key=_image_cell_sort_key)


def _load_grid_lookup(grid_csv: Path) -> dict[str, GridCell]:
    return {str(cell.cell_id): cell for cell in load_grid_cells(grid_csv)}


def _validate_output_csv_schema(csv_path: Path, fieldnames: list[str]) -> None:
    if not csv_path.exists():
        return

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        existing_header = next(reader, [])

    if existing_header == fieldnames:
        return

    existing_set = set(existing_header)
    required_set = set(fieldnames)
    if required_set.issubset(existing_set):
        return

    raise RuntimeError(
        f"Existing CSV schema at {csv_path} does not match the current format. "
        "Rename or remove the old results CSV and run the analysis again."
    )


def _normalize_mode(raw_mode: str) -> str:
    mode = raw_mode.strip().lower()
    if mode not in {"pixtral", "gemini", "openai"}:
        raise RuntimeError(f"Unsupported analysis mode: {raw_mode}")
    return mode


def _resolve_model(mode: str, explicit_model: str | None) -> str:
    if explicit_model:
        return explicit_model
    load_dotenv()
    for env_key in ENV_MODEL_KEYS[mode]:
        env_value = os.getenv(env_key)
        if env_value and env_value.strip():
            return env_value.strip()
    return DEFAULT_MODELS[mode]


def _resolve_visual_dir(output_csv: Path, raw_visual_dir: str | None) -> Path:
    if raw_visual_dir and raw_visual_dir.strip():
        return Path(raw_visual_dir).resolve()
    return (output_csv.parent / f"{output_csv.stem}_visualized_voids").resolve()


def _default_gemini_batch_manifest_path(output_csv: Path) -> Path:
    return (output_csv.parent / f"{output_csv.stem}_gemini_batch_manifest.json").resolve()


def _json_size_bytes(payload: Any) -> int:
    return len(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _build_gemini_batch_request_item(
    *,
    cell_id: str,
    image_path: Path,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
) -> dict[str, Any]:
    return {
        "request": _build_gemini_request_payload(
            image_path=image_path,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
        ),
        "metadata": {
            "key": cell_id,
        },
    }


def _chunk_gemini_batch_items(
    items: list[dict[str, Any]],
    *,
    max_requests: int,
    max_bytes: int,
) -> list[list[dict[str, Any]]]:
    if max_requests < 1:
        raise RuntimeError("--gemini-batch-max-requests must be at least 1.")
    if max_bytes < 1:
        raise RuntimeError("--gemini-batch-max-bytes must be positive.")

    wrapper_overhead = _json_size_bytes({"batch": {"display_name": "x", "input_config": {"requests": {"requests": []}}}})
    chunks: list[list[dict[str, Any]]] = []
    current_chunk: list[dict[str, Any]] = []
    current_size = wrapper_overhead

    for item in items:
        item_size = _json_size_bytes(item)
        if item_size + wrapper_overhead > max_bytes:
            cell_id = item.get("metadata", {}).get("key", "<unknown>")
            raise RuntimeError(
                f"Gemini batch request for ID {cell_id} is too large for inline batching. "
                "Reduce image size or use a smaller input image."
            )

        would_exceed_count = len(current_chunk) >= max_requests
        would_exceed_size = current_chunk and (current_size + item_size > max_bytes)
        if would_exceed_count or would_exceed_size:
            chunks.append(current_chunk)
            current_chunk = []
            current_size = wrapper_overhead

        current_chunk.append(item)
        current_size += item_size

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def _save_gemini_batch_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _load_gemini_batch_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        raise RuntimeError(f"Gemini batch manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _create_gemini_batch_job(
    *,
    api_key: str,
    model: str,
    display_name: str,
    request_items: list[dict[str, Any]],
) -> dict[str, Any]:
    payload = {
        "batch": {
            "display_name": display_name,
            "input_config": {
                "requests": {
                    "requests": request_items,
                }
            },
        }
    }
    response = requests.post(
        GEMINI_BATCH_API_URL_TEMPLATE.format(model=model),
        headers=_gemini_headers(api_key),
        json=payload,
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def _fetch_gemini_batch_job(api_key: str, batch_name: str) -> dict[str, Any]:
    response = requests.get(
        GEMINI_BATCH_STATUS_URL_TEMPLATE.format(name=batch_name),
        headers=_gemini_headers(api_key),
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def _gemini_batch_state(batch_payload: dict[str, Any]) -> str:
    metadata = batch_payload.get("metadata")
    if isinstance(metadata, dict) and metadata.get("state"):
        return str(metadata["state"])
    if batch_payload.get("state"):
        return str(batch_payload["state"])
    return "JOB_STATE_UNSPECIFIED"


def _gemini_batch_responses(batch_payload: dict[str, Any]) -> list[dict[str, Any]]:
    response = batch_payload.get("response")
    if not isinstance(response, dict):
        return []

    inline_wrapper = response.get("inlinedResponses")
    if isinstance(inline_wrapper, dict):
        nested = inline_wrapper.get("inlinedResponses")
        if isinstance(nested, list):
            return [item for item in nested if isinstance(item, dict)]

    nested = response.get("inlinedResponses")
    if isinstance(nested, list):
        return [item for item in nested if isinstance(item, dict)]

    return []


def _gemini_batch_error_message(batch_payload: dict[str, Any]) -> str:
    error = batch_payload.get("error")
    if isinstance(error, dict):
        return str(error.get("message") or json.dumps(error))
    return ""


def _analysis_context_from_manifest(manifest: dict[str, Any]) -> tuple[Path, Path, Path, str]:
    try:
        return (
            Path(manifest["output_csv"]).resolve(),
            Path(manifest["visual_dir"]).resolve(),
            Path(manifest["grid_csv"]).resolve(),
            _normalize_image_kind(str(manifest.get("image_kind", "masked"))),
        )
    except KeyError as exc:
        raise RuntimeError("Gemini batch manifest is missing required paths.") from exc


def _result_from_analysis_object(
    *,
    analysis_obj: dict[str, Any],
    cell: GridCell,
    image_path: Path,
    image_width: int,
    image_height: int,
    image_kind: str,
    mask_fill_rgb: tuple[int, int, int] | None,
    visual_dir: Path,
    save_visuals: bool,
) -> dict[str, Any]:
    visible_mask = (
        _visible_content_mask(image_path, mask_fill_rgb)
        if image_kind == "masked" and mask_fill_rgb is not None
        else None
    )
    normalized_detections = _normalize_detection_list(analysis_obj.get("detections"))
    if not normalized_detections and _normalize_label(analysis_obj.get("classification")) != "NoVoid":
        # Backward-compatible fallback for models that still answer with the older single-detection shape.
        normalized_detections = [_normalize_detection_object(analysis_obj)]

    resolved_detections = _resolve_detection_rows(
        detections=normalized_detections,
        cell=cell,
        image_width=image_width,
        image_height=image_height,
        visible_mask=visible_mask,
    )
    label, subclasses, is_void, permeability, confidence, description, detected_point = _choose_primary_detection(
        resolved_detections=resolved_detections,
        cell=cell,
        image_width=image_width,
        image_height=image_height,
    )
    detections_payload = [
        {
            "detection_index": detection["detection_index"],
            "classification": detection["classification"],
            "void_subclasses": detection["void_subclasses"],
            "permeability": detection["permeability"],
            "confidence": detection["confidence"],
            "description": detection["description"],
            "detected_point_x_px": detection["detected_point_x_px"],
            "detected_point_y_px": detection["detected_point_y_px"],
            "detected_point_lon": detection["detected_point_lon"],
            "detected_point_lat": detection["detected_point_lat"],
            "detected_point_source": detection["detected_point_source"],
            "detected_point_note": detection["detected_point_note"],
        }
        for detection in resolved_detections
    ]
    detections_json = json.dumps(detections_payload, ensure_ascii=False)
    visual_path = _write_visual_with_detections_if_needed(
        save_visuals=save_visuals,
        is_void=is_void,
        visual_dir=visual_dir,
        image_path=image_path,
        label=label,
        resolved_detections=resolved_detections,
        fallback_point=detected_point,
    )
    return _build_result_row(
        cell_id=str(cell.cell_id),
        image_path=image_path,
        image_width=image_width,
        image_height=image_height,
        label=label,
        subclasses=subclasses,
        is_void=is_void,
        permeability=permeability,
        confidence=confidence,
        description=description,
        detected_point=detected_point,
        detections_json=detections_json,
        detection_count=len(resolved_detections),
        visual_path=visual_path,
    )


def _prepare_gemini_batch_manifest(
    *,
    pending: list[Path],
    output_csv: Path,
    visual_dir: Path,
    grid_csv: Path,
    image_kind: str,
    system_prompt_override: str | None,
    temperature: float,
    max_requests: int,
    max_bytes: int,
) -> dict[str, Any]:
    request_items: list[dict[str, Any]] = []

    for image_path in pending:
        cell_id = _image_cell_id(image_path)
        mask_fill_rgb = _mask_fill_for_image(image_path, image_kind)
        with Image.open(image_path) as image:
            image_width, image_height = image.size
        system_prompt, user_prompt = _prompts_for_image(
            image_kind=image_kind,
            image_width=image_width,
            image_height=image_height,
            mask_fill_rgb=mask_fill_rgb,
            system_prompt_override=system_prompt_override,
        )

        request_items.append(
            {
                "cell_id": cell_id,
                "image_path": str(image_path),
                "image_width": image_width,
                "image_height": image_height,
                "image_kind": image_kind,
                "mask_fill_rgb": list(mask_fill_rgb) if mask_fill_rgb is not None else None,
                "request_item": _build_gemini_batch_request_item(
                    cell_id=cell_id,
                    image_path=image_path,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                ),
            }
        )

    chunks = _chunk_gemini_batch_items(
        [item["request_item"] for item in request_items],
        max_requests=max_requests,
        max_bytes=max_bytes,
    )

    jobs: list[dict[str, Any]] = []
    cursor = 0
    for chunk_index, chunk in enumerate(chunks, start=1):
        chunk_size = len(chunk)
        chunk_items = request_items[cursor : cursor + chunk_size]
        cursor += chunk_size
        jobs.append(
            {
                "chunk_index": chunk_index,
                "display_name": f"{output_csv.stem}-{chunk_index:03d}",
                "state": "LOCAL_PENDING_SUBMIT",
                "batch_name": None,
                "csv_written": False,
                "submitted_at_epoch": None,
                "completed_at_epoch": None,
                "items": [
                    {
                        "cell_id": item["cell_id"],
                        "image_path": item["image_path"],
                        "image_width": item["image_width"],
                        "image_height": item["image_height"],
                        "image_kind": item["image_kind"],
                        "mask_fill_rgb": item["mask_fill_rgb"],
                    }
                    for item in chunk_items
                ],
                "request_items": chunk,
            }
        )

    return {
        "manifest_version": 1,
        "mode": "gemini",
        "output_csv": str(output_csv),
        "visual_dir": str(visual_dir),
        "grid_csv": str(grid_csv),
        "image_kind": image_kind,
        "jobs": jobs,
    }


def _submit_gemini_batch_jobs(
    *,
    manifest: dict[str, Any],
    manifest_path: Path,
    api_key: str,
    model: str,
) -> None:
    for job in manifest.get("jobs", []):
        if job.get("batch_name"):
            continue

        request_items = job.pop("request_items", None)
        if not isinstance(request_items, list) or not request_items:
            raise RuntimeError("Gemini batch manifest is missing request payloads for an unsent job.")

        print(
            f"Submitting Gemini batch {job['chunk_index']}/{len(manifest['jobs'])} "
            f"with {len(request_items)} request(s)"
        )
        response_payload = _create_gemini_batch_job(
            api_key=api_key,
            model=model,
            display_name=str(job["display_name"]),
            request_items=request_items,
        )
        job["batch_name"] = response_payload.get("name")
        job["state"] = _gemini_batch_state(response_payload)
        job["submitted_at_epoch"] = time.time()
        _save_gemini_batch_manifest(manifest_path, manifest)


def _open_result_writer(output_csv: Path) -> tuple[Any, csv.DictWriter]:
    fieldnames = _analysis_fieldnames()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    _validate_output_csv_schema(output_csv, fieldnames)
    handle = output_csv.open("a", encoding="utf-8", newline="")
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    if not output_csv.exists() or output_csv.stat().st_size == 0:
        writer.writeheader()
        handle.flush()
    return handle, writer


def _process_completed_gemini_batch_job(
    *,
    job: dict[str, Any],
    batch_payload: dict[str, Any],
    grid_lookup: dict[str, GridCell],
    visual_dir: Path,
    save_visuals: bool,
    writer: csv.DictWriter,
    handle: Any,
    processed_ids: set[str],
) -> tuple[int, int]:
    responses = _gemini_batch_responses(batch_payload)
    response_by_key: dict[str, dict[str, Any]] = {}
    for item in responses:
        metadata = item.get("metadata")
        if not isinstance(metadata, dict):
            continue
        key = metadata.get("key")
        if key is None:
            continue
        response_by_key[str(key)] = item

    can_use_positional_fallback = not response_by_key and len(responses) == len(job.get("items", []))
    written_count = 0
    failed_count = 0
    for index, item in enumerate(job.get("items", [])):
        cell_id = str(item["cell_id"])
        if cell_id in processed_ids:
            continue

        cell = grid_lookup.get(cell_id)
        if cell is None:
            print(f"   Grid cell {cell_id} not found in grid CSV; skipping batch result.")
            failed_count += 1
            continue

        result_payload = response_by_key.get(cell_id)
        if result_payload is None and can_use_positional_fallback:
            # The API reference says inline responses are returned in input order.
            # Use that ordering only when the batch omitted metadata for every item.
            result_payload = responses[index]
        if result_payload is None:
            print(f"   Batch response missing for ID {cell_id}")
            failed_count += 1
            continue

        item_error = result_payload.get("error")
        if isinstance(item_error, dict):
            print(f"   Batch item failed for ID {cell_id}: {item_error.get('message') or json.dumps(item_error)}")
            failed_count += 1
            continue

        response_obj = result_payload.get("response")
        if not isinstance(response_obj, dict):
            print(f"   Batch item returned no analysis payload for ID {cell_id}")
            failed_count += 1
            continue

        try:
            analysis_obj = _parse_gemini_response_object(response_obj)
        except json.JSONDecodeError as exc:
            print(f"   Batch item returned invalid JSON for ID {cell_id}: {exc}")
            failed_count += 1
            continue

        if analysis_obj is None:
            print(f"   Batch item returned empty text for ID {cell_id}")
            failed_count += 1
            continue

        image_path = Path(item["image_path"]).resolve()
        image_kind = _normalize_image_kind(str(item.get("image_kind", "masked")))
        raw_mask_fill_rgb = item.get("mask_fill_rgb")
        if (
            isinstance(raw_mask_fill_rgb, list)
            and len(raw_mask_fill_rgb) == 3
            and all(isinstance(value, (int, float)) for value in raw_mask_fill_rgb)
        ):
            mask_fill_rgb = tuple(int(round(float(value))) for value in raw_mask_fill_rgb)
        else:
            mask_fill_rgb = _mask_fill_for_image(image_path, image_kind)
        row = _result_from_analysis_object(
            analysis_obj=analysis_obj,
            cell=cell,
            image_path=image_path,
            image_width=int(item["image_width"]),
            image_height=int(item["image_height"]),
            image_kind=image_kind,
            mask_fill_rgb=mask_fill_rgb,
            visual_dir=visual_dir,
            save_visuals=save_visuals,
        )
        writer.writerow(row)
        handle.flush()
        processed_ids.add(cell_id)
        written_count += 1

    return written_count, failed_count


def _run_gemini_batch_analysis(
    *,
    args: argparse.Namespace,
    api_key: str,
    model: str,
    grid_lookup: dict[str, GridCell],
    pending: list[Path],
    output_csv: Path,
    visual_dir: Path,
    grid_csv: Path,
    image_kind: str,
    system_prompt_override: str | None,
) -> int:
    manifest_path = (
        Path(args.gemini_batch_manifest).resolve()
        if args.gemini_batch_manifest
        else _default_gemini_batch_manifest_path(output_csv)
    )

    if args.gemini_batch_resume:
        manifest = _load_gemini_batch_manifest(manifest_path)
        manifest_output_csv, manifest_visual_dir, manifest_grid_csv, manifest_image_kind = _analysis_context_from_manifest(manifest)
        if manifest_output_csv != output_csv:
            raise RuntimeError("The Gemini batch manifest does not match --output-csv.")
        if manifest_visual_dir != visual_dir:
            raise RuntimeError("The Gemini batch manifest does not match the resolved visual folder.")
        if manifest_grid_csv != grid_csv:
            raise RuntimeError("The Gemini batch manifest does not match --grid-csv.")
        if manifest_image_kind != image_kind:
            raise RuntimeError("The Gemini batch manifest does not match --image-kind.")
        if manifest.get("mode") != "gemini":
            raise RuntimeError("The provided Gemini batch manifest was created for a different mode.")
    else:
        manifest = _prepare_gemini_batch_manifest(
            pending=pending,
            output_csv=output_csv,
            visual_dir=visual_dir,
            grid_csv=grid_csv,
            image_kind=image_kind,
            system_prompt_override=system_prompt_override,
            temperature=args.temperature,
            max_requests=args.gemini_batch_max_requests,
            max_bytes=args.gemini_batch_max_bytes,
        )
        _save_gemini_batch_manifest(manifest_path, manifest)
        _submit_gemini_batch_jobs(
            manifest=manifest,
            manifest_path=manifest_path,
            api_key=api_key,
            model=model,
        )

    print(f"Gemini batch manifest: {manifest_path}")
    if args.gemini_batch_submit_only:
        print("Gemini batch jobs submitted. Resume later with --gemini-batch --gemini-batch-resume.")
        return 0

    # Batch runs should always deduplicate against the existing CSV so a resumed
    # job cannot re-write rows that were already flushed before an interruption.
    processed_ids = _existing_ids(output_csv)
    handle, writer = _open_result_writer(output_csv)
    written_total = 0
    failed_total = 0

    try:
        while True:
            all_terminal = True
            for job in manifest.get("jobs", []):
                if job.get("csv_written"):
                    continue

                batch_name = job.get("batch_name")
                if not batch_name:
                    raise RuntimeError("Gemini batch manifest contains an unsubmitted job during polling.")

                batch_payload = _fetch_gemini_batch_job(api_key, str(batch_name))
                state = _gemini_batch_state(batch_payload)
                job["state"] = state
                _save_gemini_batch_manifest(manifest_path, manifest)
                print(
                    f"Gemini batch {job['chunk_index']}/{len(manifest['jobs'])}: {state} "
                    f"({len(job.get('items', []))} request(s))"
                )

                if state not in TERMINAL_BATCH_STATES:
                    all_terminal = False
                    continue

                if state not in SUCCESS_BATCH_STATES:
                    message = _gemini_batch_error_message(batch_payload) or "No additional error details."
                    print(f"   Batch failed: {message}")
                    job["csv_written"] = True
                    job["completed_at_epoch"] = time.time()
                    failed_total += len(job.get("items", []))
                    _save_gemini_batch_manifest(manifest_path, manifest)
                    continue

                batch_written, batch_failed = _process_completed_gemini_batch_job(
                    job=job,
                    batch_payload=batch_payload,
                    grid_lookup=grid_lookup,
                    visual_dir=visual_dir,
                    save_visuals=args.save_visuals,
                    writer=writer,
                    handle=handle,
                    processed_ids=processed_ids,
                )
                written_total += batch_written
                failed_total += batch_failed
                job["csv_written"] = True
                job["completed_at_epoch"] = time.time()
                _save_gemini_batch_manifest(manifest_path, manifest)

            if all_terminal:
                break

            time.sleep(args.gemini_batch_poll_seconds)
    finally:
        handle.close()

    print(f"Gemini batch complete. Wrote {written_total} row(s); {failed_total} row(s) failed.")
    print(f"Done. Results saved to: {output_csv}")
    return 0


def run_analysis(args: argparse.Namespace) -> int:
    image_dir = Path(args.image_dir).resolve()
    output_csv = Path(args.output_csv).resolve()
    visual_dir = _resolve_visual_dir(output_csv, args.visual_dir)
    grid_csv = Path(args.grid_csv).resolve()
    mode = _normalize_mode(args.mode)
    image_kind = _normalize_image_kind(args.image_kind)
    resolved_model = _resolve_model(mode, args.model)
    system_prompt_override = _load_system_prompt_override(args.system_prompt_file)

    if not image_dir.exists():
        raise RuntimeError(f"Image directory not found: {image_dir}")

    mistral_client: Mistral | None = None
    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    if mode == "pixtral":
        mistral_client = Mistral(api_key=_load_mistral_api_key())
    elif mode == "gemini":
        gemini_api_key = _load_gemini_api_key()
    else:
        openai_api_key = _load_openai_api_key()
    grid_lookup = _load_grid_lookup(grid_csv)

    all_images = _analysis_images(image_dir, image_kind)
    processed_ids = _existing_ids(output_csv) if args.skip_existing else set()
    pending = [
        path for path in all_images
        if _image_cell_id(path) not in processed_ids
    ]

    if args.ids:
        requested_ids = {part.strip() for part in args.ids.split(",") if part.strip()}
        pending = [
            path for path in pending
            if _image_cell_id(path) in requested_ids
        ]

    if args.limit is not None:
        pending = pending[: args.limit]

    print(f"Image folder    : {image_dir}")
    print(f"Output CSV      : {output_csv}")
    print(f"Visual folder   : {visual_dir}")
    print(f"Grid CSV        : {grid_csv}")
    print(f"Mode            : {mode}")
    print(f"Image kind      : {image_kind}")
    print(f"Model           : {resolved_model}")
    print(f"Total images    : {len(all_images)}")
    print(f"Already done    : {len(processed_ids)}")
    print(f"To process      : {len(pending)}")

    if args.gemini_batch and mode != "gemini":
        raise RuntimeError("--gemini-batch is only supported with --mode gemini.")
    if args.gemini_batch_resume and not args.gemini_batch:
        raise RuntimeError("--gemini-batch-resume requires --gemini-batch.")
    if args.gemini_batch_submit_only and not args.gemini_batch:
        raise RuntimeError("--gemini-batch-submit-only requires --gemini-batch.")
    if args.gemini_batch_resume and args.gemini_batch_submit_only:
        raise RuntimeError("--gemini-batch-resume and --gemini-batch-submit-only cannot be used together.")

    if args.gemini_batch and mode == "gemini":
        assert gemini_api_key is not None
        return _run_gemini_batch_analysis(
            args=args,
            api_key=gemini_api_key,
            model=resolved_model,
            grid_lookup=grid_lookup,
            pending=pending,
            output_csv=output_csv,
            visual_dir=visual_dir,
            grid_csv=grid_csv,
            image_kind=image_kind,
            system_prompt_override=system_prompt_override,
        )

    fieldnames = _analysis_fieldnames()

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    _validate_output_csv_schema(output_csv, fieldnames)
    write_header = not output_csv.exists()

    with output_csv.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for index, image_path in enumerate(pending, start=1):
            cell_id = _image_cell_id(image_path)
            print(f"[{index}/{len(pending)}] Analyzing ID {cell_id}...", end=" ")

            cell = grid_lookup.get(cell_id)
            if cell is None:
                print("FAILED")
                print(f"   Grid cell {cell_id} not found in {grid_csv}")
                continue

            with Image.open(image_path) as image:
                image_width, image_height = image.size
            mask_fill_rgb = _mask_fill_for_image(image_path, image_kind)
            system_prompt, user_prompt = _prompts_for_image(
                image_kind=image_kind,
                image_width=image_width,
                image_height=image_height,
                mask_fill_rgb=mask_fill_rgb,
                system_prompt_override=system_prompt_override,
            )

            if mode == "pixtral":
                assert mistral_client is not None
                result = _call_mistral(
                    client=mistral_client,
                    model=resolved_model,
                    image_path=image_path,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=args.temperature,
                    max_retries=args.max_retries,
                    retry_sleep_seconds=args.retry_sleep_seconds,
                )
            elif mode == "gemini":
                assert gemini_api_key is not None
                result = _call_gemini(
                    api_key=gemini_api_key,
                    model=resolved_model,
                    image_path=image_path,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=args.temperature,
                    max_retries=args.max_retries,
                    retry_sleep_seconds=args.retry_sleep_seconds,
                )
            else:
                assert openai_api_key is not None
                result = _call_openai(
                    api_key=openai_api_key,
                    model=resolved_model,
                    image_path=image_path,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=args.temperature,
                    max_retries=args.max_retries,
                    retry_sleep_seconds=args.retry_sleep_seconds,
                )
            if not result:
                print("FAILED")
                continue

            row = _result_from_analysis_object(
                analysis_obj=result,
                cell=cell,
                image_path=image_path,
                image_width=image_width,
                image_height=image_height,
                image_kind=image_kind,
                mask_fill_rgb=mask_fill_rgb,
                visual_dir=visual_dir,
                save_visuals=args.save_visuals,
            )
            writer.writerow(row)
            handle.flush()

            print(
                f"{row['classification']} "
                f"(conf={float(row['confidence']):.2f}, perm={float(row['permeability']):.3f})"
            )
            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)

    print(f"Done. Results saved to: {output_csv}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Pixtral, Gemini, or OpenAI analysis on masked or plain satellite images.",
    )
    parser.add_argument(
        "--grid-csv",
        default="grid_3.csv",
        help="Grid CSV used to convert pixel points to WGS84 coordinates.",
    )
    parser.add_argument(
        "--image-dir",
        default="output/exact_bounds_dataset/masked",
        help="Directory containing analysis images. Use masked images for --image-kind masked, or plain satellite tiles for --image-kind plain.",
    )
    parser.add_argument(
        "--image-kind",
        default="masked",
        choices=["masked", "plain"],
        help="Whether the input folder contains pre-masked tiles or plain unmasked satellite tiles.",
    )
    parser.add_argument(
        "--output-csv",
        default="output/exact_bounds_dataset/mistral_analysis.csv",
        help="CSV file for AI analysis results.",
    )
    parser.add_argument(
        "--visual-dir",
        help="Optional directory for labeled preview images. Defaults to a folder derived from --output-csv.",
    )
    parser.add_argument(
        "--model",
        help="Optional model override. If omitted, the mode-specific default is read from .env first.",
    )
    parser.add_argument(
        "--system-prompt-file",
        help="Optional text file that overrides the built-in system prompt. Useful for prompt experiments without editing the code.",
    )
    parser.add_argument(
        "--mode",
        default="pixtral",
        choices=["pixtral", "gemini", "openai"],
        help="Analysis backend. pixtral uses Mistral, gemini uses Gemini, openai uses OpenAI vision-capable models.",
    )
    parser.add_argument(
        "--gemini-batch",
        action="store_true",
        help="Use Gemini Batch API for lower-cost asynchronous processing. Only valid with --mode gemini.",
    )
    parser.add_argument(
        "--gemini-batch-submit-only",
        action="store_true",
        help="Submit Gemini batch jobs and exit without polling for completion.",
    )
    parser.add_argument(
        "--gemini-batch-resume",
        action="store_true",
        help="Resume polling an existing Gemini batch manifest instead of submitting new jobs.",
    )
    parser.add_argument(
        "--gemini-batch-manifest",
        help="Optional path for the Gemini batch manifest JSON. Defaults to a file derived from --output-csv.",
    )
    parser.add_argument(
        "--gemini-batch-max-requests",
        type=int,
        default=DEFAULT_GEMINI_BATCH_MAX_REQUESTS,
        help="Maximum requests to place in each inline Gemini batch job.",
    )
    parser.add_argument(
        "--gemini-batch-max-bytes",
        type=int,
        default=DEFAULT_GEMINI_BATCH_MAX_BYTES,
        help="Maximum serialized payload size per inline Gemini batch job.",
    )
    parser.add_argument(
        "--gemini-batch-poll-seconds",
        type=float,
        default=30.0,
        help="Polling interval in seconds while waiting for Gemini batch jobs to finish.",
    )
    parser.add_argument("--ids", help="Optional comma-separated list of image IDs to analyze.")
    parser.add_argument("--limit", type=int, help="Optional max number of images to analyze.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip rows already present in the output CSV.")
    parser.add_argument("--save-visuals", action="store_true", help="Write labeled preview images for void-positive results.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Model temperature.")
    parser.add_argument("--sleep-seconds", type=float, default=3.0, help="Pause between successful requests.")
    parser.add_argument("--max-retries", type=int, default=4, help="Retries per image if the API call fails.")
    parser.add_argument("--retry-sleep-seconds", type=float, default=10.0, help="Base wait between retries.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return run_analysis(args)


if __name__ == "__main__":
    raise SystemExit(main())
