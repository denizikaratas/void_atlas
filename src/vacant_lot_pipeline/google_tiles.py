from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

from .grid import BBox
from .mercator import TILE_SIZE, bbox_to_world_pixels


CREATE_SESSION_URL = "https://tile.googleapis.com/v1/createSession"
TILE_URL_TEMPLATE = "https://tile.googleapis.com/v1/2dtiles/{z}/{x}/{y}"
RETRYABLE_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class TileSession:
    token: str
    expiry: str
    tile_width: int
    tile_height: int
    image_format: str


@dataclass(frozen=True)
class FetchSummary:
    zoom: int
    source_pixel_width: float
    source_pixel_height: float
    tile_columns: int
    tile_rows: int


class TileDownloadError(RuntimeError):
    """Raised when a Google tile or tile session cannot be fetched reliably."""


def recommend_zoom(
    bbox: BBox,
    target_size_px: int,
    min_zoom: int = 18,
    max_zoom: int = 21,
) -> int:
    for zoom in range(min_zoom, max_zoom + 1):
        bounds = bbox_to_world_pixels(bbox, zoom=zoom)
        if min(bounds.width, bounds.height) >= target_size_px:
            return zoom
    return max_zoom


class GoogleSatelliteTileClient:
    def __init__(
        self,
        api_key: str,
        cache_dir: str | Path,
        language: str = "en-US",
        region: str = "US",
        timeout_seconds: int = 60,
        request_retries: int = 5,
        retry_backoff_seconds: float = 2.0,
    ) -> None:
        self.api_key = api_key
        self.language = language
        self.region = region
        self.timeout_seconds = timeout_seconds
        self.request_retries = max(request_retries, 1)
        self.retry_backoff_seconds = max(retry_backoff_seconds, 0.0)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session_path = self.cache_dir / "session.json"
        self.http = requests.Session()
        self.http.headers.update({"User-Agent": "vacant-lot-pipeline/0.1.0"})
        self.session = self._load_or_create_session()

    def _sleep_before_retry(self, attempt: int) -> None:
        if self.retry_backoff_seconds <= 0:
            return
        time.sleep(self.retry_backoff_seconds * (2**attempt))

    def _session_is_valid(self, session: TileSession) -> bool:
        try:
            expiry = datetime.fromisoformat(session.expiry.replace("Z", "+00:00"))
        except ValueError:
            return False
        return expiry > datetime.now(timezone.utc)

    def _load_session(self) -> TileSession | None:
        if not self.session_path.exists():
            return None

        payload = json.loads(self.session_path.read_text(encoding="utf-8"))
        session = TileSession(
            token=payload["session"],
            expiry=payload["expiry"],
            tile_width=int(payload.get("tileWidth", TILE_SIZE)),
            tile_height=int(payload.get("tileHeight", TILE_SIZE)),
            image_format=str(payload.get("imageFormat", "png")).lower(),
        )
        if not self._session_is_valid(session):
            return None
        return session

    def _create_session(self) -> TileSession:
        payload = {
            "mapType": "satellite",
            "language": self.language,
            "region": self.region,
            "imageFormat": "png",
        }
        last_error: Exception | None = None

        for attempt in range(self.request_retries):
            try:
                response = self.http.post(
                    CREATE_SESSION_URL,
                    params={"key": self.api_key},
                    json=payload,
                    timeout=self.timeout_seconds,
                )

                if response.status_code in RETRYABLE_STATUS_CODES:
                    raise requests.HTTPError(
                        f"Google createSession returned retryable status {response.status_code}",
                        response=response,
                    )

                response.raise_for_status()
                data = response.json()
                session = TileSession(
                    token=data["session"],
                    expiry=data["expiry"],
                    tile_width=int(data.get("tileWidth", TILE_SIZE)),
                    tile_height=int(data.get("tileHeight", TILE_SIZE)),
                    image_format=str(data.get("imageFormat", "png")).lower(),
                )
                self.session_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                return session

            except requests.RequestException as exc:
                last_error = exc
                if attempt < self.request_retries - 1:
                    self._sleep_before_retry(attempt)

        raise TileDownloadError("Unable to create Google tile session after multiple retries.") from last_error

    def _load_or_create_session(self) -> TileSession:
        session = self._load_session()
        if session is not None:
            return session
        return self._create_session()

    def _tile_path(self, z: int, x: int, y: int) -> Path:
        extension = "jpg" if "jpg" in self.session.image_format or "jpeg" in self.session.image_format else "png"
        return self.cache_dir / "tiles" / str(z) / str(x) / f"{y}.{extension}"

    def _download_tile(self, z: int, x: int, y: int) -> bytes:
        last_error: Exception | None = None

        for attempt in range(self.request_retries):
            try:
                response = self.http.get(
                    TILE_URL_TEMPLATE.format(z=z, x=x, y=y),
                    params={"session": self.session.token, "key": self.api_key},
                    timeout=self.timeout_seconds,
                )

                if response.status_code in {401, 403}:
                    self.session = self._create_session()
                    raise requests.HTTPError(
                        f"Google tile session was rejected with status {response.status_code}",
                        response=response,
                    )

                if response.status_code in RETRYABLE_STATUS_CODES:
                    raise requests.HTTPError(
                        f"Google tile returned retryable status {response.status_code}",
                        response=response,
                    )

                response.raise_for_status()
                return response.content

            except requests.RequestException as exc:
                last_error = exc
                if attempt < self.request_retries - 1:
                    self._sleep_before_retry(attempt)

        raise TileDownloadError(
            f"Unable to download tile z={z}, x={x}, y={y} after multiple retries."
        ) from last_error

    def get_tile(self, z: int, x: int, y: int) -> Image.Image:
        tile_path = self._tile_path(z, x, y)
        if tile_path.exists():
            try:
                with Image.open(tile_path) as image:
                    return image.convert("RGB")
            except OSError:
                tile_path.unlink(missing_ok=True)

        tile_bytes = self._download_tile(z=z, x=x, y=y)
        tile_path.parent.mkdir(parents=True, exist_ok=True)
        tile_path.write_bytes(tile_bytes)
        with Image.open(BytesIO(tile_bytes)) as image:
            return image.convert("RGB")

    def render_bbox(self, bbox: BBox, zoom: int, output_size_px: int) -> tuple[Image.Image, FetchSummary]:
        world_bounds = bbox_to_world_pixels(bbox, zoom=zoom, tile_size=self.session.tile_width)
        min_tile_x = int(math.floor(world_bounds.left / self.session.tile_width))
        max_tile_x = int(math.floor((world_bounds.right - 1e-9) / self.session.tile_width))
        min_tile_y = int(math.floor(world_bounds.top / self.session.tile_height))
        max_tile_y = int(math.floor((world_bounds.bottom - 1e-9) / self.session.tile_height))

        mosaic_width = (max_tile_x - min_tile_x + 1) * self.session.tile_width
        mosaic_height = (max_tile_y - min_tile_y + 1) * self.session.tile_height
        mosaic = Image.new("RGB", (mosaic_width, mosaic_height))

        for tile_x in range(min_tile_x, max_tile_x + 1):
            for tile_y in range(min_tile_y, max_tile_y + 1):
                tile = self.get_tile(zoom, tile_x, tile_y)
                offset_x = (tile_x - min_tile_x) * self.session.tile_width
                offset_y = (tile_y - min_tile_y) * self.session.tile_height
                mosaic.paste(tile, (offset_x, offset_y))

        local_left = world_bounds.left - (min_tile_x * self.session.tile_width)
        local_top = world_bounds.top - (min_tile_y * self.session.tile_height)
        local_right = world_bounds.right - (min_tile_x * self.session.tile_width)
        local_bottom = world_bounds.bottom - (min_tile_y * self.session.tile_height)

        exact_image = mosaic.transform(
            (output_size_px, output_size_px),
            Image.Transform.EXTENT,
            data=(local_left, local_top, local_right, local_bottom),
            resample=Image.Resampling.BICUBIC,
        )

        summary = FetchSummary(
            zoom=zoom,
            source_pixel_width=world_bounds.width,
            source_pixel_height=world_bounds.height,
            tile_columns=max_tile_x - min_tile_x + 1,
            tile_rows=max_tile_y - min_tile_y + 1,
        )
        return exact_image, summary
