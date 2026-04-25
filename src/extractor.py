"""Orchestration layer for blueprint metadata extraction."""

from __future__ import annotations

import asyncio
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import httpx

from .models import BlueprintMetadata
from .providers import AnthropicProvider


@dataclass(slots=True)
class BlueprintExtractor:
    """Coordinates input handling and provider calls."""

    provider: AnthropicProvider
    concurrency: int = 8

    async def extract_many(
        self,
        sources: list[str],
        on_progress: Callable[[int, int, dict[str, str | dict[str, str]]], None] | None = None,
    ) -> list[dict[str, str | dict[str, str]]]:
        semaphore = asyncio.Semaphore(self.concurrency)
        results: list[dict[str, str | dict[str, str]] | None] = [None] * len(sources)
        tasks = [
            asyncio.create_task(self._extract_indexed(index, source, semaphore))
            for index, source in enumerate(sources)
        ]
        total = len(sources)
        completed = 0

        for task in asyncio.as_completed(tasks):
            index, result = await task
            results[index] = result
            completed += 1
            if on_progress is not None:
                on_progress(completed, total, result)

        return [result for result in results if result is not None]

    async def _extract_indexed(
        self,
        index: int,
        source: str,
        semaphore: asyncio.Semaphore,
    ) -> tuple[int, dict[str, str | dict[str, str]]]:
        return index, await self._extract_one(source, semaphore)

    async def _extract_one(self, source: str, semaphore: asyncio.Semaphore) -> dict[str, str | dict[str, str]]:
        async with semaphore:
            try:
                image_bytes, media_type = await self._load_source(source)
                metadata = await self.provider.extract_metadata(image_bytes=image_bytes, media_type=media_type)
                return {"source": source, "status": "ok", "metadata": metadata.model_dump()}
            except Exception as exc:  # noqa: BLE001 - fail one item gracefully
                return {"source": source, "status": "error", "error": str(exc)}

    async def _load_source(self, source: str) -> tuple[bytes, str]:
        if self._is_url(source):
            return await self._fetch_url(source)
        return await self._read_file(source)

    async def _fetch_url(self, url: str) -> tuple[bytes, str]:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(url)
            response.raise_for_status()
            image_bytes = response.content
            header_type = response.headers.get("content-type", "").split(";")[0].strip()
            media_type = self._normalize_media_type(
                header_type,
                source_hint=urlparse(url).path,
                image_bytes=image_bytes,
            )
            return image_bytes, media_type

    async def _read_file(self, file_path: str) -> tuple[bytes, str]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        image_bytes = await asyncio.to_thread(path.read_bytes)
        guessed_type, _ = mimetypes.guess_type(path.name)
        return image_bytes, self._normalize_media_type(
            guessed_type or "",
            source_hint=path.name,
            image_bytes=image_bytes,
        )

    @staticmethod
    def _is_url(value: str) -> bool:
        parsed = urlparse(value)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)

    @staticmethod
    def _normalize_media_type(media_type: str, source_hint: str, image_bytes: bytes) -> str:
        allowed = {"image/jpeg", "image/png", "image/gif", "image/webp"}
        if media_type == "image/jpg":
            media_type = "image/jpeg"
        if media_type in allowed:
            return media_type

        sniffed_type = BlueprintExtractor._sniff_media_type(image_bytes)
        if sniffed_type in allowed:
            return sniffed_type

        guessed_type, _ = mimetypes.guess_type(source_hint)
        if guessed_type == "image/jpg":
            guessed_type = "image/jpeg"
        if guessed_type in allowed:
            return guessed_type

        return "image/png"

    @staticmethod
    def _sniff_media_type(image_bytes: bytes) -> str | None:
        if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        if image_bytes.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        if image_bytes.startswith((b"GIF87a", b"GIF89a")):
            return "image/gif"
        if len(image_bytes) >= 12 and image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
            return "image/webp"
        return None
