"""Model provider integrations for metadata extraction."""

from __future__ import annotations

import base64
import inspect
import io
import json
import os
import warnings
from dataclasses import dataclass, field

from anthropic import APIConnectionError, APIStatusError, AsyncAnthropic, RateLimitError
from PIL import Image
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .models import BlueprintMetadata

PROMPT_BASE = (
    "You are an expert architectural document controller. "
    "Extract metadata from the provided blueprint title block. "
    "Return Raw JSON only (no markdown, no commentary). "
)

PROMPT_ARCHITECT = (
    "For architect: collect ALL firms listed in the title block that are involved in the project — including architects, engineers, developers, and management companies. "
    "Look for firm names near addresses, phone numbers, or websites in the main title block. "
    "A firm name may be a large stylized logo (3-5 letters), or a proper name followed by a discipline label (e.g. 'DANIEL GOLDNER ARCHITECTS', 'VENTROP GROUP : MEP ENGINEERING', 'NY DEVELOPERS + MANAGEMENT'). "
    "When extracting architect from a stylized logo, also include any text directly below the logo that forms part of the firm name (e.g. a city or subtitle like 'NEW YORK'), combining them into a single string. "
    "Do not extract firms from stamp boxes. "
    "A stamp box is identified by containing labels like 'PROJECT:', 'RECEIVED:', 'APPROVED:', 'DATE:' alongside a firm name. "
    "Ignore circular seals or certification stamps. "
    "Return architect as an array of firm name strings. "
)

PROMPT_PROJECT = (
    "For project_name: prefer text explicitly labeled 'PROJECT:' anywhere on the page, even inside a stamp or review box. "
    "Also collect any text on adjacent lines immediately following or surrounding the 'PROJECT:' label that logically extends the project name (e.g. a building name on the next line, a neighborhood, a unit type). "
    "project_name may span multiple lines in the title block — collect the full address including city and state if present on adjacent lines. "
    "Do not use large decorative or stylized project branding text as project_name if a more complete labeled version exists nearby. "
    "Combine them into a single project_name string. "
    "If no 'PROJECT:' label exists, use the project name found near the architect firm name in the main title block or footer. "
    "If multiple variations exist, prefer the most complete version that includes street, city, and state. "
)

PROMPT_PAGE = (
    "For page_id: if the page number is in format 'XXXXXX.XXX/Y.ZZ' (project number/drawing number), extract only the part after the '/' as page_id (e.g. from 'L77318.000/1.HD' extract '1.HD'). "
    "For page_name: find the page number first (e.g. A1.01, A-101, G001). "
    "Extract ONLY the text that is directly adjacent to the page number and logically reads as a sheet title (e.g. 'ROWHOUSE TWIN ALT 04 LEGEND, NOTES & SCHEDULES'). "
    "Include the full title — do not truncate the prefix section. "
    "If the text near the page number is not a logical sheet title (e.g. it is a date, revision note, address, or label), return empty string for page_name. "
    "For presentation or rendering pages where the page number stands alone (e.g. just '24' in footer with no adjacent sheet title), "
    "return empty string for page_name. "
    "Do not use section headers, slide titles, or footer text as page_name substitutes. "
)

PROMPT_OUTPUT = (
    "Output keys: page_id, page_name, project_name, architect. "
    "Before returning, strip spaces and illegal characters from page_id so it contains "
    "letters, digits, '-', '.' only."
)

SYSTEM_PROMPT = PROMPT_BASE + PROMPT_ARCHITECT + PROMPT_PROJECT + PROMPT_PAGE + PROMPT_OUTPUT
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_DIMENSION = 8000


@dataclass(slots=True)
class AnthropicProvider:
    """Claude-powered visual extractor."""

    model: str = "claude-sonnet-4-6"
    max_tokens: int = 500
    _client: AsyncAnthropic = field(init=False, repr=False)

    def __post_init__(self) -> None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Missing ANTHROPIC_API_KEY in environment.")
        self.model = os.getenv("ANTHROPIC_MODEL", self.model)
        self._client = AsyncAnthropic(api_key=api_key)

    async def aclose(self) -> None:
        aclose = getattr(self._client, "aclose", None)
        if callable(aclose):
            await aclose()
            return

        close = getattr(self._client, "close", None)
        if callable(close):
            maybe_awaitable = close()
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=12),
        retry=retry_if_exception_type((RateLimitError, APIStatusError, APIConnectionError)),
    )
    async def extract_metadata(self, image_bytes: bytes, media_type: str = "image/png") -> BlueprintMetadata:
        image_bytes, media_type = self._fit_image_limit(image_bytes, media_type)
        payload = base64.b64encode(image_bytes).decode("utf-8")
        response = await self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": payload,
                            },
                        },
                        {
                            "type": "text",
                            "text": "Extract the metadata and return Raw JSON only.",
                        },
                    ],
                }
            ],
        )
        text_blocks = [block.text for block in response.content if hasattr(block, "text")]
        raw = "".join(text_blocks).strip()
        data = self._parse_json_response(raw)
        return BlueprintMetadata.model_validate(data)

    def _fit_image_limit(self, image_bytes: bytes, media_type: str) -> tuple[bytes, str]:
        needs_size_resize = self._base64_size(image_bytes) > MAX_IMAGE_BYTES

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(image_bytes))
            image.load()

        width, height = image.size
        longest_side = max(width, height)
        needs_dimension_resize = longest_side > MAX_IMAGE_DIMENSION

        if not needs_size_resize and not needs_dimension_resize:
            return image_bytes, media_type

        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")

        if longest_side > MAX_IMAGE_DIMENSION:
            scale = MAX_IMAGE_DIMENSION / longest_side
            image = image.resize(
                (max(1, int(width * scale)), max(1, int(height * scale))),
                Image.Resampling.LANCZOS,
            )
            width, height = image.size

        quality_steps = [85, 75, 65, 55, 45]
        scale_steps = [1.0, 0.85, 0.7, 0.55]

        for scale in scale_steps:
            if scale < 1.0:
                resized = image.resize(
                    (max(1, int(width * scale)), max(1, int(height * scale))),
                    Image.Resampling.LANCZOS,
                )
            else:
                resized = image

            for quality in quality_steps:
                buffer = io.BytesIO()
                resized.save(buffer, format="JPEG", quality=quality, optimize=True)
                candidate = buffer.getvalue()
                if self._base64_size(candidate) <= MAX_IMAGE_BYTES:
                    return candidate, "image/jpeg"

        raise ValueError("Image is too large for Anthropic (max 5 MB) even after compression.")

    @staticmethod
    def _base64_size(payload: bytes) -> int:
        # Base64 expands payload to 4 * ceil(n / 3) bytes.
        return 4 * ((len(payload) + 2) // 3)

    @staticmethod
    def _parse_json_response(raw: str) -> dict[str, object]:
        if not raw:
            raise ValueError("Model returned empty response, expected raw JSON object.")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(raw[start : end + 1])
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Model returned invalid JSON: {raw[:200]}") from exc
            raise ValueError(f"Model returned non-JSON output: {raw[:200]}")
