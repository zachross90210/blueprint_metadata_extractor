"""Model provider integrations for metadata extraction."""

from __future__ import annotations

import base64
import inspect
import io
import json
import os
import re
import warnings
from dataclasses import dataclass, field
from typing import Literal, Protocol

import httpx
from anthropic import APIConnectionError, APIStatusError, AsyncAnthropic, RateLimitError
from PIL import Image
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .models import BlueprintMetadata

PROMPT_BASE = (
    "You are an expert architectural document controller. "
    "Extract metadata from the provided blueprint title block. "
    "Return Raw JSON only (no markdown, no commentary). "
    "Treat text printed in different orientations (e.g. rotated 90 degrees vs horizontal) as belonging to separate blocks — do not merge them into one string. "
    "Treat text printed in different spatial zones of the page as separate entries — do not concatenate values from different regions. "
    "Each extracted value must come from a single continuous block of text in the same orientation and region. "
    "Never mix text from different orientations into a single field value. "
    "Text printed vertically and text printed horizontally are in separate blocks — treat them independently. "
    "Each extracted value must come from a single orientation only. "
    "if provided image is not presentation or schematic document, do not parse it return json object with empty values"
)

PROMPT_ARCHITECT = (
    "For architect: collect ALL firms listed in the title block that are involved in the project — including architects, engineers, developers, and management companies. "
    "Look for firm names near addresses, phone numbers, or websites in the main title block. "
    "A firm name may be a large stylized logo (3-5 letters), or a proper name followed by a discipline label (e.g. 'DANIEL GOLDNER ARCHITECTS', 'VENTROP GROUP : MEP ENGINEERING', 'NY DEVELOPERS + MANAGEMENT'). "
    "When extracting architect from a stylized logo, also include any text directly below the logo that forms part of the firm name (e.g. a city or subtitle like 'NEW YORK'), combining them into a single string. "
    "Do not treat discipline description words like 'ARCHITECTURE', 'PLANNING', 'INTERIORS', 'ENGINEERING' as a firm name unless they are part of a proper name. "
    "Do not extract firms from blocks labeled 'CLIENT', 'CLIENT INFORMATION', 'OWNER' — these are clients, not project firms. "
    "Do not extract firms from stamp boxes. "
    "A stamp box is identified by containing labels like 'PROJECT:', 'RECEIVED:', 'APPROVED:', 'DATE:' alongside a firm name. "
    "Ignore circular seals or certification stamps. "
    "Return architect as an array of firm name strings. "
    "some documents have big logo Inside a green stamp block do not consider that as architect"
    "For presentation or rendering pages with no standard title block, look for a footer line in format 'Firm Name | Project Address' or 'Firm Name | Project Name' — extract the text before the '|' as the architect. "
    "do not include any text from blocks that related to client or address or anything else"
    "client information and address information are not architect do not include them in architect"
    "if document contains multiple architects - all of them in same block so dont collect values from different blocks"
    "Strictly exclude any name that appears immediately below or next to the headers 'CLIENT INFORMATION', 'CLIENT', or 'OWNER'. If a name is associated with a 'CLIENT' label, it must not be included in the architect array, even if it is the most prominent text."
    "Primary Target: Extract the most prominent firm name in the title block, typically identified by the largest font or stylized vertical branding."
    "Legal Suffix Anchor: Prioritize names ending in professional suffixes (e.g., P.A., AIA, LLC, INC)."
    "Header Wall: Treat 'CLIENT INFORMATION', 'OWNER', and 'DEVELOPER' as hard boundaries. Any text positioned below or within these labeled sections is strictly excluded."
    "Horizontal Line Rule: Treat horizontal divider lines as 'hard stops."
    "Do not merge text from two different sections separated by a line into a single string."
    "Validation: If a name is associated with a 'CLIENT' label or box, it must be discarded, regardless of its proximity to the architect's name."
    "Clean Data Only: Exclude all addresses, phone numbers, and URLs. Return only the array of firm names."
    "Non-Blueprint/Rendering Rule: If the document is not a blueprint (e.g., a presentation or rendering) and contains a footer line like 'Firm Name | Project Name', extract only the text before the pipe symbol (|) as the architect."
)

PROMPT_PROJECT = (
    "For project_name: prefer text explicitly labeled 'PROJECT:' anywhere on the page, even inside a stamp or review box. "
    "Also collect any text on adjacent lines immediately following or surrounding the 'PROJECT:' label that logically extends the project name (e.g. a building name on the next line, a neighborhood, a unit type). "
    "project_name may span multiple lines in the title block — collect the full address including city and state if present on adjacent lines. "
    "Do not use large decorative or stylized project branding text as project_name if a more complete labeled version exists nearby. "
    "Combine them into a single project_name string. "
    "If no 'PROJECT:' label exists, use the project name found near the architect firm name in the main title block or footer. "
    "If multiple variations exist, prefer the most complete version that includes street, city, and state. "
    "if document contains green stamp block, prefer check that for project_name instead of other values"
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
PROMPT_VARIANT_APPEND: dict[str, str] = {
    "default": "",
    "strict_labels": (
        "Variant strict_labels: prioritize fields explicitly labeled in title block metadata tables. "
        "If a candidate value is unlabeled and a labeled alternative exists, choose the labeled one. "
        "When uncertain between two candidates, prefer the shortest single-block value closest to the field label."
    ),
}
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_DIMENSION = 8000


def build_system_prompt(variant: str = "default") -> str:
    if variant not in PROMPT_VARIANT_APPEND:
        supported = ", ".join(sorted(PROMPT_VARIANT_APPEND))
        raise ValueError(f"Unsupported prompt variant: {variant}. Supported variants: {supported}")
    suffix = PROMPT_VARIANT_APPEND[variant]
    if not suffix:
        return SYSTEM_PROMPT
    return f"{SYSTEM_PROMPT} {suffix}"


def _apply_optional_page_id_normalization(data: dict[str, object]) -> dict[str, object]:
    mode = os.getenv("PAGE_ID_NORMALIZATION_MODE", "off").lower().strip()
    if mode == "off":
        return data
    if mode != "soft":
        raise ValueError("Unsupported PAGE_ID_NORMALIZATION_MODE. Use 'off' or 'soft'.")

    page_id = data.get("page_id")
    if not isinstance(page_id, str):
        return data
    normalized = re.sub(r"[^A-Za-z0-9\-.]+", "", page_id)
    if normalized:
        data["page_id"] = normalized
    return data


class ProviderProtocol(Protocol):
    async def extract_metadata(self, image_bytes: bytes, media_type: str = "image/png") -> BlueprintMetadata: ...
    async def aclose(self) -> None: ...


class ProviderRetryableError(RuntimeError):
    """Retryable provider error (rate limit / transient upstream issue)."""


@dataclass(slots=True)
class AnthropicProvider:
    """Claude-powered visual extractor."""

    model: str = "claude-sonnet-4-6"
    max_tokens: int = 500
    temperature: float = 0.0
    system_prompt: str = SYSTEM_PROMPT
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
            temperature=self.temperature,
            system=self.system_prompt,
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
        data = _apply_optional_page_id_normalization(data)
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


@dataclass(slots=True)
class OpenAICompatibleVisionProvider:
    """OpenAI-compatible chat-completions vision provider."""

    base_url: str
    model: str
    api_key_env: str | None = None
    max_tokens: int = 500
    content_format: Literal["openai_multimodal", "markdown_data_url"] = "openai_multimodal"
    token_param_name: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    strict_json_only: bool = False
    enforce_json_response: bool = False
    temperature: float | None = 0.0
    reasoning_effort: str | None = None
    system_prompt: str = SYSTEM_PROMPT
    _client: httpx.AsyncClient = field(init=False, repr=False)
    _api_key: str | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self._api_key = os.getenv(self.api_key_env) if self.api_key_env else None
        if self.api_key_env and not self._api_key:
            raise ValueError(f"Missing {self.api_key_env} in environment.")
        self._client = httpx.AsyncClient(timeout=60)

    async def aclose(self) -> None:
        await self._client.aclose()

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=12),
        retry=retry_if_exception_type((ProviderRetryableError, httpx.ConnectError, httpx.ReadTimeout)),
    )
    async def extract_metadata(self, image_bytes: bytes, media_type: str = "image/png") -> BlueprintMetadata:
        payload = base64.b64encode(image_bytes).decode("utf-8")
        data_url = f"data:{media_type};base64,{payload}"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        if self.content_format == "markdown_data_url":
            user_text = (
                "Extract the metadata and return exactly one raw JSON object only.\n"
                "Do not wrap JSON in markdown fences.\n"
                "Do not add commentary or any text before/after JSON.\n\n"
                f"{self.system_prompt}\n\n"
                "Image:\n"
                f"![blueprint]({data_url})"
            )
            body = {
                "model": self.model,
                self.token_param_name: self.max_tokens,
                "messages": [
                    {"role": "user", "content": user_text},
                ],
            }
        else:
            body = {
                "model": self.model,
                self.token_param_name: self.max_tokens,
                "messages": [
                    {"role": "system", "content": self.system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Extract the metadata and return exactly one raw JSON object only. "
                                    "Do not wrap JSON in markdown fences. "
                                    "Do not add commentary or any text before/after JSON."
                                ),
                            },
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    },
                ],
            }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if self.enforce_json_response:
            body["response_format"] = {"type": "json_object"}
            body["stop"] = ["```"]
        response = await self._client.post(f"{self.base_url.rstrip('/')}/chat/completions", headers=headers, json=body)
        if response.status_code in {429, 500, 502, 503, 504}:
            raise ProviderRetryableError(f"Retryable upstream error: {response.status_code} - {response.text[:300]}")
        if response.status_code >= 400:
            raise ValueError(
                f"Provider request failed ({response.status_code}) at {self.base_url.rstrip('/')}/chat/completions: "
                f"{response.text[:800]}"
            )
        data = response.json()
        raw = self._extract_content_text(data).strip()
        if self.strict_json_only:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Model returned non-JSON output: {raw[:200]}") from exc
        else:
            if not raw:
                raise ValueError(f"Model returned empty response content: {json.dumps(data)[:1200]}")
            parsed = AnthropicProvider._parse_json_response(raw)
        parsed = _apply_optional_page_id_normalization(parsed)
        return BlueprintMetadata.model_validate(parsed)

    @staticmethod
    def _extract_content_text(response_json: dict[str, object]) -> str:
        choices = response_json.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Provider returned no choices.")
        first = choices[0]
        if not isinstance(first, dict):
            raise ValueError("Provider choice is invalid.")
        message = first.get("message")
        if not isinstance(message, dict):
            raise ValueError("Provider response has no message.")
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
                        continue
                    if item.get("type") == "output_text":
                        out_text = item.get("text")
                        if isinstance(out_text, str):
                            parts.append(out_text)
                            continue
                    if item.get("type") == "text":
                        nested = item.get("content")
                        if isinstance(nested, str):
                            parts.append(nested)
                            continue
            return "".join(parts)
        refusal = message.get("refusal")
        if isinstance(refusal, str) and refusal.strip():
            return refusal
        return ""


def create_provider(
    provider_name: Literal["anthropic", "chatgpt", "llava"],
    prompt_variant: str = "default",
) -> ProviderProtocol:
    system_prompt = build_system_prompt(prompt_variant)
    if provider_name == "anthropic":
        model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
        max_tokens = int(os.getenv("ANTHROPIC_MAX_TOKENS", "500"))
        temperature = float(os.getenv("ANTHROPIC_TEMPERATURE", "0.0"))
        return AnthropicProvider(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system_prompt=system_prompt,
        )
    if provider_name == "chatgpt":
        model = os.getenv("OPENAI_MODEL", "gpt-5.5")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        max_completion_tokens = int(os.getenv("OPENAI_MAX_COMPLETION_TOKENS", "2000"))
        reasoning_effort = os.getenv("OPENAI_REASONING_EFFORT", "low")
        return OpenAICompatibleVisionProvider(
            base_url=base_url,
            model=model,
            api_key_env="OPENAI_API_KEY",
            max_tokens=max_completion_tokens,
            content_format="openai_multimodal",
            token_param_name="max_completion_tokens",
            temperature=None,
            reasoning_effort=reasoning_effort,
            system_prompt=system_prompt,
        )
    if provider_name == "llava":
        model = os.getenv("LLAVA_MODEL", "llava")
        base_url = os.getenv("LLAVA_BASE_URL", "http://localhost:11434/v1")
        return OpenAICompatibleVisionProvider(
            base_url=base_url,
            model=model,
            api_key_env=None,
            strict_json_only=True,
            enforce_json_response=True,
            temperature=0.0,
            system_prompt=system_prompt,
        )
    raise ValueError(f"Unsupported provider: {provider_name}")
