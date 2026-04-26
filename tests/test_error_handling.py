import asyncio

import httpx
import pytest
from pydantic import ValidationError

from src.extractor import BlueprintExtractor
from src.providers import OpenAICompatibleVisionProvider


class _OkProvider:
    async def extract_metadata(self, image_bytes: bytes, media_type: str = "image/png"):  # type: ignore[no-untyped-def]
        raise AssertionError("extract_metadata should not be called in these tests")

    async def aclose(self) -> None:
        return None


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, object], text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> dict[str, object]:
        return self._payload


class _FakeClient:
    def __init__(self, response: _FakeResponse) -> None:
        self._response = response

    async def post(self, url: str, headers: dict[str, str], json: dict[str, object]) -> _FakeResponse:
        _ = (url, headers, json)
        return self._response

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_provider_returns_non_json() -> None:
    provider = OpenAICompatibleVisionProvider(
        base_url="https://example.com/v1",
        model="fake-model",
        api_key_env=None,
    )
    provider._client = _FakeClient(  # type: ignore[assignment]
        _FakeResponse(
            status_code=200,
            payload={"choices": [{"message": {"content": "not json"}}]},
        )
    )

    with pytest.raises(ValueError, match="non-JSON"):
        await provider.extract_metadata(image_bytes=b"img", media_type="image/png")


@pytest.mark.asyncio
async def test_provider_returns_empty_model_content() -> None:
    provider = OpenAICompatibleVisionProvider(
        base_url="https://example.com/v1",
        model="fake-model",
        api_key_env=None,
        strict_json_only=False,
    )
    provider._client = _FakeClient(  # type: ignore[assignment]
        _FakeResponse(
            status_code=200,
            payload={"choices": [{"message": {"content": ""}}]},
        )
    )

    with pytest.raises(ValueError, match="empty response content"):
        await provider.extract_metadata(image_bytes=b"img", media_type="image/png")


@pytest.mark.asyncio
async def test_url_fetch_timeout_fails_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    extractor = BlueprintExtractor(provider=_OkProvider())

    class _TimeoutClient:
        async def __aenter__(self):  # type: ignore[no-untyped-def]
            return self

        async def __aexit__(self, exc_type, exc, tb):  # type: ignore[no-untyped-def]
            return False

        async def get(self, url: str):  # type: ignore[no-untyped-def]
            raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr("src.extractor.httpx.AsyncClient", lambda timeout=30: _TimeoutClient())

    result = (await extractor.extract_many(["https://example.com/blueprint.png"]))[0]
    assert result["status"] == "error"
    assert "timed out" in str(result.get("error", ""))


@pytest.mark.asyncio
async def test_inaccessible_local_file_fails_gracefully() -> None:
    extractor = BlueprintExtractor(provider=_OkProvider())
    result = (await extractor.extract_many(["/tmp/definitely-missing-blueprint.png"]))[0]

    assert result["status"] == "error"
    assert "File not found" in str(result.get("error", ""))


@pytest.mark.asyncio
async def test_invalid_page_id_from_model_fails_validation() -> None:
    provider = OpenAICompatibleVisionProvider(
        base_url="https://example.com/v1",
        model="fake-model",
        api_key_env=None,
    )
    provider._client = _FakeClient(  # type: ignore[assignment]
        _FakeResponse(
            status_code=200,
            payload={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"page_id":"A-101 (REV 1)",'
                                '"page_name":"Plan",'
                                '"project_name":"Project",'
                                '"architect":"Firm"}'
                            )
                        }
                    }
                ]
            },
        )
    )

    with pytest.raises(ValidationError, match="page_id"):
        await provider.extract_metadata(image_bytes=b"img", media_type="image/png")
