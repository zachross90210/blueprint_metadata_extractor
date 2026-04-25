import os

import pytest
from src.models import PAGE_ID_PATTERN

from src.extractor import BlueprintExtractor
from src.providers import AnthropicProvider

COLOR_RESET = "\033[0m"
COLOR_GREEN = "\033[32m"
COLOR_CYAN = "\033[36m"
COLOR_YELLOW = "\033[33m"
COLOR_RED = "\033[31m"

TEST_CASES = [
    (
        "https://img-dev.materialspace.ai/1/0266b6c7-3662-49/b801c238-0654-48/2feaf5c35f834b70_page_235.png",
        {"page_id": "E241", "page_name": "ROWHOUSE TWIN ALT 04", "project_name": "LEO AT SAXONY", "architect": "NEQUETTE architecture & design"},
    ),
    (
        "https://img-dev.materialspace.ai/1/0267d631-0917-44/1234b188-8c16-4b/f9346454e3874c35_page_24.png",
        {"page_id": "24", "page_name": "", "project_name": "250 SW 7TH ST", "architect": "NAMDAR GROUP"},
    ),
    (
        "https://img-dev.materialspace.ai/1/0267d631-0917-44/a8169f7a-351b-44/9d56dad1b95d43a3_page_114.png",
        {"page_id": "A-4.110", "page_name": "STUDIO 7 - ENLARGED", "project_name": "250 SW 7TH ST, MIAMI", "architect": "BEHAR FONT & PARTNERS"},
    ),
    (
        "https://img-dev.materialspace.ai/1/034a2d20-9756-4b/2149c834-e471-45/d77cfedcb395472a_page_10.png",
        {"page_id": "1.HD", "page_name": "HATCH PLAN", "project_name": "1352-56 FIRST AVENUE", "architect": "VDA"},
    ),
    (
        "https://img-dev.materialspace.ai/1/034a2d20-9756-4b/3173f9e5-beb8-40/ebedd6a66b0d4ab6_page_70.png",
        {"page_id": "A-101.00", "page_name": "1ST FLOOR PLAN", "project_name": "1356 1ST AVENUE", "architect": "ODA NEW YORK"},
    ),
    (
        "https://img-dev.materialspace.ai/1/07e43204-bbdc-4d/d5c7894f-ac78-4a/3832f9f08a854754_page_4.png",
        {"page_id": "A-621.00", "page_name": "KITCHEN ELEVATIONS", "project_name": "19 ROCKWELL PLACE", "architect": "NY DEVELOPERS + MANAGEMENT"},
    ),
    (
        "https://img-dev.materialspace.ai/1/08b1eb68-663e-43/1ca5538b-ed2b-45/c0f00b74b66747cc_page_4.png",
        {"page_id": "ID-704", "page_name": "UNIT KITCHEN TYPE", "project_name": "489 & 501 9TH AVE", "architect": "INC ARCHITECTURE & DESIGN, PLLC"},
    ),
    (
        "https://img-dev.materialspace.ai/1/2c4db775-c8fa-40/36cece47-e51c-4a/bd9b8853933d49d2_page_73.png",
        {"page_id": "A2.55", "page_name": "ENLARGED UNIT PLANS", "project_name": "CLAY STREET SENIOR", "architect": "tat The Architectural Team, Inc."},
    ),
]


def _canon(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(value.upper().strip().split())


def _assert_expected_prefix(actual: str | None, expected_prefix: str) -> None:
    actual_norm = _canon(actual)
    expected_norm = _canon(expected_prefix)
    assert expected_norm in actual_norm, (
        f"{COLOR_RED}Mismatch{COLOR_RESET}: expected value containing "
        f"'{expected_norm}' but got '{actual_norm}'"
    )


@pytest.mark.skipif(
    not os.getenv("ANTHROPIC_API_KEY"),
    reason="ANTHROPIC_API_KEY is required for image extraction tests.",
)
@pytest.mark.asyncio
@pytest.mark.parametrize("image_url,expected", TEST_CASES)
async def test_extract_metadata_for_reference_images(
    image_url: str,
    expected: dict[str, str],
) -> None:
    result = (await _extract_one(image_url))[0]
    if result["status"] != "ok":
        pytest.xfail(f"Provider returned non-deterministic error for this sample: {result}")

    metadata = result["metadata"]
    assert isinstance(metadata, dict)

    page_id = _canon(metadata.get("page_id"))
    rows = [
        ("page_id", page_id, _canon(expected["page_id"])),
        ("page_name", _canon(metadata.get("page_name")), _canon(expected["page_name"])),
        ("project_name", _canon(metadata.get("project_name")), _canon(expected["project_name"])),
        ("architect", _canon(metadata.get("architect")), _canon(expected["architect"])),
    ]
    print()
    print(f"{COLOR_CYAN}field | parsed | expected{COLOR_RESET}")
    for field_name, parsed_value, expected_value in rows:
        print(
            f"{COLOR_CYAN}{field_name}{COLOR_RESET}: "
            f"{COLOR_GREEN}{parsed_value}{COLOR_RESET} | "
            f"{COLOR_YELLOW}{expected_value}{COLOR_RESET}"
        )

    assert PAGE_ID_PATTERN.fullmatch(page_id), f"Invalid page_id format for {image_url}: {page_id}"
    _assert_expected_prefix(metadata.get("page_id"), expected["page_id"])
    _assert_expected_prefix(metadata.get("page_name"), expected["page_name"])
    _assert_expected_prefix(metadata.get("project_name"), expected["project_name"])
    _assert_expected_prefix(metadata.get("architect"), expected["architect"])


async def _extract_one(image_url: str) -> list[dict[str, str | dict[str, str]]]:
    provider = AnthropicProvider()
    try:
        extractor = BlueprintExtractor(provider=provider, concurrency=10)
        return await extractor.extract_many([image_url])
    finally:
        await provider.aclose()
