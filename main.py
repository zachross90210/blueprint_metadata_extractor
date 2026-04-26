from __future__ import annotations

import argparse
import asyncio
import json
import os

from dotenv import load_dotenv

from src.extractor import BlueprintExtractor
from src.providers import PROMPT_VARIANT_APPEND, create_provider


def _print_progress(completed: int, total: int, result: dict[str, str | dict[str, str]]) -> None:
    source = str(result.get("source", "unknown-source"))
    status = str(result.get("status", "unknown"))
    print(f"[{completed}/{total}] {status.upper()} - {source}")


async def run(
    sources: list[str],
    concurrency: int,
    progress: bool,
    provider_name: str,
    prompt_variant: str,
) -> None:
    provider = create_provider(provider_name, prompt_variant=prompt_variant)  # type: ignore[arg-type]
    extractor = BlueprintExtractor(provider=provider, concurrency=concurrency)
    try:
        results = await extractor.extract_many(
            sources,
            on_progress=_print_progress if progress else None,
        )
        print(json.dumps(results, indent=2))
    finally:
        await provider.aclose()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract and validate blueprint metadata from files or URLs."
    )
    parser.add_argument("sources", nargs="+", help="Image file paths or image URLs")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Number of images to process in parallel (default: 8)",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Print live per-image progress while processing sources",
    )
    parser.add_argument(
        "--provider",
        choices=["anthropic", "chatgpt", "llava"],
        default=None,
        help="LLM provider (default: env LLM_PROVIDER or anthropic)",
    )
    parser.add_argument(
        "--prompt-variant",
        choices=sorted(PROMPT_VARIANT_APPEND.keys()),
        default=None,
        help="Prompt variant for A/B runs (default: env PROMPT_VARIANT or default)",
    )
    return parser


def main() -> None:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args()
    provider_name = args.provider or os.getenv("LLM_PROVIDER", "anthropic")
    prompt_variant = args.prompt_variant or os.getenv("PROMPT_VARIANT", "default")
    asyncio.run(run(args.sources, args.concurrency, args.progress, provider_name, prompt_variant))


if __name__ == "__main__":
    main()
