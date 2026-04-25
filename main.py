from __future__ import annotations

import argparse
import asyncio
import json

from dotenv import load_dotenv

from src.extractor import BlueprintExtractor
from src.providers import AnthropicProvider


def _print_progress(completed: int, total: int, result: dict[str, str | dict[str, str]]) -> None:
    source = str(result.get("source", "unknown-source"))
    status = str(result.get("status", "unknown"))
    print(f"[{completed}/{total}] {status.upper()} - {source}")


async def run(sources: list[str], concurrency: int, progress: bool) -> None:
    provider = AnthropicProvider()
    extractor = BlueprintExtractor(provider=provider, concurrency=concurrency)
    results = await extractor.extract_many(
        sources,
        on_progress=_print_progress if progress else None,
    )
    print(json.dumps(results, indent=2))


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
    return parser


def main() -> None:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args()
    asyncio.run(run(args.sources, args.concurrency, args.progress))


if __name__ == "__main__":
    main()
