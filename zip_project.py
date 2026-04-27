from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    ".pytest_cache",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".streamlit",
}

EXCLUDED_FILES = {
    ".env",
    ".streamlit/secrets.toml"
}


def should_skip(path: Path, project_root: Path) -> bool:
    relative = path.relative_to(project_root).as_posix()
    parts = relative.split("/")
    if any(part in EXCLUDED_DIRS for part in parts):
        return True
    if path.suffix.lower() == ".zip":
        return True
    return relative in EXCLUDED_FILES


def build_zip(project_root: Path, output_path: Path) -> None:
    with ZipFile(output_path, "w", compression=ZIP_DEFLATED) as archive:
        for path in project_root.rglob("*"):
            if path.is_dir() or should_skip(path, project_root):
                continue
            archive.write(path, arcname=path.relative_to(project_root))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create project zip excluding cache files and .env."
    )
    parser.add_argument(
        "--output",
        default="rostyslav_z_blueprint_metadata_extractor_v1.0.zip",
        help="Output zip file path (default: rostyslav_z_blueprint_metadata_extractor_v1.0.zip)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    output_path = Path(args.output).expanduser()
    if not output_path.is_absolute():
        output_path = project_root / output_path

    build_zip(project_root, output_path)
    print(f"Created: {output_path}")


if __name__ == "__main__":
    main()
