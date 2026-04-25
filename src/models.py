"""Pydantic schemas and validation for blueprint metadata."""

import re

from pydantic import BaseModel, Field, field_validator

PAGE_ID_PATTERN = re.compile(r"^[A-Za-z0-9\-\.]+$")


class BlueprintMetadata(BaseModel):
    """Structured metadata extracted from a blueprint title block."""

    page_id: str = Field(description="Page identifier (letters, digits, '-', '.' only)")
    page_name: str | None = ""
    project_name: str | None = ""
    architect: str | None = ""

    @field_validator("page_id")
    @classmethod
    def validate_page_id(cls, value: str) -> str:
        if not PAGE_ID_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid characters in page_id: {value}")
        return value

    @field_validator("architect", mode="before")
    @classmethod
    def coerce_architect_to_string(cls, value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, list):
            result: list[str] = []
            for item in value:
                if isinstance(item, str):
                    text = item.strip()
                    if text:
                        result.append(text)
            return ", ".join(result)
        raise ValueError("architect must be a string or string array.")
