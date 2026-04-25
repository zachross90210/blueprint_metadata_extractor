import pytest
from pydantic import ValidationError

from src.models import BlueprintMetadata


def test_page_id_accepts_allowed_chars() -> None:
    model = BlueprintMetadata(page_id="A-101.2")
    assert model.page_id == "A-101.2"


def test_page_id_rejects_illegal_chars() -> None:
    with pytest.raises(ValidationError):
        BlueprintMetadata(page_id="A-101 (REV 1)")
