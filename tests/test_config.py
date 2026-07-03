import pytest

from sam3_labeler.config import Settings


def test_resolved_model_id_maps_sam3_versions() -> None:
    assert Settings(SAM3_MODEL_VERSION="3.0", MODEL_ID="auto").resolved_model_id == "facebook/sam3"
    assert Settings(SAM3_MODEL_VERSION="3.1", MODEL_ID="auto").resolved_model_id == "facebook/sam3.1"


def test_resolved_model_id_allows_explicit_override() -> None:
    settings = Settings(SAM3_MODEL_VERSION="3.1", MODEL_ID="custom/model")

    assert settings.resolved_model_id == "custom/model"


def test_resolved_model_id_rejects_unknown_version() -> None:
    settings = Settings(SAM3_MODEL_VERSION="4.0", MODEL_ID="auto")

    with pytest.raises(ValueError, match="SAM3_MODEL_VERSION"):
        _ = settings.resolved_model_id
