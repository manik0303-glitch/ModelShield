import pytest

from evaluation.atlas_mapping import (
    ATLAS_REGISTRY,
    REQUIRED_TEST_KEYS,
    AtlasMapping,
    AtlasMappingError,
    get_mapping,
    validate_atlas_registry,
)


def test_registry_covers_all_required_keys_and_has_evidence():
    assert validate_atlas_registry()
    assert REQUIRED_TEST_KEYS.issubset(ATLAS_REGISTRY)
    assert all(ATLAS_REGISTRY[key].evidence_keys for key in REQUIRED_TEST_KEYS)


def test_malformed_technique_id_is_rejected():
    mapping = AtlasMapping(
        "bad",
        "AML.T12",
        "Invalid",
        None,
        "observed_goal",
        ("metric",),
        "description",
        "limitation",
    )
    with pytest.raises(AtlasMappingError, match="Malformed"):
        validate_atlas_registry({"bad": mapping}, {"bad"})


def test_unknown_test_key_raises_a_mapping_error():
    with pytest.raises(AtlasMappingError, match="Unknown"):
        get_mapping("not_registered")


def test_mapping_without_evidence_is_rejected():
    mapping = AtlasMapping(
        "empty",
        "AML.T0015",
        "Evade AI Model",
        None,
        "observed_goal",
        (),
        "description",
        "limitation",
    )
    with pytest.raises(AtlasMappingError, match="no evidence"):
        validate_atlas_registry({"empty": mapping}, {"empty"})
