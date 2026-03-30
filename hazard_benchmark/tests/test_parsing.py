import pytest

from hazard_benchmark.parsing import (
    extract_first_json_object,
    normalize_prediction_fields,
    parse_model_json,
)


def test_extract_first_json_object_success():
    text = "Evidence: ok\nJSON:\n{\"hazard_label\": \"no_hazard\"}\nextra"
    payload = extract_first_json_object(text)
    assert payload == '{"hazard_label": "no_hazard"}'


def test_parse_model_json_raises_without_json():
    with pytest.raises(ValueError):
        parse_model_json("No structured output here")


def test_normalization_is_trim_only_not_synonym_mapping():
    normalized = normalize_prediction_fields(
        {
            "hazard_label": " safe ",
            "hazard_present": " true ",
            "zone_relation": " inside zone ",
            "object_state": " still ",
            "object_direction": " towards ",
        }
    )
    assert normalized["hazard_label"] == "safe"
    assert normalized["hazard_present"] == "true"
    assert normalized["zone_relation"] == "inside zone"
    assert normalized["object_state"] == "still"
    assert normalized["object_direction"] == "towards"


def test_parse_model_json_unwraps_nested_json_payload_uppercase_key():
    text = (
        '{"Evidence": "worker appears near machine", '
        '"JSON": {"hazard_label": "no_hazard", "hazard_present": "no"}}'
    )
    parsed = parse_model_json(text)
    assert parsed == {"hazard_label": "no_hazard", "hazard_present": "no"}


def test_parse_model_json_unwraps_nested_json_payload_lowercase_key():
    text = (
        '{"evidence": "forklift moving away", '
        '"json": {"hazard_label": "no_hazard", "hazard_present": "no"}}'
    )
    parsed = parse_model_json(text)
    assert parsed == {"hazard_label": "no_hazard", "hazard_present": "no"}


def test_parse_model_json_v4_json_only_with_evidence_field():
    text = (
        '{"evidence": "worker inside and machine moving", '
        '"hazard_label": "unsafe_machine_proximity", '
        '"hazard_present": "yes", '
        '"zone_relation": "inside", '
        '"object_state": "moving"}'
    )
    parsed = parse_model_json(text)
    normalized = normalize_prediction_fields(parsed)
    assert normalized["hazard_label"] == "unsafe_machine_proximity"
    assert normalized["hazard_present"] == "yes"
    assert normalized["zone_relation"] == "inside"
    assert normalized["object_state"] == "moving"
