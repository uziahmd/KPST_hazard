from hazard_benchmark.prompts import (
    SUPPORTED_PROMPT_VERSIONS,
    build_benchmark_prompt,
    get_prompt_builder,
)


def test_prompt_contains_contract_and_keys():
    row = {"task_id": "A1_robot_zone_intrusion"}
    prompt = build_benchmark_prompt(row)
    assert "Evidence:" in prompt
    assert "JSON:" in prompt
    assert "hazard_label" in prompt
    assert "hazard_present" in prompt
    assert "zone_relation" in prompt
    assert "object_state" in prompt


def test_prompt_v3_supported():
    row = {"task_id": "A1_robot_zone_intrusion"}
    prompt = build_benchmark_prompt(row, prompt_version="v3")
    assert "Do not guess" in prompt
    assert "Output exactly in this format" in prompt


def test_prompt_v4_json_only_supported():
    row = {"task_id": "B1_forklift_entry_hazard"}
    prompt = build_benchmark_prompt(row, prompt_version="v4")
    assert "Return exactly one valid JSON object and nothing else" in prompt
    assert "evidence" in prompt


def test_supported_prompt_versions_complete():
    assert SUPPORTED_PROMPT_VERSIONS == ("v2", "v3", "v4")


def test_get_prompt_builder_returns_callable():
    builder = get_prompt_builder("v2")
    assert callable(builder)
