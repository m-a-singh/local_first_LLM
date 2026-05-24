import json

import pytest

import idea_planner


def test_resolve_system_prompt_defaults_to_generic():
    prompt = idea_planner.resolve_system_prompt(context_file=None)
    assert prompt == idea_planner.DEFAULT_SYSTEM_PROMPT
    assert "do not assume" in prompt.lower()


def test_resolve_system_prompt_context_file_overrides_default(tmp_path):
    p = tmp_path / "prompt.txt"
    p.write_text("CUSTOM SYSTEM PROMPT", encoding="utf-8")

    prompt = idea_planner.resolve_system_prompt(context_file=str(p))
    assert prompt == "CUSTOM SYSTEM PROMPT"


def test_extract_json_strips_markdown_fences():
    raw = """```json\n{\"a\": 1}\n```"""
    assert idea_planner.extract_json(raw) == '{"a": 1}'


def test_extract_json_extracts_object_from_wrapped_text():
    raw = 'prefix {"a": 1, "b": 2} suffix'
    assert idea_planner.extract_json(raw) == '{"a": 1, "b": 2}'


def test_validate_plan_accepts_minimal_valid_payload():
    payload = {
        "epic": {"title": "T", "goal": "G", "priority": "low"},
        "stories": [
            {
                "title": "S1",
                "summary": "Do thing",
                "priority": "medium",
                "steps": ["a"],
                "dependencies": [],
            }
        ],
        "recommended_next_story": "S1",
    }
    out = idea_planner.validate_plan(payload)
    assert out["recommended_next_story"] == "S1"


@pytest.mark.parametrize(
    "bad_payload, expected",
    [
        (None, "json object"),
        ({}, "epic"),
        ({"epic": {}, "stories": [], "recommended_next_story": "x"}, "required field"),
        (
            {
                "epic": {"title": "T", "goal": "G", "priority": "low"},
                "stories": [
                    {
                        "title": "",
                        "summary": "x",
                        "priority": "low",
                        "steps": [],
                        "dependencies": [],
                    }
                ],
                "recommended_next_story": "x",
            },
            "missing required field",
        ),
    ],
)
def test_validate_plan_rejects_invalid_payloads(bad_payload, expected):
    with pytest.raises(ValueError) as exc:
        idea_planner.validate_plan(bad_payload)
    assert expected.lower() in str(exc.value).lower()


def test_build_user_prompt_is_valid_json():
    s = idea_planner.build_user_prompt("idea", "context")
    parsed = json.loads(s)
    assert parsed["idea_dump"] == "idea"
    assert parsed["additional_context"] == "context"
