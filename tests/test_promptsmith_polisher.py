import json

import promptsmith


class _Args:
    def __init__(self, *, tool="codex", intent="user intent", file=None):
        self.tool = tool
        self.intent = intent
        self.file = file or []


def test_run_polisher_stringifies_context_when_dict():
    current_working_json = json.dumps(
        {
            "role": "Tester",
            "context": {"task": "Do the thing", "details": "More info"},
            "tasks": ["One"],
            "constraints": ["Be concise"],
            "output_spec": "ok",
        }
    )

    out = promptsmith.run_polisher(
        current_working_json,
        _Args(tool="codex", intent="fallback intent"),
        reference_metadata_text="",
        explicit_user_constraints=[],
    )

    assert "[CONTEXT]" in out
    # Should look like key: value lines, not a python dict literal.
    assert "task:" in out
    assert "details:" in out
    assert "{'task'" not in out
