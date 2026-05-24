import promptsmith


def test_extract_inline_constraints_does_not_swallow_context_section():
    intent = (
        "Write a GitHub issue comment. "
        "Context: the script currently has a huge main() that does arg parsing. "
        "Ask for the specific file if needed. "
        "Constraints: keep the response under 12 bullets."
    )

    constraints = promptsmith.extract_inline_constraints(intent)

    assert "keep the response under 12 bullets." in constraints
    # Make sure we didn't accidentally capture the Context payload as a constraint
    assert not any("context:" in c.lower() for c in constraints)
    assert not any(
        "the script currently has a huge main" in c.lower() for c in constraints
    )


def test_extract_inline_constraints_supports_under_n_bullets_phrase():
    intent = "Constraints: under 9 bullets; be concise."
    constraints = promptsmith.extract_inline_constraints(intent)

    assert any("under 9 bullets" in c.lower() for c in constraints)
    assert any("be concise" in c.lower() for c in constraints)


def test_extract_inline_constraints_prefers_last_constraints_marker():
    intent = (
        "Context: foo. Constraints: under 3 bullets. "
        "More text. Constraints: do not invent details."
    )
    constraints = promptsmith.extract_inline_constraints(intent)

    # For one-liners containing multiple "Constraints:" markers, we intentionally
    # extract the payload after the *last* marker (most recent / most explicit).
    joined = "\n".join(constraints).lower()
    assert "do not invent details" in joined
    assert "under 3 bullets" not in joined
    assert "context:" not in joined
