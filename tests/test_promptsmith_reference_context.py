from __future__ import annotations

import os

import promptsmith


def test_build_reference_context_marks_missing_file(tmp_path):
    missing = tmp_path / "does_not_exist.txt"

    block, meta, entries = promptsmith.build_reference_context(
        [str(missing)], max_context_chars=10_000
    )

    assert entries[0]["mode"] == "missing"
    assert "does not exist" in entries[0].get("reason", "").lower()
    assert "REFERENCE CONTEXT" in block
    assert "REFERENCE CONTEXT METADATA" in meta


def test_build_reference_context_skips_directory(tmp_path):
    d = tmp_path / "adir"
    d.mkdir()

    _, _, entries = promptsmith.build_reference_context(
        [str(d)], max_context_chars=10_000
    )

    assert entries[0]["mode"] == "skipped"
    assert "directory" in entries[0].get("reason", "").lower()


def test_build_reference_context_full_for_small_text_file(tmp_path):
    p = tmp_path / "small.txt"
    p.write_text("hello\nworld\n", encoding="utf-8")

    block, _, entries = promptsmith.build_reference_context(
        [str(p)], max_context_chars=10_000
    )

    assert entries[0]["mode"] == "full"
    assert "content" in entries[0]
    assert "hello" in block


def test_build_reference_context_budget_exhaustion_sets_path_only(tmp_path):
    p1 = tmp_path / "a.txt"
    p2 = tmp_path / "b.txt"
    p1.write_text("a" * 2000, encoding="utf-8")
    p2.write_text("b" * 2000, encoding="utf-8")

    # Budget small enough that after first file, second cannot be embedded.
    _, _, entries = promptsmith.build_reference_context(
        [str(p1), str(p2)], max_context_chars=2100
    )

    assert entries[0]["mode"] in {"full", "summary", "excerpt"}
    assert entries[1]["mode"] in {"path-only", "summary"}
