import argparse
import json
import os
import re
import sys
import time

from llm_client import LLMClient, LLMClientConfig


def is_binary_or_non_text(path: str):
    try:
        with open(path, "rb") as f:
            raw = f.read()
        if b"\x00" in raw:
            return True, None
        decoded = raw.decode("utf-8")
        return False, decoded
    except UnicodeDecodeError:
        return True, None
    except Exception:
        return True, None


def build_deterministic_summary(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    line_count = len(text.splitlines())
    non_empty = len(lines)
    hints = []
    for line in lines:
        if line.startswith(("#", "##", "###")) or line.startswith(
            (
                "import ",
                "from ",
                "def ",
                "class ",
                "function ",
                "const ",
                "let ",
                "var ",
            )
        ):
            hints.append(line[:140])
        if len(hints) >= 5:
            break
    if not hints:
        hints = [line[:140] for line in lines[:3]]
    hints_text = " | ".join(hints) if hints else "no obvious structural markers"
    return (
        f"Deterministic summary: {line_count} total lines, {non_empty} non-empty lines. "
        f"Key markers: {hints_text}."
    )


def build_reference_context(file_paths, max_context_chars):
    allowed_modes = {"full", "excerpt", "summary", "path-only", "missing", "skipped"}
    entries = []
    used_chars = 0

    for original_path in file_paths:
        path = os.path.abspath(original_path)
        entry = {"path": path, "size": "unknown", "mode": "path-only"}

        if not os.path.exists(path):
            entry["mode"] = "missing"
            entry["reason"] = "path does not exist"
            entries.append(entry)
            continue

        if os.path.isdir(path):
            entry["mode"] = "skipped"
            entry["reason"] = "is a directory"
            entries.append(entry)
            continue

        is_binary, text = is_binary_or_non_text(path)
        if is_binary or text is None:
            entry["mode"] = "skipped"
            entry["reason"] = "binary/non-text or unreadable"
            entries.append(entry)
            continue

        size = len(text)
        entry["size"] = size
        remaining = max(0, max_context_chars - used_chars)

        if remaining <= 0:
            entry["mode"] = "path-only"
            entry["reason"] = "context budget reached"
            entries.append(entry)
            continue

        if size <= 12000:
            if size <= remaining:
                entry["mode"] = "full"
                entry["content"] = text
                used_chars += len(text)
            else:
                summary = build_deterministic_summary(text)
                if len(summary) <= remaining:
                    entry["mode"] = "summary"
                    entry["summary"] = summary
                    entry["reason"] = "full content exceeds remaining budget"
                    used_chars += len(summary)
                else:
                    entry["mode"] = "path-only"
                    entry["reason"] = "insufficient remaining budget"
            entries.append(entry)
            continue

        if size <= 80000:
            summary = build_deterministic_summary(text)
            first = text[:3000]
            last = text[-3000:] if len(text) > 3000 else ""
            excerpt_body = (
                f"--- BEGIN EXCERPT (FIRST) ---\n{first}\n--- END EXCERPT (FIRST) ---"
            )
            if last:
                excerpt_body += f"\n--- BEGIN EXCERPT (LAST) ---\n{last}\n--- END EXCERPT (LAST) ---"
            needed = len(summary) + len(excerpt_body)

            if needed <= remaining:
                entry["mode"] = "excerpt"
                entry["summary"] = summary
                entry["excerpt"] = excerpt_body
                used_chars += needed
            elif len(summary) <= remaining:
                entry["mode"] = "summary"
                entry["summary"] = summary
                entry["reason"] = "excerpt exceeds remaining budget"
                used_chars += len(summary)
            else:
                entry["mode"] = "path-only"
                entry["reason"] = "insufficient remaining budget"
            entries.append(entry)
            continue

        entry["mode"] = "path-only"
        entry["reason"] = "file too large for embedding (>80000 chars)"
        entries.append(entry)

    for item in entries:
        if item.get("mode") not in allowed_modes:
            item["mode"] = "path-only"
            item["reason"] = "invalid mode normalized"

    if not entries:
        return "", "", entries

    block_lines = ["REFERENCE CONTEXT:"]
    metadata_lines = ["REFERENCE CONTEXT METADATA:"]
    for idx, item in enumerate(entries, start=1):
        block_lines.append(f"[{idx}] path: {item['path']}")
        block_lines.append(f"size: {item.get('size', 'unknown')}")
        block_lines.append(f"mode: {item['mode']}")
        if "reason" in item:
            block_lines.append(f"reason: {item['reason']}")
        if "summary" in item:
            block_lines.append(f"summary:\n{item['summary']}")
        if "excerpt" in item:
            block_lines.append(f"excerpt:\n{item['excerpt']}")
        if "content" in item:
            block_lines.append(f"content:\n{item['content']}")
        block_lines.append("")

        metadata = f"[{idx}] path={item['path']} | size={item.get('size', 'unknown')} | mode={item['mode']}"
        if item.get("reason"):
            metadata += f" | reason={item['reason']}"
        metadata_lines.append(metadata)

    return "\n".join(block_lines).strip(), "\n".join(metadata_lines).strip(), entries


def normalize_for_dedupe(text: str) -> str:
    """Normalize text enough to dedupe semantically identical short constraints."""
    normalized = str(text).strip().lower()
    normalized = normalized.replace("atleast", "at least")
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def extract_user_constraint_lines(intent_text: str):
    """Extract explicit user constraint lines from raw intent for preservation."""
    constraints = []
    in_constraint_block = False
    for raw_line in intent_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower_line = line.lower()
        if lower_line.startswith(("constraint:", "constraints:")):
            in_constraint_block = True
            remainder = line.split(":", 1)[1].strip()
            if remainder:
                constraints.append(remainder.lstrip("- ").strip())
            continue
        if in_constraint_block:
            if line.startswith("-"):
                constraints.append(line.lstrip("- ").strip())
                continue
            if re.match(r"^[A-Z][A-Za-z ]+:", line):
                in_constraint_block = False
                continue
            constraints.append(line.lstrip("- ").strip())
    return [constraint for constraint in constraints if constraint]


def extract_inline_constraints(intent_text: str):
    """Extract lightweight inline constraints from messy/non-structured prompts.

    This is intentionally generic: it tries to capture common constraint phrasings
    without requiring a strict "Constraints:" block.

    Behavior:
    - If a line contains an explicit "Constraints:" prefix, we extract only the
      payload after the colon (instead of storing the entire line).
    - Otherwise, we keep the whole line when it matches known constraint patterns.
    """

    # NOTE: These are regex fragments matched against the lowercased line.
    constraint_patterns = [
        # Safety / scope / change-control
        r"don't modify",
        r"do not modify",
        r"don't touch",
        r"do not touch",
        r"don't change",
        r"do not change",
        r"don't refactor",
        r"do not refactor",
        r"don't assume",
        r"do not assume",
        r"don't invent",
        r"do not invent",
        r"avoid assumptions",
        # Clarification / missing info
        r"ask (questions )?if unclear",
        r"ask for (the )?file",
        r"ask for (the )?specific file",
        r"ask for (more )?context",
        r"ask for (additional )?details",
        r"ask for (additional )?files",
        # Verbosity / formatting constraints
        r"keep (the )?response under",
        r"keep it under",
        r"under \d+ (bullets|bullet points|points|lines|sentences|words)",
        r"no more than \d+ (bullets|bullet points|points|lines|sentences|words)",
        r"limit (the )?(response|output) to",
        r"be (concise|brief|succinct)",
        r"recruiter[- ]friendly",
        # Confidence thresholds
        r"only suggest fixes if .* confident",
        r"only provide fixes if .* confident",
    ]

    discovered = []
    for raw_line in intent_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        lower_line = line.lower()

        # If the user embeds constraints inline ("Constraints: ..."), capture only
        # the payload to avoid swallowing the whole prompt.
        # If the user embeds constraints inline ("Constraints: ..."), capture only
        # the payload *after that marker* (not after the first colon in the line),
        # so mixed-section one-liners like "Context: ... Constraints: ..." work.
        constraints_marker_idx = lower_line.rfind("constraints:")
        singular_marker_idx = lower_line.rfind("constraint:")
        marker_idx = max(constraints_marker_idx, singular_marker_idx)
        if marker_idx != -1:
            marker = (
                "constraints:"
                if constraints_marker_idx >= singular_marker_idx
                else "constraint:"
            )
            payload = line[marker_idx + len(marker) :].strip()
            if payload:
                # Split common multi-constraint separators, but keep it simple.
                parts = [p.strip() for p in re.split(r"[;\n]", payload) if p.strip()]
                discovered.extend(parts)
            continue

        for pattern in constraint_patterns:
            if re.search(pattern, lower_line):
                discovered.append(line)
                break

    return discovered


def stringify_output_spec(output_spec) -> str:
    """Render output_spec consistently even when the LLM returns a dict/list."""
    if isinstance(output_spec, str):
        return output_spec
    if isinstance(output_spec, dict):
        parts = []
        for key, value in output_spec.items():
            if isinstance(value, (dict, list)):
                rendered_value = json.dumps(value, ensure_ascii=False)
            else:
                rendered_value = str(value)
            parts.append(f"{key}: {rendered_value}")
        return "\n".join(parts)
    if isinstance(output_spec, list):
        return "\n".join(f"- {item}" for item in output_spec)
    return str(output_spec)


def intent_has_any(intent_text: str, phrases) -> bool:
    lowered = intent_text.lower()
    return any(phrase.lower() in lowered for phrase in phrases)


def is_observational_or_constrained(intent_text: str, constraints) -> bool:
    lowered = intent_text.lower()
    combined_constraints = "\n".join(constraints).lower()
    return any(
        token in lowered
        for token in [
            "why",
            "figure out",
            "determine",
            "review",
            "summary",
            "explain",
            "analyze",
        ]
    ) or any(
        token in combined_constraints
        for token in [
            "do not modify",
            "don't modify",
            "dont modify",
            "do not touch",
            "don't touch",
            "dont touch",
        ]
    )


def sanitize_task(task, intent_text: str, constraints):
    cleaned = str(task).strip()
    lowered = cleaned.lower()
    observational = is_observational_or_constrained(intent_text, constraints)

    if (
        observational
        and "deploy" in lowered
        and not intent_has_any(intent_text, ["deploy", "deployment"])
    ):
        return "Ask for deployment or runtime context if it is relevant before making deployment-related recommendations."

    if observational and any(
        token in lowered
        for token in ["test in staging", "staging", "production deployment"]
    ):
        if not intent_has_any(intent_text, ["staging", "production deployment"]):
            return None

    if "create a new component" in lowered and not intent_has_any(
        intent_text, ["new component", "create component"]
    ):
        cleaned = re.sub(
            r"create a new component",
            "Add or reuse the existing component pattern",
            cleaned,
            flags=re.IGNORECASE,
        )

    unsupported_config_tokens = [
        "enable.auto.commit",
        "auto.offset.reset",
        "max.poll.records",
        "group.id",
        "consumer group id",
    ]
    if any(
        token in lowered for token in unsupported_config_tokens
    ) and not intent_has_any(intent_text, unsupported_config_tokens):
        cleaned = re.sub(
            r"\b(enable\.auto\.commit|auto\.offset\.reset|max\.poll\.records|group\.id|consumer group id)\b",
            "relevant configuration",
            cleaned,
            flags=re.IGNORECASE,
        )

    return cleaned


def sanitize_tasks(tasks, intent_text: str, constraints):
    sanitized = []
    for task in tasks:
        cleaned = sanitize_task(task, intent_text, constraints)
        if cleaned:
            sanitized.append(cleaned)
    return sanitized or tasks


def run_architect(
    client: LLMClient, args, reference_block_text: str, explicit_user_constraints
):
    architect_sys = (
        "You are a Senior Prompt Engineer and Intent Preservation Specialist. "
        "Your goal is to transform raw user intent into a higher quality, tool-optimized engineering prompt while preserving the user's exact scope, uncertainty, constraints, and requested output size. "
        "Do not just rephrase. Improve structure, clarity, operational sequencing, validation logic, and implementation precision. "
        "Add only technical depth directly implied by the user's intent. "
        "Never invent frameworks, files, architectures, parsers, hooks, deployment flows, APIs, implementation details, testing plans, infrastructure assumptions, or root causes unless explicitly mentioned or strongly implied. "
        "Preserve ambiguity when uncertainty exists. "
        "If the user requested a concise/small summary, preserve concise output expectations. "
        "If the user prohibits modification, do not suggest patches, edits, or implementation changes unless framed explicitly as a possible direction. "
        "You MUST output ONLY valid JSON."
        "For vague debugging or analysis requests, prefer investigation and evidence-gathering steps over testing, deployment, or implementation steps. "
        "Treat reference files as supporting context only; use them only when directly relevant. "
        "Do not invent relationships not present in the user intent or reference files. "
        "If file context is summarized or path-only, instruct the target tool to inspect the file path before making code-level claims. "
    )

    reference_context_section = (
        f"\n\n{reference_block_text}\n" if reference_block_text else ""
    )
    architect_user = f"""
    USER INTENT:
    {args.intent}
    {reference_context_section}

    EXPLICIT USER CONSTRAINTS TO PRESERVE:
    {json.dumps(explicit_user_constraints, indent=2)}

    Transform the user intent above into a professional prompt specification.

    Rules:
    - Preserve the user's original task scope.
    - Preserve requested output size/style (concise vs detailed).
    - Preserve uncertainty.
    - Do not invent implementation details.
    - Do not assert causes or solutions as facts unless explicitly provided.
    - Convert vague requests into operationally clear instructions.
    - Add structure and sequencing appropriate for the selected tool.
    - Preserve every explicit user constraint. Do not drop clarification, confidence, file-request, or no-modification constraints.
    - If the user asks for clarification/questions when blocked, preserve that behavior.

    Generate a JSON object with these keys:

    \"role\":
    - Specific expert persona optimized for the task.

    \"context\":
    - Concise technical framing.
    - Only include facts or strongly implied context from the user.
    - Preserve uncertainty when appropriate.

    \"tasks\":
    - 3-6 operational sub-tasks.
    - Ordered logically.
    - Concrete and implementation-focused.
    - Do not invent nonexistent systems.
    - If the user includes a confidence threshold before proposing fixes/solutions, reflect that condition directly in the generated task wording.
    - If the task is vague or observational, do not add testing, staging, deployment, or new-component creation steps unless the user explicitly requested them.

    \"constraints\":
    - Include every item from EXPLICIT USER CONSTRAINTS TO PRESERVE unless it is empty.
    - Preserve all other user constraints that appear outside the explicit constraint block.
    - Add only broad safety/faithfulness constraints when useful.

    \"output_spec\":
    - Preserve requested output style and verbosity.
    - Define expected response structure clearly.

    Return ONLY valid JSON.
    """

    print("*" * 100)
    print("Stage 1: Architecting & Enhancing Logic...", file=sys.stderr)

    return client.generate_text(
        model="qwen2.5-coder-14b",
        system_prompt=architect_sys,
        user_prompt=architect_user,
        temperature=0.0,
    )


def run_judge(
    client: LLMClient,
    args,
    reference_metadata_text: str,
    architect_sys: str,
    current_working_json: str,
):
    judge_sys = (
        "You are a strict prompt faithfulness and utility critic. "
        "Approve ONLY if the generated prompt preserves the user's original scope, ambiguity, constraints, requested output size, and intent. "
        "Reject if it invents unsupported implementation details, frameworks, root causes, files, architectures, APIs, workflows, or technical assumptions. "
        "Reject if it expands a concise request into a large analysis. "
        "Reject if it weakens user constraints. "
        "Reject if it drops explicit clarification, confidence-threshold, file-request, or no-modification constraints. "
        "Reject if it changes observational/debugging tasks into implementation/refactor/deployment/testing tasks. "
        "Prefer faithful operational clarity over unnecessary sophistication. "
        "Reject specific claims not supported by original user intent or included reference context. "
        "Prefer prompts that reference paths and ask the target tool to inspect large/path-only files directly before code-level claims. "
        "Start with APPROVED only when the prompt is both faithful and genuinely more useful than the original input."
        "Reject if it turns a generic UI addition into mandatory new-component creation when reuse would be possible. "
    )

    attempts = 0
    max_attempts = 2
    is_satisfied = False

    while not is_satisfied and attempts < max_attempts:
        attempts += 1
        print(f"Stage 2: Judging Quality (Attempt {attempts})...", file=sys.stderr)

        judge_feedback = client.generate_text(
            model="llama3-8b",
            system_prompt=judge_sys,
            user_prompt=(
                "Evaluate whether this generated JSON faithfully preserves and improves the original user intent. "
                "Check for hallucinated implementation details, invented root causes, verbosity inflation, weakened constraints, or scope expansion. "
                f"\n\nORIGINAL USER INTENT:\n{args.intent}"
                f"\n\n{reference_metadata_text if reference_metadata_text else 'REFERENCE CONTEXT METADATA: none provided.'}"
                f"\n\nGENERATED JSON:\n{current_working_json}"
            ),
            temperature=0.0,
        )

        if "APPROVED" in judge_feedback.upper():
            is_satisfied = True
            print("Judge approved the enhancement.", file=sys.stderr)
        else:
            print("Judge requested more depth. Re-drafting...", file=sys.stderr)
            current_working_json = client.generate_text(
                model="qwen2.5-coder:7b",
                system_prompt=architect_sys,
                user_prompt=(
                    "Rewrite the JSON to improve faithfulness and utility based on the judge feedback below. "
                    "Do not add unsupported technical assumptions or expand the scope beyond the user's request. "
                    f"\n\nJUDGE FEEDBACK:\n{judge_feedback}\n\nORIGINAL USER INTENT:\n{args.intent}"
                    f"\n\n{reference_metadata_text if reference_metadata_text else 'REFERENCE CONTEXT METADATA: none provided.'}"
                    f"\n\nCURRENT JSON:\n{current_working_json}"
                ),
                temperature=0.7,
            )

    return current_working_json


def run_polisher(
    current_working_json: str,
    args,
    reference_metadata_text: str,
    explicit_user_constraints,
):
    print("Stage 3: Polishing for tool format...", file=sys.stderr)

    try:
        match = re.search(r"\{.*\}", current_working_json, re.DOTALL)
        if not match:
            raise ValueError("No JSON found in response")
        data = json.loads(match.group())

        def extract_list(data_dict, key):
            items = data_dict.get(key, [])
            if not isinstance(items, list):
                return [str(items)]
            clean_items = []
            for item in items:
                if isinstance(item, dict) and item:
                    clean_items.append(list(item.values())[0])
                else:
                    clean_items.append(str(item))
            return clean_items

        role = data.get("role", "Senior React & Smithy Engineer")
        # The architect may return context as a string OR a structured object.
        # Normalize it to a readable string for downstream formatting.
        context = stringify_output_spec(data.get("context", args.intent))
        tasks_list = extract_list(data, "tasks")

        has_confidence_constraint = any(
            "80%" in constraint or "confidence" in constraint.lower()
            for constraint in explicit_user_constraints
        )

        if has_confidence_constraint:
            rewritten_tasks = []
            for task in tasks_list:
                lowered = task.lower()
                if (
                    "propose a potential fix" in lowered
                    or "suggest a fix" in lowered
                    or "provide a fix" in lowered
                    or "potential fix" in lowered
                ) and "80%" not in task:
                    task = (
                        f"{task.rstrip('.')} only if confidence is at least 80%; "
                        f"otherwise ask for clarification or additional files."
                    )
                rewritten_tasks.append(task)
            tasks_list = rewritten_tasks

        tasks_list = sanitize_tasks(tasks_list, args.intent, explicit_user_constraints)
        constraints_list = extract_list(data, "constraints")

        existing_constraints_lower = {
            normalize_for_dedupe(constraint) for constraint in constraints_list
        }
        for user_constraint in explicit_user_constraints:
            normalized_constraint = user_constraint.strip()
            dedupe_key = normalize_for_dedupe(normalized_constraint)
            if normalized_constraint and dedupe_key not in existing_constraints_lower:
                constraints_list.append(normalized_constraint)
                existing_constraints_lower.add(dedupe_key)

        tasks = "\n- ".join(tasks_list)
        constraints = "\n- ".join(constraints_list)
        output_spec = stringify_output_spec(
            data.get("output_spec", "Structured response")
        )

        reference_files_section = ""
        if args.file and reference_metadata_text:
            reference_files_section = (
                "\n\n[REFERENCE FILES]\n"
                f"{reference_metadata_text}\n"
                "Inspect referenced files directly before making code-level claims when content is summarized, excerpted, or path-only."
            )

        fmts = {
            "gemini": f"### Role\n{role}\n\n### Context\n{context}\n\n### Task\n- {tasks}\n\n### Constraints\n- {constraints}\n\n### Output\n{output_spec}{reference_files_section}",
            "codex": (
                f"[ROLE]\n{role}\n\n"
                f"[CONTEXT]\n{context}\n\n"
                f"[INSTRUCTIONS]\n- {tasks}\n\n"
                f"[CONSTRAINTS]\n- {constraints}\n\n"
                f"[OUTPUT]\n{output_spec}\n\n"
                f"[IMPORTANT]\n"
                f"- Preserve the original task scope and user constraints.\n"
                f"- Do not assume missing implementation details.\n"
                f"- Ask for clarification or files if blocked.\n"
                f"- Distinguish confirmed findings from hypotheses when uncertainty exists."
                f"{reference_files_section}"
            ),
            "claude": (
                f"Review and respond using the following context and constraints.\n\n"
                f"# Role\n{role}\n\n"
                f"# Context\n{context}\n\n"
                f"# Tasks\n- {tasks}\n\n"
                f"# Constraints\n- {constraints}\n\n"
                f"# Expected Output\n{output_spec}\n\n"
                f"Important:\n"
                f"- Preserve user constraints.\n"
                f"- Distinguish confirmed findings from hypotheses when uncertainty exists.\n"
                f"- Ask for clarification or additional files if blocked."
                f"{reference_files_section}"
            ),
            "chatgpt": (
                f"<Role>: {role}\n<Context>: {context}\n<Task>:\n- {tasks}\n<Constraints>:\n- {constraints}\n<Output>: {output_spec}{reference_files_section}"
            ),
        }

        final_prompt = fmts.get(
            args.tool,
            f"## Role\n{role}\n\n{context}\n\n## Tasks\n- {tasks}{reference_files_section}",
        )
        return final_prompt

    except Exception as e:
        print(f"Fallback: Formatting failed ({e})", file=sys.stderr)
        return current_working_json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Ultimate Agentic Prompt Engineer")
    parser.add_argument("--intent", type=str, required=True)
    parser.add_argument("--tool", type=str, default="gemini")
    parser.add_argument("--file", action="append", default=[])
    parser.add_argument("--max-context-chars", type=int, default=30000)
    return parser.parse_args(argv)


def main(argv=None):
    start = time.time()
    args = parse_args(argv)

    reference_block_text = ""
    reference_metadata_text = ""
    if args.file:
        reference_block_text, reference_metadata_text, _ = build_reference_context(
            args.file, args.max_context_chars
        )

    explicit_user_constraints = extract_user_constraint_lines(args.intent)
    inline_constraints = extract_inline_constraints(args.intent)

    merged_constraints = []
    seen_constraint_keys = set()

    for constraint in explicit_user_constraints + inline_constraints:
        dedupe_key = normalize_for_dedupe(constraint)
        if dedupe_key not in seen_constraint_keys:
            merged_constraints.append(constraint)
            seen_constraint_keys.add(dedupe_key)

    explicit_user_constraints = merged_constraints

    try:
        client = LLMClient(LLMClientConfig(ollama_base_url="http://localhost:4000/v1"))
    except Exception as e:
        print(f"Error: Could not initialize LiteLLM: {e}")
        sys.exit(1)

    current_working_json = run_architect(
        client,
        args,
        reference_block_text=reference_block_text,
        explicit_user_constraints=explicit_user_constraints,
    )

    # NOTE: run_judge currently needs the same architect_sys used by run_architect.
    # To avoid duplicating that long string, we just reconstruct it identically here.
    architect_sys = (
        "You are a Senior Prompt Engineer and Intent Preservation Specialist. "
        "Your goal is to transform raw user intent into a higher quality, tool-optimized engineering prompt while preserving the user's exact scope, uncertainty, constraints, and requested output size. "
        "Do not just rephrase. Improve structure, clarity, operational sequencing, validation logic, and implementation precision. "
        "Add only technical depth directly implied by the user's intent. "
        "Never invent frameworks, files, architectures, parsers, hooks, deployment flows, APIs, implementation details, testing plans, infrastructure assumptions, or root causes unless explicitly mentioned or strongly implied. "
        "Preserve ambiguity when uncertainty exists. "
        "If the user requested a concise/small summary, preserve concise output expectations. "
        "If the user prohibits modification, do not suggest patches, edits, or implementation changes unless framed explicitly as a possible direction. "
        "You MUST output ONLY valid JSON."
        "For vague debugging or analysis requests, prefer investigation and evidence-gathering steps over testing, deployment, or implementation steps. "
        "Treat reference files as supporting context only; use them only when directly relevant. "
        "Do not invent relationships not present in the user intent or reference files. "
        "If file context is summarized or path-only, instruct the target tool to inspect the file path before making code-level claims. "
    )

    current_working_json = run_judge(
        client,
        args,
        reference_metadata_text=reference_metadata_text,
        architect_sys=architect_sys,
        current_working_json=current_working_json,
    )

    final_prompt = run_polisher(
        current_working_json,
        args,
        reference_metadata_text=reference_metadata_text,
        explicit_user_constraints=explicit_user_constraints,
    )

    print("\n--- FINAL ENHANCED PROMPT ---")
    print(final_prompt)
    print("*" * 100)
    print(f"\n[Total Time: {time.time() - start:.2f}s]", file=sys.stderr)


if __name__ == "__main__":
    main()


# Backwards-compatible re-exports for recruiter readability/tests
# (These names were explicitly requested in the review.)
__all__ = [
    "build_reference_context",
    "run_architect",
    "run_judge",
    "run_polisher",
    "main",
]
