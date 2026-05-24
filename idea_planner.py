#!/usr/bin/env python3
import argparse
import json
import sys
import time
from typing import Any

from llm_client import LLMClient, LLMClientConfig, LLMServiceError, LLMTimeoutError

DEFAULT_SYSTEM_PROMPT = """
You are a senior product and engineering planner.

You will receive:
- an idea dump
- optional additional context (current state, constraints, goals)

Your job:
Transform the idea dump into an incremental, implementation-ready execution plan.

Return STRICT JSON only with this exact schema:
{
  "epic": {
    "title": "string",
    "goal": "string",
    "priority": "high|medium|low"
  },
  "stories": [
    {
      "title": "string",
      "summary": "string",
      "priority": "high|medium|low",
      "steps": ["string", "string"],
      "dependencies": ["string"]
    }
  ],
  "recommended_next_story": "string"
}

Rules:
- Do NOT assume any specific existing codebase, UI, frameworks, or infrastructure unless provided in additional context.
- Avoid generic setup filler (repo setup, env setup, deployment) unless explicitly requested or truly required.
- Focus on incremental, implementation-ready stories.
- If the idea is too broad, narrow it into a realistic V1 epic.
- Return at most 5 stories.
- Each story may have at most 4 steps.
- Keep each summary under 20 words.
- Keep epic goal under 25 words.
- Keep steps concrete, short, and execution-oriented.
- Use realistic dependencies.
- If dependencies are unknown, return an empty array.
- recommended_next_story must be one of the story titles.
- Do not include markdown fences.
- Do not include any text outside the JSON object.
""".strip()


def load_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def resolve_system_prompt(*, context_file: str | None) -> str:
    if context_file:
        return load_text_file(context_file).strip()
    return DEFAULT_SYSTEM_PROMPT


def extract_json(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return raw

    fenced = raw
    if raw.startswith("```"):
        parts = raw.split("```")
        if len(parts) >= 2:
            fenced = parts[1]
            if fenced.lstrip().startswith("json"):
                fenced = fenced.lstrip()[4:]
        raw = fenced.strip()

    if raw.startswith("{") and raw.endswith("}"):
        return raw

    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        return raw[start : end + 1]

    return raw


def request_plan(
    client: LLMClient,
    *,
    model: str,
    idea: str,
    context: str,
    system_prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    return client.generate_text(
        model=model,
        system_prompt=system_prompt,
        user_prompt=build_user_prompt(idea, context),
        temperature=temperature,
        max_tokens=max_tokens,
    )


def validate_plan(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("Planner output must be a JSON object")

    epic = data.get("epic")
    stories = data.get("stories")
    recommended = data.get("recommended_next_story")

    if not isinstance(epic, dict):
        raise ValueError("Missing or invalid 'epic'")
    if not isinstance(stories, list):
        raise ValueError("Missing or invalid 'stories'")
    if not isinstance(recommended, str):
        raise ValueError("Missing or invalid 'recommended_next_story'")

    for key in ("title", "goal", "priority"):
        if not isinstance(epic.get(key), str) or not epic.get(key).strip():
            raise ValueError(f"Epic is missing required field: {key}")

    for idx, story in enumerate(stories):
        if not isinstance(story, dict):
            raise ValueError(f"Story at index {idx} is not an object")
        for key in ("title", "summary", "priority"):
            if not isinstance(story.get(key), str) or not story.get(key).strip():
                raise ValueError(f"Story {idx} is missing required field: {key}")
        if not isinstance(story.get("steps"), list) or not all(
            isinstance(x, str) for x in story["steps"]
        ):
            raise ValueError(f"Story {idx} has invalid 'steps'")
        if not isinstance(story.get("dependencies"), list) or not all(
            isinstance(x, str) for x in story["dependencies"]
        ):
            raise ValueError(f"Story {idx} has invalid 'dependencies'")

    return data


def repair_plan(
    client: LLMClient,
    *,
    model: str,
    broken_output: str,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    repair_system_prompt = """
    You fix malformed or truncated JSON.
    Return STRICT JSON only.
    Preserve the intended structure and content.
    Do not add markdown fences.
    """.strip()

    repair_user_prompt = json.dumps(
        {
            "task": "Repair this malformed planner JSON so it matches the required schema exactly.",
            "required_schema": {
                "epic": {
                    "title": "string",
                    "goal": "string",
                    "priority": "high|medium|low",
                },
                "stories": [
                    {
                        "title": "string",
                        "summary": "string",
                        "priority": "high|medium|low",
                        "steps": ["string", "string"],
                        "dependencies": ["string"],
                    }
                ],
                "recommended_next_story": "string",
            },
            "broken_output": broken_output,
        },
        indent=2,
    )

    repaired = client.generate_text(
        model=model,
        system_prompt=repair_system_prompt,
        user_prompt=repair_user_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    parsed = json.loads(extract_json(repaired))
    return validate_plan(parsed)


def build_user_prompt(idea: str, context: str | None) -> str:
    payload = {
        "idea_dump": idea.strip(),
        "additional_context": (context or "").strip(),
    }
    return json.dumps(payload, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Turn a messy idea dump into an epic and detailed stories"
    )
    parser.add_argument(
        "--idea",
        required=True,
        help="Raw idea dump to structure into an epic and stories",
    )
    parser.add_argument(
        "--context",
        default="",
        help="Optional extra context such as constraints, goals, or current state",
    )
    parser.add_argument(
        "--context-file",
        default="",
        help=(
            "Optional path to a text file whose contents become the system prompt. "
            "Use this to describe your existing codebase or project state."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwen-coder-14b",
        help="LiteLLM model identifier (default: qwen-coder-14b)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature (default: 0.2)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2200,
        help="Maximum output tokens for the planner response (default: 2200)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    idea = (args.idea or "").strip()
    if not idea:
        print("--idea is required", file=sys.stderr)
        sys.exit(1)

    client = LLMClient(LLMClientConfig())
    start = time.time()

    system_prompt = resolve_system_prompt(
        context_file=(args.context_file or "").strip() or None,
    )

    try:
        response = request_plan(
            client,
            model=args.model,
            idea=idea,
            context=args.context,
            system_prompt=system_prompt,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
    except LLMTimeoutError as exc:
        print(f"LLM timeout: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
    except LLMServiceError as exc:
        print(f"LLM service error: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)

    try:
        parsed = json.loads(extract_json(response))
        validated = validate_plan(parsed)
    except Exception as exc:
        print(
            f"Initial parse failed, attempting repair: {exc}",
            file=sys.stderr,
            flush=True,
        )
        try:
            validated = repair_plan(
                client,
                model=args.model,
                broken_output=response,
                temperature=0,
                max_tokens=args.max_tokens,
            )
        except Exception as repair_exc:
            print(
                f"Failed to parse planner output: {repair_exc}",
                file=sys.stderr,
                flush=True,
            )
            print("Raw model output:", file=sys.stderr, flush=True)
            print(response, file=sys.stderr, flush=True)
            sys.exit(1)

    print(json.dumps(validated, indent=2), flush=True)
    print(f"Time Taken: {time.time() - start}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
