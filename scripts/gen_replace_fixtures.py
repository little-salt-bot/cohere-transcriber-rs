"""Generate replacement fixtures from the Python engine.

The Python app is the reference implementation, so its output is the expected output.
Run this when the rules change; the Rust test reads the JSON it writes.

    python3 scripts/gen_replace_fixtures.py
"""

import json
import sys
from pathlib import Path

PY_SRC = Path(__file__).resolve().parents[2] / "cohere-transcriber" / "src"
sys.path.insert(0, str(PY_SRC))

from transcriber.config import ReplacementRule  # noqa: E402
from transcriber.replacements import TextReplacementEngine  # noqa: E402


def rule(source, replacement="", **kw):
    return ReplacementRule(source=source, replacement=replacement, **kw)


CASES = [
    {
        "name": "starter rules",
        "rules": [
            rule("new line", "\n"),
            rule("new paragraph", "\n\n"),
            rule("cohere transcribe", "Cohere Transcribe"),
        ],
        "input": "first line new line second line new paragraph cohere transcribe is here",
    },
    {
        "name": "longest phrase wins over its own prefix",
        "rules": [rule("cohere", "XX"), rule("cohere transcribe nano", "YY")],
        "input": "open cohere transcribe nano and cohere too",
    },
    {
        "name": "whole word off matches inside a word",
        "rules": [rule("conf", "config", whole_word=False)],
        "input": "conf and conference",
    },
    {
        "name": "whole word on leaves compounds alone",
        "rules": [rule("conf", "config")],
        "input": "conf and conference",
    },
    {
        "name": "case sensitive only fires on exact case",
        "rules": [rule("API", "interface", case_sensitive=True)],
        "input": "the API and the api",
    },
    {
        "name": "case insensitive default fires on both",
        "rules": [rule("API", "interface")],
        "input": "the API and the api",
    },
    {
        "name": "rules do not feed each other",
        "rules": [rule("alpha", "beta"), rule("beta", "gamma")],
        "input": "alpha beta",
    },
    {
        "name": "disabled rule is skipped",
        "rules": [rule("um", "", enabled=False), rule("uh", "")],
        "input": "so um and uh",
    },
    {
        "name": "regex drops filler",
        "rules": [rule(r"\b(um|uh)\b,?\s*", "", is_regex=True)],
        "input": "So um, I think uh we should ship",
    },
    {
        "name": "regex group reference",
        "rules": [rule(r"(\w+)@(\w+)", r"\2 at \1", is_regex=True)],
        "input": "mail chris@example please",
    },
    {
        "name": "invalid regex is skipped, text survives",
        "rules": [rule("([unclosed", "x", is_regex=True)],
        "input": "keep this text",
    },
    {
        "name": "spaces before a newline are collapsed",
        "rules": [rule("break", " \n")],
        "input": "end here break next",
    },
    {
        "name": "empty rule set is identity",
        "rules": [],
        "input": "nothing to do",
    },
    {
        "name": "overlapping matches pick the longest",
        "rules": [rule("a b", "X"), rule("b c", "Y")],
        "input": "a b c",
    },
]


def main() -> None:
    payload = []
    for case in CASES:
        engine = TextReplacementEngine(case["rules"])
        result = engine.apply(case["input"])
        payload.append(
            {
                "name": case["name"],
                "rules": [r.to_dict() for r in case["rules"]],
                "input": case["input"],
                "expected": result.text,
            }
        )

    out = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "replace_cases.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({len(payload)} cases)")


if __name__ == "__main__":
    main()
