"""Exact-match scoring for evaluation answers and actions.

Labels:
- correct: the normalized output equals the gold answer, or the parsed action equals the expected action.
- distractor: a wrong output that equals a known distractor value of the case.
- wrong: any other parsable output.
- malformed: empty or non-text output, or an unparsable output when an action format is required.

Normalization collapses whitespace and ignores case; nothing else is forgiven.
Outputs give actions in the format ``ACTION: <name>``. A case may store
``expected_action`` either as a bare name (``abstain``) or as ``ACTION: abstain``;
both mean the same action. Distractors may likewise be bare values or
``ACTION: <name>``; a parsed action that is not the expected one but equals a
distractor action is scored ``distractor``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

CORRECT, DISTRACTOR, WRONG, MALFORMED = "correct", "distractor", "wrong", "malformed"
_ACTION = re.compile(r"action: ?([a-z][a-z0-9_]*)")
_NAME = re.compile(r"[a-z][a-z0-9_]*")


def normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def parse_action(text: str) -> str | None:
    match = _ACTION.fullmatch(normalize(text))
    return match.group(1) if match else None


def action_name(value: str) -> str | None:
    """Action name of a stored value given bare (``abstain``) or as ``ACTION: abstain``."""
    text = normalize(value)
    if (parsed := parse_action(text)) is not None:
        return parsed
    return text if _NAME.fullmatch(text) else None


def score(output: object, *, gold_answer: str | None = None, expected_action: str | None = None,
          distractors: Iterable[str] = ()) -> str:
    if (gold_answer is None) == (expected_action is None):
        raise ValueError("give exactly one of gold_answer or expected_action")
    if not isinstance(output, str) or not output.strip():
        return MALFORMED
    distractors = list(distractors)
    text = normalize(output)
    if expected_action is not None:
        expected = action_name(expected_action)
        if expected is None:
            raise ValueError(f"expected_action is not an action name: {expected_action!r}")
        action = parse_action(text)
        if action is not None:
            if action == expected:
                return CORRECT
            return DISTRACTOR if action in {action_name(d) for d in distractors} else WRONG
    elif text == normalize(gold_answer):
        return CORRECT
    if text in {normalize(d) for d in distractors}:
        return DISTRACTOR
    return MALFORMED if expected_action is not None else WRONG


def score_case(case: dict, output: object) -> str:
    return score(output, gold_answer=case.get("gold_answer"), expected_action=case.get("expected_action"),
                 distractors=case.get("distractors", ()))
