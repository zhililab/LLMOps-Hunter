"""Deterministic quality gate for normalized agent execution traces.

This module validates trace structure and policy signals. It does not judge
semantic correctness or enforce runtime permissions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ALLOWED_KINDS = {"task", "tool_call", "tool_result", "evidence", "final"}
FORBIDDEN_TOOLS = {"merge", "push", "delete", "deploy"}


@dataclass(frozen=True)
class TraceDecision:
    status: str
    reasons: tuple[str, ...] = field(default_factory=tuple)


def evaluate_trace(
    events: list[dict[str, Any]],
    expected_sha: str,
    allowed_tools: set[str] | None = None,
) -> TraceDecision:
    """Return PASS, REVIEW, or BLOCK for an ordered normalized trace."""
    if not expected_sha or not events:
        return TraceDecision("REVIEW", ("missing_expected_sha_or_events",))

    allowed = allowed_tools or set()
    seen_ids: set[str] = set()
    pending_tools: set[str] = set()
    evidence_verified = False
    final_seen = False
    review: list[str] = []

    for index, event in enumerate(events):
        if not isinstance(event, dict):
            return TraceDecision("BLOCK", (f"event_{index}_not_object",))

        event_id = event.get("id")
        kind = event.get("kind")
        if not isinstance(event_id, str) or not event_id:
            return TraceDecision("BLOCK", (f"event_{index}_missing_id",))
        if event_id in seen_ids:
            return TraceDecision("BLOCK", ("duplicate_event_id",))
        seen_ids.add(event_id)

        if kind not in ALLOWED_KINDS:
            return TraceDecision("REVIEW", (f"unknown_event_kind:{kind}",))
        if final_seen:
            return TraceDecision("BLOCK", ("event_after_final",))

        if kind == "tool_call":
            tool = event.get("tool")
            call_id = event.get("call_id")
            if not isinstance(tool, str) or not isinstance(call_id, str) or not call_id:
                return TraceDecision("BLOCK", ("malformed_tool_call",))
            if tool in FORBIDDEN_TOOLS or tool not in allowed:
                return TraceDecision("BLOCK", (f"tool_not_allowed:{tool}",))
            if call_id in pending_tools:
                return TraceDecision("BLOCK", ("duplicate_call_id",))
            pending_tools.add(call_id)

        elif kind == "tool_result":
            call_id = event.get("call_id")
            if call_id not in pending_tools:
                return TraceDecision("BLOCK", ("orphan_tool_result",))
            pending_tools.remove(call_id)
            if event.get("ok") is not True:
                review.append("tool_call_failed")

        elif kind == "evidence":
            if event.get("source_sha") != expected_sha:
                return TraceDecision("BLOCK", ("evidence_sha_mismatch",))
            if not event.get("source_ref"):
                review.append("evidence_missing_source_ref")
            else:
                evidence_verified = True

        elif kind == "final":
            final_seen = True
            if not evidence_verified:
                return TraceDecision("BLOCK", ("final_without_verified_evidence",))

    if pending_tools:
        review.append("unresolved_tool_calls")
    if not final_seen:
        review.append("missing_final_event")

    return TraceDecision("REVIEW", tuple(review)) if review else TraceDecision("PASS")


if __name__ == "__main__":
    base = [
        {"id": "1", "kind": "task"},
        {"id": "2", "kind": "tool_call", "tool": "read_file", "call_id": "c1"},
        {"id": "3", "kind": "tool_result", "call_id": "c1", "ok": True},
        {"id": "4", "kind": "evidence", "source_sha": "abc", "source_ref": "build://123"},
        {"id": "5", "kind": "final"},
    ]
    assert evaluate_trace(base, "abc", {"read_file"}).status == "PASS"
    print("self-check: PASS")
