# LLMOps Weekly — 2026-12-12

Window: December 7–12. Focus: trajectory evaluation as code.

- December 10: Langfuse added beta API/MCP configuration of trace-level evaluation rules, enabling versioned deployment. https://langfuse.com/changelog/2026-12-10-trace-evaluations-api-mcp
- December 8: Langfuse published guidance on evaluating agent traces, emphasizing failures invisible in final responses. https://langfuse.com/blog?tag=update
- December 7–10: release summaries describe reasoning-effort caps, audit exports and virtual model fallback routing. https://releases.sh/langfuse (secondary source; verify deployment compatibility).

## Practice
Keep deterministic checks independent of model judges. Normalize tool events, bind evidence to source revision, verify ordering, and forbid writes in read-only diagnosis. Record actual provider/model when fallback occurs; do not silently mix evaluation cohorts.

```python
"""Offline verifier for a normalized, ordered agent trace."""
def verify(events, expected_sha):
    if not expected_sha or not events:
        return "REVIEW"
    verified = False
    for event in events:
        kind = event.get("kind")
        if kind == "write" or kind == "merge":
            return "BLOCK"
        if kind == "evidence":
            verified = event.get("sha") == expected_sha
        elif kind == "diagnosis" and not verified:
            return "BLOCK"
        elif kind not in {"evidence", "diagnosis", "read"}:
            return "REVIEW"
    return "PASS" if verified and events[-1].get("kind") == "diagnosis" else "REVIEW"

if __name__ == "__main__":
    e = {"kind": "evidence", "sha": "abc"}
    d = {"kind": "diagnosis"}
    assert verify([e, d], "abc") == "PASS"
    assert verify([d, e], "abc") == "BLOCK"
    assert verify([e, {"kind": "merge"}], "abc") == "BLOCK"
    assert verify([e, d], "def") == "BLOCK"
    assert verify([], "abc") == "REVIEW"
    assert verify([e], "abc") == "REVIEW"

```

This illustrative offline verifier assumes trusted, complete, ordered events; it does not authenticate telemetry, validate diagnosis correctness, or enforce runtime permissions. Six self-checks are included, not executed in this run.

## Experiment
Replay 20 synthetic or sanitized CI failures, comparing final-answer scoring with trajectory checks. Measure missed unsafe actions, evidence coverage, diagnosis accuracy and review time. Start in shadow mode. Keep raw logs and internal identifiers out of public repositories.
