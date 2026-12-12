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
