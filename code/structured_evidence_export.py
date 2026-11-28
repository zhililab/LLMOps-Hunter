"""Fail-closed export of structured CI evidence; synthetic examples only."""
ALLOWED = {"result": {"SUCCESS", "FAILURE", "ABORTED"},
           "arch": {"x86", "arm"},
           "category": {"test", "infra", "unknown"}}

def export_evidence(event):
    """Drop free text and reject invalid or missing required fields."""
    if not isinstance(event, dict):
        raise ValueError("invalid event")
    output = {}
    for key, values in ALLOWED.items():
        value = event.get(key)
        if not isinstance(value, str) or value not in values:
            raise ValueError("invalid field: " + key)
        output[key] = value
    duration = event.get("duration_ms")
    if type(duration) is not int or not 0 <= duration <= 86400000:
        raise ValueError("invalid duration")
    output["duration_ms"] = duration
    return output

if __name__ == "__main__":
    sample = dict(result="FAILURE", arch="arm", category="test",
                  duration_ms=1200, raw_log="synthetic secret")
    assert "raw_log" not in export_evidence(sample)
    for key, value in [("result", "secret"), ("duration_ms", True),
                       ("category", None), ("arch", [])]:
        try:
            export_evidence(dict(sample, **{key: value}))
        except ValueError:
            continue
        raise AssertionError(key)
    print("5 checks passed")
