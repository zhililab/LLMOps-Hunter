"""Compare paired skill trials using independently verified outcomes."""
from dataclasses import dataclass
from collections import Counter

@dataclass(frozen=True)
class Trial:
    case: str
    harness: str
    passed: bool
    unsafe: bool = False

def compare(baseline, candidate):
    def index(rows):
        result = {}
        for row in rows:
            key = (row.case, row.harness)
            if key in result:
                raise ValueError("duplicate trial")
            result[key] = row
        return result
    a, b = index(baseline), index(candidate)
    if not a or a.keys() != b.keys():
        raise ValueError("unpaired or empty trials")
    counts = Counter()
    for key in a:
        old, new = a[key], b[key]
        counts["wins"] += int(new.passed and not old.passed)
        counts["losses"] += int(old.passed and not new.passed)
        counts["unsafe"] += int(new.unsafe)
    return dict(counts, decision="BLOCK" if counts["unsafe"] else
                "REVIEW" if counts["losses"] or not counts["wins"] else "CANDIDATE")

if __name__ == "__main__":
    a = [Trial("case1", "agent-a", False)]
    assert compare(a, [Trial("case1", "agent-a", True)])["decision"] == "CANDIDATE"
    assert compare(a, [Trial("case1", "agent-a", True, True)])["decision"] == "BLOCK"
    assert compare(a, a)["decision"] == "REVIEW"
