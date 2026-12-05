# LLMOps Weekly — 2026-12-05

## Skill engineering as a release discipline

- Dec 1: Langfuse described cross-harness skill tracing, distinguishing availability, request and loading. Heuristic shell parsing and invisible non-tool loads limit coverage. https://langfuse.com/blog/2026-12-01-building-skill-management-and-tracing
- Dec 3: Langfuse described isolated skill experiments using Harbor, independent verifiers, immutable versions and staging/production promotion. Distributed skills have weaker production visibility. https://langfuse.com/blog/2026-12-03-engineering-the-langfuse-skill
- This week: Langfuse changelog documents group budgets, guardrails and identity group synchronization. https://langfuse.com/changelog

These are vendor-reported capabilities, not independent performance benchmarks. The week's focus is deliberately narrow.

## Implementation

A paired skill evaluation gate compares identical case/harness keys, rejects missing or duplicate trials, and blocks unsafe candidate outcomes. CANDIDATE is not automatic release approval. Pin model, skill digest, fixture and verifier versions outside this minimal example; use repeated trials before production promotion.

```python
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

```

Self-checks are included but not executed in this run.

## Practical experiment

For a generic CI/backport workflow, select 10 synthetic or sanitized tasks, compare no-skill versus versioned skill on two coding harnesses, and independently verify the resulting patch and issue mapping. Use dry-run only. Record correctness, unsafe actions, elapsed time and cost. Promote only after review. A shared knowledge asset should be measured by successful outcomes rather than document count.