# LLMOps Weekly — 2026-12-26

Window: December 20–26. Theme: agent skill supply-chain integrity and resumable execution.

- December 21: Vercel disclosed malicious third-party skills impersonating popular skills. https://vercel.com/kb/bulletin/security-bulletin-malicious-agent-skills-listed-on-skills-sh
- December 23: VentureBeat reported an audit-to-install version mismatch window. https://venturebeat.com/security/vercel-still-showed-three-passing-security-audits-for-an-ai-agent-skill-nearly-five-hours-after-malware-was-added
- December 21: Agents SDK 0.29.0 added optional A2A execution and cooperative cancellation. December 24: 0.30.0 added configurable initial guardrail input and fixed resumed handoff input handling. https://github.com/openai/openai-agents-python/releases

Recommendation: bind review to an immutable artifact digest, isolate execution, and independently authorize side effects after resumption. Use a trusted approval store and execute only the verified bytes. The example is not a signature verifier, malware scanner, or sandbox.

```python
"""Verify exact skill artifact bytes against a trusted approval record."""
import hashlib
import hmac
import unittest


def approved(artifact: bytes, digest: str, reviewed: bool) -> bool:
    """Fail closed unless review and artifact identity both match."""
    if reviewed is not True or not isinstance(digest, str):
        return False
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        return False
    return hmac.compare_digest(hashlib.sha256(artifact).hexdigest(), digest)


class ApprovalTests(unittest.TestCase):
    def test_exact(self):
        self.assertTrue(approved(b"skill", hashlib.sha256(b"skill").hexdigest(), True))

    def test_changed(self):
        self.assertFalse(approved(b"changed", hashlib.sha256(b"skill").hexdigest(), True))

    def test_unreviewed(self):
        self.assertFalse(approved(b"skill", hashlib.sha256(b"skill").hexdigest(), False))

    def test_invalid_digest(self):
        self.assertFalse(approved(b"skill", "invalid", True))


if __name__ == "__main__":
    unittest.main()

```

Four self-tests included; execution not verified in this run. No private company data is included.
