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
