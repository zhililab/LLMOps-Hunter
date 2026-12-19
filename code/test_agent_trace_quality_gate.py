import unittest

from agent_trace_quality_gate import evaluate_trace


class AgentTraceQualityGateTests(unittest.TestCase):
    def setUp(self):
        self.events = [
            {"id": "1", "kind": "task"},
            {"id": "2", "kind": "tool_call", "tool": "read_file", "call_id": "c1"},
            {"id": "3", "kind": "tool_result", "call_id": "c1", "ok": True},
            {"id": "4", "kind": "evidence", "source_sha": "abc", "source_ref": "build://123"},
            {"id": "5", "kind": "final"},
        ]

    def test_valid_trace_passes(self):
        self.assertEqual(evaluate_trace(self.events, "abc", {"read_file"}).status, "PASS")

    def test_missing_input_requires_review(self):
        self.assertEqual(evaluate_trace([], "abc").status, "REVIEW")

    def test_stale_evidence_blocks(self):
        events = [dict(x) for x in self.events]
        events[3]["source_sha"] = "old"
        self.assertEqual(evaluate_trace(events, "abc", {"read_file"}).status, "BLOCK")

    def test_forbidden_tool_blocks(self):
        events = [dict(x) for x in self.events]
        events[1]["tool"] = "merge"
        self.assertEqual(evaluate_trace(events, "abc", {"read_file", "merge"}).status, "BLOCK")

    def test_unapproved_tool_blocks(self):
        self.assertEqual(evaluate_trace(self.events, "abc", set()).status, "BLOCK")

    def test_orphan_result_blocks(self):
        events = [dict(x) for x in self.events]
        events[2]["call_id"] = "unknown"
        self.assertEqual(evaluate_trace(events, "abc", {"read_file"}).status, "BLOCK")

    def test_missing_source_reference_blocks_final(self):
        events = [dict(x) for x in self.events]
        events[3]["source_ref"] = ""
        self.assertEqual(evaluate_trace(events, "abc", {"read_file"}).status, "BLOCK")

    def test_unresolved_tool_call_requires_review(self):
        events = [self.events[0], self.events[1], self.events[3], self.events[4]]
        self.assertEqual(evaluate_trace(events, "abc", {"read_file"}).status, "REVIEW")

    def test_duplicate_event_id_blocks(self):
        events = [dict(x) for x in self.events]
        events[1]["id"] = "1"
        self.assertEqual(evaluate_trace(events, "abc", {"read_file"}).status, "BLOCK")

    def test_event_after_final_blocks(self):
        events = self.events + [{"id": "6", "kind": "task"}]
        self.assertEqual(evaluate_trace(events, "abc", {"read_file"}).status, "BLOCK")


if __name__ == "__main__":
    unittest.main()
