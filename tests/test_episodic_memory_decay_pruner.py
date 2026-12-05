import contextlib
import io
import json
import os
import tempfile
import unittest
from episodic_memory_decay_pruner import (
    EpisodicMemory,
    MemoryPruner,
    jaccard_similarity,
    tokenize_text,
)
from episodic_memory_decay_pruner.cli import main


class TestEpisodicMemoryDecayPruner(unittest.TestCase):
    def test_ebbinghaus_decay_and_recall_reinforcement(self):
        pruner = MemoryPruner(base_stability=10.0, reinforcement_gain=2.0)
        base = EpisodicMemory("m1", "Deploy checklist", created_at=0.0, importance=0.5)
        recalled = pruner.reinforce(base, now=0.0)
        s_base = pruner.score(base, now=20.0)
        s_rec = pruner.score(recalled, now=20.0)
        self.assertGreater(s_rec.retention, s_base.retention)
        self.assertEqual(recalled.recall_count, 1)

    def test_jaccard_deduplication_merges_recalls(self):
        pruner = MemoryPruner(min_retention=0.05, jaccard_threshold=0.7)
        m1 = EpisodicMemory("m1", "User uses dark mode in editor", created_at=10.0, recall_count=2, importance=0.8)
        m2 = EpisodicMemory("m2", "User uses dark mode inside editor", created_at=11.0, recall_count=1, importance=0.4)
        report = pruner.prune([m1, m2], now=12.0)
        self.assertEqual(len(report.kept), 1)
        self.assertEqual(report.deduped_ids, ["m2"])
        self.assertEqual(report.kept[0].memory.recall_count, 3)

    def test_pinned_memories_survive_decay_and_capacity(self):
        pruner = MemoryPruner(base_stability=5.0, min_retention=0.5, max_memories=1)
        pinned = EpisodicMemory("pin", "Never delete key rule", created_at=0.0, pinned=True)
        fresh = EpisodicMemory("fresh", "Recent task", created_at=99.0, importance=0.9)
        old = EpisodicMemory("old", "Old temp fact", created_at=0.0, importance=0.2)
        report = pruner.prune([pinned, fresh, old], now=100.0)
        kept_ids = {s.memory.memory_id for s in report.kept}
        self.assertIn("pin", kept_ids)
        self.assertIn("old", report.pruned_ids)

    def test_jaccard_and_empty_inputs(self):
        self.assertEqual(jaccard_similarity(tokenize_text(""), tokenize_text("")), 1.0)
        self.assertEqual(jaccard_similarity(tokenize_text("a b"), tokenize_text("c d")), 0.0)
        report = MemoryPruner().prune([], now=10.0)
        self.assertEqual(report.kept, [])

    def test_invalid_config_raises(self):
        with self.assertRaises(ValueError):
            MemoryPruner(base_stability=0.0)
        with self.assertRaises(ValueError):
            MemoryPruner(jaccard_threshold=1.5)

    def test_cli_default_and_file(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertIn("m1", out["kept_ids"])
        self.assertIn("m3", out["deduped_ids"])

        fd, path = tempfile.mkstemp(suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(
                    [{"memory_id": "x1", "content": "alpha beta", "created_at": 0.0}],
                    fh,
                )
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = main(["--memories-file", path, "--now", "1000"])
            self.assertEqual(rc2, 0)
            out2 = json.loads(buf2.getvalue())
            self.assertEqual(out2["pruned_ids"], ["x1"])
        finally:
            os.unlink(path)
