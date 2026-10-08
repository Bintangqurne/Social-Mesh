import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import export_sqlite as exporter


def message(message_id, text, platform="youtube", **extra):
    return {"id": message_id, "platform": platform, "source_type": "comment", "thread_id": "t1", "parent_id": None,
            "author_key": "k", "created_at": "2026-01-01T00:00:00Z", "text": text, "like_count": 0,
            "account_age_days_at_post": None, "cluster_id": None, "cluster_size": 1, "cluster_authors": 1,
            "flags": [], "split": "train", **extra}


class ExportSqliteTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.corpus = Path(self.directory.name)
        lines = [
            message("a", "Slot gacor maxwin hari ini", flags=["gambling_lexicon"], cluster_size=5, cluster_authors=4),
            message("b", "video bagus sekali"),
            message("c", "makzulkan gibran", platform="x"),
            message("a", "duplicate id is ignored"),
        ]
        (self.corpus / "messages.jsonl").write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
        (self.corpus / "annotation-sample.csv").write_text(
            "message_id,strata\na,gambling_lexicon\n", encoding="utf-8")
        (self.corpus / "labels-ai.jsonl").write_text(
            json.dumps({"message_id": "a", "labels": ["JUDOL_PROMO", "TEMPLAT"], "confidence": "high", "note": "brand"}),
            encoding="utf-8")
        (self.corpus / "labels-silver.jsonl").write_text("\n".join(json.dumps(line) for line in [
            {"message_id": "a", "labels": ["JUDOL_PROMO"], "scores": {"JUDOL_PROMO": 0.9}},
            {"message_id": "b", "labels": ["NONE"]},
        ]), encoding="utf-8")
        self.out = self.corpus / "corpus.sqlite"

    def test_build_indexes_messages_labels_and_search(self):
        report = exporter.build(self.corpus, self.out)
        self.assertEqual(report, {"messages": 4, "aiLabeled": 1, "silverLabels": 1})
        db = sqlite3.connect(self.out)
        self.assertEqual(db.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 3)  # duplicate id ignored
        self.assertEqual(db.execute("SELECT text FROM messages WHERE id = 'a'").fetchone()[0], "Slot gacor maxwin hari ini")
        self.assertEqual(db.execute("SELECT in_sample, strata FROM messages WHERE id = 'a'").fetchone(), (1, "gambling_lexicon"))
        self.assertEqual(db.execute("SELECT in_sample FROM messages WHERE id = 'b'").fetchone()[0], 0)
        self.assertEqual(sorted(row[0] for row in db.execute("SELECT label FROM labels_ai_label WHERE message_id = 'a'")),
                         ["JUDOL_PROMO", "TEMPLAT"])
        self.assertEqual(db.execute("SELECT COUNT(*) FROM labels_silver").fetchone()[0], 1)  # NONE is not stored
        hits = [row[0] for row in db.execute(
            "SELECT m.id FROM messages_fts f JOIN messages m ON m.rowid = f.rowid WHERE messages_fts MATCH 'maxwin'")]
        self.assertEqual(hits, ["a"])
        stats = {key: json.loads(value) for key, value in db.execute("SELECT key, value FROM stats")}
        self.assertEqual(stats["total"], 3)
        self.assertEqual(stats["byPlatform"], {"youtube": 2, "x": 1})
        self.assertEqual(stats["sample"], 1)
        db.close()

    def test_rebuild_replaces_the_file_and_leaves_no_temp_file(self):
        exporter.build(self.corpus, self.out)
        exporter.build(self.corpus, self.out)
        self.assertTrue(self.out.exists())
        self.assertFalse(self.out.with_suffix(".sqlite.tmp").exists())

    def test_shuffle_key_is_stable(self):
        self.assertEqual(exporter.shuffle_key("youtube:abc"), exporter.shuffle_key("youtube:abc"))
        self.assertNotEqual(exporter.shuffle_key("youtube:abc"), exporter.shuffle_key("youtube:abd"))


if __name__ == "__main__":
    unittest.main()
