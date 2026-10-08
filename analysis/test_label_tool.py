import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import label_tool as tool

COLUMNS = ["message_id", "platform", "thread_id", "split", "strata", "source_type", "created_at", "account_age_days_at_post",
           "cluster_size", "cluster_authors", "text", "parent_text", "segments", "label_notes"]


def row(message_id, text, platform="youtube", strata="random_youtube"):
    return {"message_id": message_id, "platform": platform, "thread_id": "t", "split": "train", "strata": strata,
            "source_type": "comment", "created_at": "", "account_age_days_at_post": "", "cluster_size": "1",
            "cluster_authors": "1", "text": text, "parent_text": "", "segments": "", "label_notes": ""}


class LabelToolTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        self.sample, self.labels = root / "sample.csv", root / "labels.jsonl"
        with self.sample.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows([
                row("a", "Cek link slot gacor maxwin hari ini wa.me/628111"),
                row("b", "CEK link slot gacor maxwin hari ini 77 wa.me/628222"),  # same text once normalised
                row("c", "cek link slot gacor maxwin hari ini", platform="x"),  # same text, different platform
                row("d", "ok"),  # too short to be treated as a copy
                row("e", "ok"),
            ])
        patches = [mock.patch.object(tool, "SAMPLE", self.sample), mock.patch.object(tool, "LABELS", self.labels)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.directory.cleanup)

    def apply(self, text):
        with mock.patch.object(sys, "stdin", io.StringIO(text)):
            tool.apply(None)

    def labeled(self):
        return {item["message_id"]: item for item in map(json.loads, self.labels.read_text(encoding="utf-8").splitlines())}

    def test_identical_text_is_labeled_once_and_copied_within_a_platform(self):
        self.apply("0\tJUDOL_PROMO\thigh\tbrand\n")
        done = self.labeled()
        self.assertEqual(done["a"]["labels"], ["JUDOL_PROMO"])
        self.assertTrue(done["b"]["propagated"])
        self.assertEqual(done["b"]["labels"], ["JUDOL_PROMO"])
        self.assertNotIn("c", done)  # another platform keeps its own decision
        self.assertNotIn("d", done)  # short texts are never assumed to be copies

    def test_invalid_labels_are_rejected(self):
        self.apply("0\tNOT_A_LABEL\thigh\n3\tNONE|TOXIC\thigh\n3\tUNCERTAIN\tlow\n3\tNONE\tmaybe\n")
        self.assertFalse(self.labels.exists() and self.labels.read_text(encoding="utf-8").strip())

    def test_uncertain_labels_are_not_copied(self):
        self.apply("0\tUNCERTAIN\tlow\tcannot tell\n")
        done = self.labeled()
        self.assertEqual(set(done), {"a"})

    def test_a_row_is_never_labeled_twice(self):
        self.apply("3\tNONE\thigh\n3\tTOXIC\tmedium\n")
        self.assertEqual(self.labeled()["d"]["labels"], ["NONE"])

    def test_relabel_writes_a_superseding_record_only_when_asked(self):
        self.apply("3\tNONE\thigh\n")
        self.apply("3\tTOXIC\tmedium\n")
        self.assertEqual(self.labeled()["d"]["labels"], ["NONE"])
        with mock.patch.object(sys, "stdin", io.StringIO("3\tTOXIC\tmedium\n")):
            tool.apply(mock.Mock(relabel=True))
        record = self.labeled()["d"]
        self.assertEqual(record["labels"], ["TOXIC"])
        self.assertEqual(record["supersedes"], ["NONE"])
        self.assertEqual(record["view"], "full")

    def test_show_prints_full_text_and_model_note(self):
        long_text = "kata " * 80 + "bangsat"
        with self.sample.open("a", encoding="utf-8", newline="") as stream:
            item = row("z", long_text)
            item["label_notes"] = "model: TOXIC 0,9"
            csv.DictWriter(stream, fieldnames=COLUMNS).writerow(item)
        out = io.StringIO()
        with mock.patch.object(sys, "stdout", out):
            tool.show(mock.Mock(split=None, stratum=None, count=50, clip=600, relabeled=False))
        shown = [line for line in out.getvalue().splitlines() if line.startswith("5 |")][0]
        self.assertIn("bangsat", shown)
        self.assertIn("M: model: TOXIC", shown)


if __name__ == "__main__":
    unittest.main()
