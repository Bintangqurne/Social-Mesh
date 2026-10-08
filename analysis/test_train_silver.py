import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import train_silver as silver


class NormaliseTest(unittest.TestCase):
    def test_styled_unicode_is_folded_and_lowercased(self):
        self.assertEqual(silver.normalise("𝘽𝙀𝙍𝙆𝘼𝙃99 ＰＵＬＡＵ777"), "berkah99 pulau777")

    def test_none_and_long_text_are_safe(self):
        self.assertEqual(silver.normalise(None), "")
        self.assertEqual(len(silver.normalise("a" * 5000)), 600)


class TrainingDataTest(unittest.TestCase):
    def test_uncertain_and_unknown_rows_are_left_out_and_none_has_no_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = root / "sample.csv"
            sample.write_text(
                "message_id,text,platform,split\n"
                "a,slot gacor,youtube,train\n"
                "b,biasa saja,youtube,train\n"
                "c,tidak jelas,youtube,train\n",
                encoding="utf-8")
            labels = root / "labels.jsonl"
            labels.write_text("\n".join(json.dumps(item) for item in [
                {"message_id": "a", "labels": ["JUDOL_PROMO", "TEMPLAT"]},
                {"message_id": "b", "labels": ["NONE"]},
                {"message_id": "c", "labels": ["UNCERTAIN"]},
                {"message_id": "missing", "labels": ["TOXIC"]},
            ]), encoding="utf-8")
            with mock.patch.object(silver, "SAMPLES", [sample]), mock.patch.object(silver, "LABELS", labels):
                rows = silver.load_training()
        self.assertEqual([(row[0], row[3]) for row in rows], [("slot gacor", ["JUDOL_PROMO", "TEMPLAT"]), ("biasa saja", [])])

    def test_relabelled_row_uses_its_last_record(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = root / "sample.csv"
            sample.write_text("message_id,text,platform,split\na,goblok kamu,youtube,train\n", encoding="utf-8")
            labels = root / "labels.jsonl"
            labels.write_text("\n".join(json.dumps(item) for item in [
                {"message_id": "a", "labels": ["NONE"]},
                {"message_id": "a", "labels": ["TOXIC"], "supersedes": ["NONE"]},
            ]), encoding="utf-8")
            with mock.patch.object(silver, "SAMPLES", [sample]), mock.patch.object(silver, "LABELS", labels):
                rows = silver.load_training()
        self.assertEqual([(row[4], row[3]) for row in rows], [("a", ["TOXIC"])])


class CrossValidateTest(unittest.TestCase):
    def rows(self):
        data = []
        for i in range(60):
            data.append((f"slot gacor maxwin {i}", "youtube", "train", ["JUDOL_PROMO"], f"p{i}", "comment"))
            data.append((f"selamat pagi semua {i}", "youtube", "train", [], f"n{i}", "comment"))
        return data

    def test_same_folds_every_run(self):
        rows = self.rows()
        _, first = silver.cross_validate(rows, ["JUDOL_PROMO"])
        _, second = silver.cross_validate(rows, ["JUDOL_PROMO"])
        self.assertTrue((first["JUDOL_PROMO"] == second["JUDOL_PROMO"]).all())

    def test_train_filter_limits_training_but_scores_every_row(self):
        rows = self.rows()
        truth, scores = silver.cross_validate(rows, ["JUDOL_PROMO"], train_filter=lambda r: r[4] != "p0")
        self.assertEqual(len(scores["JUDOL_PROMO"]), len(rows))
        self.assertGreater(scores["JUDOL_PROMO"][0], 0.5)


if __name__ == "__main__":
    unittest.main()
