import csv
import json
from pathlib import Path
import tempfile
import unittest

import prepare_public_datasets as prepare


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class PrepareTest(unittest.TestCase):
    def test_indotoxic_annotators_are_merged_by_majority(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            rows = [
                {"text_id": "1-1", "text": "teks A", "topic": "Tionghoa", "toxicity": 1, "identity_attack": 1, "insults": 0},
                {"text_id": "1-1", "text": "teks A", "topic": "Tionghoa", "toxicity": 1, "identity_attack": 0, "insults": 0},
                {"text_id": "1-1", "text": "teks A", "topic": "Tionghoa", "toxicity": 0, "identity_attack": 0, "insults": 0},
                {"text_id": "2-1", "text": "teks B", "topic": "Kristen", "toxicity": 0},
                {"text_id": "3-1", "text": "  ", "topic": "x", "toxicity": 1},
            ]
            (root / "in.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            self.assertEqual(prepare.aggregate_indotoxic(root / "in.jsonl", root / "out.csv"), 2)
            result = {row["text_id"]: row for row in read(root / "out.csv")}
            # Two of three annotators said toxic; only one of three said identity attack.
            self.assertEqual(result["1-1"]["label"], "toxicity")
            self.assertEqual(result["1-1"]["annotators"], "3")
            self.assertEqual(result["2-1"]["label"], "none")

    def test_gambling_labels_become_words_and_multiline_captions_survive(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with (root / "in.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["id", "text_caption", "image_path", "platform", "label"])
                writer.writerow([1, "slot gacor\nmaxwin", "a.jpg", "TikTok", "1.0"])
                writer.writerow([2, "pagi yang tenang", "b.jpg", "X", "0.0"])
                writer.writerow([3, "", "c.jpg", "X", "0.0"])
            self.assertEqual(prepare.relabel_gambling(root / "in.csv", root / "out.csv"), 2)
            rows = read(root / "out.csv")
            self.assertEqual([row["label"] for row in rows], ["gambling", "not_gambling"])
            self.assertEqual(rows[0]["text"], "slot gacor\nmaxwin")


if __name__ == "__main__":
    unittest.main()
