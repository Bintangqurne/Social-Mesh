import json
from pathlib import Path
import tempfile
import unittest

import suggest_queries as queries


class SuggestTest(unittest.TestCase):
    def test_picks_frequent_new_hashtags_and_strong_brands_only(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            # TolakRUU x8, Sudah x8, fyp x4, baru x2 (below the threshold of 3)
            records = [{"id": str(n), "hashtags": ["TolakRUU", "Sudah"] + (["fyp"] if n % 2 else []) + (["baru"] if n < 2 else [])} for n in range(8)]
            (root / "raw/search-a").mkdir(parents=True)
            (root / "raw/search-a/records.json").write_text(json.dumps(records), encoding="utf-8")
            # The same tweet found by another search must not be counted twice.
            (root / "raw/search-b").mkdir()
            (root / "raw/search-b/records.json").write_text(json.dumps(records[:2]), encoding="utf-8")
            patterns = root / "patterns.json"
            patterns.write_text(json.dumps({
                "brand_like_tokens": [{"token": "berkah99", "accounts": 39}, {"token": "kecil11", "accounts": 1}],
                "split_word_terms": [{"term": "garudahoki", "z": 25, "foreground": 272}, {"term": "sihpakpak", "z": 9, "foreground": 40}],
            }), encoding="utf-8")
            file = root / "queries.txt"
            file.write_text("# existing\nSudah\n", encoding="utf-8")

            picked = queries.suggest(root / "raw", patterns, file, 10, 10)
            self.assertEqual(picked, ["#tolakruu", "berkah99", "garudahoki"])
            # fyp is noise, "baru" has too few uses, "sudah" is already queried, weak brands are ignored.


if __name__ == "__main__":
    unittest.main()
