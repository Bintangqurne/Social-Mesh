import json
from pathlib import Path
import tempfile
import unittest

import build_corpus as corpus
import discover_patterns as patterns


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class PurePatternTest(unittest.TestCase):
    def test_z_scores_prefer_terms_the_foreground_overuses(self):
        ranked = patterns.z_scores({"berkah": 40, "halo": 40}, {"berkah": 1, "halo": 400}, 100, 1000)
        self.assertEqual(ranked[0]["term"], "berkah")
        self.assertTrue(all(item["foreground"] >= patterns.MIN_TERM_COUNT for item in ranked))

    def test_words_split_to_dodge_filters_are_joined_back(self):
        self.assertIn("garudahoki", patterns.joined_fragments("90% menang di Garu da Ho ki daripada depo"))
        self.assertIn("bantenghoki", patterns.joined_fragments("Serius ＢＡＮ Ｔ ＥＮ ＧＨ Ｏ ＫＩ dijamin"))
        # Plain adjacent words have no short pieces and must not be glued together.
        self.assertEqual(patterns.joined_fragments("komentar tentang berita hari ini"), set())

    def test_components_join_accounts_linked_by_shared_clusters(self):
        groups = patterns.components([("a", "b"), ("b", "c"), ("x", "y")])
        self.assertEqual(sorted(len(group) for group in groups), [2, 3])

    def test_a_single_family_of_evidence_is_not_enough(self):
        text_only = {"authorKey": "k", "messages": 10, "duplicate_ratio": 0.9, "platforms": ["youtube"]}
        self.assertEqual(list(patterns.families(text_only, 0)), ["text"])
        both = text_only | {"handleHasBrandPattern": True}
        self.assertEqual(sorted(patterns.families(both, 0)), ["account", "text"])

    def test_live_chat_bursts_are_not_timing_evidence(self):
        live = {"authorKey": "k", "platforms": ["tiktok"], "max_burst_5min": 60}
        self.assertNotIn("timing", patterns.families(live, 0))
        organic = {"authorKey": "k", "platforms": ["x"], "max_burst_5min": 12}
        self.assertIn("timing", patterns.families(organic, 0))

    def test_creation_date_spike_needs_an_outlier_day(self):
        days = {("x", f"2026-01-{n:02d}"): [{} for _ in range(3)] for n in range(1, 21)}
        days[("x", "2026-02-01")] = [{"hasDefaultAvatar": True, "handleHasBrandPattern": True, "followersCount": 0, "duplicate_ratio": 0.8} for _ in range(60)]
        spikes = patterns.date_spikes(days)
        self.assertEqual([spike["day"] for spike in spikes], ["2026-02-01"])
        self.assertEqual((spikes[0]["default_avatar_share"], spikes[0]["mean_duplicate_ratio"]), (1.0, 0.8))

    def test_platforms_are_compared_only_with_themselves(self):
        # Two YouTube days of 60 would be a spike next to X's 3 a day, but not among YouTube's own 50-70.
        days = {("x", f"2026-01-{n:02d}"): [{} for _ in range(3)] for n in range(1, 21)}
        days |= {("youtube", f"2026-01-{n:02d}"): [{} for _ in range(60)] for n in range(1, 21)}
        self.assertEqual(patterns.date_spikes(days), [])

    def test_unknown_follower_counts_are_not_counted_as_low(self):
        self.assertIsNone(patterns.share([{}, {}], lambda a: None if patterns.audience(a) is None else patterns.audience(a) < 20))
        accounts = [{"followersCount": 5}, {"subscriberCount": 5000}, {}]
        self.assertEqual(patterns.share(accounts, lambda a: None if patterns.audience(a) is None else patterns.audience(a) < 20), 0.5)


class DiscoverTest(unittest.TestCase):
    def test_finds_a_coordinated_group_end_to_end(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            raw = root / "raw"
            comments = []
            for n in range(1, 7):  # six accounts post the same two templates, then diverge
                for template in ("BERKAH99 selalu hadir daftar sekarang wa.me/628123", "CADAS138 cair terus deposit murah slot gacor"):
                    comments.append({"id": f"{template[:3]}{n}", "text": template, "videoId": f"v{n % 2}", "publishedAt": f"2026-10-04T10:0{n}:00Z",
                                     "metadata": {"authorKey": f"acc{n}", "accountAgeDaysAtPost": 2}})
            write(raw / "youtube/videos/v0/comments.json", comments)
            write(raw / "youtube/videos/v0/metadata.json", {})
            write(raw / "youtube/videos/v0/accounts.json", [{"authorKey": f"acc{n}", "platform": "youtube", "handleHasBrandPattern": True} for n in range(1, 7)])
            for n in range(40):
                comments_plain = [{"id": f"p{n}", "text": f"komentar biasa nomor {n} tentang berita hari ini yang menarik", "videoId": "v0",
                                   "publishedAt": "2026-10-04T12:00:00Z", "metadata": {"authorKey": f"plain{n}"}}]
                write(raw / f"youtube/videos/p{n}/comments.json", comments_plain)
                write(raw / f"youtube/videos/p{n}/metadata.json", {})
            corpus.build(raw, root / "corpus", 100, 1)
            result = patterns.discover(root / "corpus", 1, 2, 20)

            self.assertEqual(result["account_groups"][0]["accounts"], 6)
            self.assertEqual(result["account_groups"][0]["shared_clusters"], 2)
            self.assertEqual({item["token"] for item in result["brand_like_tokens"]}, {"berkah99", "cadas138"})
            self.assertIn("wa.me", {item["domain"] for item in result["domains_shared_by_accounts"]})
            suspects = [json.loads(line) for line in (root / "corpus/suspects.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(sorted(item["authorKey"] for item in suspects), [f"acc{n}" for n in range(1, 7)])
            # A brand-like handle plus group membership. The text family needs 5+ messages per account,
            # and these accounts have only two, so it correctly stays out.
            self.assertEqual(suspects[0]["families"], ["account", "network"])


if __name__ == "__main__":
    unittest.main()
