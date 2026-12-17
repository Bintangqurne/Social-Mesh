import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

import buzzer_features as features

T0 = datetime(2026, 9, 1, 12, 0, tzinfo=timezone.utc)


def at(seconds):
    return (T0 + timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z")


def message(mid, author, thread, seconds, platform="x", parent=None, cluster=None, precision="second"):
    return {"id": mid, "platform": platform, "source_type": "reply" if parent else "post", "thread_id": thread, "parent_id": parent,
            "author_key": author, "created_at": at(seconds), "time_precision": precision, "cluster_id": cluster}


def account(key, messages, platform="x", **snapshot):
    return {"authorKey": key, "messages": messages, "platforms": [platform], **snapshot}


class BuzzerFeaturesTest(unittest.TestCase):
    def build(self, accounts, messages, sample=None):
        folder = Path(tempfile.mkdtemp())
        corpus_dir, out = folder / "corpus", folder / "out"
        corpus_dir.mkdir()
        out.mkdir()
        (corpus_dir / "accounts.jsonl").write_text("".join(json.dumps(a) + "\n" for a in accounts), encoding="utf-8")
        (corpus_dir / "messages.jsonl").write_text("".join(json.dumps(m) + "\n" for m in messages), encoding="utf-8")
        if sample:
            (out / "annotation-sample.csv").write_text("authorKey\n" + "\n".join(sample) + "\n", encoding="utf-8")
        summary = features.build(corpus_dir, out, log=lambda *_: None)
        with (out / "account-extra.csv").open(encoding="utf-8") as stream:
            rows = {row["authorKey"]: row for row in csv.DictReader(stream)}
        return summary, rows, out

    def test_accounts_meeting_under_several_posts_form_a_community(self):
        messages = []
        for i, thread in enumerate(["x:p1", "x:p2", "x:p3"]):
            base = i * 86400
            messages += [message(thread, "owner", thread, base),
                         message(f"x:a{i}", "a", thread, base + 30, parent=thread),
                         message(f"x:b{i}", "b", thread, base + 60, parent=thread),
                         message(f"x:c{i}", "c", thread, base + 5000, parent=thread)]  # same posts, but far later
        accounts = [account("owner", 3), account("a", 3, createdAt=None), account("b", 3), account("c", 3)]
        summary, rows, _ = self.build(accounts, messages)
        self.assertEqual(rows["a"]["co_thread_partners"], "1")
        self.assertEqual(rows["a"]["co_thread_max_shared"], "3")
        self.assertEqual(rows["a"]["community_id"], rows["b"]["community_id"])
        self.assertEqual(rows["c"]["community_id"], "")
        self.assertEqual(rows["a"]["community_size"], "2")
        self.assertEqual(summary["communities"], 1)
        # replies 30 seconds after the post
        self.assertEqual(rows["a"]["timed_replies"], "3")
        self.assertEqual(rows["a"]["fast_reply_share"], "1.0")
        self.assertEqual(rows["c"]["fast_reply_share"], "0.0")

    def test_meeting_under_one_post_only_is_not_a_link(self):
        messages = [message(f"x:{who}{i}", who, "x:p1", i * 10, parent="x:p1") for i in range(3) for who in ("a", "b")]
        _, rows, _ = self.build([account("a", 3), account("b", 3)], messages)
        self.assertEqual(rows["a"]["co_thread_partners"], "0")
        self.assertEqual(rows["a"]["co_thread_max_shared"], "1")
        self.assertEqual(rows["a"]["top_thread_share"], "1.0")

    def test_same_text_quickly_on_two_texts_links_accounts(self):
        messages = [message("x:1", "a", "x:p1", 0, cluster="k1"), message("x:2", "b", "x:p9", 600, cluster="k1"),
                    message("x:3", "a", "x:p2", 90000, cluster="k2"), message("x:4", "b", "x:p8", 91000, cluster="k2")]
        _, rows, _ = self.build([account("a", 2), account("b", 2)], messages)
        self.assertEqual(rows["a"]["co_text_partners"], "1")
        self.assertEqual(rows["a"]["co_thread_partners"], "0")
        self.assertNotEqual(rows["a"]["community_id"], "")

    def test_same_hashtags_and_links_quickly_link_accounts(self):
        messages = []
        for i, tag in enumerate(["#Satu", "#dua", "#tiga"]):
            messages += [dict(message(f"x:a{i}", "a", f"x:p{i}", i * 86400), text=f"dukung {tag}"),
                         dict(message(f"x:b{i}", "b", f"x:q{i}", i * 86400 + 300), text=f"ayo {tag.lower()}")]
        for i in range(2):
            messages += [dict(message(f"x:c{i}", "c", f"x:r{i}", 9 * 86400 + i * 86400), text=f"cek https://www.situs.id/berita/{i}."),
                         dict(message(f"x:d{i}", "d", f"x:s{i}", 9 * 86400 + i * 86400 + 60), text=f"https://situs.id/berita/{i} https://t.co/x")]
        _, rows, _ = self.build([account(k, 3 if k in "ab" else 2) for k in "abcd"], messages)
        self.assertEqual((rows["a"]["co_tag_partners"], rows["a"]["co_tag_max_shared"]), ("1", "3"))  # three different days
        self.assertEqual((rows["c"]["co_url_partners"], rows["c"]["co_url_max_shared"]), ("1", "2"))
        self.assertEqual(rows["a"]["co_url_partners"], "0")
        self.assertEqual(rows["a"]["community_id"], rows["b"]["community_id"])
        self.assertNotEqual(rows["a"]["community_id"], rows["c"]["community_id"])

    def test_several_hashtags_in_one_tweet_are_one_day(self):
        messages = [dict(message("x:a", "a", "x:p", 0), text="#satu #dua #tiga #empat"),
                    dict(message("x:b", "b", "x:q", 60), text="#satu #dua #tiga #empat"),
                    dict(message("x:a2", "a", "x:p2", 99999), text="lain"), dict(message("x:b2", "b", "x:q2", 99999), text="lain")]
        _, rows, _ = self.build([account("a", 2), account("b", 2)], messages)
        self.assertEqual((rows["a"]["co_tag_partners"], rows["a"]["co_tag_max_shared"]), ("0", "1"))

    def test_tags_and_links_are_normalised(self):
        tags, links = features.tags_and_links("Gas #AMIN #amin2024 lihat https://www.Situs.ID/a/b). dan https://t.co/zz")
        self.assertEqual(tags, {"amin", "amin2024"})
        self.assertEqual(links, {"situs.id/a/b"})

    def test_live_chat_and_coarse_times_make_no_links(self):
        messages = []
        for i in range(3):
            messages += [message(f"t:a{i}", "a", f"tiktok:live{i}", i * 86400, platform="tiktok"),
                         message(f"t:b{i}", "b", f"tiktok:live{i}", i * 86400 + 5, platform="tiktok"),
                         message(f"y:c{i}", "c", f"youtube:v{i}", i * 86400, platform="youtube", precision="coarse"),
                         message(f"y:d{i}", "d", f"youtube:v{i}", i * 86400, platform="youtube", precision="coarse")]
        accounts = [account("a", 3, "tiktok"), account("b", 3, "tiktok"), account("c", 3, "youtube"), account("d", 3, "youtube")]
        summary, rows, _ = self.build(accounts, messages)
        self.assertEqual(summary["co_thread_links"], 0)
        self.assertEqual(rows["c"]["longest_silence_days"], "")

    def test_burst_after_a_long_silence_is_counted(self):
        messages = [message("x:0", "a", "x:p0", 0)] + [message(f"x:{i}", "a", f"x:p{i}", 200 * 86400 + i * 60) for i in range(1, 7)]
        _, rows, _ = self.build([account("a", 7)], messages)
        self.assertAlmostEqual(float(rows["a"]["longest_silence_days"]), 200, places=2)
        self.assertEqual(rows["a"]["burst_after_silence"], "6")

    def test_snapshot_numbers_and_sample_cut(self):
        snapshot = {"accountCreatedAt": "2026-08-01T00:00:00Z", "observedAt": "2026-08-11T00:00:00Z", "followersCount": 3,
                    "followingCount": 400, "postsCount": 500, "hasDefaultAvatar": True, "handleHasBrandPattern": False}
        messages = [message("x:1", "a", "x:p1", 0), message("x:2", "a", "x:p2", 10), message("x:3", "b", "x:p3", 0),
                    message("x:4", "b", "x:p4", 10), message("x:5", "single", "x:p5", 0)]
        accounts = [account("a", 2, **snapshot), account("b", 2), account("single", 1)]
        _, rows, out = self.build(accounts, messages, sample=["a"])
        self.assertNotIn("single", rows)
        self.assertEqual(rows["a"]["account_age_days"], "10.0")
        self.assertEqual(rows["a"]["posts_per_day"], "50.0")
        self.assertEqual(rows["a"]["follow_ratio"], "100.0")
        self.assertEqual(rows["a"]["has_default_avatar"], "1")
        self.assertEqual(rows["a"]["brand_like_name"], "0")
        self.assertEqual(rows["b"]["followers"], "")
        with (out / "annotation-extra.csv").open(encoding="utf-8") as stream:
            self.assertEqual([row["authorKey"] for row in csv.DictReader(stream)], ["a"])


if __name__ == "__main__":
    unittest.main()
