import csv
import json
from pathlib import Path
import tempfile
import unittest

import build_corpus as corpus


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture(raw):
    template = "SLOT GACOR hari ini wa.me/628111111111 daftar sekarang"
    comments = [
        {"id": f"c{n}", "text": template.replace("hari ini", f"hari ini {n}"), "videoId": "vid1", "publishedAt": f"2026-10-04T10:0{n}:00Z",
         "metadata": {"authorKey": f"a{n}", "accountAgeDaysAtPost": 3, "likeCount": 0}}
        for n in range(1, 6)
    ]
    comments.append({"id": "c1.r1", "text": "balasan biasa saja", "videoId": "vid1", "publishedAt": "2026-10-04T11:00:00Z",
                     "metadata": {"authorKey": "b1", "parentCommentId": "c1", "likeCount": 2}})
    comments.append({"id": "short", "text": "wa", "videoId": "vid1", "publishedAt": "2026-10-04T11:01:00Z", "metadata": {"authorKey": "b2"}})
    write(raw / "youtube/videos/vid1/comments.json", comments)
    write(raw / "youtube/videos/vid1/metadata.json", {"videoId": "vid1"})
    write(raw / "youtube/videos/vid1/accounts.json", [{"authorKey": "a1", "platform": "youtube", "accountCreatedAt": "2026-10-01T00:00:00Z"}])
    write(raw / "x/search-q/records.json", [
        {"id": "100", "text": "post asal", "recordType": "search_result", "conversationId": "100", "createdAt": "Mon Jun 01 00:00:00 +0000 2026", "authorKey": "x1"},
        {"id": "101", "text": "balasan di thread yang sama", "recordType": "comment", "sourcePostId": "100", "parentPostId": "100", "conversationId": "100", "authorKey": "x2"},
        {"id": "102", "text": "iklan internet rumah cepat dan andal untuk streaming", "recordType": "comment", "sourcePostId": "100", "conversationId": "555", "authorKey": "x3"},
        {"id": "card://999", "text": "", "recordType": "comment", "sourcePostId": "100"},
    ])
    write(raw / "x/search-q/accounts.json", [])
    # The same tweet found by two searches must be counted once.
    write(raw / "x/search-other/records.json", [{"id": "100", "text": "post asal", "recordType": "search_result", "conversationId": "100"}])
    write(raw / "threads/ROOT/records.json", [
        {"id": "t1", "text": "post utama", "recordType": "post", "authorKey": "th1"},
        {"id": "t2", "text": "balasan thread", "recordType": "reply", "authorKey": "th2"},
    ])
    live = raw / "youtube/live-chat/live1/messages.json"
    write(live, [{"messageId": "m1", "videoId": "live1", "text": "halo", "messageType": "textMessageEvent", "authorKey": "l1"},
                 {"messageId": "m2", "videoId": "live1", "text": "paid", "messageType": "superChatEvent", "authorKey": "l2"}])
    tiktok = raw / "tiktok/room.jsonl"
    tiktok.parent.mkdir(parents=True, exist_ok=True)
    tiktok.write_text(json.dumps({"id": "tiktok:9:1", "text": "chat tiktok", "roomId": "9", "authorKey": "tk1", "authorFollowerCount": 5}) + "\n"
                      + '{"id": "tiktok:9:2", "te', encoding="utf-8")  # a half-written last line


class TextTest(unittest.TestCase):
    def test_template_variants_share_a_key_but_short_texts_do_not(self):
        a = corpus.cluster_key("SLOT GACOR hari ini 123 wa.me/6281 daftar sekarang!!!")
        b = corpus.cluster_key("slot gacor hari ini 456 https://x.invalid/a daftar sekarang")
        self.assertEqual(a, b)
        self.assertIsNone(corpus.cluster_key("mantap"))

    def test_words_in_scripts_with_combining_marks_stay_whole(self):
        # Telugu: every vowel sign here is a combining mark that \w would treat as punctuation.
        self.assertEqual(corpus.cluster_text("〔ఇప్పుడే〕〔కాల్〕 ఉచితంగా!!"), "ఇప్పుడే కాల్ ఉచితంగా")
        self.assertEqual(corpus.cluster_text("ok😀 mantap​nya"), "ok mantapnya")

    def test_jsonl_lines_never_contain_unicode_line_separators(self):
        line = corpus.dumps_line({"text": "satu dua tiga\nempat"})
        self.assertEqual(len(line.splitlines()), 1)  # str.splitlines also splits on U+2028/2029
        self.assertEqual(json.loads(line)["text"], "satu dua tiga\nempat")

    def test_time_formats(self):
        self.assertEqual(corpus.parse_time("Mon Jun 01 00:00:00 +0000 2026"), corpus.parse_time("2026-06-01T00:00:00Z"))
        self.assertIsNone(corpus.parse_time("kemarin"))

    def test_split_is_stable_per_thread(self):
        self.assertEqual(corpus.split_of("x:1"), corpus.split_of("x:1"))
        self.assertIn(corpus.split_of("x:2"), {"train", "validation", "test"})

    def test_burst_counts_the_densest_window(self):
        self.assertEqual(corpus.burst([0, 10, 20, 1000], 300), 3)


class BuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        fixture(root / "raw")
        cls.report = corpus.build(root / "raw", root / "out", 5000, 1)  # large enough to include every fixture row
        cls.rows = [json.loads(line) for line in (root / "out/messages.jsonl").read_text(encoding="utf-8").splitlines()]
        cls.by_id = {row["id"]: row for row in cls.rows}
        cls.out = root / "out"

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_drops_non_messages_and_duplicate_ids_only(self):
        self.assertNotIn("x:card://999", self.by_id)
        self.assertEqual(sum(row["id"] == "x:100" for row in self.rows), 1)
        self.assertNotIn("youtube-live:m2", self.by_id)  # super chat is not a text message
        self.assertEqual(self.report["dropped"].get("duplicate_id"), 1)

    def test_repeated_text_is_grouped_not_removed(self):
        repeated = [self.by_id[f"youtube:c{n}"] for n in range(1, 6)]
        self.assertEqual({row["cluster_id"] for row in repeated}, {repeated[0]["cluster_id"]})
        self.assertIsNotNone(repeated[0]["cluster_id"])
        self.assertEqual((repeated[0]["cluster_size"], repeated[0]["cluster_authors"]), (5, 5))
        clusters = [json.loads(line) for line in (self.out / "clusters.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(clusters[0]["size"], 5)
        self.assertEqual(clusters[0]["young_author_share"], 1.0)
        self.assertEqual(clusters[0]["span_minutes"], 4.0)

    def test_replies_link_to_parents_and_x_off_thread_is_flagged(self):
        self.assertEqual(self.by_id["youtube:c1.r1"]["parent_id"], "youtube:c1")
        self.assertEqual(self.by_id["threads:t2"]["parent_id"], "threads:t1")
        self.assertTrue(self.by_id["x:102"]["off_thread"])
        self.assertFalse(self.by_id["x:101"]["off_thread"])
        self.assertEqual(self.report["offThreadMessages"], 1)

    def test_threads_never_straddle_splits(self):
        self.assertEqual(self.by_id["youtube:c1"]["split"], self.by_id["youtube:c1.r1"]["split"])
        self.assertEqual(self.by_id["x:100"]["split"], self.by_id["x:101"]["split"])

    def test_tiktok_partial_line_is_ignored(self):
        self.assertIn("tiktok:9:1", self.by_id)
        self.assertEqual(sum(row["platform"] == "tiktok" for row in self.rows), 1)

    def test_accounts_merge_snapshot_and_behaviour(self):
        accounts = {a["authorKey"]: a for a in (json.loads(l) for l in (self.out / "accounts.jsonl").read_text(encoding="utf-8").splitlines())}
        self.assertEqual(accounts["a1"]["accountCreatedAt"], "2026-10-01T00:00:00Z")
        self.assertEqual(accounts["a1"]["duplicate_ratio"], 1.0)
        self.assertEqual(accounts["b1"]["reply_ratio"], 1.0)
        self.assertEqual(accounts["tk1"]["followersCount"], 5)

    def test_annotation_sample_has_context_and_empty_label_columns(self):
        with (self.out / "annotation-sample.csv").open(encoding="utf-8", newline="") as stream:
            rows = {row["message_id"]: row for row in csv.DictReader(stream)}
        self.assertEqual(rows["youtube:c1.r1"]["parent_text"].split()[0], "SLOT")
        self.assertTrue(all(row["segments"] == "" for row in rows.values()))
        self.assertIn("repeated_by_many_accounts", rows["youtube:c3"]["strata"])


if __name__ == "__main__":
    unittest.main()
