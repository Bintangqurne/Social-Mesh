import json
import os
import unittest

os.environ["AUTHOR_HASH_SALT"] = "test-salt"

from threads_parser import extract_threads_records  # noqa: E402


class ThreadsParserTest(unittest.TestCase):
    def test_extracts_only_target_root_and_direct_replies_with_pseudonymous_authors(self):
        payload = {
            "data": {
                "media": {
                    "pk": "100",
                    "code": "ROOT",
                    "caption": {"text": "Isi post"},
                    "like_count": 12,
                    "user": {"pk": "9001", "username": "secret", "is_verified": True},
                    "text_post_app_info": {
                        "is_reply": False,
                        "direct_reply_count": 1,
                        "direct_replies": {
                            "edges": [{
                                "node": {
                                    "posts": {
                                        "edges": [{
                                            "node": {
                                                "pk": "101",
                                                "code": "REPLY",
                                                "caption": {"text": "Isi balasan"},
                                                "user": {"pk": "9002", "username": "also-secret88"},
                                                "text_post_app_info": {
                                                    "is_reply": True,
                                                    "reply_level": 1,
                                                },
                                            }
                                        }]
                                    }
                                }
                            }]
                        },
                    },
                },
                "feedData": {
                    "edges": [{
                        "node": {
                            "pk": "999",
                            "code": "UNRELATED",
                            "caption": {"text": "Post rekomendasi"},
                            "text_post_app_info": {"is_reply": False},
                        }
                    }]
                },
            }
        }
        accounts = {}
        records = extract_threads_records(payload, "https://www.threads.net/@a/post/ROOT", accounts=accounts)
        by_id = {record["id"]: record for record in records}
        self.assertEqual(set(by_id), {"100", "101"})
        self.assertEqual(by_id["100"]["recordType"], "post")
        self.assertEqual(by_id["101"]["recordType"], "reply")
        self.assertEqual(by_id["101"]["replyLevel"], 1)
        self.assertNotIn("999", by_id)
        self.assertEqual(by_id["100"]["sourceUrl"], "https://www.threads.net/@_/post/ROOT")
        self.assertEqual((by_id["100"]["likeCount"], by_id["100"]["replyCount"]), (12, 1))
        self.assertRegex(by_id["100"]["authorKey"], r"^[0-9a-f]{20}$")
        self.assertNotEqual(by_id["100"]["authorKey"], by_id["101"]["authorKey"])
        self.assertEqual(set(accounts), {by_id["100"]["authorKey"], by_id["101"]["authorKey"]})
        self.assertTrue(accounts[by_id["100"]["authorKey"]]["isVerified"])
        self.assertEqual(accounts[by_id["101"]["authorKey"]]["handleTrailingDigits"], 2)
        for stored in (records, list(accounts.values())):
            self.assertNotIn("secret", json.dumps(stored))
            self.assertNotIn("user", json.dumps(stored))
            self.assertNotIn("9001", json.dumps(stored))

    def test_deduplicates_entities(self):
        post = {"pk": "200", "code": "POST", "caption": {"text": "Sama"}}
        records = extract_threads_records(
            {"post": post, "duplicate": post},
            "https://www.threads.net/@a/post/POST",
        )
        self.assertEqual(len(records), 1)

    def test_rejects_unrelated_payload_without_target_root(self):
        payload = {
            "data": {
                "feedData": {
                    "pk": "300",
                    "code": "TARGET",
                    "caption": {"text": "Nama kode sama tetapi hanya feed rekomendasi"},
                    "text_post_app_info": {"is_reply": False},
                }
            }
        }
        records = extract_threads_records(payload, "https://www.threads.net/@a/post/TARGET")
        self.assertEqual(records, [])

    def test_extracts_only_direct_replies_from_expanded_reply_response(self):
        payload = {
            "data": {
                "media": {
                    "pk": "200",
                    "code": "EXPANDED_REPLY",
                    "caption": {"text": "Reply yang sedang dibuka"},
                    "text_post_app_info": {
                        "is_reply": True,
                        "direct_replies": {
                            "edges": [{
                                "node": {
                                    "posts": {
                                        "edges": [{
                                            "node": {
                                                "pk": "201",
                                                "code": "NESTED_REPLY",
                                                "caption": {"text": "Balasan bertingkat"},
                                                "text_post_app_info": {
                                                    "is_reply": True,
                                                    "reply_level": 2,
                                                },
                                            }
                                        }]
                                    }
                                }
                            }]
                        },
                    },
                }
            }
        }
        records = extract_threads_records(payload, "https://www.threads.com/@a/post/ROOT")
        self.assertEqual([record["id"] for record in records], ["201"])
        self.assertEqual(records[0]["replyLevel"], 2)

    def test_accepts_explicit_target_code_for_a_share_source(self):
        payload = {
            "data": {
                "media": {
                    "pk": "400",
                    "code": "ROOT_FROM_SHARE",
                    "caption": {"text": "Post share"},
                    "text_post_app_info": {"is_reply": False},
                }
            }
        }
        records = extract_threads_records(
            payload,
            "https://www.threads.com/share/SHARE_TOKEN",
            target_code="ROOT_FROM_SHARE",
        )
        self.assertEqual(records[0]["id"], "400")


if __name__ == "__main__":
    unittest.main()
