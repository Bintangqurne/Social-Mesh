import json
import os
import unittest

os.environ["AUTHOR_HASH_SALT"] = "test-salt"

from collector import account_features, normalize_account, parse_target, record, user_result  # noqa: E402


def tweet(user_id="42", handle="slotgacor88", in_reply_to=None):
    return {
        "rest_id": "900",
        "source": '<a href="https://mobile.twitter.com" rel="nofollow">Twitter for Android</a>',
        "core": {"user_results": {"result": {
            "rest_id": user_id,
            "is_blue_verified": False,
            "legacy": {
                "screen_name": handle,
                "name": "Nama Rahasia",
                "created_at": "Mon Jun 01 00:00:00 +0000 2026",
                "followers_count": 3,
                "friends_count": 250,
                "statuses_count": 12,
                "default_profile_image": True,
                "description": "Bio pribadi rahasia",
                "entities": {"url": {"urls": [{"expanded_url": "https://www.example.invalid/daftar"}]}},
            },
        }}},
        "legacy": {
            "full_text": "isi balasan",
            "created_at": "Thu Jun 11 12:00:00 +0000 2026",
            "conversation_id_str": "800",
            "in_reply_to_user_id_str": in_reply_to,
            "entities": {"user_mentions": [{"id_str": "7", "screen_name": "disebut_rahasia"}]},
        },
    }


class CollectorInputTest(unittest.TestCase):
    def test_normalizes_account_handle(self):
        self.assertEqual(normalize_account(" @menuembegejelek "), "menuembegejelek")

    def test_rejects_non_handle_account(self):
        with self.assertRaises(ValueError):
            normalize_account("https://x.com/menuembegejelek")

    def test_reads_account_and_post_id_from_url(self):
        self.assertEqual(parse_target("https://x.com/menuembegejelek/status/2100878369357533305"), ("menuembegejelek", "2100878369357533305"))


class CurrentXShapeTest(unittest.TestCase):
    def test_reads_counts_from_the_current_response_layout(self):
        user = {"rest_id": "5", "core": {"screen_name": "akunbaru", "created_at": "Mon Jun 01 00:00:00 +0000 2026"},
                "relationship_counts": {"followers": 244, "following": 121}, "tweet_counts": {"tweets": 37, "media_tweets": 21},
                "action_counts": {"favorites_count": 20}, "avatar": {"image_url": "https://x/default_profile_images/a.png"},
                "website": {"url": "https://www.example.invalid/x"}, "privacy": {"protected": False}}
        features = account_features(user)
        self.assertEqual((features["followersCount"], features["followingCount"], features["postsCount"], features["mediaCount"], features["likesCount"]), (244, 121, 37, 21, 20))
        self.assertTrue(features["hasDefaultAvatar"])
        self.assertEqual(features["bioUrlDomain"], "example.invalid")


class AuthorPseudonymTest(unittest.TestCase):
    def test_record_links_author_without_storing_identity(self):
        row = record(tweet(in_reply_to="7"), "comment", "800")
        self.assertRegex(row["authorKey"], r"^[0-9a-f]{20}$")
        self.assertEqual(row["accountAgeDaysAtPost"], 10)
        self.assertEqual(row["conversationId"], "800")
        self.assertEqual(row["clientSource"], "Twitter for Android")
        self.assertEqual(row["mentionKeys"], [row["inReplyToAuthorKey"]])
        self.assertNotEqual(row["authorKey"], row["inReplyToAuthorKey"])
        serialized = json.dumps(row)
        for secret in ("slotgacor88", "Nama Rahasia", "disebut_rahasia"):
            self.assertNotIn(secret, serialized)

    def test_same_account_always_receives_the_same_key(self):
        first = record(tweet(), "comment", "800")["authorKey"]
        # Same fixture as tests/author-key.test.ts, so both languages agree.
        self.assertEqual(first, "4676bbcd16576efc3a18")
        self.assertEqual(first, record(tweet(handle="renamed"), "comment", "800")["authorKey"])
        self.assertNotEqual(first, record(tweet(user_id="43"), "comment", "800")["authorKey"])

    def test_account_features_keep_shape_but_not_identity(self):
        features = account_features(user_result(tweet()))
        self.assertEqual(features["accountCreatedAt"], "2026-06-01T00:00:00Z")
        self.assertEqual((features["followersCount"], features["followingCount"], features["postsCount"]), (3, 250, 12))
        self.assertTrue(features["hasDefaultAvatar"])
        self.assertTrue(features["handleHasBrandPattern"])
        self.assertEqual((features["handleLength"], features["handleTrailingDigits"]), (11, 2))
        self.assertEqual((features["hasBio"], features["bioUrlDomain"]), (True, "example.invalid"))
        serialized = json.dumps(features)
        for secret in ("slotgacor88", "Nama Rahasia", "Bio pribadi"):
            self.assertNotIn(secret, serialized)

    def test_account_without_id_is_skipped(self):
        self.assertIsNone(account_features({}))
