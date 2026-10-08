import unittest

from collector import normalize_post_url, normalize_threads_url, root_media_code, should_skip


class CollectorTest(unittest.TestCase):
    def test_normalizes_old_and_current_hosts_to_current_threads_domain(self):
        expected = "https://www.threads.com/@account/post/ABC123"
        self.assertEqual(
            normalize_post_url("https://www.threads.net/@account/post/ABC123?x=1"),
            expected,
        )
        self.assertEqual(
            normalize_post_url("https://www.threads.com/@account/post/ABC123/"),
            expected,
        )

    def test_accepts_and_canonicalizes_share_urls(self):
        self.assertEqual(
            normalize_threads_url("https://www.threads.net/share/ABC_123/?share=1"),
            "https://www.threads.com/share/ABC_123",
        )

    def test_skips_finished_posts_and_stops_retrying_repeated_failures(self):
        self.assertFalse(should_skip(None, False))
        self.assertTrue(should_skip({"status": "COMPLETED"}, False))
        self.assertFalse(should_skip({"status": "COMPLETED"}, True))
        # A failure recorded before attempts were counted gets one more try.
        self.assertFalse(should_skip({"status": "FAILED"}, False))
        self.assertTrue(should_skip({"status": "FAILED", "attempts": 2}, False))
        self.assertFalse(should_skip({"status": "FAILED", "attempts": 2}, True))

    def test_reads_only_a_non_reply_root_code_from_detail_payload(self):
        payload = {
            "data": {
                "media": {
                    "code": "ROOT_CODE",
                    "user": {"username": "must-not-be-returned"},
                    "text_post_app_info": {"is_reply": False},
                },
                "feedData": {"code": "UNRELATED"},
            }
        }
        self.assertEqual(root_media_code(payload), "ROOT_CODE")
        payload["data"]["media"]["text_post_app_info"]["is_reply"] = True
        self.assertIsNone(root_media_code(payload))


if __name__ == "__main__":
    unittest.main()
