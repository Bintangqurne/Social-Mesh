import unittest

import review_communities as review


def community(**values):
    row = {"co_text_links": "0", "co_thread_links": "5", "same_week_share": "", "default_avatar_share": "", "median_followers": ""}
    row.update(values)
    return row


class ReviewCommunitiesTest(unittest.TestCase):
    def test_links_point_to_the_post(self):
        self.assertEqual(review.link("x:123"), "https://x.com/i/status/123")
        self.assertEqual(review.link("youtube:abc"), "https://youtu.be/abc")
        self.assertEqual(review.link("threads:C--AX"), "https://www.threads.net/@_/post/C--AX")

    def test_guess_reads_the_dominant_link_and_uniformity(self):
        labels = {"JUDOL_PROMO": 0}
        self.assertEqual(review.guess(community(), labels, 10), "membalas post yang sama bersamaan")
        self.assertTrue(review.guess(community(co_text_links="9"), labels, 10).startswith("salin-tempel"))
        made_together = review.guess(community(same_week_share="0.9", median_followers="3"), labels, 10)
        self.assertIn("akun dibuat di minggu yang sama", made_together)
        self.assertIn("follower sangat sedikit", made_together)
        self.assertTrue(review.guess(community(), {"JUDOL_PROMO": 5}, 10).startswith("spam judol"))

    def test_picks_largest_then_uniform_without_duplicates(self):
        rows = [{"community_id": f"c{i}", "size": str(10 - i), "same_week_share": "1.0" if i in (1, 5) else "0.1"} for i in range(8)]
        picked = [row["community_id"] for row in review.pick(rows, top=2, uniform=5)]
        self.assertEqual(picked, ["c0", "c1", "c5"])


if __name__ == "__main__":
    unittest.main()
