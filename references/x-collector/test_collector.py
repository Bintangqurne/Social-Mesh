import unittest

from collector import normalize_account, parse_target


class CollectorInputTest(unittest.TestCase):
    def test_normalizes_account_handle(self):
        self.assertEqual(normalize_account(" @menuembegejelek "), "menuembegejelek")

    def test_rejects_non_handle_account(self):
        with self.assertRaises(ValueError):
            normalize_account("https://x.com/menuembegejelek")

    def test_reads_account_and_post_id_from_url(self):
        self.assertEqual(parse_target("https://x.com/menuembegejelek/status/2100878369357533305"), ("menuembegejelek", "2100878369357533305"))
