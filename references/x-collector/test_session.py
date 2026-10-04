import unittest

from session import required_cookies


class SessionTest(unittest.TestCase):
    def test_keeps_only_twikit_authentication_cookies(self):
        cookies = [
            {"name": "auth_token", "value": "secret"},
            {"name": "ct0", "value": "csrf"},
            {"name": "guest_id", "value": "not-needed"},
        ]
        self.assertEqual(required_cookies(cookies), {"auth_token": "secret", "ct0": "csrf"})


if __name__ == "__main__":
    unittest.main()
