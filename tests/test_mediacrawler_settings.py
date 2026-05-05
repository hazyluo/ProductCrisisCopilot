import os
import unittest
from unittest.mock import patch

from plugins.mediacrawler.settings import get_db_settings


class TestMediaCrawlerSettings(unittest.TestCase):
    def tearDown(self) -> None:
        get_db_settings.cache_clear()

    def test_from_env_parses_and_encodes(self) -> None:
        with patch.dict(
            os.environ,
            {
                "MYSQL_DB_HOST": "db.local",
                "MYSQL_DB_PORT": "3307",
                "MYSQL_DB_USER": "user@name",
                "MYSQL_DB_PWD": "p@ss:word",
                "MYSQL_DB_NAME": "media crawler",
            },
            clear=False,
        ):
            get_db_settings.cache_clear()
            settings = get_db_settings()
            self.assertEqual(settings.host, "db.local")
            self.assertEqual(settings.port, 3307)
            self.assertIn("user%40name", settings.connection_url)
            self.assertIn("p%40ss%3Aword", settings.connection_url)
            self.assertIn("/media+crawler?", settings.connection_url)

    def test_invalid_port_falls_back_to_default(self) -> None:
        with patch.dict(os.environ, {"MYSQL_DB_PORT": "not-a-number"}, clear=False):
            get_db_settings.cache_clear()
            settings = get_db_settings()
            self.assertEqual(settings.port, 3306)


if __name__ == "__main__":
    unittest.main()
