import os
import unittest

from llm_client import LLMSettings, build_llm_client, llm_config_snapshot


class TestLLMClientConfig(unittest.TestCase):
    def test_disabled_without_api_key(self) -> None:
        original = dict(os.environ)
        try:
            os.environ["LLM_ENABLED"] = "false"
            os.environ["LLM_API_KEY"] = ""
            settings = LLMSettings.from_env()
            self.assertFalse(settings.enabled)
            self.assertIsNone(build_llm_client())

            snapshot = llm_config_snapshot()
            self.assertFalse(snapshot["enabled"])
        finally:
            os.environ.clear()
            os.environ.update(original)


if __name__ == "__main__":
    unittest.main()

