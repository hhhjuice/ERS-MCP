"""Acceptance input preparation must cover exactly the registered inference tools."""
import json
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


class AcceptanceConfigurationTests(unittest.TestCase):
    def test_every_registered_inference_tool_has_a_named_configuration(self):
        from scripts.prepare_algorithm_acceptance_inputs import CONFIGURATION_TOOLS

        registry = json.loads((REPOSITORY_ROOT / "tools/registry.json").read_text())
        inference = {tool["tool_id"] for tool in registry["tools"]
                     if tool["category"] == "algorithm" and tool.get("role") != "model_discovery"}
        self.assertEqual(len(CONFIGURATION_TOOLS), len(set(CONFIGURATION_TOOLS)))
        self.assertEqual(set(CONFIGURATION_TOOLS.values()), inference)


if __name__ == "__main__":
    unittest.main()
