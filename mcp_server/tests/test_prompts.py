import re

import pytest

from ers_mcp import prompts
from rs_tool_contracts.paths import project_root

FORBIDDEN_SUBSTRINGS = (
    "fgsc", "fair1m", "rs-data/", "rs-dataset", "packages.json", "crowdai", "roofmapset",
    "rs_basic_mcp", "rs_perception_mcp", "rs_analysis_mcp", "/home/", "/file/",
    "polyworld", "p2net", "drnet", "roofmapnet", "asd_detect",
)
FORBIDDEN_PATTERNS = (re.compile(r"\bt\d{2}\b", re.IGNORECASE),)


def assert_prompt_hygiene(text):
    """Published guidance stays mode-neutral: no datasets, task ids or tool routing."""
    lowered = text.lower()
    for source in FORBIDDEN_SUBSTRINGS:
        assert source not in lowered, f"Prompt leaks {source}"
    for pattern in FORBIDDEN_PATTERNS:
        assert not pattern.search(text), f"Prompt leaks {pattern.pattern}"


def test_prompt_listing_and_retrieval():
    listed = prompts.list_prompts_result().prompts
    assert [prompt.name for prompt in listed] == [prompts.PROMPT_NAME]
    retrieved = prompts.get_prompt_result(prompts.PROMPT_NAME)
    assert retrieved.messages[0].role == "user"
    assert retrieved.messages[0].content.text == prompts.guide()


def test_guide_contains_result_contract_requirements():
    text = prompts.guide()
    for required in ("rs://schemas/data-analysis-result", "data/", "outputs/forward-result.json",
                     "partial", "artifacts", "next_offset", "connect_mcp"):
        assert required in text
    for removed in ("evidence", "coverage", "limitations", "summary", "class_path", "acquisition_time"):
        assert removed not in text
    assert "list_tools" not in text
    assert "input.json" not in text


def test_unknown_prompt_is_rejected():
    with pytest.raises(ValueError, match="Unknown prompt"):
        prompts.get_prompt_result("other")


def test_missing_or_empty_prompt_files_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="unreadable"):
        prompts.instructions(tmp_path)
    with pytest.raises(ValueError, match="unreadable"):
        prompts.guide(tmp_path)
    (tmp_path / "resources").mkdir()
    (tmp_path / "resources" / "instructions.md").write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        prompts.instructions(tmp_path)


def test_published_prompt_texts_are_mode_neutral():
    assert_prompt_hygiene(prompts.instructions())
    assert_prompt_hygiene(prompts.guide())


def test_server_instructions_announce_the_unified_entry():
    instructions = prompts.instructions(project_root())
    assert "everything-remote-sensing" in instructions
    assert "connect_mcp" in instructions
    assert "get_mcp_prompt" in instructions
    assert "next_offset" in instructions
    assert "list_tools" not in instructions
