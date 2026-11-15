"""Server-published guidance texts live in <repo>/resources and are read per call."""
from mcp.types import (GetPromptResult, ListPromptsResult, Prompt,
                       PromptMessage, TextContent)
from rs_tool_contracts.paths import project_root

from .input_protocol import resource_path

PROMPT_NAME = "rs_data_analysis_guide"
_INSTRUCTIONS = "instructions.md"
_GUIDE = "rs_data_analysis_guide.md"


def _read(repo, filename):
    path = resource_path(repo, filename)
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError as error:
        raise ValueError(f"Prompt file is unreadable: resources/{filename}") from error
    if not text:
        raise ValueError(f"Prompt file is empty: resources/{filename}")
    return text


def instructions(repo=None):
    return _read(repo or project_root(), _INSTRUCTIONS)


def guide(repo=None):
    return _read(repo or project_root(), _GUIDE)


def list_prompts_result():
    return ListPromptsResult(prompts=[Prompt(
        name=PROMPT_NAME, title="遥感数据分析流程指引",
        description="输入数据类型判断、全要素提取、细粒度任务规划、工具选择与执行、结果汇总的通用流程与证据纪律。")])


def get_prompt_result(name, repo=None):
    if name != PROMPT_NAME:
        raise ValueError(f"Unknown prompt: {name}")
    return GetPromptResult(messages=[PromptMessage(
        role="user", content=TextContent(type="text", text=guide(repo)))])
