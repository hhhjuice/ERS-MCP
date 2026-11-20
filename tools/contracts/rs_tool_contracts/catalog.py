"""Registry identities and environment isolation, independent of tool wire schemas."""
from typing import Literal
from pathlib import PurePosixPath
from pydantic import Field, model_validator, field_validator
from .models import ContractModel


UNIFIED_SERVER_NAME = "ERS"


class ServerRegistration(ContractModel):
    name: str
    environment: str

    @field_validator("environment")
    @classmethod
    def relative(cls, value):
        if not value or PurePosixPath(value).is_absolute() or ".." in value.split("/") or "\\" in value:
            raise ValueError("Environment locations must be repository-relative")
        return value


class RuntimeRegistration(ContractModel):
    kind: Literal["in_process", "mcp"]
    directory: str
    module: str | None = None

    _relative = field_validator("directory")(ServerRegistration.relative.__func__)


class ToolRegistration(ContractModel):
    tool_id: str = Field(pattern=r"^[a-z][a-z0-9]*_[a-z0-9_]+$", max_length=128)
    method_id: str
    runtime_id: str
    category: Literal["basic", "algorithm"]
    physical_types: list[Literal["optical_rgb", "optical_multispectral", "sar_detected", "sar_complex"]] = Field(default_factory=list)
    task_ids: list[str] = Field(default_factory=list)
    element_ids: list[str] = Field(default_factory=list)
    role: str | None = None
    support_level: Literal["full", "partial"] | None = None
    task_support: dict[str, Literal["full", "partial"]] | None = None
    task_support_notes: dict[str, str] | None = None
    label_to_element: dict[str, str] | None = None
    module: str | None = None
    operation: str = "OPERATION"


class Registry(ContractModel):
    schema_version: Literal["4.0"]
    servers: dict[str, ServerRegistration]
    runtimes: dict[str, RuntimeRegistration]
    tools: list[ToolRegistration]

    @model_validator(mode="after")
    def bindings(self):
        if set(self.servers) != {"unified"}:
            raise ValueError("Exactly the unified server must be configured")
        server = self.servers["unified"]
        if server.name == "rs_benchmark_mcp":
            self.servers["unified"] = server.model_copy(update={"name": UNIFIED_SERVER_NAME})
        elif server.name != UNIFIED_SERVER_NAME:
            raise ValueError(f"The unified server must publish as {UNIFIED_SERVER_NAME}")
        names, owners, directories, methods = set(), {}, {}, {}
        for tool in self.tools:
            if tool.tool_id in names:
                raise ValueError("tool_id must be globally unique")
            names.add(tool.tool_id)
            if len(tool.physical_types) != len(set(tool.physical_types)):
                raise ValueError("physical_types must be unique")
            if tool.category != "basic" and tool.role != "model_discovery" and not tool.physical_types:
                raise ValueError("Algorithm tools require physical_types")
            if tool.task_support is not None:
                if set(tool.task_support) != set(tool.task_ids):
                    raise ValueError("task_support must describe every and only registered task")
                if tool.support_level and any(level != tool.support_level for level in tool.task_support.values()):
                    raise ValueError("Overall and per-task support levels disagree")
            notes = tool.task_support_notes or {}
            if not set(notes) <= set(tool.task_ids) or any(not value.strip() for value in notes.values()):
                raise ValueError("Support notes must describe registered tasks with nonempty text")
            partial_tasks = ({task for task, level in (tool.task_support or {}).items() if level == "partial"}
                             | (set(tool.task_ids) if tool.support_level == "partial" else set()))
            if not partial_tasks <= set(notes):
                raise ValueError("Every partially supported task requires a support note")
            if tool.runtime_id not in self.runtimes:
                raise ValueError("Unknown runtime_id")
            runtime = self.runtimes[tool.runtime_id]
            if tool.category != "basic":
                if runtime.kind != "mcp" or not runtime.module:
                    raise ValueError("Model methods require independent MCP runtimes")
                previous = owners.setdefault(tool.runtime_id, tool.method_id)
                if previous != tool.method_id:
                    raise ValueError("Different model methods cannot share one runtime")
                if directories.setdefault(runtime.directory, tool.method_id) != tool.method_id:
                    raise ValueError("Different model methods require different environments")
                if methods.setdefault(tool.method_id, tool.runtime_id) != tool.runtime_id:
                    raise ValueError("A method's tools must share its runtime")
            elif runtime.kind == "in_process" and not tool.module:
                raise ValueError("Basic in-process tools require an installed module")
        return self
