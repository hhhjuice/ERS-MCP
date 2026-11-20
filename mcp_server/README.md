# ERS MCP 服务

统一服务 `ERS`（Everything Remote Sensing）使用 stdio 和公共响应契约 **4.0**。完整部署包含 12 个基础操作、18 个算法执行接口和 7 个模型查询接口。网关按部署配置启动受管后端，并在全部选中的后端就绪后提供服务。

服务同时发布 `rs_data_analysis_guide` 提示词、公共目录和结果 Schema。客户端启动服务，无需预先运行 `run.sh`。

独立 MCP 发布当前 `structured-input-v3` 及 `asset-discovery-v1` 指引。批次由前向入口注入 `RS_FORWARD_CASE_ID`、`RS_BENCHMARK_INPUT_PROTOCOL` 和两个 `RS_BENCHMARK_RESULT_SCHEMA_ID`、`RS_BENCHMARK_RESULT_SCHEMA_SHA256` 登记变量；缺/旧登记拒绝，哈希漂移是维护错误。历史资源只作归档，不再路由。资源按 UTF-8 原始字节发布；公共任务与要素目录不随协议切换。

## 安装

在仓库根目录安装网关，然后列出注册表中的运行时 ID、项目目录和工具数。查看清单只需网关环境。

```bash
uv sync --project mcp_server --frozen
bash mcp_server/run.sh --list-runtimes
```

按清单中的目录安装要启用的后端。以下命令安装共享基础后端。

```bash
uv sync --project tools/BasicOperations --frozen
```

完整部署需要安装全部后端。在 Linux 上可以直接用清单中的目录执行同步。

```bash
set -o pipefail
bash mcp_server/run.sh --list-runtimes | tail -n +2 | cut -f2 | xargs -r -d '\n' -n1 uv sync --frozen --project
```

从旧布局升级时，在 `tools/RemoteSensingAlgorithms/<方法名>/` 准备各方法所需的原生组件，并按新路径同步环境。已有 `gateway.runtimes` 配置可继续使用原运行时 ID。

使用 `--registry` 指定自定义注册表时，把顶层 `schema_version` 从 `3.0` 改为 `4.0`，仅包含基础工具的清单也需要更新版本号。基础工具继续使用 `basic`。将算法条目的 `perception` 和 `analysis` 分类改为 `algorithm`，并把相应运行时的 `directory` 改为新方法路径。

每个方法的 `pyproject.toml` 和 `uv.lock` 定义 Python 与依赖版本。算法权重和冻结统计量按部署清单准备，完整安装后可用 `mcp_server/.venv/bin/python scripts/validate_tool_weights.py` 检查资产。部分方法还需要适配的原生组件。[权重部署清单](../RS-Weights/README.md) · [DRNet 安装](../tools/RemoteSensingAlgorithms/DRNet/README.md) · [SGG-ToolKit 引擎构建](../tools/RemoteSensingAlgorithms/SGGToolkit/README.md#引擎环境构建)

## 选择后端

省略 `gateway.runtimes` 时使用全量配置。轻量部署在 `mcp_server/roots.local.toml` 中列出要启用的运行时 ID，例如只发布 12 个基础工具。

```toml
[gateway]
runtimes = ["basic_shared"]
```

配置支持一个或多个 ID。空列表、重复、未知或没有绑定工具的 ID 会导致配置错误。选中后端启动失败时，可在客户端的 stderr 日志中查看对应的运行时和原因。修改配置后重启服务。提示词和三项公共资源在两个部署模式中均可用。

## 配置资产目录

直接启动服务或生成客户端配置时，默认使用仓库下的 `RS-Dataset/data/` 和 `RS-Dataset/outputs/`；路径根据仓库根解析，不依赖启动目录：

```bash
mkdir -p RS-Dataset/data RS-Dataset/outputs
```

首次创建本机配置时可复制模板。如果已经配置了后端，直接编辑现有文件的 `[paths]` 段。

```bash
cp mcp_server/roots.example.toml mcp_server/roots.local.toml
```

编辑 `[paths]` 中的 `data_root`、`output_root`。相对路径以 TOML 所在目录为基准；指定自定义 `data_root` 而省略 `output_root` 时，使用该数据根下的 `tool-results/`。本机配置已被 Git 忽略。

手动启动和客户端配置生成器均优先使用 `--config`（相对当前工作目录），其次使用 `RS_BENCHMARK_CONFIG`（相对仓库根），最后查找 `mcp_server/roots.local.toml`。`RS_BENCHMARK_ROOT` 可指定部署仓库。`RS_BENCHMARK_DATA_ROOT` 和 `RS_BENCHMARK_OUTPUT_ROOT` 覆盖 TOML 中的值，其中的相对路径以配置目录为基准，没有配置文件时以仓库根为基准。

## 配置客户端

从旧版升级时，先按上文同步网关和基础工具环境，再重新生成配置，用 `ERS` 服务条目替换旧条目。已有的 `schema_version = "4.0"` 自定义注册表仍可读取，网关会统一发布为 `ERS`。

通用客户端：

```bash
mcp_server/.venv/bin/python mcp_server/scripts/client_config.py --format json
```

将完整 JSON 写入客户端 MCP 配置并重启客户端。建议超时为 **660 秒**。

RS-Harness：

```bash
mcp_server/.venv/bin/python mcp_server/scripts/client_config.py --format toml
```

将输出合并到 RS-Harness 的 `.agents/config.toml`，保留已有模型配置；已有 `[mcp]` 时合并到原表并设置 `timeout_s = 660`。然后在 RS-Harness 根目录验证：

```bash
uv run --frozen rsh list-mcp
uv run --frozen rsh --workdir ./workdir
```

`list-mcp` 应显示 `ERS` 服务，默认 37 个工具，示例基础部署 12 个。仓库位置或环境覆盖项改变后重新生成配置；仅修改 `roots.local.toml` 时重启客户端。生成内容含本机路径，不提交到仓库。

## 手动启动

仅调试时在仓库根目录运行：

```bash
bash mcp_server/run.sh
```

服务通过 stdio 通信并占用前台终端，按 Ctrl+C 停止。手动启动不读取生成的客户端配置，可显式传入 `--config mcp_server/roots.local.toml`。

## 资源与部署

- 提示词与服务 instructions 位于仓库根 `resources/`；内容不得包含工具路由、任务编号或数据集名称。
- `rs://catalogs/task-set`、`rs://catalogs/global-element-list`、`rs://schemas/data-analysis-result` 实时读取 `resources/` 中对应文件，Agent 每次分析必读。
- 网关不发布数据集资源目录；每次分析使用独立会话、工作区和数据根。
- 审计记录 `tools/call`、`prompts/get` 和 `resources/read`。`RS_TOOL_AUDIT_ROOT` 保存方法设备与权重记录，`RS_MCP_AUDIT_ROOT` 保存网关完整请求与响应；审计目录必须位于智能体工作区及可读资产根之外。
- 公开请求仅含操作参数。部署参数使用 `RS_TOOL_DEVICE`、`RS_TOOL_PREVIEW_LIMIT`、`RS_TOOL_BATCH_SIZE`、`RS_TOOL_MAX_MEMORY_MB`，输出目录由资产根配置。
- 公共响应使用 `schema_version=4.0`。各工具独立声明 `tool_version`，可通过 `tools/list` 的输出 Schema 或仓库快照查询。[工具 Schema](../tools/contracts/schemas/)

## 维护与验收

修改工具归属或新增后端时，更新[注册表](../tools/registry.json)。网关中的 `server.py` 绑定 MCP 请求，`gateway.py` 选择运行时并路由工具，`backend.py` 负责子进程握手、调用队列、重连与关闭。[网关源码](ers_mcp/) · [共享契约与资产路径](../tools/contracts/README.md)

```bash
mcp_server/.venv/bin/python -m pytest tools/contracts/tests mcp_server/tests -q
```

这组测试覆盖共享契约、网关生命周期和真实 stdio 公开接口。完整验收需要准备全部已注册后端。仅安装基础后端时可以单独验证手动启动和两种客户端绑定。

```bash
mcp_server/.venv/bin/python -m pytest mcp_server/tests/test_public_mcp.py -k basic_deployment -q
```

修改公开工具定义后，从实际后端重新导出快照。该命令默认使用完整注册表，`[gateway].runtimes` 仅用于服务部署。

```bash
mcp_server/.venv/bin/python mcp_server/scripts/export_schemas.py
```

模型权重推理和精度有各自的验收条件。原项目的部署和设备记录可查阅[历史合并验证](../docs/候选方法复现结果记录/pr9-merge-2026-11-11/README.md)。
