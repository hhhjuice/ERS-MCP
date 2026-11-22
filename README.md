# ERS-MCP

Everything Remote Sensing 是一个统一的遥感 MCP 服务，服务标识为 `everything-remote-sensing`。它通过 stdio 或 Streamable HTTP 发布 **37 个工具**，包括 12 项基础操作、18 项算法执行接口和 7 项模型查询接口。服务管理 18 个算法方法的 19 个后端运行时，公共响应契约版本为 4.0。

本仓库迁移自 `hhhjuice/RS-BenchMark@64d9f62dd4096b4bf57dc130a24ded34940c32ef`。迁移保留原有相对路径、公开接口、资源、Schema、锁文件和测试，不包含前向运行与离线评分系统。

## 目录

- `mcp_server/`：统一 MCP 网关、客户端配置生成器和接口测试。
- `tools/` 按[基础操作](tools/BasicOperations/)和[遥感算法工具](tools/RemoteSensingAlgorithms/)管理后端，另含共享契约及工具注册表。[工具清单](tools/README.md)
- `resources/`：服务提示词、公共任务/要素目录和结果 Schema。
- `schemas/`：公共目录及数据组织 Schema。
- `RS-Weights/`：模型部署清单和少量已跟踪的冻结统计资产；不包含模型二进制。
- `scripts/`：目录、权重及工具验收维护脚本。

## 快速接入

在仓库根目录安装网关，创建默认资产目录，并查看可安装的后端。

```bash
uv sync --project mcp_server --frozen
mkdir -p RS-Data/data RS-Data/outputs
bash mcp_server/run.sh --list-runtimes
```

默认部署会启动清单中的全部 19 个后端，发布 37 个工具。各后端使用独立的冻结环境，完整部署步骤和原生组件要求见[网关安装说明](mcp_server/README.md#安装)。

如只需基础操作，安装基础后端，并在本机配置文件 `mcp_server/roots.local.toml` 中加入以下设置。这个部署发布 12 个工具，使用 CPU。

```bash
uv sync --project tools/BasicOperations --frozen
```

```toml
[gateway]
runtimes = ["basic_shared"]
```

生成客户端配置后，将输出保存到客户端并重启。通用客户端用 JSON，RS-Harness 用 TOML。

```bash
mcp_server/.venv/bin/python mcp_server/scripts/client_config.py --format json
mcp_server/.venv/bin/python mcp_server/scripts/client_config.py --format toml
```

自定义数据和输出目录时，参考[配置模板](mcp_server/roots.example.toml)中的 `[paths]`。本机配置由 Git 忽略。[路径解析和环境覆盖规则](mcp_server/README.md#配置资产目录)

远程客户端使用 Streamable HTTP。在服务器上运行以下命令，客户端连接 `http://127.0.0.1:8000/mcp`（回环地址可通过 SSH 转发访问）。客户端可上传本地影像，直接使用现有遥感工具，再下载完整产物。[远程接入和文件传输示例](mcp_server/README.md#streamable-http-与远程文件传输)

```bash
bash mcp_server/run.sh --transport streamable-http
```

## 校验

```bash
uv run scripts/validate_benchmark_catalogs.py
uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -v
mcp_server/.venv/bin/python -m pytest tools/contracts/tests mcp_server/tests -q -p no:cacheprovider
```

基础工具还提供独立迁移验收，覆盖离线环境重建、只读 Schema 评测和真实 stdio 调用：

```bash
tools/BasicOperations/.venv/bin/python \
  tools/BasicOperations/tests/acceptance/validate_relocation.py \
  --work-dir RS-Data/outputs/ers-mcp-relocation \
  --uv-cache "$(uv cache dir)" \
  --report RS-Data/outputs/ers-mcp-relocation-report.json
```

按实际部署情况校验模型资产：

```bash
mcp_server/.venv/bin/python scripts/validate_tool_weights.py
```

## 部署边界

- 模型二进制不随源码仓库分发，须按 `RS-Weights/` 中各方法清单单独部署；缺失权重不代表源码缺失。
- 契约测试、基础工具迁移验收、完整 37 工具启动、真实权重推理和模型精度是不同验证层级，不得相互替代。
- 原生 wheel、扩展、Python 版本和设备要求以各方法 README、锁文件及 `build-info/` 为准。
- `docs/` 中的历史设计和验收记录只提供来源上下文，不构成本仓库当前版本的验证结论。
