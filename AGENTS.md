# 仓库贡献指南

## 项目结构

- `mcp_server/ers_mcp/` 实现支持 stdio 和 Streamable HTTP 的统一网关。客户端配置生成和 Schema 导出脚本位于 `mcp_server/scripts/`。
- `tools/BasicOperations/` 存放基础操作，`tools/RemoteSensingAlgorithms/` 按方法存放遥感算法工具。`tools/contracts/` 提供共享的请求与响应类型，`tools/registry.json` 登记工具及其运行时。
- `scripts/` 存放权重校验与工具验收脚本，`RS-Weights/` 存放部署清单和已冻结的辅助资产。

## 环境配置与本地开发

在仓库根目录执行以下命令。

- `uv sync --project mcp_server --frozen` 按锁文件安装网关的 Python 3.11 环境。各后端使用独立环境，按各自的 README 和锁文件配置。
- `mcp_server/.venv/bin/python mcp_server/scripts/client_config.py --format json` 生成通用 MCP 客户端配置（支持 `--transport stdio` 与 `--transport streamable-http`）。
- `bash mcp_server/run.sh` 在前台启动网关，供 stdio 调试。完整启动所需的后端环境和部署资产见[网关 README](mcp_server/README.md)。
- 创建 `RS-Data/data/` 和 `RS-Data/outputs/` 作为默认资产目录。需要自定义目录时，将 `mcp_server/roots.example.toml` 复制为 `mcp_server/roots.local.toml`，再修改路径。将本地配置、数据集和模型二进制文件留在本地。

## 远端部署与验证（H100）

- **职责分工与路径**：源码仅在 Mac 本地修改，并通过 GitHub 远程管理；部署、验证、完整测试与服务运行在 H100 服务器的 `/home/heguozhen/Workspace/ERS-MCP` 目录进行。
- **SSH 连接与权限**：通过 `~/.ssh/config` 中已配置免密登录的别名 `ssh H100` 连接服务器。智能体可在 H100 上自主执行代码拉取、同步、测试与启停/重启服务，无需额外确认。
- **代码同步**：开发调试阶段允许临时将 Mac 修改同步到 H100 验证（例如使用 `rsync` 或推送临时分支后在远端拉取）；定稿后统一在 Mac 整理提交并推送到 GitHub，再在 H100 拉取同步。使用 `rsync` 时避免覆盖或删除远端本地的 `.venv/`、`RS-Data/`、`RS-Weights/` 与 `mcp_server/roots.local.toml`。
- **服务启动**：在 H100 仓库根目录使用 Streamable HTTP 启动服务，绑定 `192.168.188.3:65530`（MCP 端点为 `http://192.168.188.3:65530/mcp`）：`bash mcp_server/run.sh --transport streamable-http --host 192.168.188.3 --port 65530`。

## 代码风格

Python 代码使用 4 个空格缩进。函数和模块使用 `snake_case`，类使用 `PascalCase`。沿用现有代码的格式，保留 `RoofMapNet` 等方法目录的命名。复用共享的 Pydantic 契约，修改工具接口时同步更新注册表条目、公开 Schema 和测试。

## 测试

测试文件命名为 `test_*.py`，测试函数或方法命名为 `test_*`。按各方法的 README，在对应后端环境中运行测试。仓库未设置覆盖率阈值。

- `mcp_server/.venv/bin/python -m pytest tools/contracts/tests mcp_server/tests -q -p no:cacheprovider` 检查共享契约和网关行为。公开 MCP 接口的集成测试需要已注册的后端环境。
- `uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -v` 运行维护脚本的回归测试。

## 提交与拉取请求

提交标题应简短，以动词说明改动，例如 `docs: document ERS-MCP deployment` 或 `test(mcp): align lifecycle fixtures with registry contract`。在拉取请求中概述改动，链接相关 Issue，并列出验证命令和结果。涉及推理的改动还应记录验证所用的模型资产和设备。

## 智能体指令

<!-- codebase-memory-mcp:start -->
探索代码库结构时，使用已安装的 `codebase-memory` 技能。
<!-- codebase-memory-mcp:end -->
