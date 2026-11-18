# 仓库贡献指南

## 项目结构

- `mcp_server/rs_benchmark_mcp/` 实现统一的 stdio 网关。客户端配置生成和 Schema 导出脚本位于 `mcp_server/scripts/`。
- `tools/BasicOperations/`、`tools/GeneralPerception/` 和 `tools/SpecialAnalysis/` 存放各工具的后端实现。`tools/contracts/` 提供共享的请求与响应类型，`tools/registry.json` 登记工具及其运行时。
- `resources/` 存放公开目录、提示词和结果 Schema。`schemas/` 定义目录及数据集格式，`scripts/` 存放维护校验脚本，`RS-Weights/` 存放部署清单和已冻结的辅助资产。

## 环境配置与本地开发

在仓库根目录执行以下命令。

- `uv sync --project mcp_server --frozen` 按锁文件安装网关的 Python 3.11 环境。各后端使用独立环境，按各自的 README 和锁文件配置。
- `mcp_server/.venv/bin/python mcp_server/scripts/client_config.py --format json` 生成客户端配置。需要 TOML 格式时使用 `--format toml`。
- `bash mcp_server/run.sh` 在前台启动网关，供 stdio 调试。完整启动所需的后端环境和部署资产见[网关 README](mcp_server/README.md)。
- 创建 `RS-Dataset/data/` 和 `RS-Dataset/outputs/` 作为默认资产目录。需要自定义目录时，将 `mcp_server/roots.example.toml` 复制为 `mcp_server/roots.local.toml`，再修改路径。将本地配置、数据集和模型二进制文件留在本地。

## 代码风格

Python 代码使用 4 个空格缩进。函数和模块使用 `snake_case`，类使用 `PascalCase`。沿用现有代码的格式，保留 `RoofMapNet` 等方法目录的命名。复用共享的 Pydantic 契约，修改工具接口时同步更新注册表条目、公开 Schema 和测试。

## 测试

测试文件命名为 `test_*.py`，测试函数或方法命名为 `test_*`。按各方法的 README，在对应后端环境中运行测试。仓库未设置覆盖率阈值。

- `mcp_server/.venv/bin/python -m pytest tools/contracts/tests mcp_server/tests -q -p no:cacheprovider` 检查共享契约和网关行为。公开 MCP 接口的集成测试需要已注册的后端环境。
- `uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -v` 运行维护脚本的回归测试。
- `uv run scripts/validate_benchmark_catalogs.py` 校验公开目录和注册表中的引用。

## 提交与拉取请求

提交标题应简短，以动词说明改动，例如 `docs: design independent RS-MCP migration` 或 `test(mcp): align lifecycle fixtures with registry contract`。在拉取请求中概述改动，链接相关 Issue，并列出验证命令和结果。涉及推理的改动还应记录验证所用的模型资产和设备。

## 智能体指令

<!-- codebase-memory-mcp:start -->
探索代码库结构时，使用已安装的 `codebase-memory` 技能。
<!-- codebase-memory-mcp:end -->
