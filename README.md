# RS-MCP

RS-BenchMark 遥感 MCP 服务的独立源码仓库。统一服务 `rs_benchmark_mcp` 通过 stdio 发布 **37 个工具**：12 项基础操作、18 项算法执行接口和 7 项模型查询接口，管理 18 个算法方法的 19 个后端运行时，公共响应契约版本为 4.0。

本仓库迁移自 `hhhjuice/RS-BenchMark@64d9f62dd4096b4bf57dc130a24ded34940c32ef`。迁移保留原有相对路径、公开接口、资源、Schema、锁文件和测试，不包含前向运行与离线评分系统。

## 目录

- `mcp_server/`：统一 MCP 网关、客户端配置生成器和接口测试。
- `tools/`：基础操作、通用感知、专项分析、共享契约及工具注册表。
- `resources/`：服务提示词、公共任务/要素目录和结果 Schema。
- `schemas/`：公共目录及数据组织 Schema。
- `RS-Weights/`：模型部署清单和少量已跟踪的冻结统计资产；不包含模型二进制。
- `scripts/`：目录、权重及工具验收维护脚本。

## 安装

安装 `uv`，然后在仓库根目录重建网关环境：

```bash
uv sync --project mcp_server --frozen
```

统一服务启动时会连接全部后端。完整安装需要按 [MCP 服务说明](mcp_server/README.md) 继续重建基础操作和各算法环境，并准备 DRNet、SGG-ToolKit 等方法的适配原生组件。所有环境均使用各自冻结的 `uv.lock`，不应复用其他仓库的虚拟环境。

## 配置与客户端

默认资产目录为 `RS-Dataset/data/` 和 `RS-Dataset/outputs/`：

```bash
mkdir -p RS-Dataset/data RS-Dataset/outputs
cp mcp_server/roots.example.toml mcp_server/roots.local.toml
```

`roots.local.toml` 是本机配置，已由 Git 忽略。生成客户端配置：

```bash
mcp_server/.venv/bin/python mcp_server/scripts/client_config.py --format json
mcp_server/.venv/bin/python mcp_server/scripts/client_config.py --format toml
```

详细资产根、环境覆盖、审计目录和启动方式见 [配置说明](mcp_server/README.md#配置资产目录)。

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
  --work-dir RS-Dataset/outputs/rs-mcp-relocation \
  --uv-cache "$(uv cache dir)" \
  --report RS-Dataset/outputs/rs-mcp-relocation-report.json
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
