# RS Benchmark MCP 服务

统一服务 `rs_benchmark_mcp` 使用公共响应契约 **4.0**，发布 **37 个工具**：12 项基础操作，以及 PolyWorld、P²Net、DRNet、RoofMapNet、ASD、Pix2Poly、DPA、FLAIR、SatMAE、FMoW、SAM-Road、Prithvi-EO、RoofMaterial、DamageTriage、MSTAR-SCA-CoNet、HiFRD-SegFormer、TornadoNet、SGG-ToolKit。18 个算法方法提供 18 项执行接口和 7 项模型发现接口；基础操作共用 CPU 环境，共计 19 个后端运行时，各方法后端使用独立 uv 环境并作为受管子进程运行。

服务同时发布 `rs_data_analysis_guide` 提示词、公共目录和结果 Schema。客户端启动服务，无需预先运行 `run.sh`。

独立 MCP 发布当前 `structured-input-v3` 及 `asset-discovery-v1` 指引。批次由前向入口注入 `RS_FORWARD_CASE_ID`、`RS_BENCHMARK_INPUT_PROTOCOL` 和两个 `RS_BENCHMARK_RESULT_SCHEMA_ID`、`RS_BENCHMARK_RESULT_SCHEMA_SHA256` 登记变量；缺/旧登记拒绝，哈希漂移是维护错误。历史资源只作归档，不再路由。资源按 UTF-8 原始字节发布；公共任务与要素目录不随协议切换。

## 安装

安装 `uv`，按仓库根 [RS-Weights](../RS-Weights/README.md) 的各方法清单准备权重。ASD 还需集中目录中的配套背景统计量；DRNet 按[安装说明](../tools/SpecialAnalysis/DRNet/README.md)准备原生 wheel，SGG-ToolKit 按[引擎构建说明](../tools/SpecialAnalysis/SGGToolkit/README.md#引擎环境构建)准备原生 wheel 与扩展。原生组件须匹配各包 `uv.lock` 和 `build-info/` 中的版本及哈希。旧方法目录的 `weights/` 不再作为加载入口。

网关启动时连接注册表中的全部方法后端，因此下列运行环境都须准备齐全；缺少任一环境会阻止统一服务启动。

部署完成后运行 `mcp_server/.venv/bin/python scripts/validate_tool_weights.py` 检查全部方法资产。迁移部署须同时携带方法代码、共享契约、注册表与相应 `RS-Weights/<方法名>/`；仓库根仍通过现有解析机制或 `RS_BENCHMARK_ROOT` 确定。

在仓库根目录执行：

```bash
uv sync --project mcp_server --frozen
uv sync --project tools/BasicOperations --frozen
uv sync --project tools/SpecialAnalysis/P2Net --frozen
uv sync --project tools/SpecialAnalysis/DRNet --frozen
uv sync --project tools/GeneralPerception/PolyWorld --frozen --python 3.10
uv sync --project tools/SpecialAnalysis/RoofMapNet --frozen --python 3.10
uv sync --project tools/SpecialAnalysis/ASD --frozen --python 3.11
uv sync --project tools/SpecialAnalysis/SAMRoad --frozen --python 3.11
uv sync --project tools/SpecialAnalysis/PrithviEO --frozen --python 3.11
uv sync --project tools/SpecialAnalysis/RoofMaterial --frozen --python 3.11
uv sync --project tools/SpecialAnalysis/DamageTriage --frozen --python 3.11
uv sync --project tools/GeneralPerception/Pix2Poly --frozen --python 3.11
uv sync --project tools/GeneralPerception/FLAIR --frozen --python 3.11
uv sync --project tools/GeneralPerception/SatMAE --frozen --python 3.10
uv sync --project tools/SpecialAnalysis/DPA --frozen --python 3.11
uv sync --project tools/SpecialAnalysis/FMoW --frozen --python 3.11
uv sync --project tools/SpecialAnalysis/MSTAR-SCA-CoNet --frozen --python 3.11
uv sync --project tools/SpecialAnalysis/HiFRD-SegFormer --frozen --python 3.11
uv sync --project tools/SpecialAnalysis/TornadoNet --frozen --python 3.11
uv sync --project tools/SpecialAnalysis/SGGToolkit --frozen --python 3.10
```

## 配置资产目录

直接启动服务或生成客户端配置时，默认使用仓库下的 `RS-Dataset/data/` 和 `RS-Dataset/outputs/`；路径根据仓库根解析，不依赖启动目录：

```bash
mkdir -p RS-Dataset/data RS-Dataset/outputs
```

自定义目录时：

```bash
cp mcp_server/roots.example.toml mcp_server/roots.local.toml
```

编辑 `[paths]` 中的 `data_root`、`output_root`。相对路径以 TOML 所在目录为基准；指定自定义 `data_root` 而省略 `output_root` 时，使用该数据根下的 `tool-results/`。本机配置已被 Git 忽略。

配置来源优先级：`--config` → `RS_BENCHMARK_CONFIG` → `mcp_server/roots.local.toml`。`RS_BENCHMARK_ROOT`、`RS_BENCHMARK_DATA_ROOT`、`RS_BENCHMARK_OUTPUT_ROOT` 为可选覆盖项。

## 配置客户端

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

`list-mcp` 应显示 1 个服务、37 个工具。仓库位置或环境覆盖项改变后重新生成配置；仅修改 `roots.local.toml` 时重启客户端。生成内容含本机路径，不提交到仓库。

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
- `rasterio_read_raster_window`、`rasterio_resample_raster_grid` 的工具版本为 `4.0.1`，其余为 `4.0.0`；公共响应契约保持 `4.0`。

## 维护与验收

```bash
mcp_server/.venv/bin/python -m pytest tools/contracts/tests mcp_server/tests -q
```

上述 pytest 命令验证共享契约、MCP 公开接口和受管后端生命周期；真实权重推理、独立迁移和模型精度须单独验收。前向运行使用 `scripts/run_rs_harness_forward.py`。历史验收报告及代码哈希记录保留当时的契约和设备条件，不能替代当前版本验证。

2026-11-11，[PR #9](https://github.com/hhhjuice/RS-BenchMark/pull/9) 已以 `f36387d` 合并到 `main`，上述 37 个工具已完成源码集成。合并验证使用可运行的契约与方法测试，完整 37 工具服务启动和新增方法真实权重推理仍待验证；DRNet、SGG 的原生组件及尚未配齐的运行时是当次部署阻碍。具体通过、跳过与未执行范围见[合并验证记录](../docs/候选方法复现结果记录/pr9-merge-2026-11-11/README.md)。
