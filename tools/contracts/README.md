# 公共工具契约 4.0

rs_tool_contracts 的公共类型和协议不导入模型框架，提供类型化请求/响应、输入与资产路径解析、原子成果发布及 MCP 协议适配器。支持Python 3.10及3.11；方法环境通过相对uv路径依赖安装，数值推理保留在各自方法目录。

- models.py：模型查询、船舶分类、旋转目标检测的请求、结果、`CheckpointComponent`、`PublicModelInfo`、`ModelInfo`、`RuntimeInfo` 和公共响应 `Envelope`；新增任务使用独立的结果类型。`validate_input_path` 支持本地 POSIX 绝对路径与可选 `data_root` 相对路径（含 `data/...`、`outputs/...`），拒绝 `repo/...` 与目录越界；`validate_reference` 保留用于输出/产物字段。`Envelope` 非成功态下同时强制 `model` 与 `runtime` 为 `null`。
- geometry.py：建筑候选轮廓、屋顶结构线、逐输入观测状态（向后兼容重导出 `CheckpointComponent` 与 `PublicModelInfo`）。预览按实例或线段数量截断。
- imagery.py：现有几何方法使用的 RGB 读取器；其三通道 uint8 与有效区校验不作为其他方法的统一限制。DRNet 4 使用自身的原生 MMCV 解码流程，分别报告源栅格元数据与解码结果，并保留未按掩膜过滤的原生检测。
- method_runtime.py：方法环境按需加载torch，统一验证集中权重清单与文件完整性；不读取开发归档、不自动下载。
- paths.py：`AssetPaths.resolve_input()` 在 `ERS_INPUT_POLICY=local_absolute`（默认）下支持本地 POSIX 绝对路径（拒绝 `repo` 内部路径及根内越界符号链接）和 `data_root`/`output_root` 相对路径；在 `ERS_INPUT_POLICY=confined`（Streamable HTTP 网关强制开启）下严格将输入限制于 `data_root` 与 `output_root` 内。`AssetPaths.resolve()` 仍严格限定在 `data/`、`outputs/`、`repo/` 逻辑根内；`method_weights_dir(method_name, repo=...)` 定位仓库根 `RS-Weights/<方法名>/`，拒绝越界且不依赖 cwd。
- execution.py：完整逻辑运行路径校验后再创建目录，摘要/完整结果、SHA-256、成功标记和结构化错误；仅保留标准日志输出。
- protocol.py：从同一 Pydantic 类型导出 inputSchema/outputSchema，并处理固定JSON与isError。
- catalog.py：工具/方法/运行环境映射、类别边界、独立环境检查；部分任务支持必须带维护侧支持范围说明。

schemas/ 是交付快照，不手工编辑。在仓库根运行：

```bash
mcp_server/.venv/bin/python mcp_server/scripts/export_schemas.py
mcp_server/.venv/bin/python -m pytest tools/contracts/tests -q
```

工具发现以实际后端定义为准，工具到运行时的映射统一登记在 [tools/registry.json](../registry.json)。

公共响应使用 `schema_version=4.0`。`rasterio_read_raster_window` 和 `rasterio_resample_raster_grid` 的 `tool_version=4.0.1`，包括整数最近邻采样的精度修复。各工具的实际版本见其公开输出 Schema。包发布版本和锁文件独立于契约版本。内部注册表 `4.0` 使用 `basic` 和 `algorithm` 两类。[自定义注册表升级说明](../../mcp_server/README.md#安装)

部署配置不属于公开请求，CLI、Python、MCP均拒绝这些旧字段：

| 配置 | 默认值与用途 |
|---|---|
| `RS_TOOL_DEVICE` | 方法为auto，支持cpu/cuda:N；基础工具始终CPU |
| `RS_TOOL_PREVIEW_LIMIT` | 20，范围0–100；完整成果不截断 |
| `RS_TOOL_BATCH_SIZE` | 船舶分类32，屋顶线4，正整数 |
| `RS_TOOL_MAX_MEMORY_MB` | 基础操作256，范围1–4096 |
| `ERS_INPUT_POLICY` | 默认 `local_absolute`；`confined` 禁止所有绝对路径输入（Streamable HTTP 网关自动启用） |

输出位置固定为 `outputs` 逻辑根，实际位置由 `ERS_OUTPUT_ROOT` 注入。公共响应 `Envelope`（及 `predictions.json` / `summary.json`）直接包含 `model`（`ModelInfo | PublicModelInfo | None`）与 `runtime`（`RuntimeInfo | None`）字段，其中模型查询工具为 `model=None, runtime=None`，基础工具为 `model=None` 且报告 CPU `runtime`，错误或取消响应均为 `model=None, runtime=None`。图像预览只返回PNG引用。P²Net分类固定42类模型；查询输入为 `{}`，`result.model.classes` 一次返回完整有序词表，无分页。
