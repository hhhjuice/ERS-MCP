# 公共工具契约 4.0

rs_tool_contracts 的公共类型和协议不导入模型框架，提供类型化请求/响应、逻辑资产路径解析、原子成果发布及 MCP 协议适配器。支持Python 3.10及3.11；方法环境通过相对uv路径依赖安装，数值推理保留在各自方法目录。

- models.py：模型查询、船舶分类、旋转目标检测的请求、结果和公共响应；新增任务使用独立的结果类型。
- geometry.py：建筑候选轮廓、屋顶结构线、逐输入观测状态及维护侧多组件模型描述。预览按实例或线段数量截断。
- imagery.py：现有几何方法使用的 RGB 读取器；其三通道 uint8 与有效区校验不作为其他方法的统一限制。DRNet 4 使用自身的原生 MMCV 解码流程，分别报告源栅格元数据与解码结果，并保留未按掩膜过滤的原生检测。
- method_runtime.py：方法环境按需加载torch，统一验证集中权重清单与文件完整性；不读取开发归档、不自动下载。
- paths.py：公开data/、outputs/逻辑根；内部通过 `method_weights_dir(method_name, repo=...)` 定位仓库根 `RS-Weights/<方法名>/`，支持显式仓库根或现有环境配置，拒绝目录和资产越界；不依赖 cwd 或公共任务/要素目录。
- execution.py：完整逻辑运行路径校验后再创建目录，摘要/完整结果、SHA-256、成功标记和结构化错误。
- protocol.py：从同一 Pydantic 类型导出 inputSchema/outputSchema，并处理固定JSON与isError。
- catalog.py：工具/方法/运行环境映射、类别边界、独立环境检查；部分任务支持必须带维护侧支持范围说明。

schemas/ 是交付快照，不手工编辑。在仓库根运行：

```bash
mcp_server/.venv/bin/python mcp_server/scripts/export_schemas.py
mcp_server/.venv/bin/python -m pytest tools/contracts/tests -q
```

工具发现以实际后端定义为准。公开目录独立维护，工具到运行时的映射统一登记在 [tools/registry.json](../registry.json)。

公共响应使用 `schema_version=4.0`。`rasterio_read_raster_window` 和 `rasterio_resample_raster_grid` 的 `tool_version=4.0.1`，包括整数最近邻采样的精度修复。各工具的实际版本见其公开输出 Schema。包发布版本和锁文件独立于契约版本。公共目录的 `catalog_version=7.0.0`、`schema_version=3.1.0`，任务编号为 T01–T08、T11、T12（T09、T10 随对应工具移除，其余编号不变）。内部注册表 `4.0` 使用 `basic` 和 `algorithm` 两类。[自定义注册表升级说明](../../mcp_server/README.md#安装) · [旧、新任务 ID 对照](../../docs/benchmark构建方法/rs-benchmark-tool-dataset-task-element-map-2026-11-11.md#七-2026-11-12-任务编号调整)

部署配置不属于公开请求，CLI、Python、MCP均拒绝这些旧字段：

| 配置 | 默认值与用途 |
|---|---|
| `RS_TOOL_DEVICE` | 方法为auto，支持cpu/cuda:N；基础工具始终CPU |
| `RS_TOOL_PREVIEW_LIMIT` | 20，范围0–100；完整成果不截断 |
| `RS_TOOL_BATCH_SIZE` | 船舶分类32，屋顶线4，正整数 |
| `RS_TOOL_MAX_MEMORY_MB` | 基础操作256，范围1–4096 |
| `RS_TOOL_AUDIT_ROOT` | 可选私有维护目录；前向runner始终设置；须位于data、outputs及RS_FORWARD_CASE_DIR之外 |

输出位置固定为outputs逻辑根，实际位置由 `ERS_OUTPUT_ROOT` 注入。公开响应及predictions/summary删除model、runtime；私有审计保存模型权重、环境与设备证据。图像预览只返回PNG引用。P²Net分类固定42类模型；查询输入为 `{}`，`result.model.classes` 一次返回完整有序词表，无分页。
