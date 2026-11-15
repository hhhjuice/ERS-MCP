# 无公开输入摘要协议与元数据探查工具验收记录

日期：2026-11-04。状态：代码回归完成；修正后 3 个真实 case 均完成，最终提交契约全部有效，输入前后校验通过。

## 变更范围

新批次标记 `input_protocol=asset-discovery-v1`，公开 case 只包含匿名 `data/`、必要原生配套文件与 `outputs/`。实际准备后的资产绑定、元数据、预处理与哈希保存在受信私有 manifest；资料标记待复核，不覆盖原始样本标注。提交、最终复核、重跑与评价读取均遵循该绑定。后植入 `input.json` 或同名资源不能改变资产绑定、输入协议或资源选择。

新增 `rasterio_inspect_raster_metadata`，以单个逻辑资产读取文件头，返回尺寸、逐波段 dtype、颜色解释、scale/offset、nodata、地理参考与可可靠解析的波长。声明、缺失、无效与不支持分别表达。工具不读取像素或掩膜，不计算统计，不推断模态、采集时间或标定真实性，不公开原始 tags、来源标识或绝对路径。已接入共享基础环境、Python、CLI、统一 MCP、注册表和契约快照；公共任务与要素目录未扩充。

D1 继续只评价要素提取；D2–D4 定义和评分实现保持不变。没有新增 `input.facts`、字段级理解指标或通过门槛。原 `input.interpretation` 与 `input.evidence` 保留。旧协议的 Schema、指引和启动提示保持原内容；既有批次不转换。报告分列输入协议，禁止混合汇总。

## 真实验证设置

仅使用同一清单中的 3 个样本（ENVI 加 `.hdr`、PNG、GeoTIFF），未运行 25 例全量分析。清单：`runs/input_discovery_kimi_3case_20261104/packages.json`。沿用本机 `RS-Harness/.agents/config.toml`，模型 `kimi-for-coding`，每例预算 `max_model_calls=50`，3 个 CPU worker。配置文件和凭证未修改。GPU 驱动当前不可用，因此本轮验证 CPU 路径。

第一次诊断批次位于 `runs/input_discovery_kimi_3case_20261104/forward/`：1 例 completed 且提交有效，2 例 partial 且缺少提交。两例只使用 2/50 次模型调用，在连接 MCP 后将提示中的“下一轮”理解为等待用户继续；无 API 或连接错误。此批次完整保留，不恢复、清理或拼接成果。

修正只影响新协议启动措辞：要求连接返回后在本次请求内继续完成分析与提交，不等待用户消息。旧协议启动提示 SHA256 保持 `52c7a030418f1e82bb9421c7ef8aab5be5c7aeb5a0dc265d890cd0fba824c257`。预算、调用机制和终态判定未调整。修正后整批重新验证使用独立目录 `runs/input_discovery_kimi_3case_20261104/verified/`，输入清单不变。冻结时源文件指纹记录于父目录 `source-fingerprints.json`。

启动命令：

```bash
python scripts/run_rs_dataset_forward.py \
  --dataset-root RS-Dataset \
  --package-manifest runs/input_discovery_kimi_3case_20261104/packages.json \
  --output-dir runs/input_discovery_kimi_3case_20261104/verified \
  --harness-root RS-Harness --config RS-Harness/.agents/config.toml \
  --workers 3 --device cpu
```

## 修正后真实验证结果

运行 ID：`f41f71a212d64a179b1b3078aca84052`。北京时间 09:51:21–09:58:45，约 7 分 24 秒。启动器及 3 个 worker 均退出 0。

| 输入 | 匿名 case ID | 实际输入尺寸和波段 | 模型调用 / 预算 | 执行状态 | 最终契约 |
| --- | --- | --- | --- | --- | --- |
| ENVI 与原生 `.hdr` | `aad349522ffb4114ada390ed15a186ff` | 121×121，274 波段，float32 | 28 / 50 | completed | valid |
| PNG | `a6b583aae7d4424da8f1575edb30e48b` | 512×512，3 波段，uint8 | 15 / 50 | completed | valid |
| GeoTIFF | `4240bd8db9974979a276c7907a3e5dc5` | 1000×1000，3 波段，uint8 | 15 / 50 | completed | valid |

三例均通过 `glob` 自主发现资产、实际调用元数据探查工具，并使用现有 `input.asset`、`input.interpretation`、`input.evidence` 提交。元数据成果均为 `header_only`；检查未发现开发机绝对路径。公开 case 根目录只有 `data/` 和 `outputs/`，均无 `input.json`。准备文件哈希全部匹配，运行前后 roundtrip 一致；无录制错误、维护错误或 API 失败。运行期间记录的 51 个代码及资源文件指纹未变化。

批后另对三例执行只读评价归一化，均从私有记录正确取得实际资产、尺寸与波段；协议、完成状态和最终契约均正确。受检 392 个 case 文件系统条目的大小和修改时间未改变，未运行评分。

GeoTIFF 存在中间无效提交，Agent 在同一请求内自行修正，最终提交有效。此处统计实际最终成果，不恢复最后有效快照，也不从首次诊断批次选取成果。

证据位于 `runs/input_discovery_kimi_3case_20261104/`：

- `verified/control/launcher-report.json`：配置、准备、运行前后输入校验、批次结果。
- `verified/control/summary.json` 与各私有 case 轨迹：最终契约、预算消耗和执行证据。
- `acceptance-check.json`：公开目录、资产哈希、真实工具调用、元数据成果与源码冻结复核。
- `legacy-normalization-check.json`：真实旧案只读归一化对照。
- `new-normalization-check.json`：三例新协议最终提交的只读评价归一化验证。

## 已完成回归

| 范围 | 结果 |
| --- | --- |
| 公共目录校验 | 通过；Schema 3.0.0、目录 5.0.1，5 个任务、9 个要素 |
| 必需 `scripts/tests` unittest 回归 | 39 通过 |
| 基础工具新增元数据测试 | 21 通过 |
| 基础工具现有资产、栅格、几何、数值回归 | 85 通过 |
| 基础工具 Python / CLI / 真实 MCP 一致性和生命周期 | 3 通过 |
| 共享契约与注册表 | 98 通过 |
| 统一 MCP 完整测试 | 103 通过，包含真实公共 MCP 验证 |
| 网关提示与输入协议补充验证 | 10 通过 |
| 前向基础环境全套 unittest | 161 项：124 通过、37 因环境依赖跳过 |
| Harness 环境目标前向回归 | 61 通过，覆盖真实会话及桥接 |
| 新协议启动措辞与单次请求回归 | 11 通过 |
| 离线评价回归 | 61 通过，无跳过 |

前向全套 161 项和 Harness 61 项在启动措辞修复前执行；该修复后执行目标 11 项，未重复整套测试。各组存在重叠，不合并成一个总数。基础环境跳过项由 Harness 环境目标检查补充，不能将跳过表述为通过。前向日志已保存在运行父目录 `validation-logs/`。

前向重点回归位于 `scripts/rs_forward/tests/test_input_discovery.py`：

- `test_discovery_submission_and_recheck_ignore_planted_summary_and_resources`：无摘要提交、复核与后植入文件隔离。
- `test_bad_private_record_is_maintenance_error_even_with_bad_agent_payload`：私有记录缺失、元数据漂移、错绑定、未登记资产和预处理坏类型阻断。
- `test_feedback_skips_large_asset_hashing_but_final_verifies_actual_bytes`：最终输入字节复核，包括没有提交时的维护错误分类。
- `test_discovery_rerun_cleans_planted_summary_without_losing_private_record`：清理与私有记录保留。
- `test_new_session_discovers_assets_and_inherits_protocol_during_rerun`、`test_parallel_worker_uses_private_binding_and_discovery_schema`：真实 Harness 会话重跑和并行绑定。

元数据专项验证使用代理禁止 `read`、`read_masks`、`dataset_mask`、`statistics`、`stats` 和波段 descriptions 访问；覆盖空地理参考、缺失波长、非法波长/仿射、非有限数值、未知单位、自定义 CRS、GCP/RPC，以及越界主文件和配套文件符号链接、VRT 拒绝与结果防泄漏。12 个基础工具跨三种接口一致，统一网关发现 18 个工具。

评价合成回归对同一冻结提交、轨迹、成果和参考集，仅变更输入记录读取位置，逐例和汇总断言 D1–D4 相同；同时验证实际 RGB 输入不会被原 RGBA 样本元数据覆盖、后植入摘要不会改变归一化。`score.py`、`protocol.py` 未改动。这是读取兼容性验证，不构成真实准确率或科学评分。

真实历史补充验证：从 Git HEAD `b2eaf4da928936b3eb07ab54c73c03c793c91819` 在内存加载旧归一化器，与当前实现处理同一 `moonshot_run` 冻结案例 `035f3f8f84814b7eaa02487efe2d315f`。仅排除新增的协议和私有输入记录字段后，结果逐字段完全相同。受检 91 个历史文件、32 个目录的内容哈希、修改时间和权限均未改变。完整命令、比较脚本与前后快照保存于运行父目录 `legacy-normalization-check.json`；此检查未运行评分。

规定的公共目录与脚本检查命令（缓存使用可写临时目录）：

```bash
UV_CACHE_DIR=/tmp/rs-benchmark-uv-cache uv run scripts/validate_benchmark_catalogs.py
UV_CACHE_DIR=/tmp/rs-benchmark-uv-cache uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -v
```

## 验收边界

本次验证输入协议、数据绑定、工具契约、执行与提交链路。没有开展完整新批次或正式科学评分；后续科学结论仍以人工参考审核和实验条件冻结为前提。历史真实科学评分的修改前后逐值基线尚未执行，合成一致性测试不能替代该验收。
