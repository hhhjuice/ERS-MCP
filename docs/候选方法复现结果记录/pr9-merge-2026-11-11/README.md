# PR #9 合并验证记录

本记录验证源码集成和可运行的契约回归，不构成新增模型精度或全量部署验收。

## 合并状态

[PR #9：Mcp tools](https://github.com/hhhjuice/RS-BenchMark/pull/9) 已于 **2026-11-11 10:24:36（UTC+8）** 从 `mcp_tools` 合并到 `main`。GitHub 的 `merged_at`、`merge_commit_sha` 与本地合并提交及父提交一致。

| 提交角色 | SHA |
| --- | --- |
| PR 原头，集成修复前 | `1b44bd7f50f39ef496659ee7511d3aa5e61c2f49` |
| 合并前 main，四维协议基线 | `3dc997c119c7508bee8c4f21ea04253848b5ec73` |
| 完成冲突解决与集成修复后的 PR 头 | `2eeb2ab2a9bc024c5755b17bdac5cf81eb9e359f` |
| main 最终合并提交 | [`f36387d9ebed99ed4badf45ac6bb84a940e10813`](https://github.com/hhhjuice/RS-BenchMark/commit/f36387d9ebed99ed4badf45ac6bb84a940e10813) |

最终合并提交与集成修复后的 PR 头具有相同的 Git tree：`5a9ca932c25ce582a2f79d488c785ef7026e76a8`。下列集成验证对应的文件内容随该提交进入 main。

## 集成范围

- 解决 README、MCP README、注册表、注册表契约测试及分析指引共五个文件的冲突。
- 保留父版本注册条目的精确并集：37 个工具，其中 12 项基础操作、18 项算法执行、7 项模型发现；18 个算法方法与基础共享环境共 19 个运行时，包含元数据检查工具。这些是注册范围，完整服务部署仍待验证。
- 公共目录为 5.5.0、字段结构为 3.1.0，包含 12 项任务、15 个要素；公共响应契约保持 4.0。
- structured-input-v3 Schema、四维评分实现、评测协议及前向结果契约解析器与合并前 main 逐字节一致，保留 PR 的 SAR 观测说明。当前仍配套 rs-dataset-annotation/3.0 与 rs-eval-1.0，不恢复历史五维规则。

## 集成修复

1. 维护侧词表按注册命名空间读取显式映射，支持新增 FMoW 映射，拒绝同命名空间内冲突映射；不推断未登记标签。P2Net 固定词表和源哈希保留。
2. 事务迁移测试固定独立注册表夹具，新增双算法候选必须阻断迁移的检查。生产迁移逻辑不自动选择候选算法。
3. MCP 安装说明覆盖全部运行时，说明 DRNet、SGG 原生组件及哈希要求，结果协议说明同步为 v3。
4. SatMAE CLI 测试改用测试独有临时目录，避免固定共享文件造成权限及并发冲突。

## 合并前已执行的集成验证

各项在隔离工作区的对应锁定环境执行。方法测试中的替身及随机权重检查不作为真实权重推理证据。

| 检查 | 结果 |
| --- | --- |
| `uv run --with jsonschema==4.23.0 python scripts/validate_benchmark_catalogs.py` | valid；目录 5.5.0、结构 3.1.0、12 任务、15 要素 |
| `uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -v` | 41 通过 |
| 评价环境：`PYTHONPATH=scripts python -m unittest discover -s scripts/rs_evaluation/tests -v` | 155 通过 |
| 基础操作环境：`PYTHONPATH=scripts python -m unittest discover -s scripts/rs_forward/tests -v` | 139 通过、40 按测试自带条件跳过（需 Harness 会话环境） |
| MCP 环境：`python -m pytest mcp_server/tests --ignore=mcp_server/tests/test_public_mcp.py --ignore=mcp_server/tests/test_client_config.py -q -p no:cacheprovider` | 87 通过 |
| MCP 环境：`python -m pytest mcp_server/tests/test_client_config.py -k 'not generated_clients_start' tools/contracts/tests -q -p no:cacheprovider` | 113 通过、1 跳过、2 全服务启动用例未选中 |
| 基础操作环境：`python -m pytest tools/BasicOperations/tests -q -p no:cacheprovider` | 126 通过，包含真实 CLI/MCP 基础操作检查 |
| FLAIR 独立环境：`python -m pytest tests -q -p no:cacheprovider` | 20 通过 |
| Pix2Poly 独立环境：同上 | 25 通过 |
| SatMAE 独立环境：同上 | 28 通过 |
| DPA 独立环境：同上 | 25 通过 |
| FMoW 独立环境：同上 | 22 通过 |
| 注册表父版本逐项对照、安装清单与 Python 版本核验 | 37 个工具无父版本条目丢失或改写，全部运行时已列入安装说明 |

以上不重复计数共 781 项通过、41 项跳过。首次环境引用错误及词表、测试夹具、临时文件问题均已定位，受影响测试修复后重新执行通过。

## 合并后文档同步

2026-11-11 补齐最终合并身份和时间，在[项目 README](../../../README.md)、[MCP 服务说明](../../../mcp_server/README.md)、[功能划分](../../benchmark构建方法/rs-benchmark-functional-architecture-2026-11-03.md)、[数据集标注方案](../../benchmark构建方法/rs-benchmark-dataset-annotation-plan-2026-11-03.md)和[四维重构验收记录](../../benchmark构建方法/rs-benchmark-four-dimension-refactor-verification-2026-11-10.md)中同步当前协议或增加交接入口。历史测试数量、前向结果和标注证据保留原样；本次文档同步不视为重新完成上表全部回归。

本次在最终合并源码及文档改动上，以现有 MCP 环境执行以下复核；其中 41 项为上表目录单元测试的重跑，不与合并前通过数相加。

| 检查 | 命令 | 本次结果 |
| --- | --- | --- |
| 公共目录验证 | `mcp_server/.venv/bin/python scripts/validate_benchmark_catalogs.py` | valid；目录 5.5.0、结构 3.1.0、12 任务、15 要素 |
| 目录与注册引用单元测试 | `mcp_server/.venv/bin/python -m unittest discover -s scripts/tests -v` | 41 项通过 |
| 文档事实与引用复核 | 对照 Git 提交、注册表、公共目录及本次新增 Markdown 引用 | 合并身份、tree 与数量一致；25 个本地链接及锚点有效 |
| 差异格式 | `git diff --check` | 通过 |

## 未完成的部署验证

- 完整 37 工具 MCP 集成、全部新增方法真实权重 CPU/GPU 推理与科学精度未完成，不计入通过结果。
- DRNet 本机原生 wheel 与 PR 锁定哈希不一致；SGG 缺少所需 Python 3.10 原生 wheel。未绕过哈希校验或改写锁文件。
- SAMRoad、PrithviEO 缺失依赖在本次限时下载中超时，其余尚未配齐的运行时也未记为通过。网关会启动全部后端，实际部署须先补齐全部环境和原生组件。
- 没有修改权重或数值推理，没有执行历史批次迁移、真实标注迁移或科学验收。
