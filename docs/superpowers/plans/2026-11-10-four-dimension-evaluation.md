# 四维标注与评价重构 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** 用已确认的 D0–D3 四维规则替换当前五维评价，交付对应标注、提交契约、评分器、迁移及验证证据。

**Architecture:** 公开提交直接携带对象数量和像素位置；私有标注使用 `input/elements/tasks`。评分分为显式属性比较、对象匹配、任务及调用证据匹配、二值端到端判定。冻结、身份绑定、原运行只读保护与计分规则分离，不再从算法成果文件解析评分对象或结果质量。

**Tech Stack:** 仓库现有 Python 3.11、uv、unittest、JSON Schema、NumPy、Shapely、SciPy；复用现有锁定依赖，不引入服务或模型推理。

**Spec:** [已接受设计](../specs/2026-11-10-four-dimension-evaluation-design.md)。以该文件和用户后续明确指示为准。

## Global Constraints

- 版本配套：`rs-dataset-annotation/3.0`、`structured-input-v3`、`rs-eval-1.0`。新入口拒绝旧结果登记；历史运行和冻结报告不改写、不转换、不重新拼接。
- `input` 保留 asset 与现有 22 项属性；D0 仅评价 `physical_type/format/width/height/stored_band_count/observed_band_count/dtype/valid_mask`，固定分母 8。
- D0 字符串与枚举精确比较，整数类型不接受布尔值或数字字符串；显式 null 与缺键不同；非计分属性不能间接使 D0/D3 扣分。
- 标注只用 `input/elements/tasks` 计分，不设置 `review_status` 或替代审核状态，不按人员、日期推导评分资格。
- D1 相同概念且位置匹配才为 TP；面 IoU ≥ 0.5，点距离 ≤ 2 像素，线段允许端点交换后最大端点距离 ≤ 2 像素；一对一最大匹配数优先，同分确定性处理。
- D1 的 precision/recall/F1 均以百分比报告；双方对象为空时均为 100%，只有一侧为空时均为 0%。
- D2 分母是必需的唯一 `(task_id,target_object_id)` 组合。目标经同一个 D1 匹配映射比较；null 仅表示整景，缺字段不表示整景。
- D2 解决仅检查相应目标范围内所需算法全部成功调用，不检查算法产出文件内容。发现与解决独立；没有必需任务时两项均为 100%。
- D3 仅在 D0、D1 三项、D2 两项全部满分时为 true，使用整数计数判断，不使用显示四舍五入值。
- 冻结并核验本次 case/attempt 的实际最终提交、原始轨迹及 MCP 审计；已登记证据缺失、损坏或矛盾是维护错误。只有开始无成功结束的调用是未成功。
- 工具映射仅在维护侧，不能写入公开目录、分析提示词或发现响应。输入/输出采用逻辑引用，拒绝路径逃逸和越界符号链接。
- 只读保存旧标注归档；迁移不修复来源几何、不宣称标全、不重跑算法、不发布科学准确率。不能确定的目标关联必须列入迁移报告并阻止切换。

## Review Focus

1. 最终 JSON 可读但非计分 input 字段非法：D0 的 8 项仍须独立评分，契约错误单独报告（Task 3/6）。
2. 预测和真值使用不同对象 ID，或不同对象碰巧同名：D2 必须按 D1 真实匹配关联，不能按字符串猜测（Task 5）。
3. 外层 ToolMessage success、内层算法 error，或响应被截断：不能误计成功；完整审计优先（Task 4）。
4. 派生裁片来自正确影像却没有覆盖指定对象，或被用于整景任务：不能误计解决；无需读取算法成果（Task 4/5）。
5. 准备过程删除 alpha 导致原始和实际输入波段数不同：只接受事先明确填写并绑定到实际输入的 8 项参考，不在评分时推导（Task 2/7）。

## 文件职责与共享接口

- `resources/data-analysis-result.schema.json`、`scripts/rs_forward/result_schema.py`、`submission.py`：v3 公开结果和引用校验。
- `scripts/rs_evaluation/annotation_templates/`、`annotations.py`、`annotation_drafts.py`：3.0 维护侧结构、初始化与校验。
- `annotation_snapshot.py`：读取、验证、冻结原始标注；`annotation_projection.py`：简单展开对象和任务，不生成旧结果质量参考。
- `d0.py`、`score.py`、`protocol.py`：纯计分；几何计算复用 `geometry.py` 可用能力并补充点/线及确定性匹配。
- 新增 `execution_evidence.py`：严格读取、冻结、归一化当前尝试的轨迹/审计及调用范围；`normalize.py` 仅归一化最终提交和调用证据。
- `cli.py`、`aggregate.py`、`report.py`：整合四维输出，删除旧 D4/full/结果质量评分路径。
- `annotation_migration.py`：新增显式 2.0→3.0 迁移和可回退切换；原 1.0→2.0 历史路径只保留独立维护入口，不作为评分回退。

共享数据边界（写代码前固定，跨任务修改须记入实施记录）：

```text
Annotation.input: 与公开 input 同结构
Annotation.elements[]: {element_id, count, objects:[{id, geometry}]}
Annotation.tasks[]: {task_id, target_object_id, required, required_tools:[tool_id]}
Annotation.provenance: 原有来源记录 + primary_asset/companion_assets/source_metadata/observation_group_id
Annotation.review: 原有人员、时间、许可记录，仅溯源

Normalized.input_attributes: 保留最终提交中的实际 input 字典或 null
Normalized.elements/tasks: 保留新字段与原始类型；错误记录不能因过滤而消失
Normalized.tool_calls[]: {event_ref, tool_id, success, source_asset, scope_geometry, reason}
scope_geometry: 输入主影像像素域几何；只有已证明整景覆盖可表示为整幅矩形

project_annotation(sample: dict) -> dict
  返回身份、observation_group_id、input、instances:[{id,element_id,geometry}]、tasks
score_d0(norm: dict, reference: dict, *, schema: dict | None=None) -> dict
  reference={asset,values}，values 是事先填写的8项；返回 correct,total=8,accuracy,items
score_elements(ref: dict, norm: dict) -> dict
  返回 tp,fp,fn,precision,recall,f1,matches,by_element；matches 提供预测对象到真值对象的唯一映射
score_tasks(ref: dict, norm: dict, d1: dict) -> dict
  返回 required_count,discovered_count,solved_count,discovery_accuracy,solution_rate,tasks
score_case(ref: dict, norm: dict, *, d0: dict) -> dict
  返回身份与d0/d1/d2/d3；d3={correct:bool}；契约/执行诊断另外记录
load_execution_evidence(run_root: Path, case: dict, execution: dict) -> EvidenceSnapshot
  在创建评价目录前读取验证；保存原始bytes/sha256及归一化tool_calls
freeze_execution_evidence(snapshot: EvidenceSnapshot, destination: Path) -> EvidenceSnapshot
  复制原始字节后重新加载，不把原始运行路径作为后续读取来源
```

`provenance` 下保留源资产哈希和元数据绑定。若实际待评资产经过改变待评属性的准备转换，新增显式 `evaluated_asset_sha256` 绑定该资产；未发生此类转换时复用主资产源哈希。转换参考在标注准备阶段生成，评分器只核对指纹与已有参考。ENVI 配套文件仅作现有匿名路径与保真映射，不新增评分属性。

### Task 1: 发布 v3 对象与任务提交契约

**Files:** 修改 `resources/data-analysis-result.schema.json`、`resources/rs_data_analysis_guide.md`、`resources/instructions.md`、`scripts/rs_forward/result_schema.py`、`scripts/rs_forward/submission.py`；测试 `scripts/rs_forward/tests/test_submission.py`、`test_input_attributes.py`、`test_contract_recheck.py`、`structured_fixture.py`、`mcp_server/tests/test_prompts.py` 及使用契约的 MCP 测试。

**Interfaces:** 提供 `structured-input-v3` 登记；公开 elements 增加 count/objects，tasks 使用 target_object_id 替换 targets。保留 input 全部 22 项，不公开 required_tools。

- [x] 先增加并运行失败测试：两个对象分别被任务引用可通过；引用分组 ID、重复对象 ID、count 不一致及缺失目标拒绝；null 整景合法；v2 登记在创建现场前拒绝。
- [x] 实现 Schema、语义校验与版本切换，明确 format/dtype 规范字符串；更新提示词和 fixture。保持缺失成果引用的契约诊断独立于评分。
- [x] 运行 `tools/BasicOperations/.venv/bin/python -B -m unittest discover -s scripts/rs_forward/tests -v`，预期全通过。检查公开文本无工具评分映射泄漏。

### Task 2: 简化标注、验证与冻结

**Files:** 修改 `scripts/rs_evaluation/annotation_templates/{schema.json,template.json,README.md}`、`annotations.py`、`annotation_drafts.py`、`annotation_snapshot.py`、`annotation_projection.py`；相应 `test_annotations.py`、`test_annotation_snapshot.py`、`test_annotation_projection.py`。

**Interfaces:** 产生上述 Annotation/投影结构；`AnnotationSnapshot` 继续提供 samples/d0_references/manifest/result_schema/files，`d0_references` 使用 `{asset,values}`；不再依赖 d0.py 的私有 JSON/冻结辅助函数。

- [x] 写失败测试：无审核状态的有效新样本通过；旧字段拒绝；同任务不同对象保留；悬空目标、重复组合和无效参考几何拒绝；null 整景目标合法。
- [x] 将原输入资产/完整 source_metadata 移到 provenance，input 显式保存属性；使用独立严格 JSON 辅助读取及现有身份/哈希验证，避免分数代码承担文件加载。
- [x] 冻结原始 bytes 后重新加载；验证原始标注修改不影响冻结结果；准备后波段与源不同但无实际资产绑定时拒绝，不自动计算参考。
- [x] 更新初始化新结构但不覆盖已有标注；只创建有依据的草稿，未知任务关联不能自动填 null。
- [x] 运行这三组 unittest，预期全部通过；Task 7 再处理真实旧标注切换。

### Task 3: 实现 D0 八属性与 D1 直接对象评分

**Files:** 修改 `scripts/rs_evaluation/d0.py`、`score.py` 的对象评分部分、`geometry.py`、`protocol.py`；测试 `test_d0.py`、`test_geometry.py`、`test_scoring.py`。

**Interfaces:** 实现上文 score_d0/score_elements；协议固定 8 个 D0 字段、阈值和百分比单位；D1 matches 供 Task 5 原样复用。

- [x] 先运行失败测试：8 项全对为100、错1项为87.5；分别改动其余14项得分不变；bool、数字字符串、缺键不能冒充正确整数；显式null遵守设计。
- [x] 先运行 D1 失败测试：手工构造 TP=1/FP=1/FN=1，P/R/F1 均50；类型错、重复、缺位置形成误报/漏报；面IoU0.5、点/线2px边界；双方空100、单方空0。
- [x] 实现严格字段级比较及一对一最大匹配；计分只用直接 objects，不读取 artifacts。固定排序和同分择优，防止匹配结果随列表顺序改变。
- [x] 增加贪心会少匹配的多候选测试及无效count/重复ID零TP测试，运行相关测试预期全部通过。

### Task 4: 冻结并解析真实算法执行证据

**Files:** 新增 `scripts/rs_evaluation/execution_evidence.py`、`tests/test_execution_evidence.py`；修改 `normalize.py`，必要时补充 `mcp_server` 现有审计字段及其测试。

**Interfaces:** 实现 EvidenceSnapshot、load_execution_evidence、freeze_execution_evidence；产出上述 tool_calls。登记审计为权威，无审计时才用完整轨迹。

- [x] 先写并运行真实结构 fixture 的失败测试：started→returned envelope success 才成功；外层success+内层error不成功；截断轨迹由完整审计补足；失败后同次尝试重试成功可用。
- [x] 验证 server/tool/case/attempt/session/请求与响应输入；按 callback run_id 配对轨迹，不能混用模型call ID、MCP request ID、算法run ID。
- [x] 加入失败、取消、开始无结束、伪服务、错tool_id、跨case路径、登记文件缺失/损坏及矛盾测试；明确区分未成功和维护错误。
- [x] 从成功基础操作的输入/输出逻辑引用和变换传播原图范围；使用现有 `result.transform.source_path/target_path/target_to_source/source_size/target_size` 与 `result.window`。仿射顺序为 Rasterio `[a,b,c,d,e,f]`，逐级回映后与上游覆盖范围求交，覆盖整景、矩形裁片、窗口和重采样。
- [x] `mode=mask` 或外部掩膜不能只凭窗口证明覆盖；仅在请求或完整响应含可验证几何时传播相应范围，未知范围记为无法证明目标覆盖，不额外读取算法成果。测试同一窗口但掩膜不覆盖目标的情况；本版不为此扩展公开算法响应。
- [x] 验证冻结后原始日志改动不影响评分，缺登记不能读取其他session；运行本任务 unittest 预期通过。

### Task 5: 实现 D2 任务对象匹配和 D3 二值结果

**Files:** 完成 `scripts/rs_evaluation/score.py`，替换 `tests/test_d4.py` 为新 `tests/test_d3.py`，调整 `test_scoring.py`。

**Interfaces:** 消费 Task 2 的 ref、Task 3 的D1映射、Task 4 的tool_calls，提供 score_tasks/score_case。删除旧成果质量、词表细类和旧D4/full依赖。

- [x] 写失败测试：两个必需对象任务只正确发现一个时50%；不同命名但真实对象相同可发现，同名却错对象不能发现；同任务不同对象不合并，D1漏对象不减分母。
- [x] 使用固定D1映射核对目标，状态completed/partial/not_executed/failed均表示已提出任务；负面适用性状态不发现；整景null与对象目标不可互换。
- [x] 写并实现解决率测试：任务自报完成但无成功调用为0；整景成功可覆盖多个对象；裁片只支持完整覆盖目标；裁片不能满足整景；正确调用而漏报任务仍可计解决。
- [x] 所需算法按集合全部成功才解决；两项分母均是必需组合数，N=0均100；D3逐项不满分均false，8项之外属性不额外门控。
- [x] 运行 Task 3/5 测试，预期全通过且评分过程不打开算法成果文件。

### Task 6: 接通四维离线管线、汇总和报告

**Files:** 修改 `scripts/rs_evaluation/cli.py`、`normalize.py`、`pregate.py`、`aggregate.py`、`report.py`、`common.py`；调整 `tests/test_pipeline.py`、`test_review_regressions.py`。

**Interfaces:** evaluate 保留既有参数，返回 `{evaluation_id,cases,d3}`；每例输出d0/d1/d2/d3；matches输出对象映射和任务组合判定。rows只含D0–D3。所有百分比由整数分子分母计算。

- [x] 先构造完整v3批次集成失败测试：两对象任务一项成功，核对最终cases/rows/summary/report及调用事件引用。
- [x] 在创建评价目录前完成所有参考、当前提交及调用证据读取验证；随后冻结并只从副本计分，保存原始字节与sha256。
- [x] normalize 保留可读字段中的原始类型，停止解析 artifacts；非计分字段错误不丢弃整个input，诊断与分数独立。
- [x] 汇总 D0 correct/(8×样本数)、D1合并TP/FP/FN、D2合并必需组合计数、D3正确样本/全部样本；保留逐例计数及观测组宏平均，去除旧full子集和三态范围。
- [x] 集成验证缺少提交、部分可解析提交、非计分字段错误、证据漂移、非法真值在创建产物前拒绝、旧协议拒绝及冻结后原文件变化；运行完整评价和前向回归，预期全部通过。

### Task 7: 受控迁移本机标注与模板

**Files:** 修改 `scripts/rs_evaluation/annotation_migration.py`、其CLI分支与 `tests/test_annotation_migration.py`；本机 `RS-Dataset/annotations/`；迁移报告及归档保存于新的 `runs/annotation-migration-3.0/`。

**Interfaces:** 保留现有计划/应用分离入口，新增 `--target-version 3.0`；计划包含旧字节哈希、目标文件、对象/任务映射、阻断项、归档目标。apply必须核验计划基线并具备暂存/失败恢复。

- [x] 写失败测试：2.0的两个同任务不同对象迁成两项；review_status删除；原几何与对象ID保留；旧局部无目标不得变整景；哈希变化或报告写入失败不能静默成功。
- [x] 按概念分组对象、保留旧目标引用；删除的新结构外资料保存在旧文件归档。整理有实际能力依据的required_tools建议，未知或冲突记录阻断项。
- [x] 原生资产检查补充8项显式参考，规范format/dtype；若准备转换影响待评字段，使用可重复的准备步骤生成并绑定实际输入参考，不能在评分时推导。
- [x] 先运行迁移dry-run，检查278个对象及旧必需任务的去重映射、无效几何和未完整范围报告。只在所有结构/关联/指纹问题明确解决后暂存、验证、归档并切换；不得为通过验证猜测或修复真值。
- [x] 若真实旧资料仍有无法自动解决的引用或几何问题，保留原样并交付完整新草稿、模板与阻断报告，不对现场执行半迁移。代码和其他已授权任务继续完成。
- [x] 验证交付草稿包的模板与canonical字节一致、归档可恢复、输入原资产未改变，并运行迁移回归；活动2.0目录因阻断保持原版本，未与3.0混用。

### Task 8: 同步文档、完成独立审查及验收

**Files:** 修改 `AGENTS.md`、根与scripts README、`scripts/rs_evaluation/D0.md`、标注模板指南、用户指定的评价方案与字段指南；删除或改写当前流程中的旧协议描述，历史事实明确保留。

**Interfaces:** 文档统一描述八属性D0、对象D1、任务对象D2、二值D3，无审核状态；提供迁移与新运行命令及实际测试结果。

- [x] 更新文档及命令示例，说明input保留22项但只评8项、tasks字段、对象ID映射、null整景与调用成功判定。
- [x] 运行 `uv run scripts/validate_benchmark_catalogs.py` 和 `uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -v`；运行本计划记录的完整评价、前向命令和 `mcp_server/.venv/bin/python -B -m pytest tools/contracts/tests mcp_server/tests -q -p no:cacheprovider`。前向测试包含 `test_harness_adapter.py` 的实际Harness集成，记录实际执行或跳过条件，不用历史验收替代。
- [x] 人工检查公开Schema/提示词未包含required_tools或来源答案；检查本次diff无私有数据与开发机硬编码路径。
- [x] 独立审查整个变更，针对重要发现增加失败用例并修复，随后运行受影响回归。交付变更、测试证据及真实标注未解决问题；不自动合并、发布或重跑真实模型。

## 依赖顺序与执行建议

Task 1 与 Task 3 的纯比较、Task 4 的证据读取可按文件职责并行；Task 2 消费 Task 1 的字段定义；Task 5 等待 Task 2/3/4；Task 6 集成；Task 7 在新验证器稳定后执行；Task 8 最终验收。`score.py` 的 Task 3/5 按先后交接，`normalize.py` 的 Task 4/6 按先后交接，避免同时改同一文件。

建议采用子代理分工，按以上所有权实施，每部分验证后集中集成和独立审查。当前checkout为干净的 `refactor/annotation-only-evaluation`；按应用约定优先复用，不修改或另建其他checkout。提交/合并方式在验收后处理。

## 计划自检与已有证据

- 已核对设计每节对应Task1–8；共享字段、函数名和计量单位在本计划固定。
- 五项Review Focus分别有任务测试；错误提交、错误证据与错误参考分别处理。
- 2026-11-10基线：`PYTHONPATH=scripts UV_CACHE_DIR=/tmp/rs-benchmark-uv-cache uv run --project scripts/rs_evaluation --frozen python -m unittest discover -s scripts/rs_evaluation/tests -v`，118项通过；日志 `/tmp/rs-eval-baseline.log`。
- 此计划阶段没有修改产品代码、现有标注、历史运行或公开Schema。

## 实施结果（2026-11-10）

代码与文档任务已实现，独立审查的重要问题已用反例测试修复。Task7完成迁移器、真实dry-run和完整草稿交付，实际apply未执行：87条阻断（25样本覆盖不完整/未知、60任务算法条件未确认、2源几何无效）。迁移dry-run阶段活动标注与原观测保持原字节；用户随后另行要求将旧标注归档并重建仅含3.0模板的新目录。完整3.0草稿包位于 `runs/annotation-migration-3.0/draft-bundle/`。

验证与实现决策见 [验收记录](../../benchmark构建方法/rs-benchmark-four-dimension-refactor-verification-2026-11-10.md)。用户随后明确授权提交所有未提交改动并本地合并回 main；不推送远端。
