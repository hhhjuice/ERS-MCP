# Structured Annotation-Only Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将公开提交、25 份标注和离线评价统一为 v2/2.0/0.7，使 D0–D3 只使用样本标注，D4 按 D0–D3 的标注覆盖判定，并删除文字评分、旧参考、工具调用准确率与成本。

**Architecture:** 前向以私有 manifest/run-config 登记唯一结果 Schema；评价以同一冻结 annotation snapshot 为唯一真值，纯函数投影为内存参考。Agent 预测只从结构化提交和原生 artifacts 归一化，D1/D2/D3/D4 分阶段接入三态匹配与任务解决结果。

**Tech Stack:** Python 3.11、JSON Schema Draft 2020-12、unittest、pytest、NumPy、Shapely、uv 锁定环境。

**Spec:** `docs/superpowers/specs/2026-11-09-structured-annotation-only-evaluation-design.md`

## Global Constraints

- 在当前 `refactor/annotation-only-evaluation` 分支和用户现有未提交改动上增量工作；禁止 reset、checkout、清理或覆盖无关修改。
- 新运行只支持 `structured-input-v2`、`rs-dataset-annotation/2.0`、`rs-small-eval-0.7`；旧批次以 `unsupported_result_schema` 拒绝，历史 `runs/` 和 `resources/legacy/` 字节不改。
- D1/D2 的真值只能来自每份 annotation；readiness、原标签、`source_profile` 和旧 `reference.py` 不得补真值。
- 25 份标注只做受控机械迁移，全部保持 `pending_review`；不得修复几何、改变任务决策或发布正式科学分数。
- 保留现有 D0 的 22 属性比较、严格类型、容差、alpha/ENVI 保真、输入哈希绑定和原始字节冻结。
- 不新增运行时依赖，不修改工具模型、权重、工具输出契约或公共任务/要素目录，不固化本机绝对路径。
- 每个任务先写失败测试，再实现并运行通过测试；提交信息末尾必须包含 `Co-Authored-By: Kimi <noreply@anthropic.com>`。

## Review Focus

1. **局部/重叠范围与无效参考几何**：012–015、022 的多范围和 016.B124、018.B216 不得被合并或修复；Task 6/8 固定为不可评并传播到 D4。
2. **共享 artifact 的目标歧义**：同一成果被多个概念或对象任务引用时不得批量记成功；Task 8/9/10 固定 `undecided → q=None → D4=unverified`。
3. **跨进程迁移漂移与空值语义**：`null`、空数组、缺键不得互换，check 后源文件变化必须阻止 apply；Task 5 固定计划哈希和整批回滚。
4. **Schema 登记错误与副作用**：缺/旧登记是 unsupported，哈希漂移是维护错误；Task 2/7 证明拒绝发生在锁、session、清理和评价目录创建之前。
5. **空分母与参考资格**：pending、缺失参考、Agent 关联歧义不得产生 vacuous pass；Task 10 将 `N_full` 的真值资格与 Agent 成败分开。

---

### Task 1: 公开 v2 Schema、指引与提交字段校验

**Files:**
- Modify: `resources/data-analysis-result.schema.json`
- Modify: `resources/rs_data_analysis_guide.md`
- Modify: `scripts/rs_forward/submission.py:96-173`
- Modify: `scripts/rs_forward/tests/structured_fixture.py`
- Test: `scripts/rs_forward/tests/test_submission.py`
- Test: `scripts/rs_forward/tests/test_input_attributes.py`

**Interfaces:**
- Produces: `$id=urn:rs-benchmark:data-analysis-result:structured-input-v2`；顶层仅 `status/input/elements/tasks`。
- Produces: `elements={id,element_id,state,artifacts}`、`tasks={task_id,targets,status,artifacts}`，`input` 为 `asset+22` 属性且无 `acquisition_time`。
- Produces: 测试 helper `structured_input(asset="data/image.png", **changes) -> dict` 和 `structured_result(asset="data/image.png") -> dict`。
- Consumes: 现有 `input_attribute_errors(values, schema)`、公共目录 ID 和 `relative_file()`。

- [ ] **Step 1: 写公开契约失败测试**

```python
def test_minimal_v2_and_empty_artifacts_are_valid():
    result = structured_result()
    result["elements"][0]["artifacts"] = []
    result["tasks"][0]["artifacts"] = []
    assert validate(result)["state"] == "valid"

def test_removed_fields_are_rejected():
    # 逐项注入 coverage、limitations、input.acquisition_time、
    # element.observation/evidence、task.summary/limitations/class_path。
    assert all(validate(case)["state"] == "invalid" for case in removed_field_cases())
```

同时保留 22 属性的缺字段、数组基数、有限数、主资产/配套文件测试。

- [ ] **Step 2: 运行测试并确认因 v1 契约失败**

Run: `tools/BasicOperations/.venv/bin/python -B -m unittest scripts.rs_forward.tests.test_submission scripts.rs_forward.tests.test_input_attributes -v`  
Expected: FAIL，v1 仍要求 coverage/evidence/summary，且接受 acquisition_time。

- [ ] **Step 3: 落地 v2 Schema、指引和共享夹具**

将 Schema 顶层及 `$defs` 精简到规格结构；删除不再引用的 `evidence/limitations` 定义。指引只说明结构化属性、要素/任务状态和 artifacts，不再要求 coverage、文字证据、总结、限制或采集时间。

- [ ] **Step 4: 更新提交引用收集**

`validate_submission` 只遍历：

```text
input.asset
input.companion_files
elements[].artifacts
tasks[].artifacts
```

保留要素 ID 唯一性、公共概念/任务 ID、目标引用、主资产绑定和逻辑资产边界检查；本任务暂不改变私有 Schema 登记，那是 Task 2 的接口。

- [ ] **Step 5: 运行契约测试**

Run: 同 Step 2。  
Expected: PASS；每个已删除字段都有独立 unknown-field 断言，空 artifacts 合法。

- [ ] **Step 6: 提交**

```bash
git add resources/data-analysis-result.schema.json resources/rs_data_analysis_guide.md \
  scripts/rs_forward/submission.py scripts/rs_forward/tests/structured_fixture.py \
  scripts/rs_forward/tests/test_submission.py scripts/rs_forward/tests/test_input_attributes.py
git commit -m "feat(forward): define structured result v2" \
  -m "Co-Authored-By: Kimi <noreply@anthropic.com>"
```

### Task 2: 私有结果 Schema 登记与旧批次前置拒绝

**Files:**
- Create: `scripts/rs_forward/result_schema.py`
- Modify: `scripts/rs_forward/packages.py:172-244`
- Modify: `scripts/rs_forward/inputs.py`
- Modify: `scripts/rs_forward/harness.py`
- Modify: `scripts/rs_forward/batch.py`
- Modify: `scripts/rs_forward/parallel.py`
- Modify: `scripts/rs_forward/rerun.py`
- Modify: `scripts/run_rs_dataset_forward.py`
- Modify: `scripts/run_rs_harness_forward.py`
- Test: `scripts/rs_forward/tests/test_packages.py`
- Test: `scripts/rs_forward/tests/test_config.py`
- Test: `scripts/rs_forward/tests/test_input_discovery.py`
- Test: `scripts/rs_forward/tests/test_contract_recheck.py`
- Test: `scripts/rs_forward/tests/test_forward.py`
- Test: `scripts/rs_forward/tests/test_feedback.py`
- Test: `scripts/rs_forward/tests/test_parallel.py`
- Test: `scripts/rs_forward/tests/test_batch.py`
- Test: `scripts/rs_forward/tests/test_rerun.py`

**Interfaces:**
- Produces: `RESULT_SCHEMA_ID = "structured-input-v2"`。
- Produces: `current_result_schema_registration(resources_root: Path) -> dict[str,str]`，返回 `{result_schema_id,result_schema_sha256}`，哈希针对原始字节。
- Produces: `registered_result_schema(manifest: Mapping, resources_root: Path) -> dict[str,str]`，校验 manifest。
- Produces: `matching_result_schema(manifest: Mapping, run_config: Mapping, resources_root: Path) -> dict[str,str]`，校验 manifest/run-config/实际字节三者一致。
- Produces: `UnsupportedResultSchemaError(ValueError)`，稳定属性 `code="unsupported_result_schema"`；缺/旧 ID、缺登记或旧输入协议专用。哈希漂移、文件不一致和缺失 run-config 内容损坏属于维护错误。
- Consumes: Task 1 的 canonical v2 Schema。

- [ ] **Step 1: 写登记、错误分类和无副作用失败测试**

```python
def test_missing_or_old_registration_is_unsupported_before_side_effects():
    for manifest in ({}, {"result_schema_id": "structured-input-v1"}):
        with assertRaises(UnsupportedResultSchemaError) as caught:
            registered_result_schema(manifest, resources_root)
        assert caught.exception.code == "unsupported_result_schema"
    assert not session_dir.exists() and not recheck_report.exists()

def test_hash_drift_is_maintenance_error_not_agent_invalid():
    # ID 正确，canonical 字节与登记 hash 不同；即使 payload 损坏也先报维护错误。
    assert result["state"] == "error" and "maintenance_error" in result
```

另覆盖 manifest/run-config 不一致、缺 run-config、并行 worker、rerun 清理前、批后 summary 前拒绝。

- [ ] **Step 2: 运行测试并确认缺少统一登记模块**

Run: `tools/BasicOperations/.venv/bin/python -B -m unittest scripts.rs_forward.tests.test_packages scripts.rs_forward.tests.test_config scripts.rs_forward.tests.test_contract_recheck -v`  
Expected: FAIL，找不到 `result_schema` 或登记字段。

- [ ] **Step 3: 实现统一登记接口**

在 `result_schema.py` 中读取 canonical 原始字节、核对完整 URN 和 SHA-256。`current_*` 只用于新批次；已有批次只能调用 `registered_*` 或 `matching_*`，不得重新猜测版本。

- [ ] **Step 4: 将登记贯穿所有执行入口**

- `prepare_packages` 写 manifest；`protocol_configuration` 写同一 run-config 登记。
- `case_config(..., result_schema=registration)` 注入 `RS_BENCHMARK_RESULT_SCHEMA_ID/SHA256`，输入发现协议仍为 `asset-discovery-v1`。
- `ContractResources` 持有已验证 registration；删除 `with_schema`、旧冻结 Schema 回退、`original_schema_*` 和 recheck `--schema`。
- `run_batch`、worker、runner lock、rerun 清理、最终观察、recheck 均在任何写入前完成门控。
- 已有批次 preflight 从 manifest 取登记；新批次从 canonical 生成，不能用公开提交形状推断。

- [ ] **Step 5: 运行前向登记与执行回归**

Run: `tools/BasicOperations/.venv/bin/python -B -m unittest scripts.rs_forward.tests.test_packages scripts.rs_forward.tests.test_config scripts.rs_forward.tests.test_input_discovery scripts.rs_forward.tests.test_contract_recheck scripts.rs_forward.tests.test_forward scripts.rs_forward.tests.test_feedback scripts.rs_forward.tests.test_parallel scripts.rs_forward.tests.test_batch scripts.rs_forward.tests.test_rerun scripts.rs_forward.tests.test_submission scripts.rs_forward.tests.test_input_attributes -v`  
Expected: PASS；真实 MCP 进程回归留给 Task 3，旧专项兼容测试已替换为拒绝测试，锁、并发、审批和清理语义保留。

- [ ] **Step 6: 提交**

```bash
git add scripts/rs_forward scripts/run_rs_dataset_forward.py scripts/run_rs_harness_forward.py
git commit -m "feat(forward): register result schema in private runs" \
  -m "Co-Authored-By: Kimi <noreply@anthropic.com>"
```

### Task 3: MCP 仅发布当前 v2 并核验私有上下文

**Files:**
- Modify: `mcp_server/rs_benchmark_mcp/input_protocol.py`
- Modify: `mcp_server/rs_benchmark_mcp/catalogs.py`
- Test: `mcp_server/tests/test_input_protocol.py`
- Test: `mcp_server/tests/test_catalogs.py`
- Test: `mcp_server/tests/test_prompts.py`
- Test: `mcp_server/tests/test_public_mcp.py`
- Test: `scripts/rs_forward/tests/test_harness_adapter.py`

**Interfaces:**
- Consumes: Task 2 的两个 `RS_BENCHMARK_RESULT_SCHEMA_*` 环境变量。
- Produces: `resource_path(repo, filename) -> Path`，只指向当前 `resources/`。
- Produces: 批次模式环境校验；独立无批次 MCP 只能读取当前 v2，无 legacy fallback。

- [ ] **Step 1: 写 MCP v2 与拒绝测试**

断言发布 Schema 的原始字节与 canonical 相同；批次缺任一变量、旧 ID 或错误 hash 时拒绝。指引不包含 evidence/coverage/limitations/summary/class_path/acquisition_time，也不含数据集、任务 ID 或工具路由。

- [ ] **Step 2: 运行并确认 legacy 断言失败**

Run: `mcp_server/.venv/bin/python -B -m pytest mcp_server/tests/test_input_protocol.py mcp_server/tests/test_prompts.py mcp_server/tests/test_catalogs.py -q -p no:cacheprovider`  
Expected: FAIL，仍存在 input-summary-v1 路由和旧提示词要求。

- [ ] **Step 3: 实现当前资源发布与环境核验**

删除 legacy 路由。`catalogs.py` 用 `read_bytes()` 后显式 UTF-8 解码，避免换行转换导致登记 hash 与发布字节不同。批次模式缺/旧登记抛带稳定 code 的错误，维护错误不泄露本机路径。

- [ ] **Step 4: 运行 MCP 和真实 Harness 资源测试**

Run:

```bash
mcp_server/.venv/bin/python -B -m pytest tools/contracts/tests mcp_server/tests -q -p no:cacheprovider
RS_HARNESS_TEST_ROOT="$HARNESS_ROOT" "$HARNESS_ROOT/.venv/bin/python" -B -m unittest \
  scripts/rs_forward/tests/test_config.py scripts/rs_forward/tests/test_harness_adapter.py \
  scripts/rs_forward/tests/test_parallel.py scripts/rs_forward/tests/test_feedback.py \
  scripts/rs_forward/tests/test_batch.py scripts/rs_forward/tests/test_submission.py -v
```

Expected: PASS；每个 case 的 MCP 进程登记与 manifest 完全一致。

- [ ] **Step 5: 提交**

```bash
git add mcp_server scripts/rs_forward/tests/test_harness_adapter.py
git commit -m "feat(mcp): publish only structured result v2" \
  -m "Co-Authored-By: Kimi <noreply@anthropic.com>"
```

### Task 4: annotation 2.0 Schema、初始化与语义校验

**Files:**
- Create: `scripts/rs_evaluation/annotation_drafts.py`
- Modify: `scripts/rs_evaluation/annotation_templates/schema.json`
- Modify: `scripts/rs_evaluation/annotation_templates/template.json`
- Modify: `scripts/rs_evaluation/annotation_templates/README.md`
- Modify: `scripts/rs_evaluation/annotations.py`
- Test: `scripts/rs_evaluation/tests/test_annotations.py`

**Interfaces:**
- Produces: `SCHEMA_VERSION="rs-dataset-annotation/2.0"`。
- Produces: 顶层 `task_annotations`，仅允许 `T04.structure_lines` 和 `T07.anomaly_mask`，拒绝其他任务键。
- Produces: `annotation_drafts.CONCEPTS`、`_parse_fair1m()`、`_within()`，仅供 init 草稿导入，解除 `annotations.py` 对旧 `reference.py` 的依赖。
- Consumes: 既有输入资产、source metadata、几何和掩膜绑定规则。

- [ ] **Step 1: 写 2.0 结构和引用失败测试**

覆盖旧顶层字段、各区域已删字段、未知任务键、重复 `(scope_id,concept_id)`、错误 line owner、错误 mask hash/shape/values、保留 `source_metadata` 任意原始键。分别固定 `structure_lines:null → 省略 T04`、`structure_lines:[] → 保留空数组`。

- [ ] **Step 2: 运行并确认 1.0 Schema 失败**

Run: `PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen python -m unittest scripts.rs_evaluation.tests.test_annotations -v`  
Expected: FAIL，当前版本为 1.0 且仍读取顶层 structure_lines/anomaly_reference。

- [ ] **Step 3: 实现 2.0 模板、初始化和校验**

按规格字段表精简。`_semantic_checks` 改读 `task_annotations`，保留几何边界、owner、任务 target/scope、掩膜哈希和二值检查；不新增 Shapely 修复或有效性改造。`init-annotations` 仍可读取 readiness，但只生成 pending 草稿。

- [ ] **Step 4: 运行标注测试**

Run: 同 Step 2。  
Expected: PASS；重复 init 不覆盖用户样本，Schema/template 支持文件使用 canonical 字节，README 不以初始化覆盖人工编辑。

- [ ] **Step 5: 提交**

```bash
git add scripts/rs_evaluation/annotation_drafts.py scripts/rs_evaluation/annotations.py \
  scripts/rs_evaluation/annotation_templates scripts/rs_evaluation/tests/test_annotations.py
git commit -m "feat(annotations): define annotation schema 2.0" \
  -m "Co-Authored-By: Kimi <noreply@anthropic.com>"
```

### Task 5: 跨进程安全迁移 25 份标注

**Files:**
- Create: `scripts/rs_evaluation/annotation_migration.py`
- Modify: `scripts/rs_evaluation/cli.py`
- Modify: `RS-Dataset/annotations/001.json` 至 `025.json`（仅执行阶段）
- Modify: `RS-Dataset/annotations/manifest.json`（仅执行阶段）
- Modify: `RS-Dataset/annotations/schema.json`、`template.json`（仅执行阶段）
- Test: `scripts/rs_evaluation/tests/test_annotation_migration.py`

**Interfaces:**
- Produces: `migrate_sample(source: dict) -> dict`，纯函数。
- Produces: `protected_truth(document: dict) -> dict`，类型敏感并区分 missing/null/present-empty。
- Produces: `plan_annotation_migration(dataset_root: Path, canonical_root: Path) -> dict`，生成可序列化计划，含每个 before/after SHA 和 added/removed/moved/changed 清单。
- Produces: `apply_annotation_migration(plan: dict, dataset_root: Path, canonical_root: Path) -> dict`，只消费同一计划，不重新建立 before 基线。
- Consumes: 本机迁移前 `annotations/schema.json` 的 1.0 身份和 Task 4 canonical 2.0；不新增旧评价回退。

- [ ] **Step 1: 写纯迁移、受保护字段和空值测试**

受保护白名单包含所有保留的 input/coverage/elements/task 字段、结构线几何/类型/归属、异常资产、provenance 四项和 review 四字段。逐项篡改任一字段必须使等值检查失败。

- [ ] **Step 2: 写计划防漂移与整批回滚失败测试**

```python
def test_apply_rejects_source_edited_after_plan():
    plan = plan_annotation_migration(dataset, canonical)
    (dataset / "annotations/001.json").write_text(edited_source)
    with assertRaises(ValueError):
        apply_annotation_migration(plan, dataset, canonical)
    assert_tree_unchanged(before)

def test_last_file_write_failure_rolls_back_every_file():
    # 在 manifest 或 template 最后一次替换时注入失败。
    assert_tree_unchanged(before)
```

混合 1.0/2.0 全批拒绝；全 2.0 返回 `already_migrated` 且不写文件。

- [ ] **Step 3: 运行并确认迁移接口不存在**

Run: `PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen python -m unittest scripts.rs_evaluation.tests.test_annotation_migration -v`  
Expected: FAIL，模块/CLI 尚不存在。

- [ ] **Step 4: 实现计划、校验、staging 与回滚**

plan 阶段先验证本机 1.0 Schema 和全部样本，再在内存生成并用 canonical 2.0 验证输出。apply 重新核对每个 before hash，先写 staging，任一样本/manifest/support 失败都恢复原文件集合；资产 NPY 不写。CLI：

```text
migrate-annotations --dataset-root ROOT --plan PLAN.json                              # 只生成/检查计划
migrate-annotations --dataset-root ROOT --apply --plan PLAN.json --report REPORT.json # 应用同一计划并保存结果
```

计划文件必须位于标注目录之外；常规验证不无条件执行 `--apply`。apply 成功后，report 保存计划 ID、全部 before/after SHA、字段变更和只读复核结果；report 失败不得被表述为已完成验收。

- [ ] **Step 5: 运行迁移单元测试并生成真实计划**

Run: 同 Step 3，Expected: PASS。  
Then:

```bash
PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen \
  python -m rs_evaluation.cli migrate-annotations --dataset-root RS-Dataset \
  --plan runs/annotation-migration-2.0/plan.json
```

Expected: 25 份、278 elements、439 opportunities（108 required）、13 份 T04 共 262 线、5 份 T07；全部 pending_review；无标注写入。

- [ ] **Step 6: 审核计划后应用并只读复核**

```bash
PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen \
  python -m rs_evaluation.cli migrate-annotations --dataset-root RS-Dataset \
  --apply --plan runs/annotation-migration-2.0/plan.json \
  --report runs/annotation-migration-2.0/report.json
PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen \
  python -m rs_evaluation.cli validate-annotations --dataset-root RS-Dataset
```

Expected: 全部 before hash 匹配，apply 一次成功；再次计划返回 `already_migrated`，受保护真值和资产字节不变。

- [ ] **Step 7: 提交代码与模板变更**

`RS-Dataset` 为 Git 忽略的本机数据，不强制加入提交；在提交说明和最终报告中记录其计划/结果 SHA。

```bash
git add scripts/rs_evaluation/annotation_migration.py scripts/rs_evaluation/cli.py \
  scripts/rs_evaluation/tests/test_annotation_migration.py
git commit -m "feat(annotations): add transactional 2.0 migration" \
  -m "Co-Authored-By: Kimi <noreply@anthropic.com>"
```

### Task 6: 共享冻结 AnnotationSnapshot 与纯标注投影

**Files:**
- Create: `scripts/rs_evaluation/annotation_snapshot.py`
- Create: `scripts/rs_evaluation/annotation_projection.py`
- Modify: `scripts/rs_evaluation/d0.py`
- Test: `scripts/rs_evaluation/tests/test_annotation_snapshot.py`
- Test: `scripts/rs_evaluation/tests/test_annotation_projection.py`
- Test: `scripts/rs_evaluation/tests/test_d0.py`

**Interfaces:**
- Produces: `AnnotationSnapshot(samples, d0_references, manifest, result_schema, root)`。
- Produces: `load_annotation_snapshot(run_root, run_manifest, annotations_dir=None) -> AnnotationSnapshot`；缺目录/样本/掩膜、重复或绑定失败均在产物创建前报错。
- Produces: `freeze_annotation_snapshot(snapshot, output_root, run_root, run_manifest) -> AnnotationSnapshot`；写入后从冻结字节重新加载，后续评分只使用返回的 frozen root。
- Produces: `project_annotation(sample: dict) -> dict`，不读取文件或其他真值。
- Consumes: Task 2 v2 登记、Task 4 的 2.0 样本、现有 D0 `_reference()` 和 `score_d0()`。

投影返回至少：

```python
{
  "sample_id": str,
  "review_status": str,
  "observation_group_id": str,       # null -> sample:<package_id>
  "input": {"georeferenced": bool},
  "concepts": {concept_key: {"scope_id", "concept", "completeness", "presence"}},
  "instances": [{"ref_id", "scope_id", "concept", "fine_label", "geometry",
                 "parent_element_id", "annotation_scope", "evaluable", "reason"}],
  "task_opportunities": [{"opportunity_id", "task_id", "class", "scope_id",
                          "target_kind", "target", "expected_statuses"?,
                          "result_reference", "evaluable", "reason"}],
  "reference_eligibility": {"d1": bool, "d2": bool, "d3": bool, "reasons": list}
}
```

`concept_key` 对 scene 保持概念名，对局部范围使用 `<scope_id>:<concept_id>`，保证聚合不合并范围。

- [ ] **Step 1: 写唯一真值、冻结和投影失败测试**

- 删除/篡改 readiness 或旧 reference 不改变投影。
- 缺标注和缺默认目录为维护错误；pending 不等于缺失，D0 分母为 0，D1–D3 可诊断。
- 两个空 observation_group_id 得到不同 `sample:<package_id>`。
- 冻结后修改原 sample、Schema、valid/anomaly mask 不改变冻结评分输入。

- [ ] **Step 2: 写范围和结果参考边界测试**

覆盖唯一包含、零归属、多个归属、无几何无法判断、reviewed 下要素仅落 unannotated 的维护错误。多个归属使用 `evaluable=False, reason="ambiguous_coverage_scope"`，不进入两个分母。

用 016.B124、018.B216 形状夹具证明无效几何不修复且不变成主体匹配/FN/q=0。T03 场景只选 `fine_label+geometry`；对象级无 fine_label 仍保留几何参考。T04 生成 `result_reference.kind="geometry"`，同时保留目标几何和 owner 线，T07 使用冻结掩膜引用。

- [ ] **Step 3: 运行并确认新模块不存在**

Run: `PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen python -m unittest scripts.rs_evaluation.tests.test_annotation_snapshot scripts.rs_evaluation.tests.test_annotation_projection -v`  
Expected: FAIL，snapshot/projection 未定义。

- [ ] **Step 4: 实现快照与纯投影**

加载时一次性验证 manifest/schema/样本/引用掩膜和 run case 恰好绑定。冻结后重新读取冻结副本。D0 复用同一样本对象生成 prepared-input 参考，删除缺样本 `continue` 和默认目录空回退。

投影按 decision 映射 required/optional/negative，`unobservable → not_observable`；decision=null 不进正式分母。无效或歧义参考只设置三态原因，不改标注。

- [ ] **Step 5: 运行快照、投影与 D0 回归**

Run:

```bash
PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen \
  python -m unittest scripts.rs_evaluation.tests.test_annotation_snapshot \
  scripts.rs_evaluation.tests.test_annotation_projection scripts.rs_evaluation.tests.test_d0 -v
```

Expected: PASS；D0 原有 22 属性、alpha/ENVI、容差和缺失处理测试仍通过。

- [ ] **Step 6: 提交**

```bash
git add scripts/rs_evaluation/annotation_snapshot.py scripts/rs_evaluation/annotation_projection.py \
  scripts/rs_evaluation/d0.py scripts/rs_evaluation/tests/test_annotation_snapshot.py \
  scripts/rs_evaluation/tests/test_annotation_projection.py scripts/rs_evaluation/tests/test_d0.py
git commit -m "feat(evaluation): project frozen annotations as sole truth" \
  -m "Co-Authored-By: Kimi <noreply@anthropic.com>"
```

### Task 7: evaluate 改为 annotation-only 并冻结目录/词表

**Files:**
- Modify: `scripts/rs_evaluation/cli.py`
- Modify: `scripts/rs_evaluation/pregate.py`
- Modify: `scripts/rs_evaluation/protocol.py`
- Modify: `scripts/rs_evaluation/common.py`
- Modify: `scripts/rs_evaluation/vocab.py`
- Test: `scripts/rs_evaluation/tests/test_pipeline.py`

**Interfaces:**
- Produces: `evaluate(run_root: Path, evaluation_root: Path, evaluation_id: str, *, annotations_dir: Path|None=None, repo_root: Path|None=None) -> dict`；`repo_root=None` 时仅在入口解析为仓库根。
- Consumes: `matching_result_schema()`、`load/freeze_annotation_snapshot()`、`project_annotation()`、`build_vocabularies(repo_root)`。
- Produces: 评价 manifest 的 `annotation_manifest_sha256`、`catalog_sha256`、`vocabularies_sha256`、`result_schema_id/hash`；不再有 `reference_id/reference/`。
- Consumes: 当前可信 resources 的公共目录和工具词表，只用于 ID/标签解析。

- [ ] **Step 1: 写 CLI、前置拒绝和冻结失败测试**

`--reference` 和 `build-reference` 不再接受；缺/旧登记、缺 run-config、哈希漂移、缺标注、重复 package、缺 mask 均不创建 `<evaluation-root>/<evaluation-id>`。冻结后篡改原目录、公共目录和词表，本次评分字节不变。

- [ ] **Step 2: 运行并确认仍依赖 reference_dir**

新增独立编排测试 `test_evaluate_orchestration_uses_frozen_annotations`，用 `unittest.mock` 替换 normalize/score/render，只验证本任务的加载、冻结和调用顺序，不提前依赖 Task 8–10 的评分/报告实现。

Run: `PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen python -m unittest scripts.rs_evaluation.tests.test_pipeline.PipelineTest.test_evaluate_orchestration_uses_frozen_annotations -v`  
Expected: FAIL，evaluate 仍要求 reference_dir。

- [ ] **Step 3: 重排评价编排**

在任何输出前依次完成：Schema 匹配、批次 preflight、全量标注加载、catalog/vocab 构建与哈希校验。随后创建目录、冻结并重新加载 snapshot/catalog/vocab，再逐例 normalize/project/score。`code_digest()` 加入 `rs_forward/result_schema.py`；新 annotation 模块由 package glob 自动纳入。

- [ ] **Step 4: 删除 CLI 旧参考入口并升协议**

删除 `--reference` 和 `build-reference`，保留 init/validate/migrate annotations。`PROTOCOL_VERSION="rs-small-eval-0.7"`、`EVALUATOR_VERSION="0.7.0"`，annotation=2.0、result=v2，删除旧 token/cost/text/tool 规则和“D0 never gates D4”。本任务保留 `reference.py` 文件到最终清理，但 evaluate 不再 import。

- [ ] **Step 5: 运行 annotation-only 编排测试**

Run: 同 Step 2 的独立编排测试及 preflight/CLI 新测试。  
Expected: PASS；mock 证明评分只收到冻结 snapshot、目录和词表，完整端到端报告在 Task 10 验收。

- [ ] **Step 6: 提交**

```bash
git add scripts/rs_evaluation/cli.py scripts/rs_evaluation/pregate.py \
  scripts/rs_evaluation/protocol.py scripts/rs_evaluation/common.py scripts/rs_evaluation/vocab.py \
  scripts/rs_evaluation/tests/test_pipeline.py
git commit -m "feat(evaluation): evaluate directly from frozen annotations" \
  -m "Co-Authored-By: Kimi <noreply@anthropic.com>"
```

### Task 8: v2 归一化与 D1/D2 三态 artifact-only 评分

**Files:**
- Modify: `scripts/rs_evaluation/normalize.py`
- Modify: `scripts/rs_evaluation/score.py`
- Modify: `scripts/rs_evaluation/aggregate.py`
- Modify: `scripts/rs_evaluation/cli.py`
- Test: `scripts/rs_evaluation/tests/test_scoring.py`
- Test: `scripts/rs_evaluation/tests/test_pipeline.py`

**Interfaces:**
- Produces: normalized `elements={id,concept,state,artifacts}`、`tasks={task_id,targets,status,artifacts}`；`process` 只保留执行/越界所需证据。
- Produces: artifact `status/error/items/element_links`，错误至少区分 missing、unreadable、tool_error、unresolved_frame、truncated。
- Produces: `associate(...) -> tuple[dict[str,list[str]],dict[str,str]]`，第二项为 ref_id→unresolved reason。
- Produces: D1 `hit/matched: bool|None`、D2 `evaluable/outcome/undecided`，三态行显式 denominator/reason。
- Consumes: Task 6 的 scope/evaluable 投影。

- [ ] **Step 1: 写 v2 归一化与文本删除测试**

断言 elements/tasks 两类 artifacts 都被收集，coverage/observation/evidence/summary 不再生成派生字段；缺失 predictions、JSON 损坏、非 success、不可回映分别可区分。normalized 不含 texts、coverage support、token/model/wall/tool accuracy/cost。

- [ ] **Step 2: 写 D1/D2 几何与歧义测试**

新测试集中在 `AnnotationElementTaskTests`，并新增 `test_normalized_v2_submission`：

- 文字 bbox 永不匹配；无几何主体、partial/exhaustive、重复预测、未标注区分别固定。
- 两个合法局部范围独立出现在 rows 和聚合中，不合并且不硬编码 exhaustive_building。
- 共享 artifact 无法唯一关联时 `matched=None/outcome=undecided`，不能批量 TP、FP 或 FN。
- `None` 不得被 `int()`、求和或聚合当成 0；受影响指标为 N/A，D4 后续消费 unverified。

- [ ] **Step 3: 运行并确认旧文本/布尔接口失败**

Run: `PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen python -m unittest scripts.rs_evaluation.tests.test_scoring -v`  
Expected: FAIL，当前仍解析 textparse、evidence 和文本 bbox。

- [ ] **Step 4: 实现归一化和三态关联**

删除 `_texts`、coverage support、token/tool/cost 轨迹字段、input interpretation 和 summary 派生。保留原生 artifact 解析、原图回映和异常图读取。

D1 只用 artifact 几何；多概念共享 artifact 时仅接受可解释的唯一概念/目标关联。D2 对明确漏报/错误记 fail，对关联歧义记 undecided；`required_undecided` 使全量 F1 为 N/A，而不是 FN。

- [ ] **Step 5: 清理文本调用并运行评分回归**

移除 `textparse` 的全部 import 和 test_textparse 调用（文件在 Task 11 删除）。保留 artifact、关联歧义、坐标回映和越界复核，删除 coverage/text/tool/cost 复核项。

Run: `PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen python -m unittest scripts.rs_evaluation.tests.test_scoring.AnnotationElementTaskTests scripts.rs_evaluation.tests.test_pipeline.PipelineTest.test_normalized_v2_submission -v`  
Expected: PASS；D3 和 D4 分别由 Task 9/10 接入，本任务不运行仍依赖旧实现的完整流水线。

- [ ] **Step 6: 提交**

```bash
git add scripts/rs_evaluation/normalize.py scripts/rs_evaluation/score.py \
  scripts/rs_evaluation/aggregate.py scripts/rs_evaluation/cli.py \
  scripts/rs_evaluation/tests/test_scoring.py scripts/rs_evaluation/tests/test_pipeline.py
git commit -m "feat(evaluation): score elements and tasks from artifacts only" \
  -m "Co-Authored-By: Kimi <noreply@anthropic.com>"
```

### Task 9: D3 统一读取 artifacts（含 T02/T04）

**Files:**
- Modify: `scripts/rs_evaluation/score.py`
- Modify: `scripts/rs_evaluation/vocab.py`
- Modify: `scripts/rs_evaluation/aggregate.py`
- Test: `scripts/rs_evaluation/tests/test_scoring.py`
- Test: `scripts/rs_evaluation/tests/test_pipeline.py`

**Interfaces:**
- Produces: `path_from_artifact(item: dict, vocab: Vocabulary) -> tuple[list[str]|None,str|None]`，消费 normalized 的 `label/parent/vocabulary` 字段，不直接接收原始 `class_name/label_set_id`。
- Produces: T04 内部 `result_reference.kind="geometry"`，可同时携带 `ref_ids` 和 `lines`，支持所有概念，不再 building/roof 二选一。
- Consumes: Task 6 的 T01–T07 result_reference 和 Task 8 的三态关联/artifact 状态。

- [ ] **Step 1: 写 T02 精确结果测试**

分别覆盖分类、检测、无成果、损坏成果、未知 label_set、未知 label、非法 parent、已知但不同词表、目标关联歧义。非法或缺必需成果 `q=0`；跨词表、参考不足或歧义 `q=None`。

同词表合法但细类不同的路径只记录 `label_match=False` 的模型精度诊断，不把模型 Top-1 准确度改成 Agent D3 门槛；不得用 `resolve_node` 的第一个同名标签消除词表。

- [ ] **Step 2: 写 T03/T04/T07 完整性与空参考测试**

- 对象级 fine_label=null：几何可评且 `label_match=None`；场景级无细类几何参考：`q=None`。
- ship、transport_facility、building、roof 均可作为 T04 目标；同一目标同时有几何和 owner 线，internal_structure 不成为独立实体。
- 无有效参考几何、错误 owner、缺 anomaly mask 参考为不可评；掩膜损坏为加载期维护错误。
- 同一 required 任务同时引用有效和缺失/损坏/截断/不可回映成果时不得被第一个有效成果掩盖。

- [ ] **Step 3: 运行并确认 summary/building-only 逻辑失败**

Run: `PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen python -m unittest scripts.rs_evaluation.tests.test_scoring -v`  
Expected: FAIL，T02 仍读 summary，T03 直接索引 fine_label，T04 只支持 outlines/roof_lines。

- [ ] **Step 4: 实现 D3 artifacts 评分**

T02 从 `_artifacts_of()` 和 classification/detection items 还原路径并显式核验 vocabulary。T03 使用三态 label_match。T04 统一 geometry/structure 入口，按标注要求核验目标、有效几何、线和像素单位。T07 对所有声明为必需成果的原图网格、shape 和有限值进行核验，不选择最佳一张。

未被发现有完整参考时 `q=0`；参考不足优先 `q=None`；关联歧义保持 `q=None`，不得被 `discovered=False` 强制改成 0。

- [ ] **Step 5: 运行 D3 与流水线回归**

D3 新测试集中在 `TaskResultTests`，另保留 `test_task_results_from_annotations` 作为局部集成入口。

Run: `PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen python -m unittest scripts.rs_evaluation.tests.test_scoring.TaskResultTests scripts.rs_evaluation.tests.test_pipeline.PipelineTest.test_task_results_from_annotations -v`  
Expected: PASS；聚合的 T02 path、T04 geometry 和 N/A 计数与新键一致，完整 D4 报告由 Task 10 验收。

- [ ] **Step 6: 提交**

```bash
git add scripts/rs_evaluation/score.py scripts/rs_evaluation/vocab.py \
  scripts/rs_evaluation/aggregate.py scripts/rs_evaluation/tests/test_scoring.py \
  scripts/rs_evaluation/tests/test_pipeline.py
git commit -m "feat(evaluation): derive task results from native artifacts" \
  -m "Co-Authored-By: Kimi <noreply@anthropic.com>"
```

### Task 10: 新 D4、N_full 与无成本聚合报告

**Files:**
- Modify: `scripts/rs_evaluation/score.py`
- Modify: `scripts/rs_evaluation/aggregate.py`
- Modify: `scripts/rs_evaluation/report.py`
- Modify: `scripts/rs_evaluation/cli.py`
- Create: `scripts/rs_evaluation/tests/test_d4.py`
- Delete: `scripts/rs_evaluation/tests/test_d4_inputs.py`
- Test: `scripts/rs_evaluation/tests/test_scoring.py`
- Test: `scripts/rs_evaluation/tests/test_pipeline.py`

**Interfaces:**
- Produces: `end_to_end(ref, norm, d0, d1, d2, d3) -> dict`，条件为交付、D0、D1 召回、required D2、required D3、越界。
- Produces: `score_case(ref: dict, norm: dict, vocab: Vocabulary, *, annotation_root: Path, case_root: Path, d0: dict) -> dict`，每例包含 `reference.review_status/reference_eligibility`，不再有 source_group/cost/tool_calls。
- Produces: `render(evaluation, summary, cases, annotation_manifest)`；覆盖信息来自逐例投影，不读取旧 reference_manifest。
- Produces: `N_full` 仅由真值审核与逐维可评资格决定，与 Agent q/得分分开。

- [ ] **Step 1: 写完整 D4 真值表**

覆盖：D0 错误/零分母、D1 漏 presence、partial FN、exhaustive FN、extra FP、required 漏报、optional/negative 失败、q=0/None、pending/in_progress、契约无效、越界、关联歧义。

```python
assert verdict(extra_fp=True, optional_failed=True, negative_failed=True) != "fail"
assert verdict(exhaustive_fn=1) == "fail"
assert verdict(required_association="ambiguous") == "unverified"
assert verdict(review_status="pending_review", all_agent_results_correct=True) == "unverified"
```

fail 优先于 unverified；任何 required 未解决不得 pass。

- [ ] **Step 2: 写 N_full 与报告清理测试**

- reviewed+完整参考+q=0：计入 N_full 且 fail。
- reviewed+完整参考+Agent 关联歧义：保留 full 资格但 verdict=unverified。
- D0/D1/D2/D3 任一缺参考：不计 N_full。
- pending+表面全对：不得 pass。
- full 子集单独计算 pass/fail/unverified、保守范围和观测组范围，非 full 不混入。

递归断言 normalized/scores/rows/protocol/report 不含 cost、tool_call_accuracy/success_rate、input_fields、文本正则、source_profile、旧 D4 summary/evidence 变体。

- [ ] **Step 3: 运行并确认旧 D4/聚合失败**

Run: `PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen python -m unittest scripts.rs_evaluation.tests.test_d4 scripts.rs_evaluation.tests.test_scoring -v`  
Expected: FAIL，D0 尚未直接门控，N_full 仍要求全概念 exhaustive。

- [ ] **Step 4: 实现新 D4 和聚合**

D0 要求 accuracy=1 且 denominator>0；D1 只让 FN/漏 presence 阻断，额外 FP 留在 D1；D2/D3 仅 required 门控。明确漏报为 fail，参考/关联不可评为 unverified。删除状态膨胀、总结证据、旧五字段、tool_call_eval 和 cost。

- [ ] **Step 5: 重写聚合、rows 与报告**

所有概念/范围的 exhaustive P/R/F1 通用聚合，partial 只报标注召回；保留有定义的观测组宏平均。`E2E_full=n_pass_full/N_full`，full 子集独立统计。删除成本、工具成功率/准确率、source group 和旧输入字段章节；报告明确 pending 诊断边界。

- [ ] **Step 6: 运行评价全量测试**

Run: `PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen python -m unittest discover -s scripts/rs_evaluation/tests -v`  
Expected: PASS；当前 pending 样例不被报告为正式 D4 通过。

- [ ] **Step 7: 提交**

```bash
git add scripts/rs_evaluation/score.py scripts/rs_evaluation/aggregate.py \
  scripts/rs_evaluation/report.py scripts/rs_evaluation/cli.py \
  scripts/rs_evaluation/tests/test_d4.py scripts/rs_evaluation/tests/test_d4_inputs.py \
  scripts/rs_evaluation/tests/test_scoring.py scripts/rs_evaluation/tests/test_pipeline.py
git commit -m "feat(evaluation): gate D4 on annotated D0-D3 coverage" \
  -m "Co-Authored-By: Kimi <noreply@anthropic.com>"
```

### Task 11: 删除死链路、同步文档并执行全量验收

**Files:**
- Delete: `scripts/rs_evaluation/reference.py`
- Delete: `scripts/rs_evaluation/textparse.py`
- Delete: `scripts/rs_evaluation/tests/test_textparse.py`
- Modify: `AGENTS.md`
- Modify: `README.md`
- Modify: `scripts/README.md`
- Modify: `scripts/rs_forward/README.md`
- Modify: `scripts/rs_forward/PACKAGES.md`
- Modify: `scripts/rs_evaluation/D0.md`
- Modify: `scripts/rs_evaluation/annotation_templates/README.md`
- Modify: `RS-Dataset/annotations/README.md`
- Modify: `mcp_server/README.md`
- Modify: `tools/BasicOperations/README.md`
- Modify: `docs/benchmark构建方法/rs-benchmark-five-dimension-evaluation-plan-2026-10-26.md`
- Modify: `docs/benchmark构建方法/rs-benchmark-dataset-annotation-plan-2026-11-03.md`
- Modify: `docs/benchmark构建方法/rs-benchmark-functional-architecture-2026-11-03.md`

**Interfaces:**
- Consumes: 所有前序任务最终接口。
- Produces: 仅 v2/2.0/0.7 的活动代码与操作文档；旧文件只作为不改写的历史资料存在。

- [ ] **Step 1: 写最终无旧链路检查**

用搜索证明活动代码没有 `build_reference`、`textparse`、`input-summary-v1` 路由、coverage/text 评分、工具准确率或成本输出；规格、合法历史章节、迁移记录和 resources/legacy 显式豁免，不误删历史说明。

- [ ] **Step 2: 删除死文件并同步文档**

先确认 `annotation_drafts.py` 已接管 init helper，再删除 reference/textparse。文档统一 annotation-only evaluate、私有 Schema 登记、新 D4、迁移命令和旧批次拒绝；更新本机 README 但不覆盖无关人工说明。

- [ ] **Step 3: 运行目录、前向、评价和 MCP 全量测试**

```bash
uv run scripts/validate_benchmark_catalogs.py
uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -v

tools/BasicOperations/.venv/bin/python -B -m unittest discover -s scripts/rs_forward/tests -v

PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen \
  python -m unittest discover -s scripts/rs_evaluation/tests -v

mcp_server/.venv/bin/python -B -m pytest tools/contracts/tests mcp_server/tests -q -p no:cacheprovider
```

Expected: 全部 PASS，无真实模型推理。

- [ ] **Step 4: 运行 Harness、迁移后校验和只读复核**

```bash
RS_HARNESS_TEST_ROOT="$HARNESS_ROOT" "$HARNESS_ROOT/.venv/bin/python" -B -m unittest \
  scripts/rs_forward/tests/test_config.py scripts/rs_forward/tests/test_harness_adapter.py \
  scripts/rs_forward/tests/test_parallel.py scripts/rs_forward/tests/test_feedback.py \
  scripts/rs_forward/tests/test_batch.py scripts/rs_forward/tests/test_submission.py -v

PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen \
  python -m rs_evaluation.cli validate-annotations --dataset-root RS-Dataset
```

对旧合成批次执行 recheck/evaluate，Expected: `unsupported_result_schema`，且不生成 recheck/evaluation 产物。不得再次 `--apply` 已完成迁移。

- [ ] **Step 5: 检查差异和历史文件保护**

Run: `git diff --check`、`git status --short`。  
核对 `resources/legacy/` 和历史 `runs/` 未改；迁移计划中的受保护真值和资产 SHA 仍一致；当前 25 份仍全部 pending_review。记录 Harness 等任何未实际运行的集成测试及原因，不宣称未执行的验证。

- [ ] **Step 6: 提交**

```bash
git add AGENTS.md README.md scripts mcp_server tools/BasicOperations/README.md \
  docs/benchmark构建方法
git commit -m "chore: remove legacy evaluation paths and sync docs" \
  -m "Co-Authored-By: Kimi <noreply@anthropic.com>"
```

`RS-Dataset/annotations/README.md` 与迁移数据一样仅作本机更新，不强行加入 Git；最终报告记录其变更和校验结果。
