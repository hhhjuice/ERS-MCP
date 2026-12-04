# 移除 FLAIR / SatMAE / DPA / MSTAR-SCA-CoNet / TornadoNet / FMoW 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 从本仓库移除六个效果不达标的算法后端及其全部本地数据，同时保持"公共目录 = 已注册工具覆盖面"的不变量。

**Architecture:** 仓库内容分两步提交：先原子地删除后端目录、Schema、权重清单、注册表条目，并同步收缩公共目录（任务 T09/T10、三个孤立要素）和全部静态期望；再更新文档。本地未跟踪资产（权重、虚拟环境、基准样本、输出产物）在两个提交完成并通过完整验证之后才删除。公共响应契约 `schema_version=4.0` 不变；目录 `catalog_version` 升为 7.0.0。

**Tech Stack:** Python 3.11（`mcp_server/.venv`）、pytest、unittest、uv、Git。

**Spec:** 无独立 spec 文件。依据是 2026-12-04 grilling 会话确认的共识，完整复述见下方「Global Constraints」与「固定标识」。

## Global Constraints

- **只动本仓库。** `/file/heguozhen/RS-BenchMark-Data/`、`/home/heguozhen/Workspace/RS-BenchMark/` 以及 `RS-Data/outputs/{projects,change_examples}`、`ERS-MCP组会汇报.pptx`、`ERS-MCP组会汇报_离线演示.zip`、`RS-Data/data/uploads/`、`RS-Data/outputs/real-weight-acceptance/deployment-validation/` 一律不碰。
- **直接在 `main` 上修改，不建分支。** 按用户决定只有两个提交：提交 ① 在 Task 3 末尾（Task 1–3 的全部代码与测试，原子可绿），提交 ② 在 Task 4 末尾（文档）。Task 1、Task 2 结束时不提交。
- **本地资产删除（Task 5）不可逆，只能在提交 ①② 都完成之后执行。**
- **保持不变：** 公共响应契约 `schema_version="4.0"`；目录 `schema_version="3.1.0"`；任务 ID T11、T12 不重排；`docs/superpowers/` 下的历史计划与设计文档；`RS-Data/outputs/dataset_output/{index.html,classes.html}`（无生成器，保留为历史快照，其中会有失效条目）；`scripts/dataset_tool_acceptance.py:833` 的默认 inventory 路径；`resources/TaskSet.json` 中 T01 的 `sar_detected` 数据类型（T01 仍被 DRNet/P2Net 覆盖，不属于孤立条目）。
- **不重跑其余 12 个算法的任何验收**：它们的代码、权重和样本均未变化。
- **数字映射（文档与测试一律按此）：**

  | 项 | 删除前 | 删除后 |
  | --- | ---: | ---: |
  | 工具总数 | 37 | 27 |
  | 基础操作工具 | 12 | 12 |
  | 算法推理接口 | 18 | 12 |
  | 模型查询接口 | 7 | 3 |
  | 算法方法 / 后端运行时 | 18 / 19 | 12 / 13 |
  | 公共任务 | 12（T01–T12） | 10（T01–T08、T11、T12） |
  | 公共要素 | 15 | 12 |
  | `catalog_version` | 6.0.0 | 7.0.0 |
  | `RS-Weights` 登记（按各目录 manifest 统计） | 57 项 / 30924690594 字节 | 46 项 / 22285221852 字节 |
  | 基准样本 | 90 | 60 |
  | `run.sh --list-runtimes` | 19 行数据 | 13 行数据，tools 列合计 27 |

- **验证命令（仓库根执行）：**
  - 网关与契约：`mcp_server/.venv/bin/python -m pytest tools/contracts/tests mcp_server/tests -q -p no:cacheprovider`（含 `test_public_mcp.py`，会拉起 12 个算法后端并用 `cuda:0` 推理）
  - 维护脚本：`uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -v`
  - 目录校验：`uv run scripts/validate_benchmark_catalogs.py`
  - 权重清单：`mcp_server/.venv/bin/python scripts/validate_tool_weights.py`
  - Python 代码 4 空格缩进，沿用所在文件的既有风格。

## Review Focus

1. 基准清单里若仍有一行指向已删除的工具，必须在跑任何模型之前报错 → Task 2 `test_removed_tool_row_is_rejected`。
2. 本机 `roots.local.toml` 的 `gateway.runtimes` 若仍列出已删除的 runtime，网关必须明确拒绝而不是静默忽略 → Task 1 `test_removed_runtime_ids_are_rejected_by_gateway_selection`。
3. 客户端调用已删除的工具 ID 必须得到 `-32602`（未知工具） → Task 3 在 `test_unified_discovery_schemas_errors_and_legacy` 中的循环断言。
4. `summarize()` 的通过标志必须跟随清单声明的样本数，而不是写死的 90 → Task 2 `test_summary_pass_flag_follows_declared_package_count`。
5. 裁剪后的聚合摘要不得夸大覆盖面：`summary.json` 的两个计数字典必须与保留行重算结果完全一致 → Task 5 步骤 7 的精确值断言。

## 固定标识（各任务直接引用，不得另起名字）

```
REMOVED_METHODS      = {flair, satmae, dpa, fmow, mstar_sca_conet, tornadonet}
REMOVED_RUNTIME_IDS  = {flair, satmae, dpa, fmow, mstar_sca_conet, tornadonet}
REMOVED_TOOL_IDS     = {flair_list_models, flair_predict_land_cover, satmae_list_models,
                        satmae_classify_scene, dpa_list_models, dpa_predict_land_cover,
                        fmow_list_models, fmow_classify_land_use, mstar_sca_conet_classify_targets,
                        tornadonet_detect_building_damage}
REMOVED_CONFIG_KEYS  = {flair, satmae-rgb, satmae-temporal, fmow, dpa-wuhan, dpa-chengdu,
                        dpa-shanghai, dpa-beijing, dpa-guangzhou, mstar, tornadonet}
REMOVED_SAMPLE_IDS   = {031..050, 071..075, 081..085}   # 共 30 个
REMOVED_UNIT_DIRS    = {dpa-beijing, dpa-chengdu, dpa-guangzhou, dpa-shanghai, dpa-wuhan,
                        flair, fmow, mstar, satmae-rgb, satmae-temporal, tornadonet}
REMAINING_METHODS    = ("PolyWorld", "ASD", "DRNet", "P2Net", "RoofMapNet", "SAM-Road",
                        "Prithvi-EO", "RoofMaterial", "DamageTriage", "HiFRD-SegFormer",
                        "Pix2Poly", "SGGToolkit")
```

---

### Task 1: 目录、注册表与静态期望

**Files:**
- Modify: `mcp_server/tests/deployment_expectations.py:11-23`
- Modify: `mcp_server/tests/test_contracts.py:154-161`
- Modify: `scripts/tests/test_benchmark_catalogs.py:171-218`（与 `test_release_preserves_t02_and_honest_partial_support` 同一测试类）
- Modify: `tools/registry.json`、`resources/TaskSet.json`、`resources/GlobalElementList.json`
- Modify: `tools/contracts/tests/test_weights.py:18`、`scripts/validate_tool_weights.py:10`
- Delete: `tools/RemoteSensingAlgorithms/{FLAIR,SatMAE,DPA,MSTAR-SCA-CoNet,TornadoNet,FMoW}/`
- Delete: `tools/contracts/schemas/` 下 20 个文件，即 `REMOVED_TOOL_IDS` 中 10 个工具各自的 `.input.schema.json` 与 `.output.schema.json`（其中 5 个 input 文件内容为空、不含算法名，按内容搜索会漏掉）。74 个 Schema 保留 54 个。
- Delete: `RS-Weights/{FLAIR,SatMAE,DPA,MSTAR-SCA-CoNet,TornadoNet,FMoW}/manifest.json`

**Interfaces:**
- Produces: `mcp_server/tests/deployment_expectations.py` 新增模块级 `REMOVED_TOOL_IDS: frozenset[str]`（Task 3 使用）；`ALGORITHM_TOOLS` 收缩为 15 个工具；`PRODUCTION_TOOLS` 因而等于 27 个。

- [x] **Step 1: 先改期望与测试，确认变红**

  `deployment_expectations.py`：在 `ALGORITHM_TOOLS` 之前加入
  ```python
  REMOVED_TOOL_IDS = frozenset({
      "flair_list_models", "flair_predict_land_cover", "satmae_list_models", "satmae_classify_scene",
      "dpa_list_models", "dpa_predict_land_cover", "fmow_list_models", "fmow_classify_land_use",
      "mstar_sca_conet_classify_targets", "tornadonet_detect_building_damage",
  })
  ```
  并从 `ALGORITHM_TOOLS` 删掉这 10 个 ID。

  `test_contracts.py` 的 `expected` 改为
  ```python
      expected = [
          "p2net", "p2net", "drnet", "polyworld", "pix2poly", "pix2poly",
          "roofmapnet", "asd",
      ] + ["basic_shared"] * 12 + [
          "samroad", "prithvi", "roofmaterial", "damagetriage",
          "hifrd_segformer", "sgg", "sgg",
      ]
  ```
  并新增
  ```python
  def test_removed_runtime_ids_are_rejected_by_gateway_selection():
      from ers_mcp.gateway import BenchmarkGateway
      for runtime_id in ("flair", "satmae", "dpa", "fmow", "mstar_sca_conet", "tornadonet"):
          with pytest.raises(ValueError, match=f"Unknown runtime ID {runtime_id!r}"):
              BenchmarkGateway(runtime_ids=[runtime_id])
  ```

  `test_benchmark_catalogs.py`：
  - `test_t01_admits_detected_sar_target_chips`：删掉最后两行（`tools = {...}` 与对 `mstar_sca_conet_classify_targets` 的断言）。
  - `test_release_preserves_t02_and_honest_partial_support`：任务 ID 列表断言改为 `["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T11", "T12"]`；删掉对 `tasks["T10"]["name"]`、`flair_predict_land_cover`、`fmow_classify_land_use`、`dpa_predict_land_cover`、`satmae_classify_scene` 的断言；`len(self.elements["elements"])` 改为 12。
  - 删除整个 `test_fmow_element_mapping_admits_only_semantic_equivalents`。
  - 新增
  ```python
  def test_release_drops_uncovered_tasks_and_elements(self):
      self.assertEqual(self.tasks["catalog_version"], "7.0.0")
      self.assertEqual(self.elements["catalog_version"], "7.0.0")
      self.assertEqual([task["task_id"] for task in self.tasks["tasks"]],
                       ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T11", "T12"])
      self.assertFalse({"cropland", "storage_tank", "water_body"}
                       & {e["element_id"] for e in self.elements["elements"]})
      methods = {tool["method_id"] for tool in self.registry["tools"]}
      self.assertFalse(methods & {"flair", "satmae", "dpa", "fmow", "mstar_sca_conet", "tornadonet"})
      self.assertEqual(len(self.registry["tools"]), 27)
  ```

  Run: `mcp_server/.venv/bin/python -m pytest mcp_server/tests/test_contracts.py -q -p no:cacheprovider` 与 `uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -p 'test_benchmark_catalogs.py' 2>&1 | tail -15`
  Expected: 前者 FAIL（注册表仍含 10 个工具、runtime 仍可被选中）；后者 FAIL（`catalog_version` 仍是 6.0.0、T09 仍在、要素仍是 15）。

- [x] **Step 2: 收缩注册表与公共目录**

  `tools/registry.json`：删除 `runtimes` 下 `REMOVED_RUNTIME_IDS` 六个键；删除 `tools` 数组中 `method_id ∈ REMOVED_METHODS` 的 10 个条目（含 FMoW 的 `label_to_element`）。保持 2 空格缩进与文件末尾换行。
  `resources/TaskSet.json`：删除 `task_id` 为 `T09`、`T10` 的两个条目；`"catalog_version"` 改为 `"7.0.0"`。
  `resources/GlobalElementList.json`：删除 `element_id` 为 `storage_tank`、`water_body`、`cropland` 的三个条目；`"catalog_version"` 改为 `"7.0.0"`。

- [x] **Step 3: 删除独占文件**

  Run:
  ```bash
  git rm -r -q tools/RemoteSensingAlgorithms/FLAIR tools/RemoteSensingAlgorithms/SatMAE tools/RemoteSensingAlgorithms/DPA tools/RemoteSensingAlgorithms/MSTAR-SCA-CoNet tools/RemoteSensingAlgorithms/TornadoNet tools/RemoteSensingAlgorithms/FMoW
  git rm -q RS-Weights/{FLAIR,SatMAE,DPA,MSTAR-SCA-CoNet,TornadoNet,FMoW}/manifest.json
  git rm -q tools/contracts/schemas/{dpa_list_models,dpa_predict_land_cover,flair_list_models,flair_predict_land_cover,fmow_classify_land_use,fmow_list_models,satmae_classify_scene,satmae_list_models,mstar_sca_conet_classify_targets,tornadonet_detect_building_damage}.{input,output}.schema.json
  ```
  Expected: `git status --short | grep -c '^D '` 输出 `174`（算法目录 148 + Schema 20 + 清单 6）；`git ls-files tools/contracts/schemas | wc -l` 输出 `54`。六个目录在磁盘上仍留有被忽略的 `.venv`，本任务不删，Task 5 处理。

- [x] **Step 4: 收缩 METHODS 元组**

  把 `tools/contracts/tests/test_weights.py:18` 与 `scripts/validate_tool_weights.py:10` 的 `METHODS` 都改为 `REMAINING_METHODS`。

- [x] **Step 5: 验证变绿**

  Run: `uv run scripts/validate_benchmark_catalogs.py`
  Expected: 退出码 0，输出中 `catalog_version` 为 `7.0.0`。
  Run: `uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -p 'test_benchmark_catalogs.py' -v 2>&1 | tail -5`
  Expected: `OK`。
  Run: `mcp_server/.venv/bin/python -m pytest tools/contracts/tests mcp_server/tests/test_contracts.py -q -p no:cacheprovider`
  Expected: 全部 passed。
  Run: `mcp_server/.venv/bin/python scripts/validate_tool_weights.py`
  Expected: `"status": "verified"`，`methods` 恰好 12 项。
  Run: `git grep -n -i -E 'flair|satmae|tornadonet|fmow|mstar|scaconet|\bdpa\b' -- tools/contracts tools/registry.json resources RS-Weights`
  Expected: 只剩 `RS-Weights/README.md`（Task 4 处理）。

---

### Task 2: 验收脚本与其测试

**Files:**
- Test: `scripts/tests/test_dataset_tool_acceptance.py:20-24,69-104,133-140,158-181,404,477`
- Test: `scripts/tests/test_algorithm_device_acceptance.py:461-531`
- Modify: `scripts/dataset_tool_acceptance.py:46-51,66,108-114,131-132,800`
- Modify: `scripts/algorithm_device_acceptance.py:423-424,431-435,455-460,865,962`
- Modify: `scripts/prepare_algorithm_acceptance_inputs.py:114-147,204,207`
- Modify: `scripts/mcp_auxiliary_acceptance.py:19-22`

**Interfaces:**
- Consumes: Task 1 之后的 `tools/registry.json`。
- Produces: `build_manifest(dataset_root, inventory_path, registry_path, *, expected_count=60, gpu_uuid, gpu_index=3)`；`summarize(run)['all_packages_passed']` 以 `manifest['package_count']` 为准；`MODEL_TOOLS` 为 3 项。

- [x] **Step 1: 先改测试，确认变红**

  `test_dataset_tool_acceptance.py`：
  - 夹具不再依赖 Pillow（Pillow 原只用于写 SatMAE 时间戳；标准验证环境没有 Pillow，带夹具的测试此前一直被跳过），样本文件写入固定字节。
  - `fixture(self, root, *, method='p2net')`：去掉 `timestamp` 参数、`PngInfo` 与 `acquisition_time`；清单行的 `tool_id` 取自类属性 `TOOLS = {'p2net': 'p2net_classify_ships', 'samroad': 'samroad_extract_road_network'}`。
  - `test_freezes_package_identity_hash_and_real_timestamp_for_satmae` 改名为 `test_freezes_package_identity_hash_and_model_for_samroad`（以 `fixture(root, method='samroad')` 调用），断言改为：`case['package_id'] == 'pkg-a'`、`case['arguments']['model_id'] == 'samroad-road-v1'`、`case['device'] == 'gpu'`、`case['assets'][0]['sha256'] == row['sha256']`，且 `'timestamp' not in case['arguments']['inputs'][0]`。
  - 删除 `test_missing_time_is_not_synthesized`。
  - `test_wrong_tool_mapping_is_rejected` 里的 `tool_id` 改为 `'samroad_extract_road_network'`。
  - 新增
  ```python
  def test_removed_tool_row_is_rejected(self):
      with tempfile.TemporaryDirectory() as directory:
          root = Path(directory); inventory, registry, _ = self.fixture(root)
          registry.write_text(json.dumps({'tools': []}))
          with self.assertRaisesRegex(ValueError, 'mapping'):
              self.build(root, inventory, registry)
  ```
  - 新增
  ```python
  def test_summary_pass_flag_follows_declared_package_count(self):
      with tempfile.TemporaryDirectory() as directory:
          root = Path(directory); self.completed_run(root, count=2)
          self.assertTrue(acceptance.summarize(root)['all_packages_passed'])
  ```
  - `completed_run`（承载合成证据，须用 CPU 方法：`validate_success` 要求审计的 `device_actual` 等于请求设备）：`method_id='p2net'`、`tool_id='p2net_classify_ships'`、不含 `model_id`、`device='cpu'`、`requested='cpu'`、`'device_requested': 'cpu'`、会话文件 `dict(method='p2net', device='cpu', attempts=attempts)`；`inputs[0]` 去掉 `'timestamp'`；两处 `glob('satmae-*/completion.json')` 改为 `'p2net-*/completion.json'`。默认 `count=90` 不变。

  `test_algorithm_device_acceptance.py` 的 `PredictionInputIdentityTests`：`classification()` 与 `check()` 的 `tool`/`expected_tool` 改为 `'p2net_classify_ships'`；去掉 `temporal` 参数及注入 warnings 的两行；删除 `test_real_satmae_temporal_primary_path_covers_its_group`、`test_explicit_temporal_images_cover_their_actual_paths`、`test_temporal_images_cannot_hide_wrong_path`。

  Run: `uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -p 'test_dataset_tool_acceptance.py' 2>&1 | tail -15`
  Expected: FAIL/ERROR，原因有二：`samroad` 尚不在 `MODELS` 中导致 `KeyError: 'model_id'`；`all_packages_passed` 对 `count=2` 的运行仍为 False。

- [x] **Step 2: 改 `scripts/dataset_tool_acceptance.py`**

  `MODELS = {'samroad': 'samroad-road-v1', 'sgg': 'sgg-rpcm-hbb-sgdet-v1'}`；`CPU_METHODS = {'asd', 'p2net', 'roofmaterial', 'damagetriage'}`；删除整段 `if method == 'satmae':`；`device='cpu' if method in CPU_METHODS else 'gpu'`；`timeout_seconds=1800 if method == 'samroad' else 900`；`expected_count=60`；`summarize()` 中 `'all_packages_passed': len(rows) == manifest['package_count'] and counts == {'success': manifest['package_count']}`。

- [x] **Step 3: 改其余三个脚本**

  `algorithm_device_acceptance.py`：删除 `temporal = (...)` 两行、`images = row.get("images")` 及其 `if images is not None:` 整块、`if temporal and images is None ...` 整块；第 865 行报告文案删去"DPA 五个 profile 使用同一真实四通道测试窗口，不声称五城市匹配；"；第 962 行集合改为 `{"RoofMaterial"}`。
  `prepare_algorithm_acceptance_inputs.py`：删除从 `# Test CSV records the split independently of the storage directory.` 到 DPA 五城市 `register(...)` 循环结束的整块（第 114–147 行），以及 `register("mstar", ...)`、`register("tornadonet", ...)` 两行。`staging` 目录仍被 STAR 使用，保留。
  `mcp_auxiliary_acceptance.py`：`MODEL_TOOLS = ('p2net_list_models', 'pix2poly_list_models', 'sgg_list_models')`。

- [x] **Step 4: 验证变绿**

  Run: `uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -v 2>&1 | tail -5`
  Expected: `OK`，无 fail/error/skip 以外的异常。

---

### Task 3: 公开 MCP 期望、Schema 导出、完整验证（提交 ①）

**Files:**
- Modify: `mcp_server/tests/test_public_mcp.py:84,97-98,175-176,194,196,230,232`

**Interfaces:**
- Consumes: Task 1 的 `REMOVED_TOOL_IDS`（`from deployment_expectations import ...` 的现有导入处一并导入）。

- [x] **Step 1: 改 `test_public_mcp.py`**

  第 84 行 `"flair_list_models"` 改为 `"p2net_list_models"`（该测试验证基础部署不发布算法工具）。在 `test_unified_discovery_schemas_errors_and_legacy` 的 `assert set(listing) == PRODUCTION_TOOLS` 之后加入
  ```python
              assert not REMOVED_TOOL_IDS & set(listing)
              for removed in REMOVED_TOOL_IDS:
                  with pytest.raises(MCPError) as error:
                      await client.call_tool(removed, {})
                  assert error.value.code == -32602
  ```
  删除第 175–176 行（`satmae_classify_scene` 的 `model_id` 注入）。删除两处目录/模块映射元组中的 `MSTAR-SCA-CoNet` 与 `TornadoNet` 两项。

- [x] **Step 2: Schema 导出一致性**

  Run: `mcp_server/.venv/bin/python mcp_server/scripts/export_schemas.py`
  Expected: 正常退出。随后 `git status --short tools/contracts/schemas | grep -v '^D '` 无输出（除已暂存的 20 个删除外无任何变化）。若出现其他 Schema 被改写，**不要**暂存它们，记录文件名后继续。

- [x] **Step 3: 完整验证**

  Run: `bash mcp_server/run.sh --list-runtimes`
  Expected: 表头加 13 行数据，不含 `REMOVED_RUNTIME_IDS`，tools 列合计 27。
  Run: Global Constraints 列出的四条验证命令（pytest 全量、unittest 全量、目录校验、权重清单）。
  Expected: pytest 全部 passed（集成测试在 `cuda:0` 上真实推理）；unittest `OK`；校验退出码 0；权重 `"status": "verified"`。

- [x] **Step 4: 提交 ①**

  ```bash
  git add -A tools/contracts/schemas tools/contracts/tests tools/RemoteSensingAlgorithms tools/registry.json RS-Weights resources mcp_server/tests scripts
  git commit -m "refactor(tools): remove FLAIR, SatMAE, DPA, MSTAR-SCA-CoNet, TornadoNet and FMoW"
  ```
  Expected: `git show --stat HEAD | tail -1` 为 191 个文件变更（174 删 + 16 改 + 1 新增）；`git status --short` 只剩未跟踪的计划文件 `docs/superpowers/plans/2026-12-04-remove-six-algorithms.md`。

---

### Task 4: 文档（提交 ②）

**Files:**
- Modify: `README.md:3,26,81`
- Modify: `mcp_server/README.md:3,93`
- Modify: `tools/README.md:3,88,106-121,154-169,202-209,218-225,236,242-245,252`
- Modify: `RS-Weights/README.md:16,18-19,21-23,26`
- Modify: `tools/contracts/README.md:23`
- Modify: `docs/ERS-MCP现有能力清单.md:3,35,44,68,72-89,99-100,105`
- Create（随本提交入库）: `docs/superpowers/plans/2026-12-04-remove-six-algorithms.md`

- [x] **Step 1: 按数字映射表更新计数**

  根 `README.md` 与 `mcp_server/README.md`：所有"37 个工具 / 18 项算法执行 / 7 项(个)模型查询 / 19 个后端 / 18 个算法方法"按映射表替换；在两个文件里再执行 `rg -n '\b(37|19|18) ?(个|项)' README.md mcp_server/README.md` 确认无残留。
  `tools/README.md`：第 3 行改为"27 个接口，其中 12 项为基础操作，12 项为算法执行，3 项为模型查询"；第 88 行"以下 12 个方法"；删除 `### FLAIR 航拍地表覆盖`、`### SatMAE 场景功能分类`、`### DPA 城市地表覆盖`、`### FMoW 场景功能分类`、`### MSTAR SCA-CoNet SAR 目标切片分类`、`### TornadoNet 街景建筑损伤检测` 六个小节（各 8 行，到下一个小节标题前为止）；第 236 行"以下 3 个接口"；删除模型查询表中 `flair_list_models`、`satmae_list_models`、`dpa_list_models`、`fmow_list_models` 四行；第 252 行"12 个算法方法各有独立环境，共计 13 个后端运行时"。
  `tools/contracts/README.md` 第 23 行改为"公共目录的 `catalog_version=7.0.0`、`schema_version=3.1.0`，任务编号为 T01–T08、T11、T12（T09、T10 随对应工具移除，其余编号不变）。"

- [x] **Step 2: 更新 `RS-Weights/README.md`**

  删除 `MSTAR-SCA-CoNet/`、`TornadoNet/`、`FLAIR/`、`SatMAE/`、`DPA/`、`FMoW/` 六行。`SGGToolkit/` 行的资产描述补上"2 份 HBB/OBB 检测权重"（其 manifest 实有 6 项，原表漏记 2 项，属既有遗漏）。第 26 行首句改为"清单登记合计 46 项资产、22285221852 字节，按各目录 manifest.json 统计；FLAIR、SatMAE、DPA、FMoW、MSTAR-SCA-CoNet、TornadoNet 已于 2026-12-04 移除。"，该段其余历史叙述保留。

- [x] **Step 3: 更新能力清单**

  第 3 行改为"截至 2026-12-04，全量注册表共有 **27 个 MCP 工具**。其中 **12 个基础操作工具**处理影像与几何，**15 个算法工具**按工作场景归类，包括 12 个推理接口及 3 个配套模型查询接口。"（去掉对旧提交哈希的引用）。第 35 行"T01–T12 对应公共任务集"改为"T01–T08、T11、T12 对应公共任务集"。删除 `mstar_sca_conet_classify_targets`（第 44 行）与 `tornadonet_detect_building_damage`（第 68 行）两行，以及 `### 地表覆盖制图（T09）`、`### 区域功能与土地利用判读（T10）` 两个小节整体（第 72–89 行）。第 99 行只把"18 个方法后端"改为"12 个方法后端"，其后带日期的历史核对记录原样保留。第 100 行改为"（10 项任务）""（12 类要素）""目录版本均为 7.0.0"。第 105 行删去"现有 SatMAE 时序配置返回场景类别，"，句子改为"现有 Prithvi 返回逐景灾害掩膜，DamageTriage 返回灾后建筑状态。"

- [x] **Step 4: 验证并提交 ②**

  Run: `git grep -n -i -E 'flair|satmae|tornadonet|fmow|mstar|scaconet|\bdpa\b' -- ':!docs/superpowers' ':!tools/RemoteSensingAlgorithms/SGGToolkit'`
  Expected: 仅 `RS-Weights/README.md` 中刻意保留的"已移除"说明一行（SGGToolkit 的 Visual Genome 标注 JSON 里英文单词 flair 属误匹配，已排除）。
  Run: `git grep -n -E '37 ?个(工具|接口)|19 ?个(后端|运行时)|18 ?(个|项)(算法|方法|推理)|7 ?(个|项)模型查询' -- README.md mcp_server/README.md tools/README.md RS-Weights/README.md tools/contracts/README.md`
  Expected: 无输出。注意 `tools/README.md` 中 DRNet 的"37 个细类"与工具计数无关，应保留。
  ```bash
  git add README.md mcp_server/README.md tools/README.md RS-Weights/README.md tools/contracts/README.md docs/ERS-MCP现有能力清单.md docs/superpowers/plans/2026-12-04-remove-six-algorithms.md
  git commit -m "docs: update capability counts after algorithm removal"
  ```
  Expected: `git status --short` 无输出。

---

### Task 5: 删除本地资产（不可逆）

**Files:** 仅未跟踪文件，无 Git 变更。

**Interfaces:**
- Consumes: 提交 ①② 已存在；`REMOVED_TOOL_IDS`、`REMOVED_SAMPLE_IDS`、`REMOVED_CONFIG_KEYS`、`REMOVED_UNIT_DIRS`。

- [x] **Step 1: 前置门禁**

  Run: `git status --short && git log --oneline -3`
  Expected: 工作区干净，最近两条提交是提交 ② 与提交 ①。把这两条提交和 Task 3 的验证结果展示给用户，**得到明确同意后再执行后续步骤**。

- [x] **Step 2: 删除算法目录残留与权重**

  Run: `rm -rf tools/RemoteSensingAlgorithms/{FLAIR,SatMAE,DPA,MSTAR-SCA-CoNet,TornadoNet,FMoW} && rm -rf RS-Weights/{FLAIR,SatMAE,DPA,MSTAR-SCA-CoNet,TornadoNet,FMoW}`
  Expected: `ls tools/RemoteSensingAlgorithms | wc -l` 为 12；`ls RS-Weights` 为 `README.md` 加 12 个目录。

- [x] **Step 3: 写一次性裁剪脚本并先做只读预检**

  写 `/tmp/prune_benchmark.py`（一次性脚本，用完即删；不接受参数），依次对 `R ∈ {RS-Data/data/dataset, RS-Data/outputs/dataset_output/data}` 执行：
  1. 以 `utf-8-sig`、`newline=''` 读 `R/90个数据样本_数据集对应关系.csv`，断言 90 行；`removed` = `tool_id ∈ REMOVED_TOOL_IDS` 的行，断言其 `sample_id` 集合恰为 `REMOVED_SAMPLE_IDS`；`kept` 为其余 60 行；断言 `kept` 的 `package_id` 与 `removed` 的不相交。
  2. 对每个被删 `sample_id`，删除 `R` 中名为 `<id>` 或以 `<id>.` 开头的文件，断言每个 id 至少删掉 1 个文件、两个根各删 30 个（031–035 没有伴生文件，`.hdr` 只属于 001–005）。
  3. 把 `kept` 写为 `R/60个数据样本_数据集对应关系.csv`（保留 BOM、`LF` 行结束、原列顺序与引号风格），然后删除旧 CSV。
  4. `R/packages.json`：只保留 `package_id ∈ kept` 的条目，断言剩 60；按原缩进（2 空格）写回，末尾保留换行。
  5. `R/算法工具_任务_要素对应关系.csv`：删除 `method_id ∈ REMOVED_METHODS` 的行，断言剩 12；其余行 `目录版本` 列中的"公共目录 6.0.0"替换为"公共目录 7.0.0"；同方言写回。

  脚本带 `--dry-run` 开关：先以 `--dry-run` 运行，Expected: 打印上述全部计数且所有断言通过、不写任何文件；再去掉开关正式运行，Expected: 同样的输出。运行后 `ls R | wc -l` 两个根均为 68（原 98 项：90 样本 + 5 个 `.hdr` + 3 个元数据文件；删去 30 个样本文件，旧 CSV 换成新 CSV）。

- [x] **Step 4: 删除输出目录中的专属产物**

  Run（以下全部使用绝对路径；bash 不会把 `{031..050,…}` 展开成 30 个 id，样本页面用循环删）: `rm -rf "$D/outputs/{dpa,flair,fmow,mstar_sca_conet,satmae,tornadonet}" "$D/flair-classes.html" "$D/lc_aerial_classes.json"`，再 `for i in $(seq 31 50) $(seq 71 75) $(seq 81 85); do rm -rf "$D/samples/$(printf '%03d' "$i")"; done`（删前先断言 30 个目标均存在）
  Expected: `ls outputs | wc -l` 为 15；`ls samples | wc -l` 为 60。
  Run（在 `RS-Data/outputs` 下）: `rm -rf flair fmow satmae`
  Run（在 `RS-Data/outputs/real-weight-acceptance` 下）: `rm -rf units/{dpa-beijing,dpa-chengdu,dpa-guangzhou,dpa-shanghai,dpa-wuhan,flair,fmow,mstar,satmae-rgb,satmae-temporal,tornadonet} flair-retry-without-proxy.log`
  Expected: `ls units | wc -l` 为 16。

- [x] **Step 5: 过滤 `dataset_output` 的聚合文件**

  用一次性 Python 脚本：`results.csv` 删除 `method_id ∈ REMOVED_METHODS` 的行（90 → 60，保留 BOM 与表头）；`class-vocabularies.json` 的 `algorithms` 删除键 `flair`、`satmae`、`dpa`、`fmow`、`mstar_sca_conet`、`tornadonet`（剩 `drnet, p2net, prithvi, roofmaterial, damagetriage, hifrd_segformer, sgg`），`numeric_and_geometry` 不动，以 2 空格缩进写回。

- [x] **Step 6: 过滤 `real-weight-acceptance` 的聚合文件**

  同一脚本：`results.csv` 删除 `tool_id ∈ REMOVED_TOOL_IDS` 的行（54 → 32）。`summary.json`：`rows` 按 `tool_id` 过滤为 16 条；`configurations` = 16；`units` = 保留行中非空 `cpu`/`gpu` 单元数 = 32；`unit_status_counts` 与 `configuration_counts` 分别按保留单元的 `status`、保留行的 `classification` 重新计数。`inputs.json`：`configs` 与 `assets` 各删除 `key ∈ REMOVED_CONFIG_KEYS` 的条目（27 → 16；`asd-header` 保留），其余键不动。写回前用 `head -c 60` 确认两文件缩进为 2 空格，按原样写回并保留末尾换行。

- [x] **Step 7: 验证**

  断言 `summary.json` 精确为：`configurations == 16`、`units == 32`、`unit_status_counts == {"available": 29, "input_evidence_insufficient": 2, "unsupported": 1}`、`configuration_counts == {"双设备可用": 14, "输入证据不足": 1, "仅 GPU 可用": 1}`、`len(rows) == 16`。
  Run: `find RS-Data -maxdepth 4 \( -iname '*flair*' -o -iname '*satmae*' -o -iname 'dpa*' -o -iname '*mstar*' -o -iname '*tornado*' -o -iname '*fmow*' \)`
  Expected: 只出现 `RS-Data/outputs/projects/` 下的路径（汇报材料，约定不动）。2026-12-04 实测另出现盘点时遗漏的隐藏目录 `RS-Data/.dataset_output_batch/`（生成 `dataset_output/` 的批处理工作区，187 MB，含 6 个算法的会话目录）；它不在本计划范围内，未处理，留待单独决定。
  Run: `git status --short`
  Expected: 无输出（本任务不产生 Git 变更）。

---

### Task 6: 最终冒烟并推送

- [x] **Step 1: 目录删除后的部署冒烟**

  Run: `bash mcp_server/run.sh --list-runtimes | awk -F'\t' 'NR>1{n++; s+=$3} END{print n, s}'`
  Expected: `13 27`。
  Run: `mcp_server/.venv/bin/python -m pytest mcp_server/tests/test_public_mcp.py -q -p no:cacheprovider`
  Expected: 全部 passed（证明算法目录从磁盘消失后 12 个后端仍能启动）。
  Run: `uv run scripts/validate_benchmark_catalogs.py`
  Expected: 退出码 0。

- [x] **Step 2: 推送**

  Run: `git push origin main`
  Expected: 推送成功；`git status -sb` 首行为 `## main...origin/main`，无 ahead 标记。
  若认证失败，不要改动任何配置，直接把错误原文报告给用户。

---

## 执行后记（2026-12-04，Native 执行）

按计划执行。以下是偏离计划之处及原因；执行账本随工作区删除，此处为留存记录。

- **测试夹具**：承载合成证据的 `completed_run` 改用 CPU 方法 `p2net`（`validate_success` 要求审计设备等于请求设备，GPU 方法需伪造整套 GPU 审计证据）；夹具去掉 Pillow 依赖，原本在标准验证环境里被静默跳过的 11 个测试得以运行。SatMAE 时序分支的删除由两条"例外已不存在"的拒绝测试护持（RED→GREEN）。
- **计划遗漏的计数**：`scripts/tests/test_mcp_auxiliary_acceptance.py`（19 → 15）；`tools/README.md` 的"目录与接口数量"汇总表和"后六项"→"后两项"。
- **`RS-Weights/README.md`**：原"55 项资产"本就过期（SGGToolkit 的 manifest 有 6 项，表中只列 4 项）；删除后按 manifest 统计为 46 项 / 22285221852 字节。
- **本地删除**：清单列名是中文表头；031–035 没有伴生文件，两处副本各删 30 个样本文件、剩 68 项；bash 不会把 `{031..050,…}` 展开成 30 个 id，改用 `seq` 并在删除前断言目标数量。
- **最终审查后的修复**（并入提交 ①）：三个验收脚本里写死的 `37`（工具总数）和 `prepare()` 里写死的 `27`（配置总数）会让验收重跑确定性失败。改为共享的 `require_full_discovery(listing, registered)` 和显式的 `CONFIGURATION_TOOLS`，各有以真实注册表为依据的测试；报告模板里的冻结总数改为按 manifest 推导或去掉数字。
- **未处理、待定**：盘点时遗漏的隐藏目录 `RS-Data/.dataset_output_batch/`（生成 `dataset_output/` 的批处理工作区，187 MB）不在计划范围内，保持未动。
