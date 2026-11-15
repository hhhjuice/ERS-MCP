# RS-MCP Independent Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 RS-BenchMark 的完整遥感 MCP 服务源码快照迁移到独立 Git 仓库 RS-MCP，并验证目录、契约、可迁移基础运行环境和完整后端集成边界。

**Architecture:** 从固定来源提交用 `git archive` 导出封闭路径集合，保持所有相对路径、字节和模式不变。新仓库只增加独立入口说明及 Superpowers 文档；先验证基础工具 relocated 部署，再重建全部后端并执行完整标准测试。

**Tech Stack:** Python 3.11、MCP Python SDK/stdio、uv 0.11.7、pytest、jsonschema、Git、现有遥感算法后端。

**Spec:** `docs/superpowers/specs/2026-11-15-rs-mcp-independent-migration-design.md`

## Global Constraints

- 来源固定为 `/home/heguozhen/Workspace/RS-BenchMark` 的 `64d9f62dd4096b4bf57dc130a24ded34940c32ef`；来源工作区和暂存区必须保持干净且不被修改。
- 目标固定为 `/home/heguozhen/Workspace/RS-MCP`；初始化独立 `main`，不保留过滤历史，不添加远端，不推送。
- 只迁移设计中的 2,156 个 Git 跟踪文件及新根 README/Superpowers 文档；运行代码、资源、Schema、注册表和锁文件不得改写。
- 不复制模型二进制、现有 `.venv`、缓存、本机未跟踪文档、前向/评分系统、RS-Dataset 内容或 runs；不通过链接指回来源仓库。
- 共 19 个后端加 1 个网关环境；`tools/contracts/uv.lock` 是共享库锁文件，不是独立后端。
- 不新增根许可证或作授权声明；保留各方法已有 LICENSE/NOTICE。
- 测试产物只写入 Git 忽略的 `RS-Dataset/outputs/` 或临时目录；不得提交环境、缓存、配置绑定和报告。
- 完整生产测试若被来源既有原生组件、环境或权重缺口阻断，必须实际记录并报告；不得改锁绕过、复用来源环境或宣称通过。

## Review Focus

- **来源在设计与复制间漂移：** 固定提交与干净状态必须同时满足；Task 1 Step 1 在初始化前阻断任何漂移。
- **漏复制相对路径依赖：** `../tools/contracts` 与 `tools/registry.json` 缺一不可；Task 2 Step 3 逐文件校验 2,156 个路径，Task 2 Step 5 验证目录引用闭包。
- **中文/空格路径、不同 cwd 或绝对路径残留破坏迁移：** Task 3 Step 4 使用现有 relocated 验收器验证离线重建、模块位置、4 次真实调用及持久化路径。
- **本机资产进入 Git：** Task 4 Step 5 检查跟踪文件后缀和路径组件，并要求最终 `git status` 干净。
- **既有部署缺口被误判为迁移回归或虚假成功：** Task 4 Steps 2–4 分开记录环境安装、完整 pytest 和权重清单验证；Task 3 的缩小注册表验收只作基础迁移证明。

---

### Task 1: 建立 Git 文档基线

**Files:**
- Existing: `docs/superpowers/specs/2026-11-15-rs-mcp-independent-migration-design.md`
- Existing: `docs/superpowers/plans/2026-11-15-rs-mcp-independent-migration.md`
- Create: `.git/`（由 Git 初始化，不手工编辑）

**Interfaces:**
- Consumes: 用户已批准的设计和固定来源提交。
- Produces: 目标仓库 `main` 及文档基线提交，供后续迁移提交使用。

- [ ] **Step 1: 验证来源与目标前置状态**

Run:

```bash
test "$(git -C /home/heguozhen/Workspace/RS-BenchMark rev-parse HEAD)" = "64d9f62dd4096b4bf57dc130a24ded34940c32ef"
git -C /home/heguozhen/Workspace/RS-BenchMark diff --quiet
git -C /home/heguozhen/Workspace/RS-BenchMark diff --cached --quiet
test ! -e /home/heguozhen/Workspace/RS-MCP/.git
```

Expected: 所有命令退出 0；任一失败则停止，不初始化或复制。

- [ ] **Step 2: 初始化独立 main 仓库**

Run: `git init -b main /home/heguozhen/Workspace/RS-MCP`  
Expected: 创建 `.git`，当前分支为 `main`，尚无文件被提交。

- [ ] **Step 3: 提交已批准设计与本计划**

```bash
git -C /home/heguozhen/Workspace/RS-MCP add \
  docs/superpowers/specs/2026-11-15-rs-mcp-independent-migration-design.md \
  docs/superpowers/plans/2026-11-15-rs-mcp-independent-migration.md
git -C /home/heguozhen/Workspace/RS-MCP commit -m "docs: design independent RS-MCP migration"
```

Expected: 提交只含上述两份文档，`git status --short` 为空。

### Task 2: 复制封闭源码集合并验证完整性

**Files:**
- Create: `.gitattributes`、`.gitignore`、`mcp_server/`、`tools/`、`resources/`、`schemas/`、`RS-Weights/`、原 Git 跟踪的 `docs/`、设计中列出的 12 个 `scripts/` 文件。
- Create: `README.md`
- Modify: `.gitignore`（仅移除 `/docs/` 整体忽略行）

**Interfaces:**
- Consumes: Task 1 的 Git 基线和固定来源提交。
- Produces: 与来源相同的 2,156 个迁移文件、独立入口说明、目录/维护测试通过证据及源码迁移提交。

- [ ] **Step 1: 在复制前运行存在性检查并确认失败**

Run: `test -f /home/heguozhen/Workspace/RS-MCP/mcp_server/rs_benchmark_mcp/__main__.py`  
Expected: 非零退出，因为网关尚未复制；若已存在则停止并调查意外变更。

- [ ] **Step 2: 从固定提交导出明确路径**

在一个 Bash 调用中执行，避免依赖跨调用变量：

```bash
git -C /home/heguozhen/Workspace/RS-BenchMark archive \
  --format=tar 64d9f62dd4096b4bf57dc130a24ded34940c32ef -- \
  .gitattributes .gitignore mcp_server tools resources schemas RS-Weights docs \
  scripts/algorithm_device_acceptance.py \
  scripts/dataset_tool_acceptance.py \
  scripts/mcp_auxiliary_acceptance.py \
  scripts/prepare_algorithm_acceptance_archives.py \
  scripts/prepare_algorithm_acceptance_inputs.py \
  scripts/seed_algorithm_acceptance_environment.py \
  scripts/validate_benchmark_catalogs.py \
  scripts/validate_tool_weights.py \
  scripts/tests/test_algorithm_device_acceptance.py \
  scripts/tests/test_benchmark_catalogs.py \
  scripts/tests/test_dataset_tool_acceptance.py \
  scripts/tests/test_mcp_auxiliary_acceptance.py \
  | tar -x -C /home/heguozhen/Workspace/RS-MCP
```

Expected: `git archive` 和 `tar` 均退出 0；不导出 `scripts/rs_forward/`、`scripts/rs_evaluation/`、三个前向入口或 `scripts/README.md`。

- [ ] **Step 3: 逐文件验证 SHA-256、类型和可执行位**

运行内联 Python 校验：以同一路径参数调用 `git -C <source> ls-files -z -- <paths>`，断言结果为 2,156 个唯一相对路径；逐一比较来源/目标字节的 SHA-256、是否符号链接及 `stat.S_IXUSR|stat.S_IXGRP|stat.S_IXOTH`，并检查所有符号链接解析后不越出来源/目标各自根目录。

Expected: 输出 `verified_files=2156`，无任何 mismatch、缺失、重复或越界链接。校验器只读，不保存为项目文件。

- [ ] **Step 4: 添加独立项目元数据**

编辑 `.gitignore`，只删除 `/docs/` 行，其他规则保持原样。创建根 `README.md`，包含：服务定位与 37 工具/19 后端摘要、完整来源哈希、`mcp_server/README.md` 安装导航、配置命令、目录/测试命令、权重和原生组件边界；不得新增许可证声明或引用本机绝对路径作为默认配置。

Run: `git diff --no-index -- /home/heguozhen/Workspace/RS-BenchMark/.gitignore /home/heguozhen/Workspace/RS-MCP/.gitignore`  
Expected: 退出 1 且差异仅为删除 `/docs/` 行；README 不含 `/home/`、`/file/` 或许可证授权声明。

- [ ] **Step 5: 验证公共目录与服务维护脚本**

在目标根运行：

```bash
uv run scripts/validate_benchmark_catalogs.py
uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -v
```

Expected: 目录校验输出包含 `"status": "valid"`；unittest 退出 0。记录通过/跳过数量，跳过不得被描述为已执行。

- [ ] **Step 6: 复查并提交源码快照**

再次运行 Step 3 的校验，但允许 `.gitignore` 是唯一预期内容差异；用 `git status --short` 确认新增项仅限迁移集合和根 README，然后：

```bash
git add .gitattributes .gitignore README.md mcp_server tools resources schemas RS-Weights docs scripts
git commit -m "feat: migrate remote sensing MCP service" \
  -m "Source: hhhjuice/RS-BenchMark@64d9f62dd4096b4bf57dc130a24ded34940c32ef"
```

Expected: 提交包含 2,156 个来源路径和根 README；除 `.gitignore` 外来源文件字节不变，提交后状态干净。

### Task 3: 重建网关/基础工具并验证 relocated MCP

**Files:**
- Consumes: `mcp_server/uv.lock`、`tools/BasicOperations/uv.lock`、`tools/contracts/uv.lock`。
- Consumes: `tools/BasicOperations/tests/acceptance/validate_relocation.py`、`tools/BasicOperations/tests/acceptance/evaluations/basic.xml`。
- Create (ignored): `mcp_server/.venv/`、`tools/BasicOperations/.venv/`、`RS-Dataset/outputs/rs-mcp-relocation*`。

**Interfaces:**
- Consumes: Task 2 的独立源码树。
- Produces: 可运行的基础 MCP 环境、真实 stdio 调用与 10 题只读 Schema 评测结果；报告留在忽略目录，不成为公开契约。

- [ ] **Step 1: 检查工具和磁盘前置条件**

Run: `command -v uv && uv --version && df -h /home/heguozhen/Workspace/RS-MCP`  
Expected: uv 可用；当前可用空间约 72 GB。若安装过程中空间不足，停止并报告，不删除来源或用户文件腾空间。

- [ ] **Step 2: 按冻结锁文件重建网关和基础后端**

在目标根运行：

```bash
uv sync --project mcp_server --frozen
uv sync --project tools/BasicOperations --frozen
tools/BasicOperations/.venv/bin/python -c "import rs_benchmark_mcp, rs_basic_operations, rs_tool_contracts; print('imports-ok')"
```

Expected: 两个环境创建成功，导入来自目标仓库；锁文件无 diff。

- [ ] **Step 3: 运行不依赖完整生产后端的测试**

```bash
tools/BasicOperations/.venv/bin/python -m pytest tools/BasicOperations/tests -q -p no:cacheprovider
mcp_server/.venv/bin/python -m pytest tools/contracts/tests mcp_server/tests \
  --ignore=mcp_server/tests/test_public_mcp.py -q -p no:cacheprovider
```

Expected: 两条命令退出 0；若有失败，先判断是否为复制/路径回归并修复后重跑，不能忽略。

- [ ] **Step 4: 执行现有离线 relocated 验收**

在目标根运行：

```bash
tools/BasicOperations/.venv/bin/python \
  tools/BasicOperations/tests/acceptance/validate_relocation.py \
  --work-dir RS-Dataset/outputs/rs-mcp-relocation \
  --uv-cache "$(uv cache dir)" \
  --report RS-Dataset/outputs/rs-mcp-relocation-report.json
```

Expected: 输出 `status=passed`、`tool_count=12`、`read_only_questions=10`；报告确认离线重建、4 次实际工具调用、中文/空格路径、cwd 独立、目标内模块导入和无绝对路径持久化。不得把 `inference_network_isolated=false` 改写为网络隔离通过。

- [ ] **Step 5: 通过目标 stdio 服务发现公共资源和提示词**

在 `RS-Dataset/outputs/rs-mcp-discovery-check/` 创建维护用临时注册表：保留来源注册表的 `schema_version`/`servers`，只保留 `basic_shared` runtime 及其 12 个工具。用 Python MCP Client 启动 `bash mcp_server/run.sh --registry <临时注册表>`，设置独立数据/输出根并从无关 cwd 运行；断言发现 12 个工具、提示词列表严格为 `rs_data_analysis_guide`，资源 URI 严格为 `rs://catalogs/task-set`、`rs://catalogs/global-element-list`、`rs://schemas/data-analysis-result`。读取提示词及三个资源，逐字节比对目标 `resources/` 对应文件。

Expected: stdio 初始化、工具/提示词/资源发现及读取全部成功；临时注册表和审计位于忽略目录。此检查与 Step 4 的真实工具调用共同满足端到端验证，但不声称启动完整 37 工具。

- [ ] **Step 6: 验证客户端配置绑定新仓库**

```bash
mkdir -p RS-Dataset/outputs/rs-mcp-client-check
mcp_server/.venv/bin/python mcp_server/scripts/client_config.py --format json \
  > RS-Dataset/outputs/rs-mcp-client-check/config.json
mcp_server/.venv/bin/python mcp_server/scripts/client_config.py --format toml \
  > RS-Dataset/outputs/rs-mcp-client-check/config.toml
```

解析两份输出，断言服务名为 `rs_benchmark_mcp`，启动命令/参数指向目标 RS-MCP 且不含来源 RS-BenchMark 路径。

Expected: 两种格式均可解析，配置使用新仓库；文件保持 Git 忽略。

### Task 4: 重建全部后端、执行完整标准验收并收尾

**Files:**
- Consumes: `mcp_server/README.md` 中其余 18 个算法环境的冻结安装命令。
- Create (ignored): 各工具 `.venv/`、测试缓存和临时输出。
- Modify: 仅在发现迁移引入的问题时修改对应文件，并增加回归验证后单独提交。

**Interfaces:**
- Consumes: Tasks 2–3 的完整源码和已验证基础环境。
- Produces: 全环境安装结果、完整 pytest 结果、权重部署边界和干净 Git 最终状态。

- [ ] **Step 1: 按 README 重建其余 18 个算法环境**

在目标根依次执行以下命令；逐条记录结果，一条失败不伪称后续环境已验证，也不改锁绕过：

```bash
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

Expected: 18 个命令均有明确成功/失败记录；成功环境的 Python 位于目标对应目录。失败按网络、原生 wheel、平台或磁盘分类，并继续完成不受阻的验证。

- [ ] **Step 2: 执行完整标准 pytest**

```bash
mcp_server/.venv/bin/python -m pytest tools/contracts/tests mcp_server/tests -q -p no:cacheprovider
```

Expected: 全部通过才可声明完整标准 pytest 通过。若失败，保存失败工具/后端和首个有效错误；来源既有部署阻断与迁移引入回归分别报告，后者必须修复并重跑。

- [ ] **Step 3: 核实权重部署状态**

Run: `mcp_server/.venv/bin/python scripts/validate_tool_weights.py`  
Expected: 按实际输出记录每个方法 `verified`/`error`。由于用户选择不复制模型二进制，缺失权重不是迁移源码缺失；不得把该命令的非零结果隐藏或写成权重验证通过。

- [ ] **Step 4: 汇总生产验证边界**

明确区分：37 工具源码迁移、12 基础工具 relocated 实际调用、完整 37 工具网关启动、真实权重推理、模型精度/泛化、DRNet/SGG 原生组件。只有实际执行的层级才能标记验证；Task 3 不替代完整 37 工具生产验收。

Expected: 最终报告逐项给出已验证、失败或未验证及对应命令/错误，无“全部通过”笼统结论。

- [ ] **Step 5: 清理本次临时产物并核对 Git/来源状态**

仅删除本次创建且不需要保留的 `RS-Dataset/outputs/rs-mcp-relocation*`、`rs-mcp-client-check` 和测试缓存；保留必要结果摘要用于最终回复，不删除既有文件。检查 `git ls-files` 不含 `.venv`、`__pycache__`、`.pytest_cache`、模型二进制、本地 roots/client 配置或测试报告。

```bash
git status --short
git diff --quiet
git diff --cached --quiet
git -C /home/heguozhen/Workspace/RS-BenchMark status --short
git -C /home/heguozhen/Workspace/RS-BenchMark diff --quiet
git -C /home/heguozhen/Workspace/RS-BenchMark diff --cached --quiet
git log --oneline --decorate -3
```

Expected: 目标与来源均无未提交变更；目标只有两个基线提交（若修复迁移问题则有明确额外提交），来源 HEAD 仍为固定提交。最终报告列出目标提交哈希和未验证边界。
