# RS-MCP 独立源码仓库迁移设计

日期：2026-11-15

## 意图

将 RS-BenchMark 中现有遥感 MCP 服务完整复制到空目录 `/home/heguozhen/Workspace/RS-MCP`，形成可独立维护的 Git 源码仓库。迁移保持当前工具行为、公开契约和目录布局，不重新设计服务。

来源仓库：`/home/heguozhen/Workspace/RS-BenchMark`  
来源提交：`64d9f62dd4096b4bf57dc130a24ded34940c32ef`（`main`，工作区与暂存区干净，本地领先远端 2 个提交）

用户已确认：只迁移源码与清单，不复制本机模型权重、现有虚拟环境或缓存。

## 当前服务与证据边界

- Python 3.11、stdio、统一网关 `rs_benchmark_mcp`，公共响应契约 4.0。
- 37 个公开工具：12 个基础操作、18 个算法执行接口、7 个模型查询接口。
- 18 个算法方法、19 个受管后端运行时；基础操作共享一个 CPU 运行时。
- `mcp_server/pyproject.toml` 通过 `../tools/contracts` 引用共享契约；各算法运行时同样使用相对路径本地依赖。
- `rs_tool_contracts.paths.project_root()` 通过 `tools/registry.json` 定位仓库根，因此保留相对目录结构即可独立解析，无需硬编码原仓库路径。
- 原 README 已说明：37 个工具源码已集成，但完整 37 工具启动、新增方法真实权重推理、DRNet/SGG 原生组件和部分运行时仍有既有部署阻碍。本次迁移不能把这些历史缺口写成已通过。
- 代码图谱证据采用 Verify 层级，项目 `home-heguozhen-Workspace-RS-BenchMark`，generation `2026-11-12T08:59:08Z`，已检查相关路径覆盖；忽略目录为 `.venv`、缓存等本机资产。文件清单和字节完整性以 Git 索引及直接文件校验为准，不以图谱作穷尽证明。

## 目标

1. 在新目录建立独立 Git 仓库，默认分支为 `main`，记录来源提交，不修改来源仓库。
2. 保留 MCP 网关、全部工具源码、测试、锁文件、资源、Schema、注册表、权重清单和直接相关的维护/验收脚本。
3. 保留原相对路径、可执行位和文件字节，确保现有 uv 路径依赖及运行时根目录发现机制继续工作。
4. 提供适用于独立仓库的入口说明和 Git 忽略规则，避免本机路径、凭证、权重、环境、数据和运行产物入库。
5. 在新仓库实际安装可安装的锁定环境，运行目录/契约/生命周期测试和真实 MCP 调用；完整生产集成与真实推理按实际条件验证并如实报告边界。
6. 将设计和实施计划纳入 Git，最终提交迁移结果；不添加远端、不推送。

## 非目标与反目标

- 不迁移 `scripts/rs_forward/`、`scripts/rs_evaluation/`、三个前向运行入口、RS-Harness、RS-Dataset、runs、评测答案或批次证据。
- 不迁移 `methods/` 开发上游、本机未跟踪文档、`.venv`、缓存、构建产物、原生 wheel、模型二进制或本地客户端配置。
- 不升级 MCP SDK、更改工具名/Schema、调整算法、修复既有模型或原生依赖问题。
- 不用指回 RS-BenchMark 的符号链接、Git 子模块或 `RS_BENCHMARK_ROOT` 默认值冒充独立迁移。
- 不复制权重后伪称 Git 可完整追踪部署，也不以替身测试宣称真实模型精度或完整 37 工具生产验收。
- 本次不是新 MCP 功能开发，不另建 10 题功能评测集；复用并执行现有契约、集成和验收测试。

## 方案比较与选择

### 方案 A：独立源码快照仓库（选择）

以来源提交为基线，用 `git archive` 导出明确路径，初始化新的 `main` 仓库，在设计/提交信息和入口 README 中记录来源哈希。

优点：目标仓库只含服务相关内容，历史清晰，路径依赖不变，无原仓库评测历史。代价：不保留逐文件原提交历史；来源哈希提供可追溯快照。

### 方案 B：过滤并保留原 Git 历史

用历史重写工具仅保留服务路径，再作为新仓库历史。

优点：保留文件演进。代价：引入额外历史重写工具和路径变更复杂性，容易带入已删除的评测/数据历史；对本次“复制当前服务并独立管理”的目标没有必要。

### 不采用：子模块或本机链接

它们不是完整复制，会使目标继续依赖原仓库，违背独立管理目标。

## 迁移范围

使用来源提交中的 Git 跟踪文件，保持相对路径：

- `mcp_server/`：完整网关、客户端配置生成器、Schema 导出器、测试、模板、README、`uv.lock`。
- `tools/`：完整 `BasicOperations/`、`GeneralPerception/`、`SpecialAnalysis/`、`contracts/`、注册表及其 Schema、锁文件、方法文档和测试。
- `resources/`：当前提示词、任务/要素目录、结果 Schema；`legacy/` 保持原样归档，不改变路由。
- `schemas/`：现有公共 Schema 集合。
- `RS-Weights/`：仅 Git 跟踪的 README、manifest、标签/配置及冻结背景清单；二进制权重仍由部署阶段提供。
- `docs/`：仅原仓库已跟踪的 15 份文档，保留已有参考上下文；本机未跟踪的验收归档不复制，历史内容不作为本次验证结论。
- 服务维护脚本及其直接测试：
  - `scripts/algorithm_device_acceptance.py`
  - `scripts/dataset_tool_acceptance.py`
  - `scripts/mcp_auxiliary_acceptance.py`
  - `scripts/prepare_algorithm_acceptance_archives.py`
  - `scripts/prepare_algorithm_acceptance_inputs.py`
  - `scripts/seed_algorithm_acceptance_environment.py`
  - `scripts/validate_benchmark_catalogs.py`
  - `scripts/validate_tool_weights.py`
  - `scripts/tests/test_algorithm_device_acceptance.py`
  - `scripts/tests/test_benchmark_catalogs.py`
  - `scripts/tests/test_dataset_tool_acceptance.py`
  - `scripts/tests/test_mcp_auxiliary_acceptance.py`
- 根 `.gitattributes` 原样保留；根 `.gitignore` 以原规则为基础，去掉 `/docs/` 的整体忽略，使新设计和计划可入库，其余本机资产继续忽略。

不复制原根 README 和 AGENTS.md，因为它们描述完整 Benchmark 而非独立 MCP 项目。新根 README 只提供独立服务导航、迁移来源、安装、配置、测试和部署边界；详细服务说明仍在 `mcp_server/README.md`。

## 实施方式

1. 迁移前再次核对来源 HEAD、工作区和暂存区；若来源发生漂移则停止并重新确认基线。
2. 在 RS-MCP 初始化 `main`，先提交用户已批准的设计。随后按 Superpowers 工作流编写实施计划并纳入 Git，不需要不存在的“设计作者”二次审批。
3. 从指定来源提交通过 `git archive` 导出上述路径到 RS-MCP；不使用 Shell 读取或复制 secrets，不包含忽略文件。
4. 对迁移集合逐文件比较 SHA-256、文件类型和可执行位；确认没有越界符号链接、绝对本机路径新增、意外缺失或额外文件。
5. 仅对独立项目说明和 Git 忽略规则做必要调整。运行代码、公开资源、Schema、注册表和锁文件保持来源字节不变。
6. 按现有 README 的冻结锁文件命令逐一重建网关及 19 个后端运行环境，共 20 个服务环境。另有 `tools/contracts/uv.lock`，它是共享契约库的锁文件，不是第 21 个后端；全仓库因而有 21 份 uv 锁文件。安装失败按原生依赖/网络/平台原因记录，不改锁绕过，也不复用原仓库环境冒充目标验证。
7. 在新仓库执行标准目录与测试命令，并执行真实 MCP stdio 调用。测试产生的缓存、输出和临时配置不提交。

## 验证与完成判定

迁移完成必须通过：

- 来源路径集合与目标迁移文件逐一匹配，除明确允许调整的 `.gitignore`、新 README 和 Superpowers 文档外无内容差异。
- `uv run scripts/validate_benchmark_catalogs.py`。
- `uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -v`。
- 不依赖缺失生产资产的共享契约、网关生命周期和公开资源测试。
- 通过 Python MCP Client 对新仓库 stdio 服务执行初始化、工具/资源/提示词发现及至少一次实际工具调用；若完整生产网关受阻，使用显式临时注册表仅裁剪后端集合作补充诊断，但仍须单独报告完整 37 工具启动未验证，不能以缩小配置替代标准验收。
- 客户端配置生成结果指向 RS-MCP，而非 RS-BenchMark。
- 来源仓库状态与迁移前一致；目标 `git status` 最终干净，提交包含全部应跟踪文件且无本机资产。

完整标准命令 `mcp_server/.venv/bin/python -m pytest tools/contracts/tests mcp_server/tests -q -p no:cacheprovider` 必须实际执行并记录结果。依赖全部生产后端或权重的项目若因来源既有部署条件失败，列出具体阻断，不将其写成通过，也不把缩小配置的结果称为完整标准测试通过。

真实模型权重推理、模型精度、跨域泛化和 DRNet/SGG 原生组件只有在实际环境与资产具备时才能声明验证；否则明确保留为未验证边界。若标准测试存在迁移引入的失败，不完成迁移；若失败确属来源已有部署缺口，完成可验证的迁移工作并清楚列出剩余阻断。

## Git 管理

- 文档提交：记录已批准迁移设计和实施计划。
- 迁移提交：包含完整源码快照及独立项目说明，提交信息记录完整来源哈希。
- 不执行 `git remote add`、`git push`、来源仓库提交/回滚或历史改写。

## 独立实施者检查决议

- **许可**：来源没有根 LICENSE。新根 README 不新增许可证、不作任何再授权或“沿用某许可证”的推断；各方法已有 LICENSE/NOTICE 随 `tools/` 原样保留，许可问题保持现状。
- **审批**：用户对本设计的批准是实施门槛；实施计划由后续 Superpowers 计划工作流生成，无额外设计作者审批。
- **脚本边界**：上述 12 个脚本/测试文件是封闭清单。`scripts/README.md` 明确排除，因为它主要描述不迁移的前向和离线评测系统；独立根 README 提供保留下来的脚本入口。
- **环境计数**：19 个后端加 1 个网关，共 20 个服务环境；`tools/contracts/uv.lock` 是共享库锁文件，不计作后端。安装命令以 `mcp_server/README.md` 为权威清单。

## 留给实施者的决定

- 依据实际测试耗时选择前台或后台执行，以及互不依赖测试的并行方式。
- 在不改源码和锁文件的前提下，处理临时目录、缓存位置和测试环境变量。
- 根据实际失败输出区分迁移回归与来源既有限制，并保留可复查证据。
