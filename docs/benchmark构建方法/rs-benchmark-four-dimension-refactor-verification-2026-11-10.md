# 四维评价重构验收记录

日期：2026-11-10。代码基线：`439c3df63a97bc440bb02ef3d0494147774e5808`。本记录形成于 `refactor/annotation-only-evaluation`；当时按用户授权提交全部改动并本地合并回 `main`，该轮收尾未推送远端。

2026-11-11 后续交接：[PR #9](https://github.com/hhhjuice/RS-BenchMark/pull/9) 已合并到 `main`（`f36387d9ebed99ed4badf45ac6bb84a940e10813`），保留 `3dc997c` 的四维评分实现、结果 Schema 与协议。新增工具集成及其验证范围见[PR #9 合并验证记录](../候选方法复现结果记录/pr9-merge-2026-11-11/README.md)；本页下列数字仍为四维重构当次结果，不替换为后续集成测试数量。

## 交付范围

- `rs-eval-1.0` 四维计分：D0仅比较指定8项属性；D1直接匹配对象类型与像素位置；D2按任务与对象组合判断发现，并用对应目标范围的成功算法调用判断解决；D3使用整数计数判断前三维全部满分。
- 结果契约 `structured-input-v3`：直接提交 `count/objects`，任务引用 `target_object_id`；input仍保留22项流程属性，另外14项不进入D0或额外D3门控。
- 标注 `rs-dataset-annotation/3.0`：计分字段为 `input/elements/tasks`，无审核状态字段或替代评分资格开关。
- 标注、结果Schema、实际输入绑定、最终提交及同次尝试的MCP审计/轨迹均有冻结原始字节和哈希。评分不读取算法成果内容；执行与契约诊断独立报告。
- 新前向记录将执行预约令牌绑定到私有审计，旧结果契约在运行/评分入口拒绝。历史运行原样保留。
- 迁移计划、应用、回滚、只读归档与恢复；保留显式历史1.0→2.0维护能力，不恢复旧评分路径。

## 实际验证

| 检查 | 命令 | 最终结果 |
| --- | --- | --- |
| 评价完整回归 | `PYTHONPATH=scripts UV_CACHE_DIR=/tmp/rs-benchmark-uv-cache uv run --project scripts/rs_evaluation --frozen python -m unittest discover -s scripts/rs_evaluation/tests -v` | 149项通过，19.314秒 |
| 前向回归 | `tools/BasicOperations/.venv/bin/python -B -m unittest discover -s scripts/rs_forward/tests -v` | 179项，OK，40项因该环境缺少Harness依赖跳过 |
| Harness补充回归 | `RS-Harness/.venv/bin/python -B -m unittest scripts.rs_forward.tests.test_batch scripts.rs_forward.tests.test_parallel scripts.rs_forward.tests.test_feedback scripts.rs_forward.tests.test_config scripts.rs_forward.tests.test_harness_adapter scripts.rs_forward.tests.test_input_discovery -v` | 75项通过，含真实MCP Schema桥接 |
| MCP与共享契约 | `mcp_server/.venv/bin/python -B -m pytest tools/contracts/tests mcp_server/tests -q -p no:cacheprovider` | 181项通过，1项跳过 |
| 公共目录验证 | `UV_CACHE_DIR=/tmp/rs-benchmark-uv-cache uv run scripts/validate_benchmark_catalogs.py` | valid，5任务、9要素 |
| 仓库规定的目录单元测试 | `UV_CACHE_DIR=/tmp/rs-benchmark-uv-cache uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -v` | 39项通过 |
| 差异格式 | `git diff --check` | 通过 |

各套件存在重叠，不把以上数字相加作为独立测试总数。环境未安装额外模型依赖，未运行真实模型或发布科学精度。

本机日志已保存到本次实施工作区 `../../.superpowers/sdd/2026-11-10-four-dimension-evaluation/verification-logs/`；过程与独立审查记录位于该工作区。

## 审查及修复

独立模块审查和完整变更审查发现的问题均已补充反例，先确认失败，再修复并运行回归：

- 包装请求与外部掩膜不能把不明有效范围当作整景；嵌套/字符串MCP错误包装不得误计成功。
- 审计必须绑定当前执行令牌，结构化与文本响应副本必须一致，重复算法运行标识拒绝。
- 派生输入必须在消费者开始前已完成；与消费区间重叠的覆盖写入不能借用旧或新范围；窗口与仿射变换冲突拒绝。
- 畸形对象声明不能被过滤掉而获得D1/D3满分；每个无可用对象数组的非法声明保留一个不可匹配FP，不按巨大count分配对象。
- 未完成或未知标注范围、尚未确定的任务必要性不能迁成可运行的空真值；相同已确定任务—对象组合按设计合并。
- 迁移报告写入失败恢复活动目录；重试只复用完全匹配且逐文件哈希验证的本次归档，不覆盖无关归档。
- 标注冻结仅从已捕获字节和绑定重建；原始文件在捕获后改变不会污染结果。评价报告失败清理本次新建目录，避免留下半成品。

## 真实标注迁移结果

当前完成的是完整草稿交付，**没有切换活动标注**：

- 草稿包：[draft-bundle](../../runs/annotation-migration-3.0/draft-bundle/)。25份3.0草稿，278个保留对象，223个唯一正向任务组合，其中108项必需、115项可选。
- 新模板：[template.json](../../scripts/rs_evaluation/annotation_templates/template.json)；新Schema：[schema.json](../../scripts/rs_evaluation/annotation_templates/schema.json)。草稿包内配套文件与canonical原始字节一致。
- 最终87条阻断：25个样本的范围不完整或未知，60项算法条件未确认（16必需、44可选），2处无效源几何（016/B124、018/B216）。
- 样本001/003/005的未知空对象来源使用 `elements=null` 草稿，不能充当确认没有对象的 `[]`。
- 活动 `RS-Dataset/annotations/` 的25份2.0样本及配套文件、源影像、配套观测和包清单保持原字节。未单独覆盖活动Schema或模板，避免新旧混用。
- 008的alpha删除准备结果已显式绑定并独立复现；没有在评分时推导或修复参考。

完整阻断、映射和原始资料见[迁移报告](../../runs/annotation-migration-3.0/report.md)及[字节核验证据](../../runs/annotation-migration-3.0/verification-evidence.json)。真实科学评分仍需修正来源问题并取得v3提交；工程回归不代表科学验收。

## 实施决策

1. 按已接受计划复用当前干净开发分支，依用户明确要求使用子代理按文件分工。工作区和实施记录保留，无外部发布动作。
2. 评分模块与冻结/证据模块通过固定接口协作；并行修改使用独立所有权，复用文件的后续任务顺序接手。
3. 畸形对象容器使用一个无效FP作为有界错误声明，避免静默漏计，也避免不可信count导致内存分配。
4. 新v3审计要求当前令牌；未绑定的旧审计不会被新评分接受，历史运行不被改写。
5. 真实迁移有未决真值问题时按计划保留活动目录，交付完整草稿与阻断报告，不能猜测、修复几何或宣称标全。
6. 最终审查的重复任务组合问题按已接受设计修复，未作为待办遗留。无未处理的重要代码审查项。

## 后续目录重建与收尾

用户在本次验证后明确要求归档旧标注并重新建立目录。已将原25份样本及配套资料（59个文件）完整移动至 `RS-Dataset/annotation-archives/annotations-2.0-20261110-165328/annotations/`，归档父目录的 `ARCHIVE.json` 记录逐文件哈希；原始观测哈希保持不变。

当前 `RS-Dataset/annotations/` 仅含3.0模板、Schema、说明、`manifest.template.json` 和空 `assets/`，尚无样本标注或活动 `manifest.json`。这次重新开始不代表前述有阻断的旧草稿通过迁移。Git仍忽略本机数据、归档与运行产物；提交只包含代码、测试及相应文档。

收尾复验：评价149项通过；前向179项（40项跳过）；Harness补充75项通过；MCP与共享契约181项通过、1项跳过；目录单元测试39项通过；公共目录验证valid。后续 PR #9 的集成验证见上述交接记录。
