# SGG-ToolKit 场景图工具（已封装注册，CUDA 引擎）

上游方法为 SGG-ToolKit，用于 STAR 大幅高分影像的 RPCM 场景图预测。本包为 **0.2.0 正式工具包**，包含编译引擎、集中权重与统计缓存、公共契约以及 CLI/Python/MCP 一致性测试。工具已登记在 `tools/registry.json` 中，由统一服务 `everything-remote-sensing` 发布。

## 功能

| 项 | 值 |
| --- | --- |
| 推理接口 | `sgg_predict_scene_graph`（大幅 RGB 场景 → 主体-谓词-客体三元组，输入像素坐标框） |
| 查询接口 | `sgg_list_models`（RPCM HBB SGDet 单 profile，只读） |
| 工具分类 | 遥感算法工具（`algorithm`） |
| 引擎 | torch 2.0.0+cu118、本地构建 mmcv-full 1.7.2（sm_90）、mmdet 2.28.2 以包内 `lib_mmdet` 优先加载、编译版 `maskrcnn_benchmark._C`、apex 推理 shim |
| 设备 | **仅 CUDA**；上游前向硬编码 GPU，CPU 请求返回结构化 `DEVICE_UNAVAILABLE`。请求 GPU 经 `CUDA_VISIBLE_DEVICES` 映射为进程内 cuda:0（每后端进程单卡） |

## 引擎环境构建

引擎依赖在 `pyproject.toml` 与 `uv.lock` 冻结；mmcv-full 为本地构建 wheel（`.wheels/`，Git 忽略）。全新部署按序执行（构建脚本自带 CUDA 11.8 工具链下载，scratch 可经 `RS_SGG_BUILD_SCRATCH` 外置）：

```bash
# 1) 轻量 stage-1 环境（无 mmcv-full/mmdet）：临时注释两依赖后 uv sync，或手动安装 torch 栈
uv sync --project tools/RemoteSensingAlgorithms/SGGToolkit --python 3.10

# 2) 构建 mmcv wheel（需 venv 内已有 torch 与 pip/setuptools/ninja）
tools/RemoteSensingAlgorithms/SGGToolkit/.venv/bin/python tools/RemoteSensingAlgorithms/SGGToolkit/scripts/build_mmcv.py

# 3) 编译 maskrcnn_benchmark C++/CUDA 扩展（CUDA_HOME 指向上一步工具链，TORCH_CUDA_ARCH_LIST=9.0+PTX）
(cd tools/RemoteSensingAlgorithms/SGGToolkit && .venv/bin/python maskrcnn_benchmark/setup.py build_ext --inplace)

# 4) 终态同步（从本地 wheel 安装 mmcv-full 及其余引擎依赖）
uv sync --project tools/RemoteSensingAlgorithms/SGGToolkit --frozen --python 3.10
```

注意：解释器必须带开发头文件（uv 托管 CPython 满足；系统 python3.10 无 `Python.h` 会导致扩展编译失败）。构建产物与版本记录在 `build-info/`。

从旧目录升级后，Git 会移动 `csrc/`，本机编译的 `_C*.so` 可能仍在旧目录。这时 `scripts/algorithm_device_acceptance.py sync` 会校验扩展的 SHA-256 和目标目录的完整源码清单，再复制扩展。默认清单取自 2026-11-11 验收的 `runs/tool-inference-cpu-gpu3-20261111/environments/native-components.json`。[迁移前的原生组件记录](build-info/pre-migration-native-components.json)

自行编译过扩展的部署可向 `sync` 传入 `--source-native-components <迁移前验收目录>/native-components.json`。缺少该构建记录时，可按上面的编译步骤在新方法目录中重新生成扩展。

## 权重部署（集中式）

仓库根 `RS-Weights/SGGToolkit/` 集中存放 RPCM SGDet 检查点、Swin-L 检测器源权重、GloVe 词嵌入和冻结统计缓存 `STAR_with_attribute_train_statistics.cache`。当前 SGDet 配置关闭频率先验。引擎从缓存读取类别列表初始化嵌入，随后载入 RPCM 检查点中训练好的对象和谓词嵌入。当前配置需要 `glove/glove.6B.200d.(pt|txt)`；维护侧验收部署同时从已校验归档准备 200d/300d 文件并记录哈希。缺少配置所需的本地词向量时直接报部署错误，阻断上游下载回退。推理每次调用严格校验清单；维护侧统一部署入口为仓库根 `scripts/algorithm_device_acceptance.py deploy`。

## 输入 / 输出

- 输入：大幅 RGB 场景影像（支持本地 POSIX 绝对路径及可选 `data_root` 相对路径，包括 `data/...`、`outputs/...` 或无前缀相对路径，拒绝 `repo/...`），`score_threshold`（默认 0.05）。
- `result.triples[]` 按“主体 → 谓词 → 客体”描述一对检测框，附未校准的 SGDet 三元组联合分数。公开结果以 `class-NN` 和 `predicate-NN` 保存类别与关系编号，完整产物为 `predictions.json`、`summary.json` 和 `status.json`（均写入 `output_root` 下的 `outputs/sgg/<run_id>/`）；公开响应直接包含 `model` 与 `runtime` 字段（`sgg_list_models` 的 `model`/`runtime` 为 `null`）。
- 当前 HBB SGDet 权重的 48 个对象和 58 个谓词均可按 `NN` 直接查表。例如 `class-01 → predicate-01 → class-08` 表示“船舶 → 平行停靠于 → 码头”。词表保留 STAR 原始英文并提供中文释义，编号 0 是背景。[HBB SGDet 中英文词表](star_hbb_classes.json)
- 语义边界：SGDet 分数未校准；先验关系不等于影像证据；PredCls/SGCls（给定真值框/类别）模式未封装。

## 维护检查

```bash
tools/RemoteSensingAlgorithms/SGGToolkit/.venv/bin/python -m pytest tools/RemoteSensingAlgorithms/SGGToolkit/tests -q
tools/RemoteSensingAlgorithms/SGGToolkit/.venv/bin/python tools/RemoteSensingAlgorithms/SGGToolkit/scripts/validate_mcp.py
```

已验证：契约严格性、错误路径（含 CPU 拒绝的结构化错误）、预览截断（FakeModel 回归）、GPU 端到端推理（H100 sm_90、torch 2.0.0+cu118、合成 1600×1200 场景产出有限坐标三元组）。**未验证**：与上游 py3.8/torch1.7.1 环境的同设备数值对照（验收项，见 SOURCE.md）、真实 STAR 影像精度、PredCls/SGCls 轨。

## 来源

- 上游：<https://github.com/Zhuzi24/SGG-ToolKit>；论文 <https://arxiv.org/abs/2406.09410>（STAR）；上游 README 徽章标注 Apache-2.0，但仓库当前无 LICENSE 文件（见 `NOTICE`）。
- 供应商化范围、引擎适配 diff 清单与未完成边界见 `NOTICE` 与 `SOURCE.md`。
