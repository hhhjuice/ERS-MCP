# SGG-ToolKit 场景图工具（已封装注册，CUDA 引擎）

上游方法：SGG-ToolKit（RPCM 场景图预测，STAR 大幅高分影像）。本包为 **0.2.0 正式工具包**：编译引擎环境、集中权重与统计缓存、公共契约、CLI/Python/MCP 三面一致性与契约测试齐备；**已登记 `tools/registry.json` 并通过 `rs_analysis_mcp` 分类服务发布**。

## 功能

| 项 | 值 |
| --- | --- |
| 推理接口 | `sgg_predict_scene_graph`（大幅 RGB 场景 → 主体-谓词-客体三元组，输入像素坐标框） |
| 查询接口 | `sgg_list_models`（RPCM HBB SGDet 单 profile，只读） |
| 分类服务 | `rs_analysis_mcp`（专项分析） |
| 引擎 | torch 2.0.0+cu118、本地构建 mmcv-full 1.7.2（sm_90）、mmdet 2.28.2 以包内 `lib_mmdet` 优先加载、编译版 `maskrcnn_benchmark._C`、apex 推理 shim |
| 设备 | **仅 CUDA**；上游前向硬编码 GPU，CPU 请求返回结构化 `DEVICE_UNAVAILABLE`。请求 GPU 经 `CUDA_VISIBLE_DEVICES` 映射为进程内 cuda:0（每后端进程单卡） |

## 引擎环境构建

引擎依赖在 `pyproject.toml` 与 `uv.lock` 冻结；mmcv-full 为本地构建 wheel（`.wheels/`，Git 忽略）。全新部署按序执行（构建脚本自带 CUDA 11.8 工具链下载，scratch 可经 `RS_SGG_BUILD_SCRATCH` 外置）：

```bash
# 1) 轻量 stage-1 环境（无 mmcv-full/mmdet）：临时注释两依赖后 uv sync，或手动安装 torch 栈
uv sync --project tools/SpecialAnalysis/SGGToolkit --python 3.10

# 2) 构建 mmcv wheel（需 venv 内已有 torch 与 pip/setuptools/ninja）
tools/SpecialAnalysis/SGGToolkit/.venv/bin/python tools/SpecialAnalysis/SGGToolkit/scripts/build_mmcv.py

# 3) 编译 maskrcnn_benchmark C++/CUDA 扩展（CUDA_HOME 指向上一步工具链，TORCH_CUDA_ARCH_LIST=9.0+PTX）
tools/SpecialAnalysis/SGGToolkit/.venv/bin/python tools/SpecialAnalysis/SGGToolkit/maskrcnn_benchmark/setup.py build_ext --inplace

# 4) 终态同步（从本地 wheel 安装 mmcv-full 及其余引擎依赖）
uv sync --project tools/SpecialAnalysis/SGGToolkit --frozen --python 3.10
```

注意：解释器必须带开发头文件（uv 托管 CPython 满足；系统 python3.10 无 `Python.h` 会导致扩展编译失败）。构建产物与版本记录在 `build-info/`。

## 权重部署（集中式）

权重与配套统计缓存统一部署在仓库根 `RS-Weights/SGGToolkit/`：RPCM SGDet 检查点、Swin-L 检测器源权重、GloVe 词嵌入，以及模型构造所需的冻结统计缓存（`STAR_with_attribute_train_statistics.cache`；SGDet profile 关闭频率先验，缓存仅承载词表长度）。当前配置需要 `glove/glove.6B.200d.(pt|txt)`；维护侧验收部署同时从已校验归档准备 200d/300d 文件并记录哈希。缺少配置所需的本地词向量时直接报部署错误，阻断上游下载回退。推理每次调用严格校验清单；维护侧统一部署入口为仓库根 `scripts/algorithm_device_acceptance.py deploy`。

## 输入 / 输出

- 输入：大幅 RGB 场景影像（逻辑资产引用），`score_threshold`（默认 0.05）。
- 输出：`result.triples[]`（主体/客体类别与框、关系词、未校准 SGDet 三元组联合分数）；类别与关系词表为 opaque 位置占位（上游 48 对象类 / 58 关系类语义名待验收审核）；`predictions.json/summary.json/status.json` 完整产物。
- 语义边界：SGDet 分数未校准；先验关系不等于影像证据；PredCls/SGCls（给定真值框/类别）模式未封装。

## 维护检查

```bash
tools/SpecialAnalysis/SGGToolkit/.venv/bin/python -m pytest tools/SpecialAnalysis/SGGToolkit/tests -q
tools/SpecialAnalysis/SGGToolkit/.venv/bin/python tools/SpecialAnalysis/SGGToolkit/scripts/validate_mcp.py
```

已验证：契约严格性、错误路径（含 CPU 拒绝的结构化错误）、预览截断（FakeModel 回归）、GPU 端到端推理（H100 sm_90、torch 2.0.0+cu118、合成 1600×1200 场景产出有限坐标三元组）。**未验证**：与上游 py3.8/torch1.7.1 环境的同设备数值对照（验收项，见 SOURCE.md）、真实 STAR 影像精度、PredCls/SGCls 轨。

## 来源

- 上游：<https://github.com/Zhuzi24/SGG-ToolKit>；论文 <https://arxiv.org/abs/2406.09410>（STAR）；上游 README 徽章标注 Apache-2.0，但仓库当前无 LICENSE 文件（见 `NOTICE`）。
- 供应商化范围、引擎适配 diff 清单与未完成边界见 `NOTICE` 与 `SOURCE.md`。
