# fMoW 基线 维护侧来源与版本

本文件供维护审计，不进入 MCP 发现、公开响应或被评智能体输入。

- 上游：<https://github.com/fMoW/baseline>，本地复现工作区 `methods/fMoW-baseline`（上游 HEAD `26a59ed`，工作区仅新增未跟踪 `pyproject.toml`/`uv.lock`），论文 <https://arxiv.org/abs/1711.07846>。
- 工具环境按复现 `fmow-baseline-repro` 锁定：Python 3.11、TensorFlow 2.15.1（上游 README 所写 Keras 2.0.8/TF 1.3 为 2017 环境，复现即以 TF 2.15 的 keras 2.15 兼容层为准）、numpy 1.26.4、opencv-python-headless 4.8.1.78、pillow 10.4.0。
- 2026-11-11 部署验收发现基础 TensorFlow 依赖未安装 GPU 所需动态库，增加同版本 `tensorflow[and-cuda]==2.15.1` 的 12 个精确锁定 NVIDIA 依赖；按 [TensorFlow 官方 pip 配置](https://www.tensorflow.org/install/pip#6_gpu_only_virtual_environment_configuration)在本环境内建立库和 ptxas 的相对链接。模型、权重、类别顺序、预处理和 TensorFlow 版本保持原样，首次失败和修复后推理证据独立保存。

## 供应商化范围

本包未整体拷贝上游 `code/`（其入口为数据集导向的训练/评测脚本）；以下要素被复刻进 `fmow_tool/`：

- `runtime.py` 预处理：`cv2.resize` 到 224×224 → `imagenet_utils.preprocess_input` → `/255`（逐行等价 `dataFunctions.getImageCrops` 的裁片缩放 + `mlFunctions.load_cnn_batch` 的数组归一化）。
- `densenet.py`：上游 `mlFunctions` 通过 `from .DenseNet import densenet` 引用的 DenseNetImageNet161 **不在上游发布中**（`data_ml_functions/` 仅含 dataFunctions.py、mlFunctions.py、__init__.py）。本文件按公开瓶颈 DenseNet-161 配置恢复（growth 48、初始滤波 96、压缩 0.5、四段 6/12/36/24、瓶颈 BN-Conv1×1-Conv3×3），调用签名与上游一致（`input_shape/include_top/input_tensor`）；头部 fc1/fc2 宽度取上游 `params.cnn_lstm_layer_length = 2208`。**结构及层名与发布 `.model` 权重的匹配未经真实权重验证**，加载失败时须按权重结构修订并重新版本化。
- 类名表逐字拷贝自上游 `code/params.py::category_names`，共 **63 类**（62 个功能类 + false_detection，`num_labels = len(category_names) = 63`；label_semantics=semantic）。

## 封装适配（部署适配，非算法修改）

- 上游 `test_models()` 中 `load_model` 行被注释（加载的是随机初始化网络）；封装显式 `load_weights` 发布权重，属对上游缺陷的修复，记录于此。
- 逐图 batch=1 前向；TF 设备选择在工具内实现与共享 torch 契约同语义的 auto/cpu/cuda:N（共享 `method_runtime.select_device` 依赖 torch，本环境为 TF）。
- 元数据融合 profile（45 维特征 + `dataset_stats.json` 归一化统计）与 LSTM 时序 profile（需 CNN codes 中间特征）未封装；其依赖的训练集统计文件亦不在上游仓库中，扩展时须作为部署资产另行获取并验收。

## 权重

| 组件角色 | 部署文件名 | 来源 |
| --- | --- | --- |
| checkpoint-nometa | `weights/fmow_cnn_no_metadata.model` | GitHub Releases `fMoW/baseline` tag `paper` 的 `cnn_model_no_metadata.model` |

权重未部署：`weights/manifest.json` 由 `scripts/deploy.py` 部署时生成；推理每次调用严格校验。

## 维护侧任务支持

T10（区域功能与土地利用分类）登记为 partial：仅单景证据、无时序分组；类目混合功能与外观，含 false_detection 非目标类。与 SatMAE 同任务但独立标签体系（同名类不合并）。2026-11-02 契约 4.0 迁移并经真实权重推理验证后随目录 5.1.0 登记，当时编号为 T11；2026-11-12 随目录 6.0.0 调整为 T10。
