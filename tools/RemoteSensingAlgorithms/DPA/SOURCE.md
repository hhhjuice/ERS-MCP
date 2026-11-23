# DPA 维护侧来源与版本

本文件供维护审计，不进入 MCP 发现、公开响应或被评智能体输入。

- 上游：<https://github.com/x-ytong/DPA>，本地复现工作区 `methods/DPA`（上游 HEAD `49ba7ee`，工作区仅新增未跟踪 `pyproject.toml`），论文 <https://arxiv.org/abs/2209.00727>。
- 复现环境：`dpa-repro` v0.1.0（uv，Python 3.11.15，torch 2.6.0+cu124、torchvision 0.21.0+cu124、numpy 1.26.4、pillow 10.4.0）。工具环境沿用同一锁定组合。

## 供应商化范围

- `unet/`（`__init__.py`、`unet_parts.py`、`unet_model.py`）：逐字节拷贝自 `methods/DPA/unet/`，未修改。
- `dpa_tool/palette.py`：上游 `dataloaders/utils.py::get_gid24_labels()` 的 24 色表逐值拷贝，仅用于显示预览。
- 未拷贝 `train.py`、`evaluate.py`、`dataloaders/` 其余文件、`utils/`（训练与评测组件不进入公开工具包）。

## 封装适配（部署适配，非算法修改）

- 原生 `predict.py` 通过文件名 `unet_<city>.pth.tar` 推断城市归一化并硬编码 `cuda:0`；封装改为 `model_id` 显式选择 profile、`map_location` 跟随请求设备。归一化常数、CMYK 解码、3/4 最近邻缩放（chengdu/shanghai）、512/256 分块、ZeroPad 公式、argmax 排除第 0 类均保持上游逐行等价。
- 上游把类别图解码为彩色 RGB 后用最近邻放大回原尺寸；24 色板两两不同，等价于直接对类别索引做最近邻放大，封装采用后者。
- 输出栅格 CRS/仿射透传、processing 记录、类别计数为封装新增产物；类别索引本身不变。
- 数值等价性须经验收阶段同设备与 `methods/DPA` 源码对照确认；此前不宣称已验证。
- 2026-11-11 真实 MCP 验收发现 chengdu/shanghai 将 torchvision 的 `InterpolationMode.NEAREST` 直接传入 Pillow，导致 Pillow 10.4 拒绝该枚举。适配为 Pillow 自身的 `Image.Resampling.NEAREST`；3/4 尺寸、最近邻规则及后续归一化、切片和类别回映定义保持原样。两配置新增真实预处理路径的像素映射回归，不将替身分类器测试计为权重推理或完整上游数值等价性证据。

## 权重

| 组件角色 | 部署文件名（相对 `RS-Weights/DPA/`） | 来源 |
| --- | --- | --- |
| checkpoint-wuhan | `unet_wuhan.pth.tar` | 上游 Google Drive 发布目录（见上游 README「model_DPA」） |
| checkpoint-chengdu | `unet_chengdu.pth.tar` | 同上 |
| checkpoint-shanghai | `unet_shanghai.pth.tar` | 同上 |
| checkpoint-beijing | `unet_beijing.pth.tar` | 同上 |
| checkpoint-guangzhou | `unet_guangzhou.pth.tar` | 同上 |

当前部署按角色从 [DPA 权重清单](../../../RS-Weights/DPA/manifest.json) 校验文件。`dpa-unet-wuhan-v1` 使用 `checkpoint-wuhan`，对应 `unet_wuhan.pth.tar`。实测文件 SHA-256 为 `a1bcf0bd4d2a44fe241be235b5b0c295d6a25a87a75b10df614ffc42b61f3037`，分类头有 25 个输出通道。

## 武汉模型类别索引

[GID-24 类别表](gid24_classes.json) 以输出栅格值 `id` 为索引。模型通道 0 对应黑色的未标注像元，上游训练将 0 设为忽略标签，推理在其余 24 个通道上取 argmax，因此 `model_channel = id + 1`。输出 0 表示工业区，23 表示机场。见[上游训练](https://github.com/x-ytong/DPA/blob/49ba7eea7cda383db4559c63602fc1783601efe8/train.py#L137)和[上游推理](https://github.com/x-ytong/DPA/blob/49ba7eea7cda383db4559c63602fc1783601efe8/predict.py#L65-L76)。

`get_gid24_labels()[id]` 给出预览 RGB。`evaluate.py` 的颜色表为同一 RGB 标注了英文类名，排列顺序与推理色表不同。两表按 RGB 关联，24 个色值均与 Five-Billion-Pixels 作者图例中的具名色块一致。中文名称为对应英文类名的译名，`bare land` 沿用作者图例中的拼写。见[上游推理色表](https://github.com/x-ytong/DPA/blob/49ba7eea7cda383db4559c63602fc1783601efe8/dataloaders/utils.py#L52-L79)、[上游具名色表](https://github.com/x-ytong/DPA/blob/49ba7eea7cda383db4559c63602fc1783601efe8/evaluate.py#L16-L40)和[作者标注图例](https://x-ytong.github.io/figure/FBP/FBPexample.png)。

## 维护侧任务支持

T09（像素级地表覆盖分类）登记为 full。任意尺寸场景经原生切片推理，逐像素输出 24 类编号。成都和上海配置内部使用 3/4 缩放，其原生 GSD 语义需在后续验收中核对。2026-11-02 契约 4.0 迁移并经真实权重推理验证后随目录 5.1.0 登记。
