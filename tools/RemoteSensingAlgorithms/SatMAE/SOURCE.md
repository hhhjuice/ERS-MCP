# SatMAE 维护侧来源与版本

本文件供维护审计，不进入 MCP 发现、公开响应或被评智能体输入。

- 上游：<https://github.com/sustainlab-group/SatMAE>，本地复现工作区 `methods/SatMAE`（上游 HEAD `0b210ac`，工作树干净），论文 <https://arxiv.org/abs/2207.08051>。
- 许可证 CC BY-NC 4.0：非商业用途限制随上游 `LICENSE` 原文保留；商业部署需另行核对授权。
- 工具环境按上游 `env.yml` 锁定：Python 3.10、torch 1.11.0+cu113、torchvision 0.12.0+cu113、numpy 1.23.5、pillow 9.5.0；**timm 例外**：上游 env.yml 所列 timm 0.3.2（PyPI）依赖 `torch._six.container_abcs`，与同文件所列 torch 1.11 不兼容（import 即失败），故升至最小兼容版 timm 0.4.12；所用 `timm.models.vision_transformer.VisionTransformer` 子类化 API 兼容，随机权重构模与前向已实测，数值等价性验收时与源码工作区同设备对照确认。注意：冻结 cu113 运行时在 H100 等较新 GPU 上可能无法执行模型内核；当前 auto 先做真实 CUDA 运算探测，遇明确兼容性故障回退 CPU，显式 CUDA 则报错。验收按实际设备如实记录，详见下述设备选择适配。

## 2026-11-11 设备选择适配（行为版本 `satmae-device-probe-v1`）

新增本包局部 `satmae_tool/device.py`：在模型加载前，以小型 float32 16×16 patch convolution、8×8 矩阵乘法和 CUDA synchronize 探测运行时能力。只在固定探测中识别 `CUDNN_STATUS_NOT_INITIALIZED`、`CUDNN_STATUS_ARCH_MISMATCH`、缺失可执行设备内核、`CUDA error: invalid device function`；auto 可回退 CPU，显式 CUDA 报 `DEVICE_UNAVAILABLE`。包含 OOM/分配失败的消息优先保留失败；其他异常、取消、模型或输入问题不触发回退。

探测张量总存储小于 32 KiB（不包括运行时工作区），退出即释放局部引用；不缓存模型探测结果、不重试推理、不调整 cuDNN/数学选项。回退原因写响应 warnings 和私有审计顶层 `device_fallback_reason`，实际设备仍写 `runtime.device_actual`；公共 Schema、模型版本、预处理、权重和锁定依赖保持不变。此前需手动选择 CPU 的不兼容部署，现在 auto 会经真实探测选择 CPU。此策略不保证所有 CUDA 模型运算可用，也不把 CPU 成功解释为 GPU 成功。

## 供应商化范围

- `satmae/models_vit.py`、`satmae/models_vit_temporal.py`：逐字节拷贝自上游根目录，仅把 `from util.pos_embed import` 改为相对导入。
- `satmae/pos_embed.py`：逐字节拷贝自上游 `util/pos_embed.py`（无内部依赖）。
- 未拷贝：`main_pretrain.py`/`main_finetune.py`（训练与评测入口）、`util/datasets.py`（CSV 数据集加载）、`engine_*.py`、预训练模型（MAE encoder）、sentinel/group_c/resnet 分支。

## 封装适配（部署适配，非算法修改）

- 封装沿用 `main_finetune.py --eval --resume` 的构模与加载路径。RGB 使用 `CustomDatasetFromImages` 的评测变换 ToTensor→Normalize→BICUBIC Resize(256)→CenterCrop(224)，并调用 `vit_large_patch16(patch_size=16, img_size=224, in_chans=3, num_classes=1000, drop_path_rate=0.1, global_pool=True)`。temporal 使用 `models_vit_temporal.vit_large_patch16(num_classes=1000, ...)`，按 `CustomDatasetFromImagesTemporal` 逐图 ToTensor→Scale(224)→三图对齐裁剪→224² 裁剪→逐图归一化，时间戳按上游 `parse_timestamp` 编码为 [年-2002, 月-1, 时]。checkpoint 取 `checkpoint['model']`（缺省回退 `state_dict`）。
- temporal 去随机化：上游评测在 `__getitem__` 随机选取同伴图与 `RandomCrop(224)`；封装改为调用方显式提供 1–3 张同 AOI 影像与采集时间（单张按上游回退复制三时隙，两张映射为 [a,b,b]），随机裁剪替换为确定性中心裁剪（尺寸恰为 224² 时等价恒等）；偏差记录于响应 warnings。
- 两个 profile 加载完整的 1000 维分类头。推理时先取第 0–61 位 logits，再在这 62 个位置上计算 softmax。[本地实现](satmae_tool/runtime.py)

## 权重

| 组件角色 | 部署文件名 | 来源 |
| --- | --- | --- |
| checkpoint-fmow-rgb | `RS-Weights/SatMAE/fmow_rgb_finetune.pth` | Zenodo 记录 7369797（`fmow_finetune.pth`） |
| checkpoint-fmow-temporal | `RS-Weights/SatMAE/fmow_temporal_finetune.pth` | Zenodo 记录 7369797（`finetune_fmow_temporal.pth`） |

## RGB 类别编号

`satmae-fmow-rgb-v1` 对应作者发布的非时序 ViT-L 权重 `fmow_finetune.pth`。本地文件共 3,652,227,367 字节，实测 MD5 为 `aed4f7d3463c06f50d6b3456c3c6fed1`，两者与 Zenodo 一致。实测 SHA-256 与部署清单及词表的 `checkpoint_sha256` 一致。文件内的训练参数记录了 `dataset_type=rgb`、`train_path=/atlas_alt/train_62classes.csv` 和 `nb_classes=1000`。`checkpoint["model"]["head.weight"]` 形状为 `(1000, 1024)`。[上游权重说明](https://github.com/sustainlab-group/SatMAE/blob/0b210aceb37a14bbbd897110db5b104b3271d818/README.md#L110-L116) · [Zenodo 发布记录](https://zenodo.org/records/7369797) · [部署清单](../../../RS-Weights/SatMAE/manifest.json)

上游 RGB 加载器直接使用 CSV 第一列 `category` 作为训练目标，第二列 `image_path` 的形式为 `划分/英文类别/样本目录/图片`。逐行核对作者发布的 363,571 条训练记录和 53,041 条验证记录后，两份清单各自得到相同的 62 对“编号 → 英文类别”，覆盖 0–61，每个编号对应唯一类别。词表的 `en` 保留原目录拼写，`zh` 是本地中文译名。对照页使用这份 RGB 词表解释原始响应中的位置编号。[RGB 加载器](https://github.com/sustainlab-group/SatMAE/blob/0b210aceb37a14bbbd897110db5b104b3271d818/util/datasets.py#L93-L125) · [训练及验证清单](https://drive.google.com/drive/folders/1-xSXNpq0xJ4z3F7BPzEcZ04eZ7LqPbYD) · [RGB 62 类词表](fmow_rgb_classes.json)

下载上述两份 CSV 后，在本方法目录运行以下检查即可复核源文件指纹和全部编号。

```bash
python - train_62classes.csv val_62classes.csv <<'PY'
import csv
import hashlib
import json
from pathlib import Path
import sys

vocab = json.loads(Path("fmow_rgb_classes.json").read_text(encoding="utf-8"))
expected = {(row["id"], row["en"]) for row in vocab["classes"]}
for path in map(Path, sys.argv[1:]):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == vocab["metadata_sha256"][path.name]
    with path.open(encoding="utf-8", newline="") as stream:
        observed = {(int(row["category"]), row["image_path"].split("/")[1]) for row in csv.DictReader(stream)}
    assert observed == expected, path
    print(f"{path.name}: {len(observed)} 类一致")
PY
```

## 维护侧任务支持

T10（区域功能与土地利用分类）登记为 full：单景或同 AOI 时序组（1–3 图带采集时间）闭集分类，不承担区域发现；功能预测不证明真实用途。原始响应保留 62 个位置编号，softmax 分数未经校准。2026-11-02 契约 4.0 迁移并经真实权重推理验证后随目录 5.1.0 登记，当时编号为 T11；2026-11-12 随目录 6.0.0 调整为 T10。
