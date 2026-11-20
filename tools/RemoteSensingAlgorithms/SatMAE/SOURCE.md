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

- 上游无独立预测脚本；封装按 `main_finetune.py --eval --resume` 的构模与加载路径新写单样本前向：RGB 走 `CustomDatasetFromImages` 路径（`vit_base_patch16(patch_size=16, img_size=224, in_chans=3, num_classes=62, drop_path_rate=0.1, global_pool=True)`，eval 变换 ToTensor→Normalize→BICUBIC Resize(256)→CenterCrop(224)），temporal 走 `CustomDatasetFromImagesTemporal` 路径（`models_vit_temporal.vit_large_patch16(num_classes=62, ...)` + 逐图 ToTensor→Scale(224)→三图对齐裁剪→224² 裁剪→逐图归一化，时间戳按上游 `parse_timestamp` 编码为 [年-2002, 月-1, 时]）；checkpoint 取 `checkpoint['model']`（缺省回退 `state_dict`）。
- temporal 去随机化：上游评测在 `__getitem__` 随机选取同伴图与 `RandomCrop(224)`；封装改为调用方显式提供 1–3 张同 AOI 影像与采集时间（单张按上游回退复制三时隙，两张映射为 [a,b,b]），随机裁剪替换为确定性中心裁剪（尺寸恰为 224² 时等价恒等）；偏差记录于响应 warnings。
- **验收时须核对**：上游 README 提到部分发布 checkpoint 需 `--nb_classes 1000`；本封装按 62 类构模，若 checkpoint 头部形状不符将在加载时报错，届时须按实际权重修订 profile 并重新版本化。

## 权重

| 组件角色 | 部署文件名 | 来源 |
| --- | --- | --- |
| checkpoint-fmow-rgb | `weights/fmow_rgb_finetune.pth` | Zenodo 记录 7369797（`fmow_finetune.pth`） |
| checkpoint-fmow-temporal | `weights/fmow_temporal_finetune.pth` | Zenodo 记录 7369797（`finetune_fmow_temporal.pth`） |

权重未部署：`weights/manifest.json` 由 `scripts/deploy.py` 部署时生成；推理每次调用严格校验。类名表（62 类语义名）上游不在仓库内，公开标签暂以位置占位（opaque）；语义命名待验收阶段依据可核验的上游元数据审核后版本化发布。

## 维护侧任务支持

T10（区域功能与土地利用分类）登记为 full：单景或同 AOI 时序组（1–3 图带采集时间）闭集分类，不承担区域发现；功能预测不证明真实用途；62 类 opaque 词表、softmax 未校准。2026-11-02 契约 4.0 迁移并经真实权重推理验证后随目录 5.1.0 登记，当时编号为 T11；2026-11-12 随目录 6.0.0 调整为 T10。
