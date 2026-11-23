# FLAIR 维护侧来源与版本

本文件供维护审计，不进入 MCP 发现、公开响应或被评智能体输入。

- 上游：<https://github.com/IGNF/FLAIR-HUB>，本地复现工作区 `methods/FLAIR`（上游 HEAD `2dfd938`，工作区仅新增未跟踪 `pyproject.toml`），论文 <https://arxiv.org/abs/2506.07080>。
- 许可证：代码 Apache-2.0（`LICENSE`）；上游发布的模型权重为另一套许可（HF 数据卡），部署时单独核对。
- 工具环境按上游 `setup.py` 与复现 `flair-repro` 锁定：Python 3.11、torch 2.6.0+cu124、pytorch-lightning 2.5.1、segmentation-models-pytorch 0.4.0、rasterio 1.4.3、geopandas 1.1.2、safetensors、omegaconf、jsonargparse 等。

## 供应商化范围

- `flair_hub/`：`methods/FLAIR/src/flair_hub` 全量拷贝（含 data/models/tasks/writer/utils 模块），仅补一个空 `__init__.py`（上游 src 布局无包初始化文件），无其他修改。
- 未拷贝：`flair_zonal_detection`（大幅面切分后处理，验收阶段如需再评估）、`flair-hub-HF-dl.py`（数据下载 GUI）、`setup.py`、训练 CSV。

## 封装适配（部署适配，非算法修改）

- v1 仅启用上游默认配置即航拍单模态路径：`config_modalities` 中仅 `AERIAL_RGBI: True`，其余模态 False；模型经上游 `FLAIR_HUB_Model` 构造（monotemp `swin_base_patch4_window12_384-upernet` 编码器 + UPerNet 解码头，19 类 LC），输入 512×512 原生 patch。
- 预处理逐行复刻 `flair_hub.data.dataloader`/`utils_data`：rasterio 按 [4,1,2] 读波段（`read_patch`），custom 归一化 `(x-mean)/std`（上游发布常数 float64）。
- 上游 `FLAIR_HUB_Model.forward` 从 batch 的标签槽读取影像尺寸；封装按原生 predict 数据通道提供同形状零张量占位（数值不参与计算），在 processing 记录中说明。
- checkpoint 以 safetensors 加载；若键带 `model.` 前缀（SegmentationTask 保存格式）则剥除后载入 `FLAIR_HUB_Model`；键匹配与数值等价性**待权重部署后验收**。
- 对照页使用同一权重附带的 `config_supervision.yaml` 中 `AERIAL_LABEL-COSIA.value_name` 解释 0–18，颜色来自上游 `flair_LC`。本地文件 SHA-256 与 IGN 发布的 LC-A IR Swin-Base UPerNet 权重一致。15–18 的训练损失权重为 0，官方逐类指标覆盖 0–14。公开接口继续使用原有位置标签。[映射、权重哈希与固定版本来源](lc_aerial_classes.json)
- 融合 profile（LC-F：航空+S2 十波段时序+S1 升降轨）与 LPIS-I（SPOT+S2/S1）需要多模态时序装配与 MTD 过滤，v1 未封装；扩展时须新增模态角色资产契约并重新验收。

## 权重

| 组件角色 | 部署文件名 | 来源 |
| --- | --- | --- |
| checkpoint-lc-aerial | `weights/flair_lc_aerial.safetensors` | HF collection `IGNF/flair-models` 的 LC 航空权重（如 `FLAIR-HUB_LC-A_swinbase-upernet.safetensors`，以实际发布名为准确认） |

权重未部署：`weights/manifest.json` 由 `scripts/deploy.py` 部署时生成；推理每次调用严格校验。

## 维护侧任务支持

T09（像素级地表覆盖分类）登记为 partial：仅原生 512×512 四波段航拍块，更大场景需上游切片；接口保留 19 类位置编号，上游逐类评测覆盖其中 15 类；argmax 无逐像素置信度。旧目录中已移除的 T10 需 LPIS profile（未封装），与目录 6.0.0 的 T10（区域功能与土地利用分类）含义不同。2026-11-02 契约 4.0 迁移并经真实权重推理验证后随目录 5.1.0 登记 T09。
