# Pix2Poly 维护侧来源与版本

本文件供维护审计，不进入 MCP 发现、公开响应或被评智能体输入。

- 上游：<https://github.com/yeshwanth95/Pix2Poly>，本地复现工作区 `methods/Pix2Poly`（上游 HEAD，工作树干净），论文 <https://arxiv.org/abs/2412.07899>。
- 工具环境按上游 README conda 规格锁定为 Python 3.11、torch 2.1.2+cu118、torchvision 0.16.2+cu118、timm 0.9.12、albumentations 1.3.1、shapely 2.0.4、transformers 4.32.1、torchmetrics 1.2.1。

## 供应商化范围

- `pix2poly/config.py`、`pix2poly/utils.py`、`pix2poly/tokenizer.py`：逐字节拷贝自上游根目录，仅把 `from config import CFG` 改为相对导入。
- `pix2poly/models/model.py`：逐字节拷贝，仅改相对导入并删除 `sys.path.insert(1, os.getcwd())`。
- 未拷贝：`datasets/`（数据集加载与 GT 处理）、训练入口 `train_ddp.py`/`engine.py`、评测入口 `evaluation.py`/`eval/`/`evaluate_mass_roads_predictions.py`、数据预处理脚本。

## 上游缺陷与恢复

- 上游四个预测脚本 `from test_config import CFG`，但 `test_config.py` 不在仓库与 Git 历史中（上游发布遗漏）。封装以进程内构造 profile 配置（`pix2poly_tool/runtime.py` 的 `SimpleNamespace` cfg + `pix2poly.config.CFG.DEVICE` 注入）恢复同等作用；模型构造所需的 cfg 全部经构造参数传入（上游 `EncoderDecoder(cfg=...)` 设计本身支持）。
- 上游预测脚本 `Encoder(pretrained=True)` 会在推理时联网下载 timm 预训练权重；部署适配改为 `pretrained=False` 并加载完整 checkpoint `state_dict`（含 encoder），加载后参数逐一致。

## 封装适配（部署适配，非算法修改）

- 逐图 batch=1 前向（上游 batch=24）：eval 模式 argmax 解码与逐样本独立的置换打分，分批不改变结果；数值等价性须经验收阶段同设备对照确认。
- 多边形坐标按上游 `out='torch'` + `fliplr` + 去 PAD 行路径取得（224 域），上游 `IMG_SIZE/INPUT_WIDTH` 缩放系数为 1；面积 >50 过滤在 224 域应用后，再按宽高线性回映到输入像素网格（回映为封装新增，与 PolyWorld 回映约定一致）。
- COCO 工件保持上游 annotations 结构（image_id/category_id=100/score=1/segmentation/bbox），坐标为输入像素域。

## 权重

| 组件角色 | 部署文件名 | 来源 |
| --- | --- | --- |
| checkpoint-inria | `weights/pix2poly_inria.pth` | 上游 runs_share.zip（Google Drive/MEGA，见上游 README） |
| checkpoint-spacenet | `weights/pix2poly_spacenet.pth` | 同上 |
| checkpoint-whu | `weights/pix2poly_whu.pth` | 同上 |

权重未部署：`weights/manifest.json` 由 `scripts/deploy.py` 部署时生成；推理每次调用严格校验。Mass Roads 检查点为栅格道路任务，不属于本建筑多边形工具范围。

## 维护侧任务支持（登记前的维护结论）

旧目录中的建筑轮廓相关任务 T12 已从公共任务目录移除（4.0.0 迁移），与目录 6.0.0 的 T12（对象空间关系/场景图）含义不同；本工具与 PolyWorld 同属建筑轮廓能力域，按 PolyWorld 先例登记 T04（building，partial：仅可见二维候选轮廓，无原生实例置信度、孔洞或完整实例分离）。2026-11-02 契约 4.0 迁移并经真实权重推理验证后登记。
