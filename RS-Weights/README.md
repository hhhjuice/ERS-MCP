# 工具权重集中管理

正式工具的模型权重、配套统计量和维护侧校验清单统一部署在仓库根的本目录，按方法分开存放。

| 方法目录 | 资产数量 | 清单 |
| --- | ---: | --- |
| `PolyWorld/` | 3 份网络组件 | [manifest.json](PolyWorld/manifest.json) |
| `ASD/` | 4 份网络组件与 1 份冻结背景统计量 | [manifest.json](ASD/manifest.json) |
| `DRNet/` | 1 份检测权重 | [manifest.json](DRNet/manifest.json) |
| `P2Net/` | 4 份模型权重 | [manifest.json](P2Net/manifest.json) |
| `RoofMapNet/` | 1 份结构线权重 | [manifest.json](RoofMapNet/manifest.json) |
| `SAM-Road/` | 2 份道路图模型与 1 份 SAM ViT-B 骨干 | [manifest.json](SAM-Road/manifest.json) |
| `Prithvi-EO/` | 2 份洪水/火烧迹地分割权重 | [manifest.json](Prithvi-EO/manifest.json) |
| `RoofMaterial/` | 12 份屋顶材料 CNN 集成权重 | [manifest.json](RoofMaterial/manifest.json) |
| `DamageTriage/` | 1 份建筑损伤类型权重 | [manifest.json](DamageTriage/manifest.json) |
| `MSTAR-SCA-CoNet/` | 1 份 SAR 目标分类权重 | [manifest.json](MSTAR-SCA-CoNet/manifest.json) |
| `HiFRD-SegFormer/` | 5 份五折屋顶材料分割权重 | [manifest.json](HiFRD-SegFormer/manifest.json) |
| `TornadoNet/` | 1 份建筑损伤检测权重 | [manifest.json](TornadoNet/manifest.json) |
| `FLAIR/` | 1 份航拍地表覆盖权重 | [manifest.json](FLAIR/manifest.json) |
| `Pix2Poly/` | 3 份建筑多边形权重 | [manifest.json](Pix2Poly/manifest.json) |
| `SatMAE/` | 2 份场景分类权重 | [manifest.json](SatMAE/manifest.json) |
| `DPA/` | 5 份城市地表覆盖 U-Net 权重 | [manifest.json](DPA/manifest.json) |
| `FMoW/` | 1 份土地利用分类权重 | [manifest.json](FMoW/manifest.json) |
| `SGGToolkit/` | 1 份 RPCM SGDet 场景图检查点、1 份 Swin-L 检测器权重、1 份 GloVe 词嵌入包与 1 份冻结统计缓存 | [manifest.json](SGGToolkit/manifest.json) |

清单登记合计 55 项资产、30924578708 字节。本轮集中化 FLAIR、Pix2Poly、SatMAE、DPA 与 FMoW 共 12 项资产，补齐 ASD、DRNet、P2Net、PolyWorld、RoofMapNet 此前仅登记清单未迁入载荷的 13 项组件，并新登记 SGG-ToolKit 引擎的 4 项资产（含 GloVe 词嵌入与冻结统计缓存，GloVe 解压目录随同部署但不计入清单）；上述各方法工具包内的旧 `weights/` 副本已在复核一致后撤除。基础操作不使用模型权重。候选方法工作区及历史归档不属于本目录的部署清单。

## 部署与校验

按清单准备原文件名的资产，不修改字节内容。大型 `.pt`、`.pth` 等权重沿用仓库的 Git 忽略规则，不随 Git 分发；清单和现有轻量 `ASD/background.npz` 继续保存在仓库。标签表、模型结构配置和标签校验信息保留在各方法工具包。

在仓库根执行完整性检查，无需加载模型或使用 GPU：

```bash
mcp_server/.venv/bin/python scripts/validate_tool_weights.py
```

其他部署可用 `--repo` 显式指定仓库根。推理中的 `method_weights_dir(method_name, repo=...)` 优先使用显式仓库根，否则沿用 `RS_BENCHMARK_ROOT` 和现有仓库根解析机制，不依赖当前工作目录，也不新增独立权重根环境变量。文件、清单与符号链接均须留在相应部署边界内。

P2Net 集中清单中的组件角色为模型 ID，其文件名、大小和摘要是权重部署的唯一配置来源；方法包中的模型配置按该 ID 关联。DRNet 保留已有单权重清单格式，其余方法使用组件清单。迁移存储位置不改变模型参数、模型版本、标签顺序、预处理或公共响应契约。

## 迁移部署

搬迁时同时携带方法代码、共享契约、注册表和所需方法的本目录资产，并按锁文件重建独立环境。升级旧部署时先按清单验证资产，再迁入本目录；全部文件复核一致后撤除旧方法目录中的 `weights/`。正式加载不回退到旧目录、不自动下载，也不读取开发归档。私有审计使用 `repo/RS-Weights/<方法名>/...` 逻辑引用；部署元数据不进入公共工具响应和智能体成果。
