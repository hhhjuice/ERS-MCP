# 算法工具与数据集、任务、要素关系表

核对日期：2026-11-11；任务编号修订：2026-11-12。本文为维护侧资料，覆盖 `tools/RemoteSensingAlgorithms/` 中的遥感算法工具；不包含基础操作。任务 ID 关联取自 [registry.json](../../tools/registry.json)；数据集位置按当前实物核对，要素关联依据源标签、算法输出与公共定义从严推断。任务及要素名称取自 [TaskSet.json](../../resources/TaskSet.json) 和 [GlobalElementList.json](../../resources/GlobalElementList.json)。

本机资料根为 `/file/heguozhen/RS-BenchMark-Data`；第二节中已定位数据的路径均相对于该根，仅表示本机存储位置。第六节中的 `RS-Dataset/` 路径相对于仓库根。正式输入仍使用匿名逻辑资产引用，不能把本表中的数据集名、来源路径或工具映射提供给被评智能体。

| 核对项 | 当前范围 |
| --- | --- |
| 算法方法 | 18 个 |
| MCP 接口 | 25 个：算法执行 18 个、模型发现 7 个 |
| 注册表版本 | `schema_version=4.0` |
| 公共目录版本 | 两目录均为 `catalog_version=6.0.0`、`schema_version=3.1.0` |
| 关联任务与要素 | 12 项任务；14 个直接语义要素（洪水关联有附加条件）及 1 个 is-a 祖先；仅复用公共目录现有 ID |

本表按维护者确认的口径，将算法—任务支持关系统一记为 `full`：算法在其论文对应数据集及既定输入、输出范围内承担所列任务，输入条件和输出边界另列说明。18 个算法方法均已定位至少一份对应的本机来源数据，已解压数据、压缩归档和工具样例分别记录。

任务 ID 沿用注册表；本表的要素推断与支持口径不自动写回注册表或运行时标签映射。本表的 `full` 是算法—任务关系标记，部署验收、数据完整性和模型精度分别核验；当前部署记录见 [PR9 合并验证记录](../候选方法复现结果记录/pr9-merge-2026-11-11/README.md)。

## 一 算法执行接口关系

下表要素列表示有来源依据的对象、部件或区域语义关联，允许比注册表更少或增加可核实的来源关系；不表示已经恢复 opaque 输出的数字索引映射。`[]` 表示本轮证据不足以建立可靠语义关系。第二节列本机数据位置，第四节列推断依据与边界。

| 方法与工具目录 | 分析 tool_id | 数据集或权重来源 | 任务 ID 与支持 | 可靠要素 ID（语义关联） | 输入及能力边界 |
| --- | --- | --- | --- | --- | --- |
| [PolyWorld](../../tools/RemoteSensingAlgorithms/PolyWorld/README.md) | `polyworld_extract_building_polygons` | CrowdAI Mapping Challenge | `T04` full | `building` | RGB 建筑场景；仅二维候选外轮廓，无完整实例分离、孔洞或原生实例置信度。 |
| [Pix2Poly](../../tools/RemoteSensingAlgorithms/Pix2Poly/README.md) | `pix2poly_extract_building_polygons` | Inria、SpaceNet、WHU 对应模型 profile | `T04` full | `building` | RGB 建筑场景，内部 224×224 推理后回映；有限顶点数，固定工件分数不代表实例置信度。 |
| [FLAIR](../../tools/RemoteSensingAlgorithms/FLAIR/README.md) | `flair_predict_land_cover` | FLAIR-HUB TOY / FULL | `T09` full | `building`、`water_body` | 512×512 四波段航拍 LC-A；要素来自 COSIA 源标签语义。当前公开 19 类仍为位置占位，不据像素覆盖统计计建筑实例。 |
| [SatMAE](../../tools/RemoteSensingAlgorithms/SatMAE/README.md) | `satmae_classify_scene` | fMoW RGB | `T10` full | `bridge`、`water_body`、`cropland`、`storage_tank` | RGB 单幅或同 AOI 1–3 景时序分类；源类别可关联桥梁、水体等，但 62 类公开位置索引未恢复，不产生对象定位。 |
| [P2Net](../../tools/RemoteSensingAlgorithms/P2Net/README.md) | `p2net_classify_ships` | FGSCR-42；FGSC-23 仅历史复现 | `T01` full | `ship` | 已定位单船 RGB 切片；当前只发布固定 42 类模型，不承担整景船舶检测。 |
| [DRNet](../../tools/RemoteSensingAlgorithms/DRNet/README.md) | `drnet_detect_oriented_objects` | FAIR1M-1.0 | `T03` full；`T02` full | `aircraft`、`ship`、`vehicle`、`sports_field`、`road_junction`、`bridge` | RGB 场景，37 类旋转框；T02 仅提供固定父类映射，无独立逐层识别或逐层置信度。 |
| [RoofMapNet](../../tools/RemoteSensingAlgorithms/RoofMapNet/README.md) | `roofmapnet_extract_roof_structure` | RoofMapSet | `T04` full | `roof` | 512×512 RGB 屋顶切片；仅二维结构线，不提供建筑定位、完整几何量测或三维结构。 |
| [ASD](../../tools/RemoteSensingAlgorithms/ASD/README.md) | `asd_detect_anomalies` | FAS 森林异常数据 | `T07` full | `[]` | 高光谱 ENVI；固定选取零基波段 [110,70,33]，依赖冻结正常背景；输出连续异常分数。 |
| [DPA](../../tools/RemoteSensingAlgorithms/DPA/README.md) | `dpa_predict_land_cover` | Five-Billion-Pixels 及目标城市测试影像 | `T09` full | `[]` | 五城市 profile、24 类位置占位；支持内部切片；原生 PIL CMYK 转换不能当作物理波段证明。 |
| [FMoW](../../tools/RemoteSensingAlgorithms/FMoW/README.md) | `fmow_classify_land_use` | fMoW RGB | `T10` full | `bridge`、`water_body`、`cropland`、`storage_tank` | 单幅已裁 RGB AOI 的 63 类分类；本表从严保留四项源语义关系，不把功能区域、损伤状态或 AOI 框视为实体边界。 |
| [SAMRoad](../../tools/RemoteSensingAlgorithms/SAMRoad/README.md) | `samroad_extract_road_network` | CityScale；SpaceNet 道路处理版 | `T11` full | `road_network` | RGB 场景；输出中心线节点、边与连通结构，不输出道路宽度或铺装类型。 |
| [Prithvi-EO](../../tools/RemoteSensingAlgorithms/PrithviEO/README.md) | `prithvi_segment_anomalies` | Sen1Floods11；HLS Burn Scars | `T08` full | `flood_water`、`burn_scar`（洪水须事件与常年水证据） | 光学六波段或受支持 S2 输入；每次选择洪水或火烧模型。water/flood 标签不能直接等同排除常年水后的洪水范围。 |
| [RoofMaterial](../../tools/RemoteSensingAlgorithms/RoofMaterial/README.md) | `roofmaterial_classify_materials` | Namur 屋顶材料数据集 | `T05` full | `roof` | 64×64 RGB 屋顶表面 12 类分类；原数据将 red/green/blue 分存为单波段，需按同名与同网格组合。 |
| [DamageTriage](../../tools/RemoteSensingAlgorithms/DamageTriage/README.md) | `damagetriage_classify_buildings` | DamageTriage-Bench | `T06` full | `building` | 单张灾后 RGB 影像及给定建筑 footprint；支持绑定原图的显式像素图层或真实 CRS 矢量。五类损伤类型，不是灾前后变化检测。 |
| [MSTAR-SCA-CoNet](../../tools/RemoteSensingAlgorithms/MSTAR-SCA-CoNet/README.md) | `mstar_sca_conet_classify_targets` | MSTAR-SOC | `T01` full | `vehicle` | 非复数 SAR 单目标切片，固定十类；不承担整景目标检测。 |
| [HiFRD-SegFormer](../../tools/RemoteSensingAlgorithms/HiFRD-SegFormer/README.md) | `hifrd_segformer_segment_roof_materials` | HiFRD training samples and masks | `T05` full | `roof` | 四类屋顶外观像素分割；代表源 TIFF 为 RGBA，运行需按工具规则使用 RGB，不输出屋顶实例。 |
| [TornadoNet](../../tools/RemoteSensingAlgorithms/TornadoNet/README.md) | `tornadonet_detect_building_damage` | TornadoNet 街景数据 | `T06` full | `building` | 单时相 RGB 街景建筑框及 DS0–DS4；观测视角不能混同卫星或航拍俯视图。 |
| [SGG-ToolKit](../../tools/RemoteSensingAlgorithms/SGGToolkit/README.md) | `sgg_predict_scene_graph` | STAR | `T12` full | `ship`、`aircraft`、`vehicle`、`bridge`、`road_junction`、`sports_field` | STAR 源对象字典可核实六项语义关联；CUDA SGDet 输出框与三元组，当前公开对象/关系仍为位置占位，未验证索引对齐。 |

## 二 数据集来源与本机状态

“实存”只表示已见相应文件或目录，不代表下载完整、划分正确、标签完整或当前工具已通过精度验收。上游训练来源、历史复现数据与当前可用输入分别说明。归档与压缩包不自动计为可直接运行的评测集。

| 方法 | 数据集 | 本机路径或定位状态 | 用途与可支持的结论 | 来源证据 |
| --- | --- | --- | --- | --- |
| PolyWorld | CrowdAI Mapping Challenge | `PolyWorld-Datasets/CrowdAI-Mapping-Challenge/raw/val/images/`、`PolyWorld-Datasets/CrowdAI-Mapping-Challenge/raw/val/annotation.json`；`PolyWorld-Datasets/CrowdAI-Mapping-Challenge/archives/` | 实存验证影像与 COCO 标注；历史官方 checkpoint 前向/离线复现，未重训。历史精度不能直接沿用为当前封装精度。 | [SOURCE](../../tools/RemoteSensingAlgorithms/PolyWorld/SOURCE.md)；归档 A1 |
| Pix2Poly | Inria / SpaceNet / WHU | `Inria-Datasets/aerialimagelabeling.7z.001` 至 `.005`；`SpaceNet2-Datasets/SN2_buildings_train_AOI_2_Vegas.tar.gz`；`WHU-Datasets/` 的裁片 ZIP、整图 TIF 和 shape ZIP | 对应三个建筑模型 profile；Inria 与 SpaceNet 为下载归档，WHU 有影像/标签文件。`Pix2Poly-Datasets/` 当前为空；尚未证实这些本机文件均用于该封装复现，SpaceNet 单 AOI 包也不证明完整训练来源。 | [SOURCE](../../tools/RemoteSensingAlgorithms/Pix2Poly/SOURCE.md)、[README](../../tools/RemoteSensingAlgorithms/Pix2Poly/README.md) |
| FLAIR | FLAIR-HUB TOY / FULL | `FLAIR-Datasets/FLAIR-HUB_TOY/`、`FLAIR-Datasets/FLAIR-HUB_TOY_DATASET.zip`、`FLAIR-Datasets/csv/`、`FLAIR-Datasets/FULL/` | TOY 解压数据及作者 CSV 划分实存，train/valid/test 为 150/50/50；FULL 仅确认 39 个 ZIP。当前工具只使用航拍 LC-A，不代表已封装数据集全部模态。 | [SOURCE](../../tools/RemoteSensingAlgorithms/FLAIR/SOURCE.md)、[README](../../tools/RemoteSensingAlgorithms/FLAIR/README.md)；本机 csv |
| SatMAE | Functional Map of the World RGB | `fMoW-Datasets/fmow-rgb/`、`fMoW-Datasets/val/val/` | 实存 RGB 库及另一验证子集，作为微调数据来源线索；未据此宣称完整下载或本轮全量复现。SatMAE 的 62 类与 FMoW 工具的 63 类不能互换。 | [SOURCE](../../tools/RemoteSensingAlgorithms/SatMAE/SOURCE.md)、[README](../../tools/RemoteSensingAlgorithms/SatMAE/README.md)；本机 fMoW README |
| P2Net | FGSCR-42 NoAug / Aug；FGSC-23 NoAug / Aug | `P²Net-Datasets/raw/FGSCR-42-NoAug/`、`P²Net-Datasets/raw/FGSCR-42-Aug/`、`P²Net-Datasets/raw/FGSC-23-NoAug/`、`P²Net-Datasets/raw/FGSC-23-Aug/`；`P²Net-Datasets/` 下另有 ZIP | 四组划分实存，历史做过官方 checkpoint 的完整 test 推理，未完成重训；当前公开模型仅 FGSCR-42。Aug/NoAug 的相同 test 不能算作独立测试集，FGSC-23 不扩展当前支持范围。 | [SOURCE](../../tools/RemoteSensingAlgorithms/P2Net/SOURCE.md)、[README](../../tools/RemoteSensingAlgorithms/P2Net/README.md)；归档 A2 |
| DRNet | FAIR1M-1.0 | `DRNet-Datasets/FAIR1M-1.0/raw/train/part1/`、`DRNet-Datasets/FAIR1M-1.0/raw/train/part2/`、`DRNet-Datasets/FAIR1M-1.0/raw/test/images/`、`DRNet-Datasets/FAIR1M-1.0/processed/`、`DRNet-Datasets/FAIR1M-1.0/archives/` | 训练影像/XML 与测试影像实存；历史记录为训练 16488 图、测试 8137 图，仅各选 3 图前向，未计算完整 mAP。`processed/` 为派生处理数据。 | [README](../../tools/RemoteSensingAlgorithms/DRNet/README.md)；归档 A3 |
| RoofMapNet | RoofMapSet | `RoofMapNet-Datasets/RoofMapSet/raw/valid/`、`RoofMapNet-Datasets/RoofMapSet/archives/valid.zip`、`RoofMapNet-Datasets/RoofMapSet/archives/RoofMapSet.zip` | 实存 valid 图像与 `_label.npz` 结构线标签，历史记录为 2684 对；完整集归档不等于当前训练或当前封装精度已复验。 | [README](../../tools/RemoteSensingAlgorithms/RoofMapNet/README.md)；归档 A4 |
| ASD | FAS 森林异常数据 | `ASD-Datasets/train/`、`ASD-Datasets/test/`；运行证据在 `FAS-Reproduction/20261016-full-v2/` | 15 幅正常 train 用于历史背景拟合，5 幅 test 及真值用于复现；当前使用冻结背景。原始观测为 121×121、274 波段浮点 ENVI。FAS 英文展开未核实；复现输出不另算数据集。 | [README](../../tools/RemoteSensingAlgorithms/ASD/README.md)；本机 run.json / summary.json |
| DPA | Five-Billion-Pixels；跨传感器目标城市测试影像 | `FiveBillionPixels/Image_16bit_BGRNir/`、`FiveBillionPixels/Image__8bit_NirRGB/`、`FiveBillionPixels/Annotation__index/`、`FiveBillionPixels/Annotation__color/`、`FiveBillionPixels/Coordinate_files/`；`downloads/5bp-test/Image__8bit_NirRGB/` | 源域影像和标签实存，目标域下载影像另存。当前 `DPA-Datasets/` 为空；不能将五城市模型 profile 与每张下载影像自动配对，`.part` 不计可用标签。 | [SOURCE](../../tools/RemoteSensingAlgorithms/DPA/SOURCE.md)、[README](../../tools/RemoteSensingAlgorithms/DPA/README.md)；归档 A5 |
| FMoW | Functional Map of the World RGB | `fMoW-Datasets/fmow-rgb/`；`fMoW-Datasets/val/val/` | RGB 库可见 train/val/test/seq 等目录与实际 JPEG；另一验证子集可见 23 类目录。工具使用单幅已裁 AOI；未确认本版本使用的具体验收样本，不能推断整景自动定位。 | [SOURCE](../../tools/RemoteSensingAlgorithms/FMoW/SOURCE.md)、[README](../../tools/RemoteSensingAlgorithms/FMoW/README.md)；本机 fMoW README |
| SAMRoad | CityScale；SpaceNet 道路处理版 | `SAMRoad-Datasets/data/20cities/`、`SAMRoad-Datasets/data/data_split.json`；`SAMRoad-Datasets/RGB_1.0_meter/`；相应 `data.zip`、`RGB_1.0_meter_full.zip` 在 `SAMRoad-Datasets/` 下 | CityScale 180 个场景及道路标签/图已解压，划分 144/9/27；SpaceNet 处理版有 2780 张 RGB、2549 张 gt 与 2549 个 gt_graph，并非每张 RGB 均有同名标签。旁置 test/ 是工具裁片。 | [SOURCE.md](../../tools/RemoteSensingAlgorithms/SAMRoad/SOURCE.md)；`SAMRoad-Datasets/DOWNLOAD_MANIFEST.json`、`SAMRoad-Datasets/data/data_split.json` |
| Prithvi-EO | Sen1Floods11；HLS Burn Scars | `PrithviEO-Datasets/sen1floods11/v1.1/data/flood_events/HandLabeled/`；`PrithviEO-Datasets/sen1floods11/v1.1/splits/flood_handlabeled/`；`PrithviEO-Datasets/hls_burn_scars.tar.gz`；`PrithviEO-Datasets/examples/` | 手标数据五层各 446 TIF，同名观测齐；光学输入取 S2Hand，不取 S1Hand。四份划分为 252/89/90/15。HLS 可读归档核实 804 个 merged 与 804 个 mask；解压 training/validation 目录权限受限，未验证其中内容。 | [SOURCE.md](../../tools/RemoteSensingAlgorithms/PrithviEO/SOURCE.md)；`PrithviEO-Datasets/DOWNLOAD_MANIFEST.json`、`PrithviEO-Datasets/examples/flood/README.md`、`PrithviEO-Datasets/examples/burn/README.md` |
| RoofMaterial | Namur 屋顶材料数据集 | `RoofMaterial-Datasets/red/`、`RoofMaterial-Datasets/green/`、`RoofMaterial-Datasets/blue/`；`RoofMaterial-Datasets/Namur_roof_materials_trainingData.zip`；`RoofMaterial-Datasets/test/patch_64.tif` | 三个通道目录各 1601 张 64×64 单波段 TIF，同名集合一致；代表三通道的网格一致。公开工具需要组合 RGB。文件后缀类码为 0–10 及 12，不据此猜测材料名顺序；test/ 是单独工具样例。 | [SOURCE.md](../../tools/RemoteSensingAlgorithms/RoofMaterial/SOURCE.md)；`RoofMaterial-Datasets/DOWNLOAD_MANIFEST.json` |
| DamageTriage | DamageTriage-Bench | `DamageTriage-Datasets/DamageTriage-Bench/images/`、`DamageTriage-Datasets/DamageTriage-Bench/damage/`、`DamageTriage-Datasets/DamageTriage-Bench/photo_splits.json`；`DamageTriage-Datasets/test/` | 7472 张 PNG 与同名损伤 mask 已解压；photo-atomic 推荐 train/val/test 为 5231/1124/1117。旁置 image.tif 与五个 footprint 是工具输入样例，不是官方 test 全集，也不证明该样例地理参考真实。 | [SOURCE.md](../../tools/RemoteSensingAlgorithms/DamageTriage/SOURCE.md)；`DamageTriage-Datasets/DOWNLOAD_MANIFEST.json`、`DamageTriage-Datasets/DamageTriage-Bench/README.md`、`DamageTriage-Datasets/DamageTriage-Bench/photo_splits.json` |
| MSTAR-SCA-CoNet | MSTAR-SOC | `MSTAR-SCA-CoNet-Datasets/MSTAR-SOC/train/`、`MSTAR-SCA-CoNet-Datasets/MSTAR-SOC/test/` | 各十个类别目录已解压，train 2747、test 2425 张 JPEG；代表切片为 158×158 灰度图。这里是 SAR 来源的图像编码切片，不是原始复数 SAR，也不是整景检测数据。 | [SOURCE.md](../../tools/RemoteSensingAlgorithms/MSTAR-SCA-CoNet/SOURCE.md)；`MSTAR-SCA-CoNet-Datasets/DOWNLOAD_MANIFEST.json` |
| HiFRD-SegFormer | HiFRD training samples and masks | `HiFRD-SegFormer-Datasets/Samples/Samples/`、`HiFRD-SegFormer-Datasets/Samples/masks/`；`HiFRD-SegFormer-Datasets/hifrd_samples.zip` | 已解压 520 张 TIFF 与 520 张同名 mask，另有 482 份 LabelMe JSON。代表 TIFF 为 512×512 RGBA。来源是公开 training samples，不声明独立隐藏测试划分；JSON 类码与 mask 索引不由单例互相套用。 | [SOURCE.md](../../tools/RemoteSensingAlgorithms/HiFRD-SegFormer/SOURCE.md)；`HiFRD-SegFormer-Datasets/DOWNLOAD_MANIFEST.json` |
| TornadoNet | TornadoNet 街景数据 | `TornadoNet-Datasets/TornadoNet/train/`、`TornadoNet-Datasets/TornadoNet/valid/`、`TornadoNet-Datasets/TornadoNet/test/`；`TornadoNet-Datasets/TornadoNet/tornadonet.yaml` | 2333/499/501 张 JPG 与同名 YOLO TXT 已解压；.npy 缓存不计影像数。实际 YAML 类序为 DS1/DS2/DS3/DS4/DS0，不能按 README 示例重排；输入为街景。 | [SOURCE.md](../../tools/RemoteSensingAlgorithms/TornadoNet/SOURCE.md)；`TornadoNet-Datasets/DOWNLOAD_MANIFEST.json`、`TornadoNet-Datasets/TornadoNet/tornadonet.yaml` |
| SGG-ToolKit | STAR | `STAR-Datasets/_raw/STAR.7z.001` 至 `.005`；`STAR-Datasets/_raw/STAR_SGG_Annotation.zip` | 实存五个影像分卷及场景图标注 ZIP；当前086–090为从归档提取的真实原生RGB包，已完成正式MCP推理。运行可用性不证明完整归档、标签索引对齐或STAR精度。 | [SOURCE](../../tools/RemoteSensingAlgorithms/SGGToolkit/SOURCE.md)、[README](../../tools/RemoteSensingAlgorithms/SGGToolkit/README.md)、[上游 README](../../tools/RemoteSensingAlgorithms/SGGToolkit/UPSTREAM_README.md) |

新增七个方法的数据集已定位。Pix2Poly 与 DPA 的同名专用目录仍为空，但其来源数据分别位于 Inria/SpaceNet2/WHU 与 FiveBillionPixels/downloads，按实际路径建立关系。Prithvi 的 HLS 解压目录有访问限制，关系以已读归档成员与可读示例为证据，不把无法列举误写为空目录。

归档证据 A1–A5 均位于本机资料根下的 `development-archive/2026-10-15/docs/`，只作历史来源：

| 编号 | 相对该归档 docs 的文件 |
| --- | --- |
| A1 | `候选方法复现结果记录/PolyWorld/README.md` |
| A2 | `候选方法复现结果记录/P²Net-reproduction-results/p2net-reproduction-2026-10-13.md` |
| A3 | `候选方法复现结果记录/DRNet/README.md` |
| A4 | `候选方法复现结果记录/RoofMapNet/README.md` |
| A5 | `benchmark构建方法/remote-sensing-fine-grained-research-2026-10-12.md` 的 DPA / Five-Billion-Pixels 条目 |

本机来源补充文件：`FLAIR-Datasets/csv/FLAIR-HUB_TOY-DATASET_{TRAIN,VALID,TEST}.csv`；`fMoW-Datasets/fmow-rgb/README.md`；`FAS-Reproduction/20261016-full-v2/cpu/run.json` 与同级 `summary.json`。它们不随本表转为公共输入或科学参考。


## 三 任务 ID 反查

名称保持公共目录原文；这里的关系只表示工具登记，不能替代逐观测的任务适用性判断。

| 任务 ID | 任务名称 | 任务目录允许的物理类型 | 已登记方法与支持 |
| --- | --- | --- | --- |
| `T01` | 对象切片子类识别 | `optical_rgb`、`sar_detected` | P2Net (full)；MSTAR-SCA-CoNet (full) |
| `T02` | 层级类别识别 | `optical_rgb` | DRNet (full) |
| `T03` | 带定位的细粒度检测 | `optical_rgb` | DRNet (full) |
| `T04` | 可见二维几何与结构提取 | `optical_rgb` | PolyWorld (full)；Pix2Poly (full)；RoofMapNet (full) |
| `T05` | 可见外观/材料属性识别 | `optical_rgb` | RoofMaterial (full)；HiFRD-SegFormer (full) |
| `T06` | 单时相对象损伤/状态分级 | `optical_rgb` | DamageTriage (full)；TornadoNet (full) |
| `T07` | 背景偏离分析 | `optical_multispectral` | ASD (full) |
| `T08` | 有明确定义类别的异常类型识别 | `optical_multispectral` | Prithvi-EO (full) |
| `T09` | 像素级地表覆盖分类 | `optical_rgb`、`optical_multispectral` | FLAIR (full)；DPA (full) |
| `T10` | 区域功能与土地利用分类 | `optical_rgb` | SatMAE (full)；FMoW (full) |
| `T11` | 线状网络提取和连通结构 | `optical_rgb` | SAMRoad (full) |
| `T12` | 对象空间关系/场景图 | `optical_rgb` | SGG-ToolKit (full) |

任务级物理类型范围不代表表中每个方法均支持该范围内的所有输入。例如 T01 同时允许光学 RGB 与 SAR 切片，P2Net 与 MSTAR-SCA-CoNet 各自仍有不同输入边界。

## 四 要素关系与推断依据

本节只收录源标签或任务对象语义明确、且与公共定义相符的关系；不追求填满每个算法。源数据词表可支持“分析什么要素”的维护关系，但不能替代当前模型输出索引核验，也不把区域分类扩写成实例提取。屋顶是部件，材料、损伤、变化是属性，不能重复计实体。

| 要素 ID | 中文名称 | 语义种类 | is-a 父类 | 本表关联的方法 |
| --- | --- | --- | --- | --- |
| `ship` | 船舶 | 实体 | — | P2Net、DRNet、SGG-ToolKit |
| `aircraft` | 航空器 | 实体 | — | DRNet、SGG-ToolKit |
| `vehicle` | 车辆 | 实体 | — | DRNet、MSTAR-SCA-CoNet、SGG-ToolKit |
| `building` | 建筑 | 实体 | — | PolyWorld、Pix2Poly、FLAIR、DamageTriage、TornadoNet |
| `roof` | 屋顶 | 部件 | — | RoofMapNet、RoofMaterial、HiFRD-SegFormer |
| `storage_tank` | 储罐 | 实体 | — | SatMAE、FMoW |
| `transport_facility` | 交通设施 | 上位概念 | — | —（仅由子类关联） |
| `bridge` | 桥梁 | 实体 | `transport_facility` | DRNet、SatMAE、FMoW、SGG-ToolKit |
| `road_junction` | 道路交汇区 | 区域 | `transport_facility` | DRNet、SGG-ToolKit |
| `road_network` | 道路网络 | 区域 | `transport_facility` | SAMRoad |
| `sports_field` | 运动场地 | 区域 | — | DRNet、SGG-ToolKit |
| `water_body` | 水体 | 区域 | — | FLAIR、SatMAE、FMoW |
| `cropland` | 耕地 | 区域 | — | SatMAE、FMoW |
| `flood_water` | 洪水淹没区 | 区域 | — | Prithvi-EO（模型目标；需事件及常年水区分） |
| `burn_scar` | 火烧迹地区域 | 区域 | — | Prithvi-EO |

`transport_facility` 只作为 `bridge`、`road_junction`、`road_network` 的祖先保留；同一身份链不重复计数。

| 方法 | 采用的关系 | 判断依据与限制 | 来源证据 |
| --- | --- | --- | --- |
| PolyWorld / Pix2Poly | `building` | 建筑轮廓任务与 CrowdAI、Inria/SpaceNet/WHU 建筑来源一致；记录二维建筑语义，不将候选多边形称为完整实例分割。 | [SOURCE.md](../../tools/RemoteSensingAlgorithms/PolyWorld/SOURCE.md)；[SOURCE.md](../../tools/RemoteSensingAlgorithms/Pix2Poly/SOURCE.md) |
| P2Net | `ship` | FGSCR-42 实存 42 个明确船型目录，给定单船切片分类；细型只归并到船舶，不推算整景船数。 | `P²Net-Datasets/raw/FGSCR-42-NoAug/Test/`；[SOURCE.md](../../tools/RemoteSensingAlgorithms/P2Net/SOURCE.md) |
| DRNet | `aircraft`、`ship`、`vehicle`、`sports_field`、`road_junction`、`bridge` | FAIR1M 的 37 类按 11/9/10/4/2/1 归并；XML 为四点旋转框。`transport_facility` 仅作桥梁/交汇区的 is-a 祖先，不额外计实体。 | `DRNet-Datasets/FAIR1M-1.0/raw/train/part1/labelXml/1433.xml`；[taxonomy](../../tools/RemoteSensingAlgorithms/DRNet/drnet_tool/taxonomy.py) |
| RoofMapNet | `roof` | RoofMapSet 的 junc、Lpos、lpos 等标注和工具结构线输出都针对可见屋顶结构；不扩展为建筑定位或三维几何。 | `RoofMapNet-Datasets/RoofMapSet/raw/valid/` 的 `_label.npz`；[README.md](../../tools/RemoteSensingAlgorithms/RoofMapNet/README.md) |
| FLAIR | `building`、`water_body`（源标签关联） | 本机 COSIA 词表有 building、water，且 swimming_pool 单列。仅建立源数据语义关系；证据位于 LC-F 发布配置，未证明当前 LC-A opaque 数字索引对应。agricultural land 定义不足，暂不推为 cropland；不将覆盖像素计为建筑实例。 | `FLAIR-Checkpoints/FLAIR-HUB_LC-F_swinbase-upernet/configs_train/config_supervision.yaml` 的 AERIAL_LABEL-COSIA；[SOURCE.md](../../tools/RemoteSensingAlgorithms/FLAIR/SOURCE.md) |
| SatMAE / FMoW | `bridge`、`water_body`、`cropland`、`storage_tank`（源标签关联） | fMoW 源类 road_bridge/railway_bridge、lake_or_pond/aquaculture、crop_field、storage_tank 具有对应语义；只分类给定 AOI。SatMAE 62 类位置索引不借 FMoW 的 63 类表恢复；本表不把 AOI 当对象或水面精确边界。 | `fMoW-Datasets/fmow-rgb/train/` 对应六类的原生 JSON；[SOURCE.md](../../tools/RemoteSensingAlgorithms/SatMAE/SOURCE.md)；[SOURCE.md](../../tools/RemoteSensingAlgorithms/FMoW/SOURCE.md) |
| SAMRoad | `road_network` | 道路 mask 及含节点、边的源图结构与工具中心线拓扑输出一致；不从道路覆盖标签推断铺装或通行方向。CityScale 的 *_gt_graph.json 实际为 protocol-0 pickle，未当 JSON 或执行反序列化。 | `SAMRoad-Datasets/data/20cities/region_0_gt_graph.json`；`SAMRoad-Datasets/RGB_1.0_meter/AOI_2_Vegas_1001__gt_graph_dense_spacenet.json`；[README.md](../../tools/RemoteSensingAlgorithms/SAMRoad/README.md) |
| Prithvi-EO | `burn_scar`；`flood_water` 为条件关联 | Burn Scars 的 Burn scar 正类支持火烧迹地；洪水模型虽以洪水事件训练，LabelHand 的 1 仅表示 water/flood。只有结合事件与 JRC 等辅助信息排除常年水后，才能按公共定义使用 flood_water；本表不宣称已完成该像素级区分。 | `PrithviEO-Datasets/examples/burn/README.md`、`PrithviEO-Datasets/examples/flood/README.md`；`PrithviEO-Datasets/sen1floods11/v1.1/data/flood_events/HandLabeled/JRCWaterHand/`；[burn 配置](../../tools/RemoteSensingAlgorithms/PrithviEO/configs/burn.yaml) |
| RoofMaterial | `roof` | 来源及当前 T05 明确是给定屋顶表面的可见材料属性；仅关联屋顶部件，不猜测文件后缀材料码的名称，不扩展为建筑检测或化学成分验证。 | `RoofMaterial-Datasets/red/`、`RoofMaterial-Datasets/green/`、`RoofMaterial-Datasets/blue/`；[SOURCE.md](../../tools/RemoteSensingAlgorithms/RoofMaterial/SOURCE.md) |
| DamageTriage | `building` | 来源按建筑进行单时相损伤分型，工具以外部 footprint 为条件；损伤是建筑属性，不重复计作实体。 | `DamageTriage-Datasets/DamageTriage-Bench/README.md`、`DamageTriage-Datasets/DamageTriage-Bench/class_index.json`；[README.md](../../tools/RemoteSensingAlgorithms/DamageTriage/README.md) |
| MSTAR-SCA-CoNet | `vehicle` | 2S1/BMP2/BRDM_2/BTR70/BTR_60/D7/T62/T72/ZIL131/ZSU_23_4 均为陆地车辆或工程作业载体；目录类别支持该语义，不证明整景定位。 | `MSTAR-SCA-CoNet-Datasets/MSTAR-SOC/train/` 的十类目录；[SOURCE.md](../../tools/RemoteSensingAlgorithms/MSTAR-SCA-CoNet/SOURCE.md) |
| HiFRD-SegFormer | `roof` | 非背景类为装光伏屋顶、金属坡屋顶、非金属平屋顶；只关联屋顶部件。背景及地面光伏负样本不计为 roof，不由 LabelMe 数字标签猜 mask 类序。 | `HiFRD-SegFormer-Datasets/Samples/Samples/`、`HiFRD-SegFormer-Datasets/Samples/masks/`；[SOURCE.md](../../tools/RemoteSensingAlgorithms/HiFRD-SegFormer/SOURCE.md) |
| TornadoNet | `building` | 街景建筑框附 DS0–DS4 损伤属性；实际类码按 YAML 的 DS1/DS2/DS3/DS4/DS0，损伤状态不另设实体，二维街景框不视为地面 footprint。 | `TornadoNet-Datasets/TornadoNet/README.md`、`TornadoNet-Datasets/TornadoNet/tornadonet.yaml`；[README.md](../../tools/RemoteSensingAlgorithms/TornadoNet/README.md) |
| SGG-ToolKit | `ship`、`aircraft`、`vehicle`、`bridge`、`road_junction`、`sports_field`（源标签关联） | STAR 原字典：ship/boat；airplane；truck/car/engineering_vehicle；bridge；intersection/roundabout；ground_track_field/basketball_court/soccer_ball_field/tennis_court/baseball_diamond。仅关联这些明确类；tank、boarding_bridge、stadium 等不猜测等价。原字典索引不等于已验证当前 opaque 输出顺序。 | `STAR-Datasets/_raw/STAR_SGG_Annotation.zip!STAR-SGG-dicts-with-attri.json`；[SOURCE.md](../../tools/RemoteSensingAlgorithms/SGGToolkit/SOURCE.md) |
| DPA | `[]` | 公开 24 类仍为位置占位，本机 FiveBillionPixels 的说明文件当前不可读，尚无可核实的类名表；不凭调色板或数据集名猜 building/water_body/cropland。数据集与 T09 关系不受影响。 | `FiveBillionPixels/readme (important).txt`（权限受限）；[README.md](../../tools/RemoteSensingAlgorithms/DPA/README.md) |
| ASD | `[]` | 冻结正常森林仅是背景条件，连续偏离分数不提供异常目标语义；不据异常 GT 推为建筑、车辆或火烧迹地。数据集与 T07 关系不受影响。 | `FAS-Reproduction/20261016-full-v2/cpu/run.json`；[README.md](../../tools/RemoteSensingAlgorithms/ASD/README.md) |

本表与旧注册字段的区别：FLAIR、SatMAE、SGG 新增的是源数据语义关联，其公开词表仍为位置占位；DRNet 把六个直接概念与祖先分开；FMoW 从严保留四项，不将 airport/port 等功能 AOI、flooded_road 状态、stadium 等设施整体直接视为公共要素实例。注册表原有 `element_ids` 和 19 条 FMoW `label_to_element` 未因本表被改写。

## 五 模型发现接口

七个查询接口通过所属算法追溯到相同数据集和分析任务。查询接口自身的 `task_ids=[]`、`element_ids=[]`、`role=model_discovery` 保持原登记，不计作算法成功执行。

| 所属方法 | 模型发现 tool_id | 所属算法的数据集 | 由执行接口承担的任务 | 查询自身 task_ids / element_ids |
| --- | --- | --- | --- | --- |
| P2Net | `p2net_list_models` | FGSCR-42 | `T01` | `[]` / `[]` |
| Pix2Poly | `pix2poly_list_models` | Inria / SpaceNet / WHU | `T04` | `[]` / `[]` |
| FLAIR | `flair_list_models` | FLAIR-HUB | `T09` | `[]` / `[]` |
| DPA | `dpa_list_models` | Five-Billion-Pixels | `T09` | `[]` / `[]` |
| SatMAE | `satmae_list_models` | fMoW RGB | `T10` | `[]` / `[]` |
| FMoW | `fmow_list_models` | fMoW RGB | `T10` | `[]` / `[]` |
| SGG-ToolKit | `sgg_list_models` | STAR | `T12` | `[]` / `[]` |

## 六 与开发诊断数据包的区别

当前仓库 `RS-Dataset/data/packages.json` 登记90个匿名输入包（原有25包+新增65包），18个算法方法各5包。包清单只含身份与主/配套资产引用；数据集—方法对应关系仅在 `RS-Dataset/maintenance/expansion-20261111/inventory-90.csv` 维护。上游来源范围仍大于所选90包，入库或运行成功不证明完整来源真值。

90包当前已完成对应算法的真实统一MCP调用，全部成功；另有7个发现接口和12个基础接口的正向调用证据，合计37个接口。维护执行登记见 `RS-Dataset/maintenance/tool-acceptance-20261111/manifest.json`，详细记录见 [90包工具验收](../候选方法复现结果记录/mcp-dataset90-2026-11-11/README.md)。DamageTriage的066–070使用模型预测的像素轮廓；RoofMaterial的061/063仅分类已记录的有效ROI（原图覆盖90.84%/41.04%）。这些工具可用性结果不能替代自主前向、D0–D3评价或科学准确率验收。

当前 `RS-Dataset/annotations/` 已同步为 3.1 模板与说明（配套 `rs-eval-1.1` 与 `structured-input-v3`），历史 25 份 2.0 标注保存在 `RS-Dataset/annotation-archives/annotations-2.0-20261110-165328/`。历史 provenance 可供来源追溯，不等于当前冻结的完整科学参考。

本表更新的是维护关系与运行证据入口，来源核查不等于全集科学标注验收。原始数据、标注和既有尝试保留；工具兼容修复及新尝试单独记录。部署验收、模型精度与端到端能力仍分别核验。

评估侧冻结注册表的明确任务/要素/physical_types 映射及工具输入契约，新增来源仅初始化可追溯草稿；不从方法、类别或模型默认值自动生成对象、任务和科学真值。95个观测文件及包清单在本次模板同步中保持原字节，当前仍无活动标注manifest。

## 七 2026-11-12 任务编号调整

此前任务目录沿用历史编号，12 项任务的 ID 为 `T01`–`T09`、`T11`、`T13`、`T14`，缺少 `T10` 和 `T12`。本次按现有任务顺序连续编号为 `T01`–`T12`，前三节及模型发现接口表中的任务引用同步更新。

| 任务名称 | 旧 ID（目录 5.5.0） | 新 ID（目录 6.0.0） |
| --- | --- | --- |
| 区域功能与土地利用分类 | `T11` | `T10` |
| 线状网络提取和连通结构 | `T13` | `T11` |
| 对象空间关系/场景图 | `T14` | `T12` |

`T01`–`T09` 保持原编号，任务顺序、定义、输入输出、工具支持范围及要素语义均不变。维护注册表的 `task_ids`、`task_support` 和 `task_support_notes` 同步使用新 ID；表中原有算法—任务 `full` 口径仍按本文约定保留，不改写注册表的 full/partial 边界。

由于同一 ID 的含义发生变化，两份公共目录配对升至 `catalog_version=6.0.0`；字段结构未变，仍为 `schema_version=3.1.0`。尤其旧 `T11` 表示区域功能分类，新 `T11` 表示线状网络，旧目录中已经移除的 `T10`、`T12` 也不能按新编号解释。

历史运行、冻结标注、提交和验收记录保留原始编号及哈希，按各自冻结的目录解释。本次不改写这些证据；复用未冻结的旧任务记录时，须先核对原目录版本和任务语义，按上表一次性映射，并与新注册表核验后重新冻结，不能只替换目录或顺序执行字符串替换。
