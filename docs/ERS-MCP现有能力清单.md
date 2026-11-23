# ERS-MCP 现有能力清单

截至 2026-11-23，本地提交 `4135348` 的全量注册表共有 **37 个 MCP 工具**。其中 **12 个基础操作工具**处理影像与几何，**25 个算法工具**按工作场景归类，包括 18 个推理接口及 7 个配套模型查询接口。可在仓库根运行 `bash mcp_server/run.sh --list-runtimes` 查看各后端及工具数。各部署发布哪些工具取决于 `gateway.runtimes`。[工具注册表][registry] · [输入输出 Schema][schemas] · [网关部署][deployment]

| 我想做什么                                         | 从哪里查                                 |
| -------------------------------------------------- | ---------------------------------------- |
| 读影像、裁切、渲染、处理掩膜或量测几何             | [基础操作工具](#基础操作工具)             |
| 根据输入和任务挑选已注册模型，查询其配置           | [算法工具与任务场景](#算法工具与任务场景) |
| 比较同一地点的前后两次观测，选算法和验证数据       | [双时相变化检测候选](#双时相变化检测候选) |
| 把候选封装为项目中的工具，定义输入、产物和验收方式 | [接入与验收](#接入与验收)                 |

## 基础操作工具

12 项操作共用 `basic_shared` CPU 后端。常见顺序是先检查元数据和有效域，再读取窗口或裁剪 AOI，最后按需统计、渲染或量测。[基础操作说明][basic]

| 工具 ID                                | 使用方式与产物                                                                                      | 关键条件                                                                              |
| -------------------------------------- | --------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| `rasterio_inspect_raster_metadata`   | 读取文件头，返回尺寸、波段、dtype、颜色解释、scale/offset、NoData、掩膜声明、地理参考及 ENVI 波长。 | 支持 GTiff、PNG、JPEG、ENVI 资产。像素、有效率、真实标定和采集时间需另取证。          |
| `rasterio_read_raster_window`        | 读指定窗口及波段，可缩放，输出定量栅格、有效域、PNG 和双向像素映射。                                | 波段为 1 基索引。显示波段按请求位置选择。                                             |
| `rasterio_clip_raster_aoi`           | 按矩形、方形上下文或多边形裁剪，支持边距、越界策略、全有效条件。                                    | 保留对象 ID、裁片到父影像映射，AOI 与观测有效性用独立掩膜。                           |
| `rasterio_resample_raster_grid`      | 按尺寸或同 CRS 的仿射参考栅格重采样，输出值、有效域与网格映射。                                     | 类别、实例、掩膜用最近邻。连续量默认按有效权重双线性插值。跨 CRS 和影像配准另需接口。 |
| `pillow_render_raster_view`          | 按范围或分位数渲染灰度/RGB，叠加几何或同网格热图，输出 PNG 和渲染配方。                             | PNG 供观察，定量运算读取原数据。                                                      |
| `affine_transform_coordinates`       | 组合六参数矩阵，或用可信的仿射地理参考完成像素/地图坐标转换，输出完整图层、正逆映射。               | 限同 CRS 与仿射参考。GCP、RPC 或跨 CRS 需独立处理。                                   |
| `rasterio_convert_raster_vector`     | 离散标签栅格矢量化，或将显式坐标框架的几何栅格化，保留孔洞、有效域与 ID。                           | 坐标框架须相容。重叠默认报错，可显式按输入顺序覆盖。                                  |
| `shapely_validate_repair_geometries` | 默认检查有效性，显式触发修复可保留所有修复组件并报告拆分、降维、空结果及面积变化。                  | 审核修复对下游量测和对象身份的影响。                                                  |
| `shapely_analyze_spatial_relations`  | 在同一框架中做缓冲、求交、相交判断、包含及覆盖，保留来源 ID。                                       | 缓冲使用像素或投影单位。几何关系的业务含义需结合额外证据。                            |
| `shapely_measure_geometries`         | 面积、周长、线长，可计算两图层对象对的最短距离。                                                    | 像素量测为 px/px²，地图量测用投影单位，经纬度角度需先转换。                          |
| `numpy_summarize_valid_pixels`       | 逐波段统计有效有限像素的数量、比例、均值、极值、标准差、分位数和直方图。                            | 统计基于存储值。全无效返回 null，超内存预算返回失败。                                 |
| `scipy_process_threshold_mask`       | 固定阈值、开闭运算、填孔、小连通域移除，输出前后掩膜和摘要。                                        | 处理限于有效区，阈值区域的地物类别需额外证据。                                        |

几何可按接口契约来自内联图层、图层资产或成功推理的完整结果。像素几何以原图左上像素边界为原点。面积和距离应随结果带出像素单位或投影单位，定量比较前还应核实波段、物理量及 scale/offset。[共享契约][contracts] · [基础操作说明][basic]

## 算法工具与任务场景

下表按使用者要交付的成果组织。T01–T12 对应公共任务集，模型查询均接收 `{}`，可在同一场景下查配置或词表。注册表对 T02、T04、T07、T12 的支持均标为部分覆盖，其余任务的支持范围需结合具体方法与输入判断。[公共任务集][tasks] · [逐方法输入与输出][tooling] · [任务支持映射][registry]

### 目标定位与切片识别（T01–T03）

| 工具 ID                              | 适用输入                                         | 交付结果与条件                                                                                  |
| ------------------------------------ | ------------------------------------------------ | ----------------------------------------------------------------------------------------------- |
| `drnet_detect_oriented_objects`    | 单张光学整景                                     | T03/T02。滑窗检测 37 个细类，返回原图旋转框、多边形与固定父类映射。可信仿射参考下可附地理几何。 |
| `p2net_classify_ships`             | 已定位的单船 uint8 RGB 裁片                      | T01。返回 42 个具名船型中的 top-k 及未校准分数。                                                |
| `p2net_list_models`                | 模型查询                                         | `result.model` 给出固定配置 `p2net-ship-set-b-base-v1` 和完整有序的 42 类船型词表。         |
| `mstar_sca_conet_classify_targets` | 符合 MSTAR 成像条件、已定位的单通道 SAR 目标切片 | T01。固定 10 类及分类分数，适用于检测后的切片。                                                 |

### 建筑轮廓、屋顶结构与材料制图（T04、T05）

| 工具 ID                                    | 适用输入                                       | 交付结果与条件                                                                                       |
| ------------------------------------------ | ---------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `polyworld_extract_building_polygons`    | 三通道 uint8 RGB 影像，部分无效时先裁有效区    | T04。建筑候选轮廓和几何质量标记，缺少原生实例置信度和可靠的孔洞信息。                                |
| `pix2poly_extract_building_polygons`     | RGB 影像，可选择区域模型                       | T04。闭合候选面、原图坐标与 COCO 结果。面积过滤在 224×224 模型域内进行，COCO 固定分值用于格式兼容。 |
| `pix2poly_list_models`                   | 模型查询                                       | 查询 Inria、SpaceNet、WHU 三种配置。                                                                 |
| `roofmapnet_extract_roof_structure`      | 已定位且全部有效的 512×512 uint8 RGB 屋顶裁片 | T04。输出二维屋顶结构线端点及未校准分数。                                                            |
| `roofmaterial_classify_materials`        | 已定位的 64×64 uint8 RGB 屋顶表面裁片         | T05。集成模型识别 12 类可见材料外观。                                                                |
| `hifrd_segformer_segment_roof_materials` | 单张 RGB 航拍影像                              | T05。背景、装光伏的屋顶、金属坡屋顶、非金属平屋顶四类像素，以及逐类概率与统计。                      |

### 道路网络制图（T11）

| 工具 ID                          | 适用输入                          | 交付结果与条件                                                             |
| -------------------------------- | --------------------------------- | -------------------------------------------------------------------------- |
| `samroad_extract_road_network` | 道路可辨识且有效的 uint8 RGB 场景 | 道路中心线节点、无向边、完整图与预览。跨片网络需接续，通行状态需另外取证。 |

### 灾害解译与异常排查（T06–T08）

| 工具 ID                               | 适用输入                                                                                                    | 交付结果与条件                                                            |
| ------------------------------------- | ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `damagetriage_classify_buildings`   | 单张灾后 uint8 RGB 影像，附有 CRS 的建筑面或绑定该图的像素图层                                              | T06。逐栋五类可见损伤、分数和跳过原因，输出像素图层或 GeoPackage。        |
| `tornadonet_detect_building_damage` | 单时相 RGB 街景                                                                                             | T06。建筑框、DS0–DS4 可见损伤等级和未校准检测分数，适用视角为街景。      |
| `asd_detect_anomalies`              | 至少 111 个存储波段，0 基索引 `[110,70,33]` 对应约 641.409、552.947、471.120 nm，且与参考背景辐射条件相容 | T07。相对冻结背景的连续距离和单次请求归一化图。跨请求比较分数需统一基准。 |
| `prithvi_segment_anomalies`         | 具有 HLS 六波段语义的 GeoTIFF/COG，洪水配置另支持指定排列的 Sentinel-2 L1C                                  | T08。洪水配置的正类为当期水体，火烧配置的正类为火烧迹地。0 为负类、1 为正类、255 为无效。         |

### 地表覆盖制图（T09）

| 工具 ID                      | 适用输入                                                        | 交付结果与条件                                                                    |
| ---------------------------- | --------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| `flair_predict_land_cover` | 512×512 航拍裁片，至少四波段，按 1 基 `[4,1,2]` 取 NIR、R、G | 19 类地表覆盖图、计数与预览。像元值从 0（建筑物）到 18（未确定地类），其中 6 为水体、7 为积雪。[完整中英类别与配色](../tools/RemoteSensingAlgorithms/FLAIR/lc_aerial_classes.json)                                       |
| `flair_list_models`        | 模型查询                                                        | 查询单一航拍配置 `flair-lc-aerial-v1`。                                         |
| `dpa_predict_land_cover`   | PIL 可解码影像，内部转 CMYK                                     | 逐像元输出 24 类及其统计。武汉配置的栅格值 0 是工业区，23 是机场。CMYK 为显示色彩空间。[编号与色表](../tools/RemoteSensingAlgorithms/DPA/gid24_classes.json) |
| `dpa_list_models`          | 模型查询                                                        | 查询武汉、成都、上海、北京、广州五种配置。                                        |

### 区域功能与土地利用判读（T10）

| 工具 ID                    | 适用输入                                                                | 交付结果与条件                                                            |
| -------------------------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `fmow_classify_land_use` | RGB AOI 裁片                                                            | 无元数据 DenseNet-161，返回 63 类具名功能 top-k，含 `false_detection`。 |
| `fmow_list_models`       | 模型查询                                                                | 查询单一配置 `fmow-densenet161-nometa-v1`。                             |
| `satmae_classify_scene`  | RGB 单图，或以同一 `object_id` 分组的 1–3 张同区域、有真实时间的观测 | 输出 62 类场景功能索引。RGB 配置 0 是机场，44 是跑道。时序预处理可能复制影像。[RGB 类别表](../tools/RemoteSensingAlgorithms/SatMAE/fmow_rgb_classes.json)          |
| `satmae_list_models`     | 模型查询                                                                | 查询 RGB 单图和 temporal 时序两种配置。                                   |

### 对象空间关系与场景图（T12）

| 工具 ID                     | 适用输入                                 | 交付结果与条件                                                                                          |
| --------------------------- | ---------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `sgg_predict_scene_graph` | 大幅 RGB 影像，CUDA，固定 RPCM HBB SGDet | 输出带方向的主体–关系–客体三元组及原图水平框。HBB 配置有 48 个前景对象类、58 个前景关系类，均从 1 编号。[中英对象与关系表](../tools/RemoteSensingAlgorithms/SGGToolkit/star_hbb_classes.json)         |
| `sgg_list_models`         | 模型查询                                 | 查询配置 `sgg-rpcm-hbb-sgdet-v1`。若需计算相交、包含等明确几何关系，可使用基础操作中的 Shapely 工具。 |

## 服务与证据范围

- **部署与发现。** 当前服务名为 `everything-remote-sensing`，支持 stdio 与 Streamable HTTP。全量部署包含 1 个基础后端和 18 个方法后端。2026-11-20 的历史在线核对以 `f85ceb1` 为源码基准，记录了 37 个工具 ID 一致、7 项模型查询及 4 项资源读取成功，其中 3 项公共 JSON 与当时的源码文件一致。除 P2Net 外，另外 6 项查询的 13 条配置当时均报告 `available=true`，字段指部署文件存在。2026-11-23 的本地 stdio 集成测试也核验了全量工具发现结果和 37 对输入输出 Schema。可用 `git show f85ceb1:tools/registry.json` 查看历史注册表。[部署说明][deployment]
- **资源与提示词。** 网关提供 `rs_data_analysis_guide`、`rs://catalogs/task-set`（12 项任务）、`rs://catalogs/global-element-list`（15 类要素）及 `rs://schemas/data-analysis-result`。目录版本均为 6.0.0。当前 `structured-input-v3` 结果顶层为 `status`、`input`、`elements`、`tasks`，其中 `input` 描述一个主观测。[任务集][tasks] · [要素目录][elements] · [结果 Schema][result]
- **资产与交付。** 公共响应 4.0 返回工具版本、`run_id`、状态、输入、结果、`artifacts`、警告和结构化错误。分析链用 `data/…` 和 `outputs/…` 交接资产，计数和量测应读取完整产物。HTTP 额外提供 `rs://transfers/http`，上传单文件默认上限 1 GiB，下载按 `resource_link`、大小与 SHA-256 对照。[共享契约][contracts] · [HTTP 文件传输][deployment]

## 双时相变化检测候选

下列 **7 个候选场景**均比较同一区域的两次观测。现有 SatMAE 时序配置返回场景类别，Prithvi 返回逐景灾害掩膜，DamageTriage 返回灾后建筑状态。要回答“哪里变了、变成什么、变了多少”，还需要保留两期身份、共同有效域及变化方向。本次在一个真实裁片上复算了火烧基线，其余六项已核对上游代码、数据和复现入口，整套基准评测留待接入验收。[现有算法及输入输出][tooling]

| 场景                     | 两期输入                                 | 拟交付成果                      | 部署起点                        |
| ------------------------ | ---------------------------------------- | ------------------------------- | ------------------------------- |
| 火烧迹地圈定             | 火前、火后 Sentinel-2 多光谱             | dNBR、火烧候选掩膜              | CPU，无需权重                   |
| 暴雨或洪灾新增淹没       | 灾前、灾后 Sentinel-1 双极化 SAR         | 背景、常水、新增淹没三类栅格    | 冻结 TerraMind 骨干，训练解码器 |
| 新增建筑与轮廓更新       | 同一 AOI 两个月的 Planet 光学合成影像    | 两期建筑轮廓、匹配 ID、新增候选 | SpaceNet 7 已发布基线权重       |
| 灾后建筑损伤分级         | 灾前光学 RGB、灾后 SAR                   | 完好、受损、毁坏建筑的像元分布  | BRIGHT 指定事件子集训练         |
| 耕地、荒漠与建设用地转移 | 同一区域两期 Landsat RGB                 | 带“从哪类到哪类”的转移栅格    | PerASCD 在 Landsat-SCD 上训练   |
| 森林冠层高度损失         | 两年 SPOT 6/7 RGB+NIR                    | 高度差（m）、显著损失斑块       | Open-Canopy 已发布高度模型      |
| 沙质海岸岸线进退         | 同一岸段两期 Landsat，加断面、潮位和滩坡 | 两条岸线、沿断面有符号位移（m） | CoastSat 自带分类器             |

### 火烧迹地 · dNBR + Otsu / CaBuAr

- **数据和参考标签。** 选 CaBuAr 的 `pre-post-fire` 原始值版本，按同一火场和裁片 ID 读取 `pre_fire`、`post_fire` 和 CAL FIRE 边界生成的 `mask`。发布者提供 HDF5、五折划分及 CDLA-Permissive-2.0 数据许可。512×512 预裁片只含至少一个火烧像元，整景误报率须另用含纯负样本的范围评估。[作者数据卡、下载与许可](https://huggingface.co/datasets/DarthReca/california_burned_areas)
- **算法和验收。** 在共同有效网格用 B08、B12 计算两期 `NBR = (B08 − B12) / (B08 + B12)`，排除无效分母。取 `dNBR = NBR前 − NBR后`，在有效像元上求 Otsu 阈值，输出连续差值和二值候选。CaBuAr 的 NBR 实现为 MIT，scikit-image 的 Otsu 实现为 BSD-3-Clause。论文表 III 的双时相设置报告 dNBR 基线平均 F1 为 0.114、IoU 为 0.079，应将其作为低成本对照。[NBR 实现](https://github.com/DarthReca/CaBuAr/blob/3f76da96d3e3b8f9d7691fc85380da847ab02522/utils/index_function.py) · [MIT 许可](https://github.com/DarthReca/CaBuAr/blob/3f76da96d3e3b8f9d7691fc85380da847ab02522/LICENSE) · [Otsu 函数](https://scikit-image.org/docs/stable/api/skimage.filters.html#skimage.filters.threshold_otsu) · [scikit-image 许可](https://scikit-image.org/docs/stable/license.html) · [论文实验](https://arxiv.org/html/2401.11519v1#S5)

**本地单裁片复算。** 使用同一作者发布的 ChaBuD 测试文件，选择 `04800581-b540-4f9b-9df8-7ee433e83f46_0`。用 `h5py` 和 `hdf5plugin` 读取 `pre_fire`、`post_fire`、`mask`。对两期均取 0 基通道 7、11（B08、B12），转为 float64，排除无效值与非正分母，分母加 `1e-5`。scikit-image 0.25.0 在 262,144 个有效像元上以 256 个直方图区间求得阈值 0.358714，将严格高于阈值的像元判为火烧。预测 1,027 个，标注 7,166 个，重叠 0 个，单裁片 IoU 和 F1 均为 0。这组数可复核接入后的计算，整套基准的精度需在相应划分上评估。[固定版本测试文件](https://huggingface.co/datasets/DarthReca/california_burned_areas/blob/4eccf7af0f3522f7c174ac4074848e80ecc7b489/raw/patched/chabud_test.h5)

### 新增淹没 · TerraMind + U-Net / GEOID-Flood

- **数据和参考标签。** 固定 GEOID-Flood v1.1，使用同一瓦片的灾前、灾后 Sentinel-1 GRD（VV、VH，10 m）。人工核查标签区分背景、常水和洪水，255 为忽略值。数据以 CC BY 4.0 发布，按卡片标注 Copernicus 来源。可先用 `scripts/get_data.py --sample --dest data` 下载小样本，完整复现选择 `--revision v1.1 --layer s1grd label`。[版本化数据卡与样本](https://huggingface.co/datasets/links-ads/geoid-flood/tree/v1.1) · [下载与训练说明](https://github.com/links-ads/geoid-flood/tree/1a97884b63bd8f1f7e750967800da578576231f8)
- **算法和验收。** 上游 MIT 配置 `early_s1_frozen.yaml` 将前后两组 VV/VH 合为四通道，按加载器将线性后向散射转成 dB，冻结 TerraMind 基础权重（Apache-2.0），训练 U-Net 解码器。使用 `terratorch fit --config configs/fusion/early_s1_frozen.yaml`，用同一配置和训练所得检查点运行 `terratorch test`。沿用按 AOI 划分的测试集报告洪水类 IoU，单列常水误报。[双时相配置](https://github.com/links-ads/geoid-flood/blob/1a97884b63bd8f1f7e750967800da578576231f8/configs/fusion/early_s1_frozen.yaml) · [基础权重与许可](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base)

### 建筑轮廓更新 · 实例分割与跨期匹配 / SpaceNet 7

- **数据和参考标签。** SpaceNet 7 提供约 4 m 的 Planet 月合成影像，以及带跨月 ID 的逐月建筑轮廓，竞赛数据许可为 CC BY-SA 4.0。两期适配固定同一 AOI 的两个不同月份，保存月份和共同可见区域。可用有标签的公开训练区域按 AOI 留出验证集。[官方数据、下载和许可](https://www.spacenet.ai/sn7-challenge/)
- **算法和验收。** CosmiQ 基线（Apache-2.0）依次做逐期分割、轮廓矢量化和跨期 ID 匹配。`notebooks/sn7_data_prep.ipynb` 准备数据，`notebooks/sn7_baseline.ipynb` 支持训练或从 `models/` 加载已发布权重。服务输出匹配轮廓及第二期新出现的候选。在共同有效域内，用标签 ID 算新增建筑的对象级精确率、召回率和 F1。遮挡或一期漏检都可能产生假新增，应保留两期轮廓供复核。[实现、权重与 Apache-2.0 许可](https://github.com/CosmiQ/CosmiQ_SN7_Baseline/tree/1979e829ba691677ee903abb13d13dbe009ebc72) · [作者复现笔记本](https://github.com/CosmiQ/CosmiQ_SN7_Baseline/blob/1979e829ba691677ee903abb13d13dbe009ebc72/notebooks/sn7_baseline.ipynb)

### 灾后建筑损伤 · 跨模态 U-Net / BRIGHT

- **数据和参考标签。** 选 BRIGHT v2.4 的 **La Palma 2021 火山事件**。该事件灾前 IGN 光学、灾后 SAR 和对应标注均为 CC BY 4.0。发布页按事件授权，多数其他事件的光学与标签带 NC 限制。使用基准已配对裁片，以 `la_palma-volcano_` 过滤官方训练、验证、测试清单，保持原有分组。[版本归档与分事件许可](https://zenodo.org/records/20072020) · [官方划分](https://github.com/ChenHongruixuan/BRIGHT/tree/59269142f3a3550320513e362692732f46486985/bda_benchmark/dataset/splitname/standard_ML)
- **算法和验收。** 使用 BRIGHT 的 Apache-2.0 U-Net，向 `bda_benchmark/script/standard_ML/train_UNet.py` 指定上述清单及资产目录，自训并冻结事件子集权重，再用同目录的 `infer_UNet.py` 推理。输出背景、完好、受损、毁坏四类像元，报告该事件测试集的分级 IoU 和 mIoU。光学与 SAR 的输入顺序及配准质量应随结果记录。[训练与推理脚本](https://github.com/ChenHongruixuan/BRIGHT/tree/59269142f3a3550320513e362692732f46486985/bda_benchmark/script/standard_ML) · [代码许可](https://github.com/ChenHongruixuan/BRIGHT/blob/59269142f3a3550320513e362692732f46486985/LICENSE) · [论文标签定义](https://essd.copernicus.org/articles/17/6217/2025/)

### 地类定向转移 · PerASCD / Landsat-SCD

- **数据和参考标签。** Landsat-SCD v1 来自新疆图木舒克，含两期 30 m Landsat RGB 和像元级转移标注。原始 416×416 裁片区分未变与九种有方向的转移，如耕地转为荒漠。Figshare 给出原包、版本 DOI、CC BY 4.0 和 MD5 `c66a53c2c0ef12c8d232418200e4952a`。PerASCD 作者另提供适配其加载器的 `LandsatSCD512.zip`，训练时保留原标注到两期语义索引的映射。[原包下载、DOI 与许可元数据](https://api.figshare.com/v2/articles/19946135/versions/1) · [作者论文中的转移类别表](https://lwtj.shzu.edu.cn/openfile?dbid=72&lwsing=0648d7ab92651a4232a6f06cd9900726&objid=56_55_49_55_50) · [预处理包](https://huggingface.co/datasets/SathShen/PerASCD-datasets/tree/main)
- **算法和验收。** 采用 MIT 实现的 ResNet-50 配置，读取同名 `im1/im2/label1/label2`，运行 `python train.py --encoder resnet50 --data-name LandsatSCD --data-path <数据根>`。用 `evaluate.py` 指定相同编码器、数据和 `--load-path` 载入本次权重。上游直接发布的任务权重训练自 SECOND。将变化掩膜和两期语义合成为方向明确的转移栅格，按验证划分报告 Fscd 和各转移类混淆情况。[数据布局、训练与评估](https://github.com/SathShen/PerASCD/blob/448a90f0dc053fdc23302754023836d7f8be9e67/readme.md) · [代码许可](https://github.com/SathShen/PerASCD/blob/448a90f0dc053fdc23302754023836d7f8be9e67/LICENSE)

### 森林冠层损失 · PVTv2 高度估计与差分 / Open-Canopy-Δ

- **数据和参考标签。** 法国 Chantilly 森林的 `spot_1.tif` 和 `spot_2.tif` 是 2022、2023 年 1.5 m 的 SPOT 6/7 RGB+NIR 影像。验证用同期 LiDAR 高度及专家核查斑块。论文基准选择高度下降超过 15 m 的像元，经形态学处理保留面积至少 200 m² 的斑块。数据卡列明法国 Etalab Open Licence 2.0。[两期影像与真值文件](https://huggingface.co/datasets/AI4Forest/Open-Canopy/tree/561aa17069c338325b8982ebf1479d88fc2217b2/canopy_height_change) · [数据许可](https://huggingface.co/datasets/AI4Forest/Open-Canopy) · [基准定义](https://arxiv.org/html/2407.09392v3#S4)
- **算法和验收。** 用作者 PVTv2 检查点分别估计两期高度，输出 `H后 − H前`（m）及超过损失阈值的斑块。代码为 Apache-2.0，也提供重新训练入口 `src/train.py`。用 `src/metrics/compute_change_detection_metrics.py` 对照相同阈值和面积的参考斑块报告 IoU、F1。损失原因需要额外证据。[实现与复现步骤](https://github.com/fajwel/Open-Canopy/tree/c511ce99f775530961c19995ec613d9284f410f6) · [权重下载](https://huggingface.co/datasets/AI4Forest/Open-Canopy/tree/561aa17069c338325b8982ebf1479d88fc2217b2/pretrained_models) · [变化评估配置](https://github.com/fajwel/Open-Canopy/blob/c511ce99f775530961c19995ec613d9284f410f6/src/metrics/configs/compute_change_detection_metrics_config.yaml)

### 沙质岸线进退 · CoastSat / Landsat 与 Narrabeen 实测断面

- **数据和参考标签。** 可复用澳大利亚 Narrabeen 的 PF1 断面和 1987-09-11、1987-09-27 两期 Landsat 5 影像。USGS 对 Landsat 数据的使用和再分发无限制。Narrabeen 的断面实测与天文潮数据在 Dryad 发布为 CC0，可按靠近过境的测次核验。固定海向为断面正方向。[USGS 数据条款](https://www.usgs.gov/faqs/are-there-any-restrictions-use-or-redistribution-landsat-data) · [断面与潮位数据](https://doi.org/10.5061/dryad.28g01) · [CC0 登记](https://api.datacite.org/dois/10.5061/dryad.28g01)
- **算法和验收。** CoastSat（GPL-3.0）提供分类器和 `example.py`。两期分别提取水边线，用 `compute_intersection_QC` 求同一断面交点，给定滩坡并统一潮位基准后求位移。作者示例 CSV 中上述两天未经潮位修正的交点为 93.97 m、105.04 m，差值 **+11.07 m**，可核对符号和单位。实际岸线进退用潮位修正值与实测对照，报告位移绝对误差和有效断面数。[参考实现](https://github.com/kvos/CoastSat/blob/b9abb0c5902d9b160ba2790d55de41f0d5068497/example.py) · [代码许可](https://github.com/kvos/CoastSat/blob/b9abb0c5902d9b160ba2790d55de41f0d5068497/LICENSE) · [PF1 参考结果](https://github.com/SatelliteShorelines/SDS_Benchmark/blob/c0747c52b310433411fc4ab96822ee67441a8d2e/submissions/example_submission/NARRABEEN/raw_timeseries/PF1_timeseries_raw.csv)

## 接入与验收

**可先用 CaBuAr 的 dNBR 验证接入流程。** 它无需权重，两期反射率、连续差值、阈值掩膜和参考标注能检验一条完整的 MCP 分析链。有了共同网格和配对契约，再接入 GEOID-Flood 可检验双极化 SAR 和学习模型。建筑 ID、定向转移和断面位移则各自需要不同的结果类型。

1. **给两期资产明确角色。** 在新方法请求类型中显式绑定 `before`、`after`、采集时间或合成时间段、传感器、波段和单位。检查 CRS、仿射网格、覆盖范围和配准残差，同网格后取两期观测有效域交集。存储值先按产品约定解码。类别栅格采用最近邻，光学云影及 SAR 无效像元排除。当前基础工具可做元数据检查、窗口裁剪和同 CRS 仿射重采样。跨 CRS 重投影、影像配准及检索原始影像仍需额外处理。[基础操作与边界][basic]
2. **沿用项目的工具发布方式。** 方法放在 `tools/RemoteSensingAlgorithms/<方法>/`，独立锁定依赖。在 `tools/contracts/` 定义 Pydantic 类型，在 `tools/registry.json` 登记 `algorithm` 和运行时，再由 `mcp_server/scripts/export_schemas.py` 生成 Schema。需要权重的方法记录来源、适用许可、版本和 SHA-256，按 `RS-Weights/<方法>/` 部署。训练及基准评估在维护侧完成，公开工具接收影像资产并返回推理结果。[共享契约][contracts] · [注册表][registry] · [权重管理][weights]
3. **让变化成果能接着使用。** 响应沿用 4.0，`result` 记录两期引用、共同网格、有效像元数、变化方向和单位，`artifacts` 引用完整有效域和变化栅格、矢量或断面表。将无效区与“已观测且未变”独立编码。已有矢量化、相交和量测操作可接着做面积统计。若将双时相任务纳入综合分析提交，应先扩展当前单主观测 `input` 的证据表达，并补齐相应任务目录、映射和测试。[工具 Schema][schemas] · [分析结果 Schema][result]
4. **分别验收接口与算法。** 用同图配对、时序交换、错网格、部分 NoData 和无共同有效域样例检查输入边界及产物。双时相交换时，带方向的高度差、地类转移和位移应按各自定义变化。再运行各场景所列公开验证集，冻结数据划分、代码提交、参数、权重与环境。二值检测报告变化类 IoU/F1，定向转移检查前后类别，建筑计数按对象 ID，岸线误差用米。最后由网关发现工具、执行一对影像、读取完整产物并核验哈希。[发布与测试入口][deployment]

[registry]: ../tools/registry.json
[schemas]: ../tools/contracts/schemas/
[deployment]: ../mcp_server/README.md
[basic]: ../tools/BasicOperations/README.md
[tooling]: ../tools/README.md
[contracts]: ../tools/contracts/README.md
[tasks]: ../resources/TaskSet.json
[elements]: ../resources/GlobalElementList.json
[result]: ../resources/data-analysis-result.schema.json
[weights]: ../RS-Weights/README.md
