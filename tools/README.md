# Everything Remote Sensing 工具功能总览

`tools/` 按基础操作和遥感算法工具管理后端。统一 MCP 服务 `everything-remote-sensing` 登记 **37 个接口**，其中 12 项为基础操作，18 项为算法执行，7 项为模型查询。本文逐项介绍这些接口的功能、输入、输出和适用边界。

清单对应[工具注册表](registry.json)、各方法公开接口及[输入输出 Schema](contracts/schemas/)。这里说明接口能力；模型精度、跨域适用性和实际部署可用性须结合相应验收证据判断。任务与要素的支持映射由维护侧注册表管理。

## 目录与接口数量

| 目录 | 用途 | 执行接口 | 模型查询接口 | 合计 |
| --- | --- | ---: | ---: | ---: |
| [BasicOperations](BasicOperations/README.md) | 栅格、几何、统计与掩膜等确定性处理 | 12 | 0 | 12 |
| [RemoteSensingAlgorithms](RemoteSensingAlgorithms/) | 遥感算法工具，涵盖分类、检测、分割、几何提取及场景图分析 | 18 | 7 | 25 |
| **合计** | | **30** | **7** | **37** |

[contracts/](contracts/README.md) 提供共享类型、逻辑资产解析、成果发布与协议适配，不是额外的分析工具。各方法的内部网络模块、部署脚本和维护侧评测脚本也不计入上述接口。

导航：[共用约定](#共用调用与结果约定) · [基础操作](#基础操作) · [遥感算法工具](#遥感算法工具) · [模型查询](#模型查询接口) · [部署与详细契约](#部署与详细契约)

## 共用调用与结果约定

### 输入资产与参数

影像执行接口通常通过 `inputs` 接收资产列表，每项包含 `path` 和可选的 `object_id`。几何工具主要使用 `source` 等显式图层参数；模型查询接收空对象 `{}`。是否支持多张输入，以各接口 Schema 为准。

例如，`p2net_classify_ships` 的请求为：

```json
{
  "inputs": [
    {
      "path": "data/incoming/ship.png",
      "object_id": "ship-1"
    }
  ],
  "top_k": 5
}
```

公开资产引用使用 `data/...` 或 `outputs/...`；`repo/...` 用于内部部署资产解析。请求拒绝绝对路径、根外跳转、越界符号链接和未知参数。设备、批量、预览数量、内存预算与实际输出根由部署配置控制，不作为公开请求字段；个别工具具有独立的显示尺寸等操作参数。

调用不要求提供数据集名称。可解码、尺寸相同或物理类型相同，都不能代替波段含义、辐射数值域、尺度、视角和可观测性的核实。

### 结果与坐标

工具使用公共响应契约 `schema_version="4.0"`，工具自身版本按接口分别记录。响应包含 `tool_id`、`tool_version`、`run_id`、`status`、`inputs`、`result`、`artifacts`、`warnings` 和 `error`。`status` 为 `success`、`error` 或 `cancelled`；失败或取消时不返回成功结果。

执行接口将完整成果保存到 `outputs/...`，通过 `artifacts` 给出逻辑路径、文件大小和 SHA-256。响应中的列表可能受预览上限截断；具有 `total_count`、`returned_count`、`preview_truncated` 的结果须结合这些字段判断完整性，并读取完整成果。只读模型查询不执行影像推理。

几何输出通常使用输入影像的连续像素 `(x,y)` 坐标，左上角边界为原点。可靠地理参考存在时，部分工具额外导出地图坐标成果；仅有像素坐标时使用 px、px²。显示图、插值与重采样不增加独立观测细节，模型分数也不能自动视为经过校准的概率。零预测与不可观测、输入无效、执行失败须分别解释。

## 基础操作

以下 12 项工具共用 CPU 环境，完成确定性处理，不进行学习模型推理。详细输入和科学语义见 [基础操作说明](BasicOperations/README.md)。

### 栅格探查与处理

| 接口 | 功能与主要输入 | 输出与边界 |
| --- | --- | --- |
| `rasterio_inspect_raster_metadata` | 只读探查一个 GTiff、PNG、JPEG 或 ENVI 资产的文件头；仅需 `inputs`。 | 尺寸、存储波段、各波段 dtype、颜色解释、scale/offset、NoData、掩膜声明、地理参考状态及可解析的 ENVI 波长。**不读取像素数组或像素掩膜**，不生成统计或预览，不推断传感器、采集时间、物理模态或真实标定。 |
| `rasterio_read_raster_window` | 选择波段与像素窗口，可按 `output_size` 调整输出尺寸，设置越界与插值策略。 | 定量窗口栅格、逐波段有效域、PNG 浏览图及原图与输出间的双向像素映射。`bands` 为 **1 基**索引；非 1/3 波段输出默认以首波段生成灰度预览，可显式指定预览波段。 |
| `pillow_render_raster_view` | 将 1 个灰度波段或显式排列的 3 个 RGB 显示波段进行固定范围或分位数拉伸；可叠加点线面和同网格热图。 | PNG、显示配方和预览映射。原定量资产保持原值；渲染结果仅供观察。 |
| `rasterio_clip_raster_aoi` | 按像素窗口或 AOI 裁剪，支持矩形、方形上下文和多边形掩膜模式，可设置边距、越界策略和全有效要求。 | 裁片、独立的 AOI 掩膜与观测有效掩膜、对象标识和父影像映射。不将 AOI 外部与原始无效观测混为一类。 |
| `rasterio_resample_raster_grid` | 按目标宽高，或可靠的同 CRS 仿射参考栅格，调整像元网格。`data_kind` 区分类别、实例、掩膜与连续量。 | 重采样栅格、有效域与坐标映射。类别、实例和掩膜只能用最近邻；连续量默认使用考虑有效权重的双线性插值。**不执行跨 CRS 重投影或影像配准**。 |

这些基础处理工具支持的像素格式、仿射参考和数据类型有各自限制；元数据工具能报告复数 dtype 或 GCP/RPC 声明，不表示后续像素处理支持复数或非仿射参考。基础处理不会隐式应用 scale/offset。

### 几何变换与空间分析

| 接口 | 功能与主要输入 | 输出与边界 |
| --- | --- | --- |
| `affine_transform_coordinates` | 对声明坐标参考的点线面图层应用六参数仿射矩阵组合，或使用可靠的同 CRS 栅格参考推导映射；可求整体逆变换。 | 变换后的完整图层、组合矩阵及逆矩阵。矩阵 `[a,b,c,d,e,f]` 表示 `x'=a*x+b*y+c`、`y'=d*x+e*y+f`。像素索引中心必须显式声明；不支持跨 CRS、GCP/RPC 变换。 |
| `shapely_measure_geometries` | 对有效几何计算面积、面周长和线长；提供 `other` 同参考图层时计算各对象对最短距离。 | 完整量测表与单位。像素域使用 px/px²，投影域保留真实 CRS 单位；拒绝以经纬度角度直接做米制量测。空几何距离为 null。 |
| `shapely_analyze_spatial_relations` | 在同一坐标参考下执行 `buffer`、`intersection`、`intersects`、`contains` 或 `covers`。 | 缓冲/相交几何或对象对关系，保留来源标识。缓冲距离使用实际像素或投影单位，不据几何关系推断语义归属。 |
| `shapely_validate_repair_geometries` | 默认只检查几何拓扑；设置 `repair=true` 才尝试修复。 | 原始几何、有效性说明、修复后全部组件及拆分、降维、空结果和面积变化报告。修复可能改变结构，须检查报告。 |

几何来源可为内联图层、已保存图层，或已有成功运行的完整 `predictions.json`。必须明确参考影像及坐标空间；同 shape 不代表同网格。

### 栅格矢量转换与数值处理

| 接口 | 功能与主要输入 | 输出与边界 |
| --- | --- | --- |
| `rasterio_convert_raster_vector` | `polygonize` 将离散标签栅格转成多边形；`rasterize` 将显式图层按参考栅格写回标签、实例或掩膜栅格。 | 栅格/几何、孔洞、对象标识及标签映射。默认 4 连通、背景 0、`all_touched=false`；重叠默认报错，须显式设置 `overlap="last"` 才按输入顺序覆盖并报告冲突。 |
| `numpy_summarize_valid_pixels` | 对指定波段的有限有效像素做全量统计，可设置分位数和直方图。 | 有效数量、覆盖率、最值、均值、总体标准差、线性分位数与直方图。全无效时统计量为 null；真实零值仍可有效。整数有效值须位于 ±2⁵³ 内，超内存预算明确失败，不自动抽样。 |
| `scipy_process_threshold_mask` | 对一个波段应用显式固定阈值，支持大于/小于及含等号比较、像素半径开闭运算、填洞与小连通域移除。 | 处理前后掩膜和连通区域摘要，不扩展有效观测范围。阈值区域只是候选，不自动赋予异常类型或实体身份。 |

## 遥感算法工具

以下 18 个方法各有独立运行时，其执行接口和模型查询接口在注册表中均归为 `algorithm`。

### PolyWorld 建筑候选轮廓

执行接口：`polyworld_extract_building_polygons`。详细说明见 [PolyWorld](RemoteSensingAlgorithms/PolyWorld/README.md)。

- **输入**：一张或多张三通道 uint8 RGB 影像；内部逐张缩放至 320×320，再回映到输入网格。全 NoData 跳过推理，部分无效影像须先提供有效 ROI。
- **输出**：二维闭合建筑候选多边形、原图像素坐标、自交/退化/触边等质量标记，以及逐图观测记录和完整成果。
- **边界**：没有原生实例置信度，不保证完整实例分离或可靠孔洞恢复；不输出高度，不自动对大场景切片或跨片去重。

### Pix2Poly 建筑候选轮廓

执行接口：`pix2poly_extract_building_polygons`。详细说明见 [Pix2Poly](RemoteSensingAlgorithms/Pix2Poly/README.md)。

- **输入**：一张或多张可经 PIL 解码的 RGB 影像；非 RGB 存储按原生流程转换。可用 `model_id` 选择三个冻结配置，内部缩放至 224×224；大场景须由调用方合理切片。
- **输出**：回映到原图的闭合建筑候选多边形、几何质量标记、逐图记录及原生格式 COCO 工件。
- **边界**：顶点预算为 192 或 144；原生面积过滤发生在 224×224 域。COCO 中固定 `score=1` 不是置信度；不提供可靠孔洞、结构线或完整实例分割保证。

### FLAIR 航拍地表覆盖

执行接口：`flair_predict_land_cover`。详细说明见 [FLAIR](RemoteSensingAlgorithms/FLAIR/README.md)。

- **输入**：一张或多张 **512×512、至少四波段**的航拍栅格。原生流程读取 **1 基 `[4,1,2]`，即 NIR、R、G**；更大场景须先切片，不能把任意四通道当成满足条件。
- **输出**：原输入网格的 19 类索引栅格（0–18）、显示预览、逐类像素数量与比例，以及处理记录；存在地理参考时透传 CRS 与仿射信息。
- **边界**：当前只封装航拍单时相配置，未封装多模态融合。输出为 argmax，无逐像素置信度；公开接口保留位置编号。对照页按相同 LC-A 权重的官方配置标注 19 个中文类名，0–14 有公开逐类指标。[类别与官方配色](RemoteSensingAlgorithms/FLAIR/lc_aerial_classes.json)

### SatMAE 场景功能分类

执行接口：`satmae_classify_scene`。详细说明见 [SatMAE](RemoteSensingAlgorithms/SatMAE/README.md)。

- **输入**：RGB 场景影像，可通过 `model_id` 选择单图或时序配置。默认时序配置以相同 `object_id` 的 1–3 张同 AOI 影像组成一组，保留提交顺序；每张须有真实 `timestamp`，格式为 `YYYY-MM-DDTHH`。未给对象 ID 时每张独立成组。单图配置逐张分类。
- **输出**：每个样本在固定 62 类中的 top-k 类别与未校准 softmax 分数；`top_k` 为 1–62，默认 5。
- **边界**：时序预处理将单张复制为三帧，两张以第二张补足第三帧。缩放后，只有整组宽度均大于 224 或高度均大于 224 时才保留各时相；否则（例如正方形或横竖混合组）仅取首张影像及首个时间复制三次，后续时相不参与推理。复制不构成新的时间观测；结果不输出变化位置或变化检测结论。RGB 配置的编号可按实际训练清单解释为 62 种区域功能。[RGB 中英类别表](RemoteSensingAlgorithms/SatMAE/fmow_rgb_classes.json)

### P²Net 船舶细粒度分类

执行接口：`p2net_classify_ships`。详细说明见 [P²Net](RemoteSensingAlgorithms/P2Net/README.md)。

- **输入**：一张或多张已定位的单船、三通道 uint8 RGB 裁片；内部按比例缩放、补黑至 224×224。
- **输出**：固定 42 类具名船型的预测类别与 top-k 分数，保留对象 ID；`top_k` 为 1–42，默认 5。
- **边界**：不负责从场景中发现或定位船舶，不提供开放集拒识或真实身份验证。分类模型固定，分数为未校准 softmax。

### DRNet 细粒度旋转目标检测

执行接口：`drnet_detect_oriented_objects`。详细说明见 [DRNet](RemoteSensingAlgorithms/DRNet/README.md)。

- **输入**：每次一张光学场景影像，使用原生 MMCV 彩色解码；内部采用 1024×1024 窗口和旋转 NMS 合并。`score_threshold` 默认 0.05，可用 `visualize` 控制可视化。
- **输出**：飞机、船舶、车辆、场地设施等 37 个细类的检测分数、旋转框、闭合多边形与固定父类展示映射。旋转框使用输入像素，角度为 LE90 约定的顺时针弧度；可靠仿射 CRS 下附地理几何成果。
- **边界**：彩色解码可能转换灰度、透明度或高位深数值，不能视为定量观测无损保留。源掩膜只作质量记录，不过滤预测；父类映射不是独立层级推理，也没有开放集拒识。

### RoofMapNet 屋顶结构线

执行接口：`roofmapnet_extract_roof_structure`。详细说明见 [RoofMapNet](RemoteSensingAlgorithms/RoofMapNet/README.md)。

- **输入**：一张或多张已定位的 **512×512、三通道 uint8 RGB** 屋顶对象切片；其他尺寸须先显式适配，部分无效切片须换成有效 ROI。
- **输出**：二维结构线的两个原图像素端点、未校准 sigmoid 分数、对象标识和逐图观测记录。
- **边界**：不负责建筑定位、线类型或屋脊语义判定，不输出三维结构或地理线几何。地理参考仅保留为元数据。

### ASD 光谱异常分数

执行接口：`asd_detect_anomalies`。详细说明见 [ASD](RemoteSensingAlgorithms/ASD/README.md)。

- **输入**：一张或多张至少 111 波段的多波段栅格；按 **0 基 `[110,70,33]`** 选取波段，转 float32 并双线性缩放至 256×256。ENVI 资产指向二进制影像并保留配套头文件。
- **输出**：相对固定正常背景的连续异常距离、当前请求归一化分数图、原图网格回映、有效观测记录及显示预览；完整数值数组保存在工件中。
- **边界**：固定背景的已验证条件包括约 641.409、552.947、471.120 nm 的选定波长及相容辐射、尺度和背景。读取器不应用 scale/offset 或按掩膜过滤预测；不可观测输入产生的数值不能作为观测证据。分数不是概率，不提供二值异常区域或具体异常类型。

### DPA 城市地表覆盖

执行接口：`dpa_predict_land_cover`。详细说明见 [DPA](RemoteSensingAlgorithms/DPA/README.md)。

- **输入**：一张或多张原生 PIL 读取器可解码的影像，通过 `model_id` 选择五个冻结配置；内部转为 CMYK 四通道，采用原生滑窗流程。部分配置先缩小至 3/4，再将类别映射回输入网格。
- **输出**：24 类索引栅格（0–23）、显示预览、逐类像素统计与处理记录；有地理参考时透传。
- **边界**：CMYK 转换不构成新增的近红外观测；原生读取流程没有 NoData 排除策略。模型背景类在原生流程中被排除，输出无逐像素置信度；武汉配置输出值 0–23 对应网络通道 1–24。解释跨区域结果时须结合城市配置。[中英类别与色表](RemoteSensingAlgorithms/DPA/gid24_classes.json)

### FMoW 场景功能分类

执行接口：`fmow_classify_land_use`。详细说明见 [FMoW](RemoteSensingAlgorithms/FMoW/README.md)。

- **输入**：一张或多张 RGB AOI 裁片，内部缩放至 224×224；当前只封装单一无元数据 DenseNet-161 配置。
- **输出**：固定 63 类语义词表中的 top-k 类别和未校准 softmax 分数，包含 62 个功能类别与 `false_detection`；`top_k` 为 1–63，默认 5。
- **边界**：逐图使用单时相证据，不做时序分组、元数据融合、目标定位或开放集拒识。整幅裁片的功能标签不等于其中每个对象的身份。

### SAM-Road 道路网络

执行接口：`samroad_extract_road_network`。详细说明见 [SAM-Road](RemoteSensingAlgorithms/SAMRoad/README.md)。

- **输入**：一张或多张三通道 uint8 RGB 场景，支持 PNG、JPEG、GeoTIFF，可通过 `model_id` 选择两个冻结配置。部分无效、非 uint8 或仅 GCP/RPC 参考的影像须先显式处理。
- **输出**：输入像素坐标中的道路中心线图，包括节点、无向边及连通拓扑，另有完整图和预览；可靠仿射 CRS 下附源 CRS 几何。
- **边界**：道路必须具有可辨识的尺度和可见性。结果不提供道路宽度、铺装材料、通行权、车道方向或经过校准的置信度，缺边不证明道路中断或不存在。

### Prithvi-EO 洪水与火烧迹地

执行接口：`prithvi_segment_anomalies`。详细说明见 [Prithvi-EO](RemoteSensingAlgorithms/PrithviEO/README.md)。

- **输入**：一张或多张 GeoTIFF/COG，选用六个具有明确物理含义的波段，顺序为蓝、绿、红、窄近红外、SWIR1、SWIR2。支持六波段 HLS 顺序；洪水配置还支持按既定顺序选择 Sentinel-2 L1C 波段。其他排列须通过 `input_band_indices_zero_based` 显式指定并核实含义；火烧迹地配置对非六波段输入要求显式选择。
- **输出**：`model_id="prithvi-flood-v2"` 或 `"prithvi-burn-scar-v2"` 对应的原图网格二值类别栅格、正类未校准概率、像素统计与预览。类别 0 为负类、1 为正类、255 为无效。洪水配置将当期水体标为正类，火烧配置将火烧迹地标为正类。
- **边界**：每次调用只判断选定类别；不输出其他异常类型、异常程度或矢量边界。原生流程在有效存储值均值大于 1 时除以 10000，无效像素单独保留；必须核实这种数值处理是否符合输入物理量。

### RoofMaterial 屋顶材料分类

执行接口：`roofmaterial_classify_materials`。详细说明见 [RoofMaterial](RemoteSensingAlgorithms/RoofMaterial/README.md)。

- **输入**：一张或多张 **64×64、三通道 uint8 RGB** 屋顶表面切片；内部保留原生 CLAHE、方向旋转及 BGR 通道处理，使用十二模型集成。
- **输出**：固定 12 类可见材料的全部未校准概率、预测类别及处理记录，涵盖瓦、膜、板、金属、砾石、植被屋顶和太阳能板等外观类别。
- **边界**：不负责屋顶定位，不证明化学成分或损伤状态。类别中涉及石棉的名称只是模型外观标签；亮度超出训练范围时提供弱证据提示。

### Damage-TriageFormer 建筑损伤类型

执行接口：`damagetriage_classify_buildings`。详细说明见 [DamageTriage](RemoteSensingAlgorithms/DamageTriage/README.md)。

- **输入**：每次一张完整有效的灾后三通道 uint8 RGB 影像，另以 `footprints` 提供建筑轮廓资产。有可靠地理参考时支持带 CRS 的矢量图层；像素模式必须提供与该影像引用精确绑定的 `GeometryLayer/1.0` JSON。
- **输出**：每个可处理建筑的五类未校准概率、预测类型和受损概率。类型为未损伤、局部屋顶损伤、屋顶完全损伤、局部结构损伤、整体结构坍塌；同时输出全量记录、CSV 和像素图层或 GeoPackage，跳过项附原因。
- **边界**：至少一个轮廓须可评分；不负责建筑检测，不使用灾前影像。损伤类型不是连续严重度，不能作为建筑安全或宜居性鉴定。

### MSTAR SCA-CoNet SAR 目标切片分类

执行接口：`mstar_sca_conet_classify_targets`。详细说明见 [MSTAR-SCA-CoNet](RemoteSensingAlgorithms/MSTAR-SCA-CoNet/README.md)。

- **输入**：一张或多张已定位的 SAR 目标切片，内部转灰度并缩放至 128×128。
- **输出**：固定十类目标词表的全部未校准 softmax 概率、预测类别和处理记录。
- **边界**：适用于相容条件下的检测后 SAR 目标切片分类；不承担整景检测、目标定位、真实部署身份确认或复数 SAR 相位分析。普通图像可解码不代表具有适用的 SAR 观测语义。

### HiFRD-SegFormer 屋顶外观材料分割

执行接口：`hifrd_segformer_segment_roof_materials`。详细说明见 [HiFRD-SegFormer](RemoteSensingAlgorithms/HiFRD-SegFormer/README.md)。

- **输入**：每次一张 RGB 航拍影像，支持 GeoTIFF、PNG、JPEG，以及有/无地理参考场景。
- **输出**：五折集成的四类概率栅格、类别栅格、逐类像素统计和主导屋顶类别。四类为背景、安装光伏的屋顶、金属坡屋顶、非金属平屋顶。
- **边界**：输出是像素语义类别，不标识独立屋顶实例或建筑轮廓，也不验证实际建材成分。上游代码、数据及权重的许可尚待确认，分发条件见方法说明。

### TornadoNet 街景建筑损伤检测

执行接口：`tornadonet_detect_building_damage`。详细说明见 [TornadoNet](RemoteSensingAlgorithms/TornadoNet/README.md)。

- **输入**：一张或多张单时相 RGB **街景**影像，`score_threshold` 默认 0.25。
- **输出**：二维建筑检测框、DS0–DS4 可见损伤类别、`damage_level`、未校准检测分数，以及 CSV、预览和处理记录。
- **边界**：街景视角适用性不能直接推广到俯视遥感影像。不使用灾前影像，不恢复建筑 footprint；检测得分不是完整类别概率向量，不能代替结构鉴定。

### SGG-ToolKit 场景图

执行接口：`sgg_predict_scene_graph`。详细说明见 [SGG-ToolKit](RemoteSensingAlgorithms/SGGToolkit/README.md)。

- **输入**：一张或多张大幅 RGB 场景，使用固定 RPCM HBB SGDet 配置；`score_threshold` 默认 0.05。引擎**仅支持 CUDA**，CPU 请求返回设备不可用错误。
- **输出**：主体—谓词—客体三元组、主体与客体的输入像素矩形框、类别标识及未校准联合分数，附完整成果。
- **边界**：对照页按 STAR 官方 HBB 字典解释 48 个前景对象类和 58 个前景关系类，保留主客体方向。关系先验需结合影像核查。水平框描述对象的定位范围，当前接口使用 SGDet 模式。[对象与关系表](RemoteSensingAlgorithms/SGGToolkit/star_hbb_classes.json)

## 模型查询接口

以下 7 个接口均接收 `{}`，用于只读查询冻结配置；不运行影像算法，不提供训练或在线下载。

| 接口 | 查询内容 | 使用时的解释 |
| --- | --- | --- |
| `p2net_list_models` | 唯一部署船舶模型、完整有序的 42 类具名船型词表、闭集与分数语义。 | 响应为 `result.model`，不是可任意切换模型的列表；分类接口仍使用固定模型。 |
| `pix2poly_list_models` | 三个建筑多边形模型配置、默认配置、类别体系与文件存在状态。 | 查询结果用于了解可选 `model_id`；不同配置的顶点预算和适用条件仍须核实。 |
| `flair_list_models` | 单一航拍地表覆盖配置、19 类体系及文件存在状态。 | 查询限航拍配置，类别编号可查 [LC-A 类别表](RemoteSensingAlgorithms/FLAIR/lc_aerial_classes.json)。 |
| `satmae_list_models` | 单图 RGB 与时序两个场景分类配置、62 类体系及文件存在状态。 | 选择时序配置后仍须提供采集时间及相容的同 AOI 观测。 |
| `dpa_list_models` | 五个冻结地表覆盖配置、默认配置、24 类体系及文件存在状态。 | 武汉配置的 24 类名称见 [GID-24 类别表](RemoteSensingAlgorithms/DPA/gid24_classes.json)。城市配置标识用于选择模型。 |
| `fmow_list_models` | 单一无元数据功能分类配置、含 `false_detection` 的 63 类体系及文件存在状态。 | 不提供元数据融合或时序模型。 |
| `sgg_list_models` | 单一 RPCM HBB SGDet 配置、48 对象类/58 关系类体系及文件存在状态。 | CUDA 引擎输出的位置编号可查 [STAR HBB 字典](RemoteSensingAlgorithms/SGGToolkit/star_hbb_classes.json)。 |

后六项查询返回 `result.models` 及默认模型标识等摘要；其中 `available` 仅表示部署文件存在，不证明哈希校验、模型加载、设备推理或科学适用性已经通过。

## 部署与详细契约

统一网关位于 [mcp_server/](../mcp_server/README.md)。基础工具共用一个环境，18 个算法方法各有独立环境，共计 19 个后端运行时。网关启动时连接登记后端，须按服务说明准备运行环境、原生组件和集中模型资产；大型权重不随 Git 分发，推理不自动下载。

公共接口以 [Schema 快照](contracts/schemas/) 和各方法请求类型为准：`<tool_id>.input.schema.json` 定义参数，`<tool_id>.output.schema.json` 定义响应。部署变量、资产根及私有审计说明见 [共享契约](contracts/README.md) 和 [统一服务说明](../mcp_server/README.md)；各方法的来源、许可证、设备条件与验收记录见上文对应 README。

工具发现和公开能力说明用于表达真实输入、输出与限制；维护侧注册映射、评分参考和路由资料不应加入被评智能体的自主规划提示。工具成功调用、模型预测正确与完整评测链路正确分别核验。
