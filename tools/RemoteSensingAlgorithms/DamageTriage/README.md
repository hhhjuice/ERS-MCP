# Damage-TriageFormer 建筑损伤类型分类工具

上游方法：Damage-TriageFormer crop mode。输入一张灾后 8-bit RGB PNG/JPEG/GeoTIFF 和建筑 footprint 图层，对每个建筑输出固定的五类损伤类型概率。**不使用灾前影像或时间序列。**

| 项 | 值 |
| --- | --- |
| 工具 | `damagetriage_classify_buildings` |
| 工具版本 | `1.1.0`（模型版本仍为 `1.0.0`） |
| 模型 | DINOv3 ViT-L/16 + gated damage head，`damagetriage-crop-dinov3-vitl16-v1` |
| 状态 | 地理输入已有历史真实权重验收；1.1.0 像素输入的真实 MCP 验收单独记录 |

## 安装

```bash
uv sync --project tools/RemoteSensingAlgorithms/DamageTriage --frozen --python 3.11
```

权重按 [`RS-Weights/DamageTriage/manifest.json`](../../../RS-Weights/DamageTriage/manifest.json) 部署。仓库内的 DINOv3 架构配置只用于构建模型结构；发布 checkpoint 已包含完整微调骨干，推理不需要下载门控基础权重。

## 输入输出

- 输入影像与 footprint 路径均支持本地 POSIX 绝对路径及可选 `data_root` 相对路径（包括 `data/...`、`outputs/...` 或无前缀相对路径，拒绝 `repo/...`）。
- 输入影像必须是三通道 uint8 RGB，完整有效且无需未应用的 scale/offset。PNG/JPEG/GeoTIFF 由原生读图器读取，不伪造地理参考。
- 地理 footprint 支持带 CRS 的 GeoPackage、GeoJSON 和 Shapefile；影像须有可靠仿射 CRS，轮廓在裁片规划时重投影至影像 CRS。输出轮廓保留原图层 CRS。
- 无地理参考时，仅接受显式 `GeometryLayer/1.0` JSON：`schema_version="1.0"`，frame 必须包含 `space="pixel"`、`crs=null`、`reference_path`（解析后与 `inputs[0].path` 指向同一影像资产）及 `convention="continuous_pixel_xy_top_left_corner"`。普通无 CRS 矢量不会推断为像素坐标。
- 图层 features 包含唯一 `feature_id`、合法二维 `geometry` 和可选 `source_ids`；未知字段、非有限坐标、未闭合或无效多边形拒绝。Polygon（包括洞）与 MultiPolygon 可评分；合法非面或空几何、质心在影像外、面积小于 30 像素的项明确 skip，至少须有一项可评分。
- 每个 footprint 以 32 像素上下文扩展、裁剪、JPEG-90 往返、缩放至 224×224。
- 输出五类未校准概率、argmax 类别、受损概率、完整预测、CSV、预览和处理记录（均写入 `output_root` 下的 `outputs/damagetriage/<run_id>/`）；公开响应直接包含 `model` 与 `runtime` 字段。响应 `result.coordinate_space` 与 `result.reference_path` 明确坐标空间和原图引用；缺失的影像 CRS/WKT/affine 为 null。
- 像素模式完整几何成果为 `predictions.layer.json`（artifact role `predictions_layer`），包含 `frame` 和 `predictions`，每条记录包含 geometry、footprint_id 和评分或 skip 原因；不写 GeoPackage。地理模式保留 `predictions.gpkg`。两模式 CSV 仅含 footprint ID 和预测字段，不复制输入任意属性或 source_ids。
- `predictions.json`、像素图层/GeoPackage 和 CSV 保留全部记录；响应与 summary 中的 buildings 列表按部署预览上限截断，计数仍为全量。
- 5 类：Undamaged、Partial Roof Damage、Total Roof Damage、Partial Structural Damage、Total Structural Collapse。
- 需要外部 footprint，不负责建筑检测；损伤类型学不是连续严重度；概率未校准。

## 调用

```bash
export ERS_DATA_ROOT="$PWD/RS-Data/data"
export ERS_OUTPUT_ROOT="$PWD/RS-Data/outputs"
tools/RemoteSensingAlgorithms/DamageTriage/.venv/bin/python -m damagetriage_tool classify \
  --asset data/damage_triage/test/image.tif \
  --footprints data/damage_triage/test/footprints.geojson
```

设备由 `RS_TOOL_DEVICE=auto|cpu|cuda:N` 控制。

像素图层示例（独立于数据来源）：

```json
{
  "schema_version": "1.0",
  "frame": {
    "reference_path": "data/post.png",
    "space": "pixel",
    "crs": null,
    "convention": "continuous_pixel_xy_top_left_corner"
  },
  "features": [{
    "feature_id": "footprint-0",
    "geometry": {"type": "Polygon", "coordinates": [[[10,10],[20,10],[20,20],[10,20],[10,10]]]},
    "source_ids": []
  }]
}
```

1.1.0 只增加明确的像素坐标输入/输出与验证，模型、权重、32 像素上下文、30 像素面积阈值、预处理与类别语义均保持原定义。单元测试使用轻量测试引擎验证实际 IO、规划与产物，不代表模型精度或新版本真实推理验收。
