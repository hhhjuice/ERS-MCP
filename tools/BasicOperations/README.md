# 基础操作工具

公共契约为 `4.0`。窗口读取与网格重采样工具版本为 `4.0.1`，其余工具为 `4.0.0`。请求只保留分析操作参数，未知字段被拒绝，响应固定 JSON。设备、批量、预览数量和内存由部署环境配置，见 [共享契约](../contracts/README.md)。模型、权重和运行设备证据只写维护侧 `RS_TOOL_AUDIT_ROOT`，不进入公开响应或完整成果。


`rs_benchmark_mcp` 统一服务发布 12 项确定性操作，共用一个 Python 3.11 uv 环境和受统一网关管理的后端。包版本 `3.1.1`，公共响应契约 `4.0`。基础工具固定使用 CPU，设备参数不对外暴露。正式运行离线执行，不下载权重或数据。

## 安装与接口

在仓库根执行，资产根按[统一服务配置](../../mcp_server/README.md)注入：

```bash
uv sync --project tools/BasicOperations --frozen
bash mcp_server/run.sh
```

客户端自动启动服务时无需先运行上述调试命令。完整部署应发现 1 个服务（`rs_benchmark_mcp`）、18 个工具。公开请求使用 `data/...`、`outputs/...`，拒绝绝对资产路径、路径跳转、越界符号链接和未知参数。

```bash
tools/BasicOperations/.venv/bin/python -m rs_basic_operations \
  rasterio_read_raster_window --input-json request.json
```

`request.json` 示例：

```json
{
  "inputs": [
    {
      "path": "data/incoming/scene.tif",
      "object_id": "scene-1"
    }
  ],
  "bands": [
    1,
    2,
    3
  ],
  "window": {
    "x": 0,
    "y": 0,
    "width": 256,
    "height": 256
  },
  "output_size": {
    "width": 128,
    "height": 128
  },
  "preview_max_edge": 1024
}
```

Python 使用同名函数及相同请求字典：

```python
from rs_basic_operations import rasterio_read_raster_window
response = rasterio_read_raster_window({
    "inputs": [{"path": "data/incoming/scene.tif"}], "bands": [1, 2, 3],
})
assert response.status == "success"
```

另可用 `execute(tool_id, arguments)` 在固定操作集合内分派。CLI 的复杂参数通过 `--input-json` 提供。正式接口不提供训练、跑分或任意命令执行。

## 已发布能力

| 编号 | 工具 | 输入与输出 |
| --- | --- | --- |
| B01 | `rasterio_inspect_raster_metadata` | 单个逻辑资产；只读文件头，返回尺寸、存储波段、dtype、颜色解释、系数、nodata、掩膜声明、地理参考状态及可解析的 ENVI 波长。 |
| B03 | `rasterio_read_raster_window` | 波段、窗口、目标尺寸；窗口栅格、浏览图、有效域及双向原图映射。 |
| B04 | `pillow_render_raster_view` | 1/3 个显示波段、固定/分位数拉伸、几何/热图；PNG、配方及预览映射。 |
| B05 | `rasterio_clip_raster_aoi` | 窗口或 AOI，矩形/方形/多边形模式；裁片、独立 AOI/观测掩膜、ID 及变换。 |
| B08 | `affine_transform_coordinates` | 显式图层、目标参考、六参数矩阵；点线面图层、组合矩阵及逆矩阵。 |
| B10 | `rasterio_resample_raster_grid` | 目标尺寸或同 CRS 参考图；适配栅格、有效域及坐标映射。 |
| B13 | `shapely_measure_geometries` | 有效几何及可选另一图层；面积、周长、线长和对象对最短距离。 |
| B14 | `shapely_analyze_spatial_relations` | 同参考图层；buffer/intersection/intersects/contains/covers 结果及来源。 |
| B16 | `rasterio_convert_raster_vector` | 离散栅格或图层与参考栅格；标签/实例栅格、几何及 ID 映射。 |
| B18 | `shapely_validate_repair_geometries` | 默认检查，显式修复；保留原几何、拆分、降维和面积变化报告。 |
| B22 | `numpy_summarize_valid_pixels` | 原生数值与有效域；数量、覆盖率、最值、均值、总体标准差、全量分位数及直方图。 |
| B24 | `scipy_process_threshold_mask` | 显式阈值和像素尺度形态学；处理前后掩膜与连通区域摘要。 |

输入/输出 Schema 自动导出到 [公共契约快照](../contracts/schemas/)。B16 的 `mode` 仅允许转换方向，B05 仅允许三种裁剪形状，不是通用执行入口。

## 科学语义和限制

- 支持本地 GTiff、PNG、JPEG、ENVI 数值栅格及可靠仿射参考；不支持 VRT、跨 CRS 转换、旋转裁片、三维量测或跨窗实例去重。B01 能报告 RPC/GCP 声明，处理工具仍拒绝这类非仿射参考。无 CRS 不补造地图坐标。像素/投影图层采用版本化 JSON，不称为经纬度 GeoJSON。
- B01 请求仅为 `{"inputs":[{"path":"data/scene.tif"}]}`。元数据按 `reported`、`missing`、`invalid`、`unsupported` 表达；scale/offset 是驱动报告值或默认 1/0，不能证明真实标定。nodata 的 NaN/无穷用显式字符串哨兵表达，所有数值 JSON 均有限。掩膜 flags 仅为声明，不代表已检查像素有效率；复杂 dtype 可探查，不表示现有像素处理支持复数。
- B01 只导出标准化单位和可识别的 EPSG 编号；自定义 CRS 标为不支持导出，仍保留仿射/GCP/RPC 存在状态。波长仅解析 ENVI 的逐波段数值及单位，数量必须匹配；其他格式标为不支持解析。任意 tags、波段名称、来源文字和绝对路径不公开，不推断传感器、采集时间、物理模态或校准真实性。不生成预览、统计或有效域；需要时调用现有读窗及统计工具。
- 像素采用连续 `(x,y)` 左上角边界原点；B08 可显式接收索引中心，输出恒为边界坐标。六参数 `[a,b,c,d,e,f]` 表示 `x'=a*x+b*y+c, y'=d*x+e*y+f`，按矩阵列表顺序作用。
- 地图图层须核对参考资产真实 CRS；shape 相同不证明同网格。量测使用实际投影单位或 px/px²，不直接将经纬度用于米制量测。几何关系不证明语义归属。
- 不隐式应用 scale/offset。类别/实例/掩膜只用 nearest，连续值默认 bilinear，独立计算有效权重。`output_dtype=preserve` 默认保留源 dtype，整数插值明确舍入和范围裁剪；定量输出可选择 float32/float64。
- 窗口读取与网格重采样 `4.0.1` 对整数 nearest 直接索引原生数组，修复 `4.0.0` 中 int64/uint64 超过 ±2⁵³ 后标签被浮点中转舍入的问题；保留半整数向较大索引取样、边界和逐波段有效域规则。浮点 nearest 与 bilinear 行为不变。
- 派生主 TIFF 使用保守的共同有效掩膜，同时保存逐波段有效域。基础工具再次读取时校验成功标记、网格及哈希后恢复逐波段掩膜。外置掩膜支持栅格和明确 NPZ key；无地理参考/NPZ 必须以 `reference_path` 声明对应影像。有效域与源掩膜、finite 值相交，NPZ 在分配前检查 header、shape、dtype、payload 长度且禁止 pickle。
- B22 全无效时计数 0、统计值 null，真实零值仍有效。不抽样；默认 256 MiB 显式工作预算，超预算报错。整数统计限制在 ±2⁵³，避免 float64 转换静默失真。结果保留原生系数及单位，不自动转换物理量。
- B16 默认 4 连通、`all_touched=false`、背景 0，背景与无效区分开。不同实例须有唯一标签；重叠默认报错，显式 `overlap=last` 才覆盖并报告冲突。8 连通可能产生需拓扑检查的点接触面；不可栅格化结构明确失败。
- 阈值和连通区域仅为候选，不自动赋予异常语义或实体身份。无效区不被填为前景；阈值不从测试真值自动拟合。

## 成果与衔接

每次调用新建 `outputs/<tool_id>/<run_id>/`，保存完整 `predictions.json`、`summary.json`、`processing.json`、工件哈希和最后写入的成功 `status.json`。预览不截断完整成果。中断目录不能消费或自动重放；强杀可能留下 `running` 状态。

B01 的处理记录明确 `read_scope=header_only`，未读取像素数组或像素掩膜。它为 Agent 自主探查提供能力，不要求固定调用顺序。[五维能力评估方案](../../docs/benchmark构建方法/rs-benchmark-five-dimension-evaluation-plan-2026-10-26.md)中的 D0 单独评价覆盖算法输入兼容性所需的核心基础属性判断准确率，D1 继续评价要素提取；当前 D0 已按 22 项结构化属性与冻结标注直接比较。D0 不以工具种类、调用次数、成功状态或是否有探查记录作为得分门槛，工具原始响应也不自动视为 Agent 的判断。文件头声明与像素统计须区分，最终判断仍须与独立审核参考比较。

B03/B04 返回 PNG 资产引用，最长边默认 1024；不重复内嵌图片。智能体使用 read_image 查看预览。CLI/Python/MCP 的结构化结果一致。

几何源可为 `kind=inline` 图层、`kind=layer` 资产或 `kind=result` 的完整成功 `predictions.json`。适配器读取检测框、建筑候选和屋顶线，由调用方以 `ids/image_path` 选择，不依赖预览或维护映射。

维护侧五方法衔接须从真实颜色解释显式选择 RGB，不能把 RGBA 四波段或任意伪彩当原生 RGB。P²Net 内置 224 适配；RoofMapNet 使用全有效方形上下文裁片再适配 512；ASD 使用原始距离 TIFF 与 `scores_asset` 的 `valid_native`。不修改模型推理行为或合并不同词表。

## 验收

```bash
tools/BasicOperations/.venv/bin/python -m pytest tools/BasicOperations/tests -q
mcp_server/.venv/bin/python mcp_server/scripts/export_schemas.py
mcp_server/.venv/bin/python -m pytest tools/contracts/tests mcp_server/tests -q
uv run scripts/validate_benchmark_catalogs.py
uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -v
```

`tests/acceptance/validate_pipelines.py` 使用真实分类 stdio 服务验证同场景三分支。`validate_relocation.py` 在中文/空格目录离线重建共享环境，验证无关 cwd 启动、代表性操作及十条只读问答。样本、设备、缓存和工作目录通过维护参数提供，两脚本的 `--help` 列出具体参数，不随公开包安装。

本版证据见 [基础工具验收](../../docs/候选方法复现结果记录/basic-operations-2026-10-19/README.md)。工具可用性及流程联调通过不表示模型精度、阈值泛化、联合真值或完整 benchmark 已验收。

当前4.0验证入口是本方法 `test_*.py` 的契约回归和本轮 Harness 前向运行。历史 `tests/acceptance`、独立部署/迁移验收脚本及其报告保留原契约和原设备条件，尚未全部迁移至4.0，不作为本轮已复跑通过的证明；本轮不进行标注对比或精度评分。
