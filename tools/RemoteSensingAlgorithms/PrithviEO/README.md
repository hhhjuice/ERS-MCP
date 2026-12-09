# Prithvi-EO-2.0 洪水/火烧迹地分割工具

上游框架：TerraTorch；冻结权重：IBM-NASA Prithvi-EO-2.0 洪水与火烧迹地微调模型。本包只暴露闭集二类像素分割，不提供训练、拟合、真值对比或开放词汇异常识别。

| 项 | 值 |
| --- | --- |
| 工具 | `prithvi_segment_anomalies` |
| 模型 | `prithvi-flood-v2`、`prithvi-burn-scar-v2` |
| 状态 | 契约、真实权重 CPU/GPU 推理和设备切换验收记录见本目录及维护侧复现记录 |

## 安装

```bash
uv sync --project tools/RemoteSensingAlgorithms/PrithviEO --frozen --python 3.11
```

权重按 [`RS-Weights/Prithvi-EO/manifest.json`](../../../RS-Weights/Prithvi-EO/manifest.json) 部署。模型配置固定 `backbone_pretrained=false`，推理设置 HF/Transformers 离线并只加载本地校验权重。

## 调用

```bash
export ERS_DATA_ROOT="$PWD/RS-Data/data"
export ERS_OUTPUT_ROOT="$PWD/RS-Data/outputs"
tools/RemoteSensingAlgorithms/PrithviEO/.venv/bin/python -m prithvi_tool predict \
  --asset data/incoming/hls_scene.tif --model-id prithvi-flood-v2
```

洪水模型可直接识别六波段 HLS 或 Sentinel-2 L1C 13 波段；火烧迹地模型要求六波段 HLS，其他顺序需通过 `input_band_indices_zero_based` 显式给出。CLI 可用 `--band-indices` 或 `--input-json` 设置显式波段顺序，Python 接口示例：

```python
from prithvi_tool import segment_anomalies
response = segment_anomalies(
    inputs=[{"path": "data/incoming/hls_scene.tif"}],
    model_id="prithvi-burn-scar-v2",
)
```

设备由部署变量 `RS_TOOL_DEVICE=auto|cpu|cuda:N` 控制。

## 输入与输出

- 输入路径支持本地 POSIX 绝对路径及可选 `data_root` 相对路径（包括 `data/...`、`outputs/...` 或无前缀相对路径，拒绝 `repo/...`）。
- 六波段顺序为 `BLUE/GREEN/RED/NIR_NARROW/SWIR_1/SWIR_2`；Sentinel-2 L1C 默认使用零基 `[1,2,3,8,11,12]`。
- 存储值均值大于 1 时按上游规则除以 10000；NoData 置零并作为无效像素单独记录。
- 输出原始网格二值类别栅格（0=负类，1=正类，255=无效）、正类未校准概率栅格、预览和处理记录（均写入 `output_root` 下的 `outputs/prithvi/<run_id>/`）；公开响应直接包含 `model` 与 `runtime` 字段。
- 零正类不证明异常不存在；概率未经校准，不能直接解释为置信度；不输出异常程度、其他异常类别或矢量边界。
