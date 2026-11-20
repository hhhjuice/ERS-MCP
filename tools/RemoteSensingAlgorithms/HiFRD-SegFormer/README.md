# HiFRD-SegFormer 屋顶材料分割工具

上游方法：HiFRD-SegFormer 五折集成，对单张 RGB 航拍影像做屋顶材料语义分割。

| 项 | 值 |
| --- | --- |
| 工具 | `hifrd_segformer_segment_roof_materials` |
| 任务 | T05 可见外观/材料属性识别（partial） |
| 要素 | `roof` |
| 模型 | `hifrd-segformer-roof-material-4-v1` |
| 状态 | 真实权重 CPU/GPU 推理与 CLI/MCP 契约验收；许可待确认 |

## 安装

```bash
uv sync --project tools/RemoteSensingAlgorithms/HiFRD-SegFormer --frozen --python 3.11
```

权重按 [`RS-Weights/HiFRD-SegFormer/manifest.json`](../../../RS-Weights/HiFRD-SegFormer/manifest.json) 部署，推理前校验五个 fold 的 SHA-256，不自动下载。

## 输入输出

- 输入：单张 RGB GeoTIFF/PNG/JPEG；支持有地理参考和无地理参考影像。
- 输出：四类概率栅格、类别栅格、各类像素统计、dominant roofing class 和处理记录。
- 类别：Background、PV-installed roof、Metal pitched roof、Non-metal flat roof。
- 不输出屋顶实例或建筑轮廓；可见类别不等同于经验证的建筑材料。
- 上游未声明代码/数据/权重许可证，正式分发前必须完成许可确认。

## 调用

```bash
export RS_BENCHMARK_DATA_ROOT="$PWD/RS-Dataset/data"
export RS_BENCHMARK_OUTPUT_ROOT="$PWD/RS-Dataset/outputs"
tools/RemoteSensingAlgorithms/HiFRD-SegFormer/.venv/bin/python -m hifrd_tool segment \
  --asset data/hifrd_segformer/Samples/Samples/<image>.tif
```

设备由 `RS_TOOL_DEVICE=auto|cpu|cuda:N` 控制。
