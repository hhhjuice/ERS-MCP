# TornadoNet 建筑损伤检测工具

上游方法：TornadoNet ordinal RT-DETR-L，对单张街景影像检测建筑并分为五级可见损伤状态。

| 项 | 值 |
| --- | --- |
| 工具 | `tornadonet_detect_building_damage` |
| 任务 | T06 单时相对象损伤/状态分级（partial） |
| 要素 | `building` |
| 模型 | `tornadonet-rtdetr-l-ordinal-ds0-ds4-v1` |
| 状态 | 真实权重 CPU/GPU 推理与 CLI/MCP 契约验收 |

## 安装

```bash
uv sync --project tools/RemoteSensingAlgorithms/TornadoNet --frozen --python 3.11
```

权重按 [`RS-Weights/TornadoNet/manifest.json`](../../../RS-Weights/TornadoNet/manifest.json) 部署，推理前校验 SHA-256，不自动下载。

## 输入输出

- 输入：一张或多张单时相 RGB 街景影像。
- 输出：二维建筑框、DS0–DS4 类别、damage_level、检测分数、CSV、预览和处理记录。
- 不输出建筑 footprint，不使用灾前影像，不提供校准概率，也不代替结构工程鉴定。

## 调用

```bash
export RS_BENCHMARK_DATA_ROOT="$PWD/RS-Dataset/data"
export RS_BENCHMARK_OUTPUT_ROOT="$PWD/RS-Dataset/outputs"
tools/RemoteSensingAlgorithms/TornadoNet/.venv/bin/python -m tornadonet_tool detect \
  --asset data/tornadonet/TornadoNet/test/images/<image>.jpg
```

设备由 `RS_TOOL_DEVICE=auto|cpu|cuda:N` 控制。
