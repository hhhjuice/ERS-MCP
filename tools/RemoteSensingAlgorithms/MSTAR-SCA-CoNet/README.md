# MSTAR SCA-CoNet SAR 目标切片分类工具

上游方法：`SCA-CoNet`，在 MSTAR-SOC 十类目标切片上训练。输入单张 SAR 目标切片，输出十类概率与 argmax。

| 项 | 值 |
| --- | --- |
| 工具 | `mstar_sca_conet_classify_targets` |
| 任务 | T01 对象切片子类识别 |
| 要素 | `vehicle` |
| 模型 | `mstar-sca-conet-soc10-v1` |
| 状态 | 真实权重 CPU/GPU 推理与 CLI/MCP 契约验收 |

## 安装

```bash
uv sync --project tools/RemoteSensingAlgorithms/MSTAR-SCA-CoNet --frozen --python 3.11
```

权重按 [`RS-Weights/MSTAR-SCA-CoNet/manifest.json`](../../../RS-Weights/MSTAR-SCA-CoNet/manifest.json) 部署，推理前校验 SHA-256，不自动下载。

## 输入输出

- 输入：任意可解码的单通道或 RGB 图像切片；工具统一转换为灰度并缩放至 128×128。
- 输出：固定十类未校准 softmax 概率、argmax 类别、完整处理记录。
- 类别：2S1、BMP2、BRDM_2、BTR70、BTR_60、D7、T62、T72、ZIL131、ZSU_23_4。
- 不承担目标检测、整景定位、真实部署身份确认或概率校准。

## 调用

```bash
export RS_BENCHMARK_DATA_ROOT="$PWD/RS-Dataset/data"
export RS_BENCHMARK_OUTPUT_ROOT="$PWD/RS-Dataset/outputs"
tools/RemoteSensingAlgorithms/MSTAR-SCA-CoNet/.venv/bin/python -m mstar_tool classify \
  --asset data/mstar_sca_conet/MSTAR-SOC/test/2S1/HB14931.000.jpeg
```

设备由 `RS_TOOL_DEVICE=auto|cpu|cuda:N` 控制。
