# 屋顶材料 12 类集成分类工具

上游方法：Wyard 等公开的 12 类屋顶材料 CNN 集成。输入为 64×64 RGB 屋顶切片，输出 12 类可见材料概率。

| 项 | 值 |
| --- | --- |
| 工具 | `roofmaterial_classify_materials` |
| 模型 | 12 个 Keras CNN 集成，`roofmaterial-namur-ensemble-v1` |
| 状态 | 真实权重 CPU/GPU 推理、CLI/Python/MCP 契约验收 |

## 安装

```bash
uv sync --project tools/RemoteSensingAlgorithms/RoofMaterial --frozen --python 3.11
mcp_server/.venv/bin/python scripts/algorithm_device_acceptance.py native-libs \
  --environment tools/RemoteSensingAlgorithms/RoofMaterial --output runs/roofmaterial-native-links.json
```

以上命令在仓库根执行；GPU 库相对链接只位于本方法环境内，按 TensorFlow 官方 pip 配置方式解决 NVIDIA wheel 的动态库发现问题，并记录实际文件哈希。

权重按 [`RS-Weights/RoofMaterial/manifest.json`](../../../RS-Weights/RoofMaterial/manifest.json) 部署。推理前校验所有 12 份权重的 SHA-256，不自动下载。

## 输入输出

- 输入路径支持本地 POSIX 绝对路径及可选 `data_root` 相对路径（包括 `data/...`、`outputs/...` 或无前缀相对路径，拒绝 `repo/...`）。
- 输入必须是 64×64 三通道 uint8 RGB；工具逆向使用上游保存的 BGR 训练顺序。
- 预处理遵循上游：逐通道 CLAHE、亮度统计、除以 255、HOG 各向异性旋转。
- 输出 12 类未校准 softmax 概率、argmax 材料类别、集成成员数及处理记录（均写入 `output_root` 下的 `outputs/roofmaterial/<run_id>/`）；公开响应直接包含 `model` 与 `runtime` 字段。
- 12 类：太阳能板、棕瓦、橙瓦、黑瓦、深色防水膜、白色防水膜、含石棉石板、无石棉石板、波纹石棉水泥板、砾石、植被屋顶、金属。
- 不检测屋顶，不证明材料化学成分，不评价损坏状态；亮度超出训练范围时输出弱证据警告。

## 调用

```bash
export ERS_DATA_ROOT="$PWD/RS-Data/data"
export ERS_OUTPUT_ROOT="$PWD/RS-Data/outputs"
tools/RemoteSensingAlgorithms/RoofMaterial/.venv/bin/python -m roofmaterial_tool classify \
  --asset data/roof_material/test/patch_64.tif
```

设备由 `RS_TOOL_DEVICE=auto|cpu|cuda:N` 控制。
