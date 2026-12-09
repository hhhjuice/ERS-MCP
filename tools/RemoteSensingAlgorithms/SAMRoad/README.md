# SAM-Road 道路网络图提取工具

上游方法：SAM-Road（CVPRW 2024）。本包将冻结模型、SAM ViT-B 骨干、图提取与 TopoNet 推理封装为统一 Python/CLI/MCP 工具。

| 项 | 值 |
| --- | --- |
| 工具 | `samroad_extract_road_network` |
| 模型 | `samroad-road-v1`、`samroad-road-compact-v1` |
| 状态 | 契约、真实权重 CPU/GPU 推理和设备切换验收记录见本目录及维护侧复现记录 |

## 安装

```bash
uv sync --project tools/RemoteSensingAlgorithms/SAMRoad --frozen --python 3.11
```

权重按仓库根 [`RS-Weights/SAM-Road/manifest.json`](../../../RS-Weights/SAM-Road/manifest.json) 部署。运行时校验文件大小和 SHA-256，不自动下载，也不读取 `methods/`。

## 调用

```bash
export ERS_DATA_ROOT="$PWD/RS-Data/data"
export ERS_OUTPUT_ROOT="$PWD/RS-Data/outputs"
tools/RemoteSensingAlgorithms/SAMRoad/.venv/bin/python -m samroad_tool extract \
  --asset data/incoming/road_scene.png
```

Python：

```python
from samroad_tool import extract_road_network
response = extract_road_network(inputs=[{"path": "data/incoming/road_scene.png"}])
```

设备由部署变量 `RS_TOOL_DEVICE=auto|cpu|cuda:N` 控制；显式不可用设备直接失败，不静默回退。

## 输入与输出

- 输入路径支持本地 POSIX 绝对路径及可选 `data_root` 相对路径（包括 `data/...`、`outputs/...` 或无前缀相对路径，拒绝 `repo/...`）。
- 输入为三通道 uint8 RGB，支持 PNG、JPEG 和 GeoTIFF；部分无效、GCP/RPC 或非 uint8 输入要求上游显式转换。
- 输出节点和边使用连续输入像素 `x/y` 坐标，左上角为原点；可靠仿射 CRS 另写出来源 CRS 坐标 GeoJSON。
- 每次调用生成完整图、GeoJSON、预览和处理记录（均写入 `output_root` 下的 `outputs/samroad/<run_id>/`）；公开响应直接包含 `model` 与 `runtime` 字段；零节点/零边明确警告，不证明道路不存在。
- 不输出道路宽度、铺装材料、通行权、车道方向或经过真值验证的概率。

## 验证

```bash
tools/RemoteSensingAlgorithms/SAMRoad/.venv/bin/python -m pytest tools/RemoteSensingAlgorithms/SAMRoad/tests -q
tools/RemoteSensingAlgorithms/SAMRoad/.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

真实权重、CPU/GPU 输出和当前版本验收范围记录在 `docs/候选方法复现结果记录/`，历史测试不能替代当前锁文件重建后的检查。

运行时回归覆盖稀疏节点、单节点、空图、邻域距离限制及混合裁片批次。候选邻居不足时保持固定查询宽度并屏蔽补位，不生成额外边；修复来源见 [SOURCE.md](SOURCE.md)。这些 CPU 回归以轻量网络替身运行，不代表当前真实权重或 MCP 验收。
