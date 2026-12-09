# RoofMapNet 屋顶结构线提取工具

公共契约为 `4.0`，工具版本为 `4.0.0`。请求只保留分析操作参数，未知字段被拒绝，响应固定 JSON。设备、批量、预览数量和内存由部署环境配置，见 [共享契约](../../contracts/README.md)。模型与运行设备信息通过公开响应的 `model` 与 `runtime` 字段返回。


## 功能

从已定位的屋顶 RGB 切片中提取二维结构线及模型分数。工具名为 `roofmapnet_extract_roof_structure`，通过统一服务 `everything-remote-sensing` 发布，并提供 CLI 和 Python 接口。

当前不提供建筑定位、线类型或屋脊判定、三维重建及地理线几何导出；线分数为未校准的 sigmoid 分数。

正式 MCP、CLI 和 Python 接口仅提供样本推理，不提供训练或精度评估。原生前向内部的 `validation` 标记用于取得预测，不接受调用方传入训练或评估模式；离线评测保留在维护侧 `scripts/evaluate.py`。

## 安装部署

使用 Linux x86_64、uv 和独立 Python 3.10 环境。在仓库根目录执行：

```bash
uv sync --project tools/RemoteSensingAlgorithms/RoofMapNet --frozen --python 3.10
export ERS_DATA_ROOT="$PWD/data"
export ERS_OUTPUT_ROOT="$PWD/outputs"
mkdir -p "$ERS_DATA_ROOT" "$ERS_OUTPUT_ROOT"
```

部署前将模型权重放入仓库根 `RS-Weights/RoofMapNet/roof-lines-v1.pth`，字节数与 SHA-256 须匹配 [权重清单](../../../RS-Weights/RoofMapNet/manifest.json)。推理时校验权重，不自动下载，也不依赖 `methods/`。

CLI 调用示例：

```bash
uv run --project tools/RemoteSensingAlgorithms/RoofMapNet --frozen python -m roofmapnet_tool predict \
  --asset data/incoming/roof.png
```

Python 入口为 `roofmapnet_tool.api.extract_roof_structure(**arguments)`；MCP 客户端配置见 [统一服务安装与接入](../../../mcp_server/README.md)。

目录中的 `roofmapnet/` 保存模型实现，`roofmapnet_tool/` 保存标准接口、数值运行时与唯一模型配置 `model.yaml`，`scripts/` 保存离线评测，`tests/` 保存回归测试和基线。历史根目录 `predict.py`、`server.py`、`core.py` 已移除；CLI/MCP 分别使用 `python -m roofmapnet_tool`、`python -m roofmapnet_tool.server`，Python 调用使用上述标准 API。

## 输入

支持一张或多张 **512×512、三通道 uint8 RGB** PNG/JPEG/TIFF 屋顶对象切片。其他尺寸、灰度、RGBA、16 位及待应用 scale/offset 的输入需先显式处理；全 NoData 标为 `unobservable` 并跳过推理，部分无效像素需先提供有效 ROI。

```json
{
  "inputs": [
    {
      "path": "data/incoming/roof.png",
      "object_id": "roof-1"
    }
  ]
}
```

`inputs[].path` 支持本机绝对路径或可选 `data_root` 相对路径（包括 `data/...` 与 `outputs/...`），拒绝路径穿越（`..`）、`repo/...` 内部引用及相对路径的根外符号链接。`object_id` 可选；部署变量 `RS_TOOL_DEVICE` 接受 `auto|cpu|cuda:N`，自动模式优先 GPU，显式 CUDA 失败时返回错误。固定模型为 `roofmapnet-roof-lines-v1`。完整参数见 [输入 Schema](../../contracts/schemas/roofmapnet_extract_roof_structure.input.schema.json)。

## 输出

- `result.lines`：结构线的两个端点 `endpoints_pixels`、`score`、输入索引与对象标识。端点为原图连续像素 `(x,y)`，不伪造地理坐标；`confidence_type` 为 `uncalibrated_sigmoid`。
- `result.images`：每张输入的尺寸、观测状态和线数量，保留真实空间元数据。零预测不能直接证明屋顶结构不存在。
- 默认最多预览 20 条线，部署变量 `RS_TOOL_PREVIEW_LIMIT` 可设为 0–100；`total_count`、`returned_count`、`preview_truncated` 表示预览完整性。`artifacts` 引用完整 `predictions.json` 和摘要 `summary.json`，附字节数与 SHA-256；运行目录的 `status.json` 记录成功、失败或取消。

## 来源

- 上游实现：[RoofMapNet](https://github.com/CVEO/RoofMapNet)；论文为 *RoofMapNet: Utilizing geometric primitives for depicting planar building roof structure from high-resolution remote sensing imagery*（JAG 2025）。
- 代码版本、组件来源及许可说明见 [NOTICE](NOTICE)。上游声明 Non-Commercial Academic License，部分代码源自 MIT 许可的 LCNN。
- 既有复现与 CPU/GPU 验证见 [RoofMapNet 记录](../../../docs/候选方法复现结果记录/RoofMapNet/README.md) 和 [标准接口验收记录](../../../docs/候选方法复现结果记录/MCP-v2-geometry/README.md)；推理可用性与完整精度评测分别报告。

当前4.0验证入口是本方法 `tests/test_*.py` 的契约回归与统一网关公开测试。历史 `tests/acceptance`、独立部署/迁移验收脚本及其报告保留原契约和原设备条件，尚未全部迁移至4.0，不作为本轮已复跑通过的证明；本轮不进行标注对比或精度评分。
