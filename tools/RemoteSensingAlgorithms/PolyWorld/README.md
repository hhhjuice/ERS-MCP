# PolyWorld 建筑轮廓提取工具

公共契约为 `4.0`，工具版本为 `4.0.0`。请求只保留分析操作参数，未知字段被拒绝，响应固定 JSON。设备、批量、预览数量和内存由部署环境配置，见 [共享契约](../../contracts/README.md)。模型与运行设备信息通过公开响应的 `model` 与 `runtime` 字段返回。


## 功能

从光学 RGB 影像中提取二维建筑候选轮廓，返回建筑多边形及几何质量标记。工具名为 `polyworld_extract_building_polygons`，通过统一服务 `everything-remote-sensing` 发布，并提供 CLI 和 Python 接口。

当前逐张缩放至 320×320 推理，再将坐标回映到输入影像。不提供原生实例置信度、可靠孔洞恢复、高度、场景自动切片或跨瓦片去重。

正式 MCP、CLI 和 Python 接口仅提供样本推理，不提供训练或精度评估。原生单图推理保留 train 模式，但禁用梯度并恢复 BatchNorm 缓冲，不更新模型参数。离线评测使用维护侧 `scripts/evaluate.py`，不随公开推理包发布。评测器 2.0.0 在预测与 GT 两侧排除闭环重复端点后计算顶点复杂度；IoU 掩膜与推理结果不变，历史 C-IoU 不自动重写。运行评测测试时启用锁定的 `evaluation` 依赖组。

## 安装部署

使用 Linux x86_64、uv 和独立 Python 3.10 环境。在仓库根目录执行：

```bash
uv sync --project tools/RemoteSensingAlgorithms/PolyWorld --frozen --python 3.10
export ERS_DATA_ROOT="$PWD/data"
export ERS_OUTPUT_ROOT="$PWD/outputs"
mkdir -p "$ERS_DATA_ROOT" "$ERS_OUTPUT_ROOT"
```

部署前按 [权重清单](../../../RS-Weights/PolyWorld/manifest.json) 将 `backbone.pt`、`vertex_head.pt`、`matching.pt` 放入仓库根 `RS-Weights/PolyWorld/`。也可使用 [scripts/deploy.py](scripts/deploy.py) 的 `--backbone`、`--vertex-head`、`--matching` 参数校验并复制到集中目录。推理时校验权重，不自动下载，也不依赖 `methods/`。

CLI 调用示例：

```bash
uv run --project tools/RemoteSensingAlgorithms/PolyWorld --frozen python -m polyworld_tool predict \
  --asset data/incoming/tile.png
```

Python 入口为 `polyworld_tool.api.extract_building_polygons(**arguments)`；MCP 客户端配置见 [统一服务安装与接入](../../../mcp_server/README.md)。

目录中的 `polyworld/` 保存数值推理，`polyworld_tool/` 保存标准接口，`scripts/` 保存部署与离线评测，`tests/` 保存回归测试和基线。历史根目录 `predict.py`、`server.py` 已移除；分别使用 `python -m polyworld_tool`、`python -m polyworld_tool.server`。

## 输入

支持一张或多张三通道 uint8 RGB PNG/JPEG/TIFF 影像。灰度、RGBA、16 位及待应用 scale/offset 的输入需先显式转换；全 NoData 标为 `unobservable` 并跳过推理，部分无效像素需先提供有效 ROI。

```json
{
  "inputs": [
    {
      "path": "data/incoming/tile.png",
      "object_id": "tile-1"
    }
  ]
}
```

`inputs[].path` 支持本机绝对路径或可选 `data_root` 相对路径（包括 `data/...` 与 `outputs/...`），拒绝路径穿越（`..`）、`repo/...` 内部引用及相对路径的根外符号链接。`object_id` 可选；部署变量 `RS_TOOL_DEVICE` 接受 `auto|cpu|cuda:N`，自动模式优先 GPU，显式 CUDA 失败时返回错误。固定模型为 `polyworld-building-outline-single-v1`，不接受 `batch_size`。完整参数见 [输入 Schema](../../contracts/schemas/polyworld_extract_building_polygons.input.schema.json)。

## 输出

- `result.instances`：建筑多边形、输入索引与对象标识，以及闭合、自交、退化、触边等质量标记。坐标为原图连续像素 `(x,y)`，仅输出像素几何；真实空间元数据予以保留。
- `result.images`：每张输入的尺寸、观测状态和结果数量。零检测不能直接证明建筑不存在。
- 默认最多预览 20 个实例，部署变量 `RS_TOOL_PREVIEW_LIMIT` 可设为 0–100；`total_count`、`returned_count`、`preview_truncated` 表示预览完整性。`artifacts` 引用完整 `predictions.json` 和摘要 `summary.json`，附字节数与 SHA-256；运行目录的 `status.json` 记录成功、失败或取消。

## 来源

- 上游实现：[PolyWorldPretrainedNetwork](https://github.com/zorzi-s/PolyWorldPretrainedNetwork)；论文为 *PolyWorld: Polygonal Building Extraction with Graph Neural Networks in Satellite Images*（CVPR 2022）。
- 代码版本、组件来源和本地改动见 [SOURCE.md](SOURCE.md)；使用条款见 [LICENSE](LICENSE)，包含学术研究用途和期限等限制。
- 既有复现与 CPU/GPU 验证见 [PolyWorld 记录](../../../docs/候选方法复现结果记录/PolyWorld/README.md)；推理可用性与完整精度评测分别报告。

当前4.0验证入口是本方法 `tests/test_*.py` 的契约回归与统一网关公开测试。历史 `tests/acceptance`、独立部署/迁移验收脚本及其报告保留原契约和原设备条件，尚未全部迁移至4.0，不作为本轮已复跑通过的证明；本轮不进行标注对比或精度评分。
