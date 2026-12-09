# P²Net 船舶细粒度分类工具

公共契约为 `4.0`，工具版本为 `4.0.0`。请求只保留分析操作参数，未知字段被拒绝，响应固定 JSON。设备、批量、预览数量和内存由部署环境配置，见 [共享契约](../../contracts/README.md)。模型与运行设备信息通过公开响应的 `model` 与 `runtime` 字段返回。


## 功能

对已定位的单船光学 RGB 裁片进行细粒度分类，固定使用42类具名船型模型 `p2net-ship-set-b-base-v1`。通过统一服务 `everything-remote-sensing` 发布 `p2net_classify_ships`（分类）和 `p2net_list_models`（模型与标签查询），并提供 CLI 和 Python 接口。

内部按比例缩放、补黑至 224×224，保留官方双视图前向。不提供船舶检测或开放集拒识；分类分数为未校准的 softmax 分数。

正式 MCP、CLI 和 Python 接口仅提供样本分类及必要的只读模型/标签查询，不提供训练、微调或测试集评估。离线评测辅助代码位于维护侧 `scripts/evaluation.py`，不随公开推理包发布。

## 安装部署

使用 Linux x86_64、uv 和独立 Python 3.11 环境；锁定 PyTorch 2.6.0+cu124。在仓库根目录执行：

```bash
uv sync --project tools/RemoteSensingAlgorithms/P2Net --frozen --python 3.11
export ERS_DATA_ROOT="$PWD/data"
export ERS_OUTPUT_ROOT="$PWD/outputs"
mkdir -p "$ERS_DATA_ROOT" "$ERS_OUTPUT_ROOT"
```

部署前按 [权重清单](../../../RS-Weights/P2Net/manifest.json) 将权重放入仓库根 `RS-Weights/P2Net/`，保持文件名、字节数及 SHA-256 一致。集中清单包含四份已部署模型，以模型 ID 关联；公开推理仍固定使用默认的 42 类模型。[模型配置](p2net_tool/assets/models.json) 的内部结构版本为 `4.0`，保留模型与标签配置，权重文件信息统一来自集中清单。迁移时携带集中权重、方法代码和标签资产，按锁文件重建环境；推理不自动下载，也不依赖 `methods/`。

CLI 调用示例：

```bash
uv run --project tools/RemoteSensingAlgorithms/P2Net --frozen p2net models
uv run --project tools/RemoteSensingAlgorithms/P2Net --frozen p2net predict \
  --asset data/incoming/ship.jpg
```

Python 入口为 `p2net_tool.classify_ships(**arguments)` 和 `p2net_tool.list_models(**arguments)`；MCP 客户端配置见 [统一服务安装与接入](../../../mcp_server/README.md)。两个接口共用方法环境和模型缓存。

## 输入

分类接收一张或多张已定位的单船、三通道 uint8 RGB 裁片，常用格式为 PNG/JPEG/TIFF。灰度、RGBA、多波段及 16 位输入需先显式转换。输入可来自任意来源，不需要提供数据集名称。

```json
{
  "inputs": [
    {
      "path": "data/incoming/ship.jpg",
      "object_id": "ship-001"
    }
  ],
  "top_k": 5
}
```

`inputs[].path` 支持本机绝对路径或可选 `data_root` 相对路径（包括 `data/...` 与 `outputs/...`），拒绝路径穿越（`..`）、`repo/...` 内部引用及相对路径的根外符号链接。`object_id` 可选；固定权重与标签体系，不能通过请求切换模型。部署变量 `RS_TOOL_DEVICE` 接受 `auto|cpu|cuda:N`，自动模式优先 GPU，显式 CUDA 失败时返回错误。

模型查询接受空对象，返回唯一部署模型的完整42类词表：

```json
{}
```

完整参数见 [分类输入 Schema](../../contracts/schemas/p2net_classify_ships.input.schema.json) 和 [模型查询输入 Schema](../../contracts/schemas/p2net_list_models.input.schema.json)。

## 输出

- 分类的 `result.predictions` 保持输入顺序与 `object_id`，包含 `class_index`、`class_name`、`confidence` 和 `top_k`。42类标签使用语义名称；闭集输出不构成身份验证或开放集拒识。
- 默认最多预览 20 条分类，部署变量 `RS_TOOL_PREVIEW_LIMIT` 可设为 0–100；`total_count`、`returned_count`、`preview_truncated` 表示预览完整性。`artifacts` 引用完整 `predictions.json` 和摘要 `summary.json`，附字节数与 SHA-256；运行目录的 `status.json` 记录成功、失败或取消。
- 模型查询的 `result.model` 返回唯一模型标识、标签集和完整有序标签，明确闭集与未校准分数限制。

## 契约 4.0 迁移

公开推理固定使用 `p2net-ship-set-b-base-v1` 与 `ship-types-b-v1`。其他历史模型只保留维护实现，不进入当前工具参数和发现结果；原始权重、标签顺序和数值推理不变。

维护侧旧新标识、原标签和文件名的对应关系见 [契约迁移记录](../../../docs/候选方法复现结果记录/contract-v3-2026-10-15/README.md)，不通过模型查询发布。

## 维护检查

`tests/test_*.py` 保存单元与契约回归；`tests/independence.py` 验证 CPU、无网络及隐藏开发归档时的运行独立性。离线精度评测辅助代码保留在 `scripts/evaluation.py`。

统一服务的共享契约、MCP 公开接口和受管后端生命周期回归在仓库根执行：

```bash
mcp_server/.venv/bin/python -m pytest tools/contracts/tests mcp_server/tests -q
```

该命令不替代真实权重推理或模型精度验收。既有验收报告见 [历史迁移记录](../../../docs/候选方法复现结果记录/P²Net-reproduction-results/tool-2026-10-14/README.md)，不作为当前版本复测结果。

## 来源

- 上游实现：[Push-and-Pull-Network](https://github.com/WindVChen/Push-and-Pull-Network)；论文为 *Contrastive Learning for Fine-Grained Ship Classification in Remote Sensing Images*（TGRS 2022）。
- 代码版本、权重及原始标签来源见维护侧 [SOURCE.md](SOURCE.md)；[模型清单](p2net_tool/assets/models.json)仅包含部署所需公共模型配置。代码采用 [MIT 许可](LICENSE)，数据与权重的来源条款另行保留。
- 既有 CPU/H100 迁移回归见 [契约 2.0 验收记录](../../../docs/候选方法复现结果记录/MCP-v2/README.md)；抽样回归与完整精度评测分别报告。

当前4.0验证入口是本方法 `tests/test_*.py` 的契约回归与统一网关公开测试。历史 `tests/acceptance`、独立部署/迁移验收脚本及其报告保留原契约和原设备条件，尚未全部迁移至4.0，不作为本轮已复跑通过的证明；本轮不进行标注对比或精度评分。
