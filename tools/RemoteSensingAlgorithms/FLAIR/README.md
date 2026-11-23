# FLAIR 地表覆盖分割工具（v1 航拍单模态）

上游方法：FLAIR-HUB（UPerFuse 架构，swin-base UPerNet 单时相编码器）。本包 v1 仅封装**航拍单模态 LC profile**（LC-A checkpoint，与上游默认训练配置一致）；融合（LC-F：航空+S2+S1）与 SPOT/LPIS profile 不在本版范围。按《遥感工具封装标准 v3.0》封装，已迁移公共契约 `4.0`，登记于 `tools/registry.json`，通过统一服务发布。

## 功能

| 项 | 值 |
| --- | --- |
| 推理接口 | `flair_predict_land_cover`（512×512 四波段航拍 patch → 19 类 LC 分割图） |
| 查询接口 | `flair_list_models`（单一 aerial profile，只读） |
| 分类服务 | 统一服务 `everything-remote-sensing`（已登记，T09 部分支持） |
| 状态 | 契约测试全数通过；checkpoint 已部署并经真实影像GPU推理验证 |

## 安装部署

```bash
uv sync --project tools/RemoteSensingAlgorithms/FLAIR --frozen --python 3.11
```

权重部署（验收阶段执行；推理不自动下载；来源 HuggingFace `IGNF` collection，见 `SOURCE.md`）：

```bash
tools/RemoteSensingAlgorithms/FLAIR/.venv/bin/python tools/RemoteSensingAlgorithms/FLAIR/scripts/deploy.py \
  --lc-aerial /path/FLAIR-HUB_LC-A_swinbase-upernet.safetensors
```

CLI 示例：

```bash
tools/RemoteSensingAlgorithms/FLAIR/.venv/bin/python -m flair_tool --asset data/incoming/patch.tif --device cpu
```

## 输入

- `inputs[]`：逻辑资产引用；**必须为 512×512、≥4 波段**的航拍栅格（更大场景请先切片）。原生读取为 rasterio 读第 [4,1,2] 波段（NIR, R, G）。上游读取器无 NoData 策略。
- `model_id`：仅 `flair-lc-aerial-v1`。

## 输出

- `result.maps[]`：类别栅格（uint8，0–18，输入网格，CRS 透传）、显示预览、逐类像素计数、完整 processing 记录。
- 类别栅格的像元值直接对应 LC-A 的 0–18 号输出通道。0 为建筑物、6 为水体、7 为积雪、18 为未确定地类。模型查询仍返回位置编号。对照页按已核对的权重解释类别，并保留原始像元值。[完整中英类别、官方配色和来源](lc_aerial_classes.json)
- 输出为 argmax，无逐像元置信度。官方报告给出 0–14 的逐类指标。15–18 是已定义的类别，其训练损失权重设为 0。

## 维护检查

```bash
tools/RemoteSensingAlgorithms/FLAIR/.venv/bin/python -m pytest tools/RemoteSensingAlgorithms/FLAIR/tests -q
tools/RemoteSensingAlgorithms/FLAIR/.venv/bin/python tools/RemoteSensingAlgorithms/FLAIR/scripts/validate_mcp.py --asset data/... --report /tmp/flair-mcp.json
```

已验证：契约严格性、512/4 波段约束、错误路径、CLI/Python/MCP 错误面一致（FakeModel 回归）。**未验证**：真实权重推理、checkpoint 键匹配、数值回归、精度、迁移验收。

## 来源

- 上游：<https://github.com/IGNF/FLAIR-HUB>；论文 <https://arxiv.org/abs/2506.07080>；代码 Apache-2.0（`LICENSE`）。
- 供应商化范围与本地修改见 `NOTICE`；权重来源与部署记录见 `SOURCE.md`。
