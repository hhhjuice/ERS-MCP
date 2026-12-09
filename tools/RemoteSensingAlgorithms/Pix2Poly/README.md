# Pix2Poly 建筑轮廓提取工具

上游方法：Pix2Poly，基于顶点 token 解码与置换矩阵的建筑多边形提取（224×224 原生尺度）。本包遵循公共契约 `4.0`，登记于 `tools/registry.json`，通过统一服务发布，模型与运行设备信息随公开响应 `model` 与 `runtime` 字段返回。

## 功能

| 项 | 值 |
| --- | --- |
| 推理接口 | `pix2poly_extract_building_polygons`（RGB 影像 → 闭合建筑多边形候选，输入像素坐标） |
| 查询接口 | `pix2poly_list_models`（inria / spacenet / whu 三个 checkpoint profile，只读） |
| 分类服务 | 统一服务 `everything-remote-sensing`（已登记 `tools/registry.json`） |
| 状态 | 契约测试 25/25 通过；三个 checkpoint 已部署并经真实影像 CPU/GPU 推理验证 |

三种调用面一致：`python -m pix2poly_tool`（CLI）、`pix2poly_tool.api`（Python）、`python -m pix2poly_tool.server`（MCP stdio 后端）。

## 安装部署

```bash
uv sync --project tools/RemoteSensingAlgorithms/Pix2Poly --frozen --python 3.11
```

权重部署（验收阶段执行；推理不自动下载）：从上游发布页下载 `runs_share.zip` 并解出对应 checkpoint 后：

```bash
tools/RemoteSensingAlgorithms/Pix2Poly/.venv/bin/python tools/RemoteSensingAlgorithms/Pix2Poly/scripts/deploy.py \
  --inria /path/inria_ckpt.pth --spacenet /path/spacenet_ckpt.pth --whu /path/whu_ckpt.pth
```

CLI 示例：

```bash
tools/RemoteSensingAlgorithms/Pix2Poly/.venv/bin/python -m pix2poly_tool --asset data/incoming/patch.tif --device cpu
```

## 输入

- `inputs[]`：支持本机绝对路径或可选 `data_root` 相对路径（包括 `data/...` 与 `outputs/...`），拒绝路径穿越（`..`）、`repo/...` 内部引用及相对路径的根外符号链接；PIL 解码后 `convert('RGB')`（原生读取方式），非 RGB 存储会转换并在 warnings 说明。
- `model_id`：`pix2poly-inria-v1`（192 顶点预算）、`pix2poly-spacenet-v1`（192，默认）、`pix2poly-whu-v1`（144）。
- 原生流水线将每张影像缩放到 224×224 后推理；大场景请由调用方切片后逐片提交（上游即为 224 patch 数据训练）。

## 输出

- `result.instances[]`：闭合多边形（连续输入像素 x,y），质量标志（自交、退化、触界、遮挡未知）；`result.images[]` 为逐图观测记录。
- 工件：原生格式 COCO JSON（`score` 恒为上游固定值 1，非置信度）、`predictions.json`、`summary.json`、`status.json`。
- `model` 与 `runtime`：随 `pix2poly_extract_building_polygons` 公开响应返回所用模型摘要与运行设备信息（`pix2poly_list_models` 为只读查询，保留 `model=null`、`runtime=null`）。
- 语义边界：上游面积 >50（224 域）过滤在回映前应用；顶点预算有限，复杂边界可能被截断；无原生实例置信度；缩放不新增细节。

## 维护检查

```bash
tools/RemoteSensingAlgorithms/Pix2Poly/.venv/bin/python -m pytest tools/RemoteSensingAlgorithms/Pix2Poly/tests -q
tools/RemoteSensingAlgorithms/Pix2Poly/.venv/bin/python tools/RemoteSensingAlgorithms/Pix2Poly/scripts/validate_mcp.py --asset data/... --report /tmp/pix2poly-mcp.json
```

已验证：契约严格性、错误路径、224→输入网格回映、COCO 工件、CLI/Python/MCP 错误面一致（FakeModel 回归）。**未验证**：真实权重推理、数值回归、精度、迁移验收。

## 来源

- 上游：<https://github.com/yeshwanth95/Pix2Poly>；论文 <https://arxiv.org/abs/2412.07899>；许可证 MIT（`LICENSE`）。
- 供应商化范围与本地修改见 `NOTICE`；权重来源与部署记录见 `SOURCE.md`。
