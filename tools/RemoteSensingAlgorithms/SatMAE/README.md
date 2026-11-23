# SatMAE 场景功能分类工具

上游方法：SatMAE（fMoW 微调 ViT 权重），对给定 AOI 场景输出 62 类功能类别分数。本包为按《遥感工具封装标准 v3.0》封装的独立方法工具包，已迁移公共契约 `4.0`，登记于 `tools/registry.json`，通过统一服务发布。

## 功能

| 项 | 值 |
| --- | --- |
| 推理接口 | `satmae_classify_scene`（RGB 单景或同 AOI 时序组 → 62 类 softmax 分数） |
| 查询接口 | `satmae_list_models`（rgb / temporal 两个 profile，只读） |
| 分类服务 | 统一服务 `everything-remote-sensing`（已登记，T10 完整支持） |
| 状态 | 契约测试全数通过；checkpoint 已部署并经真实影像CPU 双 profile推理验证 |

## 安装部署

```bash
uv sync --project tools/RemoteSensingAlgorithms/SatMAE --frozen --python 3.10
```

权重部署（验收阶段执行；推理不自动下载；来源 Zenodo，见 `SOURCE.md`）：

```bash
tools/RemoteSensingAlgorithms/SatMAE/.venv/bin/python tools/RemoteSensingAlgorithms/SatMAE/scripts/deploy.py \
  --fmow-rgb /path/fmow_finetune.pth --fmow-temporal /path/finetune_fmow_temporal.pth
```

CLI 示例：

```bash
tools/RemoteSensingAlgorithms/SatMAE/.venv/bin/python -m satmae_tool --asset data/incoming/scene.jpg --device cpu
```

## 输入

- `inputs[]`：逻辑资产引用，PIL 解码（非 RGB 自动转换）。
- `model_id` 可选 `satmae-fmow-rgb-v1`（单图 ViT-L）或 `satmae-fmow-temporal-v1`（默认，时序 ViT-L）。
- temporal profile：同一 `object_id` 的输入（1–3 张）构成一个时序样本，按提交顺序堆叠；单张图像按上游回退行为复制到三个时隙；无 `object_id` 时每个输入独立成单图样本。rgb profile：每个输入独立。
- `top_k`（1–62，默认 5）。

## 设备选择

部署环境变量 `RS_TOOL_DEVICE` 支持 `auto`（默认）、`cpu`、`cuda:N`，不属于公开请求参数。显式 CPU 不探测 CUDA；auto 在 CUDA 不可用时直接使用 CPU。选择 CUDA 时，在加载模型前执行小型 float32 patch convolution、矩阵乘法与 synchronize，检查冻结运行时是否能执行真实内核。

仅探测阶段出现明确的 cuDNN 初始化/架构不兼容、缺失设备内核或无效设备函数错误时，auto 改用 CPU，并在响应及完整产物的 warnings、私有运行审计 `device_fallback_reason` 中记录原因；审计 `runtime.device_actual` 始终记录实际设备。显式 CUDA 遇到同类问题返回 `DEVICE_UNAVAILABLE`。OOM、取消、其他探测错误及后续模型/权重/输入错误均保留失败路径，不重试模型或切换设备。不修改 cuDNN 开关、权重或数值依赖。

## 输出

- `result.predictions[]` 返回逐样本的 top-k 闭集类别与未校准的 softmax 分数。原始响应中的 `class_index` 为 0–61，`class_name` 为 `class-00` 至 `class-61`。
- 对照页按 `satmae-fmow-rgb-v1` 的 `class_index` 补注中英文语义。例如，`class-00` 是机场（`airport`），`class-44` 是机场跑道（`runway`）。[RGB 62 类词表](fmow_rgb_classes.json) · [训练标签与权重核对记录](SOURCE.md#rgb-类别编号)
- 运行产物：`outputs/satmae/<run_id>/{predictions.json,summary.json,status.json}`。

## 维护检查

```bash
tools/RemoteSensingAlgorithms/SatMAE/.venv/bin/python -m pytest tools/RemoteSensingAlgorithms/SatMAE/tests -q
tools/RemoteSensingAlgorithms/SatMAE/.venv/bin/python tools/RemoteSensingAlgorithms/SatMAE/scripts/validate_mcp.py --asset data/... --report /tmp/satmae-mcp.json
```

FakeModel 回归覆盖契约严格性、错误路径、时序分组语义和 CLI/Python/MCP 错误面一致性。RGB 词表已与发布权重的分类头和训练、验证 CSV 核对。数值回归、精度和迁移仍需单独验收。[核对方法](SOURCE.md#rgb-类别编号)

2026-11-11 设备策略回归使用隔离的 CUDA 操作测试选择、错误边界与真实审计写入；该单元测试不证明真实 GPU 推理成功。真实设备验收须分别记录 auto 的实际设备、显式 CPU 和显式 CUDA 结果，CPU 回退成功不能计为 GPU 成功。

## 来源

- 上游：<https://github.com/sustainlab-group/SatMAE>；论文 <https://arxiv.org/abs/2207.08051>；许可证 CC BY-NC 4.0（`LICENSE`，非商业限制，商用需另行授权）。
- 供应商化范围与本地修改见 `NOTICE`；权重来源与部署记录见 `SOURCE.md`。
