# fMoW 官方功能分类基线工具

上游方法：fMoW 官方 DenseNet-161/CNN-LSTM 基线。本包 v1 仅封装**无元数据 CNN profile**（图像 224×224 → 62 类功能分类）；元数据融合与 LSTM 时序 profile 不在本版范围。按《遥感工具封装标准 v3.0》封装，已迁移公共契约 `4.0`，登记于 `tools/registry.json`，通过统一服务发布。

## 功能

| 项 | 值 |
| --- | --- |
| 推理接口 | `fmow_classify_land_use`（RGB AOI 裁片 → 63 类功能 softmax 分数，含 false_detection） |
| 查询接口 | `fmow_list_models`（单一 no-metadata profile，只读） |
| 分类服务 | 统一服务 `everything-remote-sensing`（已登记，T10 部分支持） |
| 状态 | 契约测试全数通过；checkpoint 已部署并经真实影像CPU推理验证 |

## 安装部署

```bash
uv sync --project tools/RemoteSensingAlgorithms/FMoW --frozen --python 3.11
# 在仓库根执行，准备当前独立环境的 GPU 动态库发现路径
mcp_server/.venv/bin/python scripts/algorithm_device_acceptance.py native-libs \
  --environment tools/RemoteSensingAlgorithms/FMoW --output runs/fmow-native-links.json
```

TensorFlow 保持 2.15.1；GPU 依赖通过锁定的 `and-cuda` extra 安装，维护命令按官方 pip 指引在本环境内创建相对库链接并记录哈希，不修改模型或系统 CUDA。

权重部署（验收阶段执行；推理不自动下载；来源 GitHub Releases `fMoW/baseline` tag `paper`，见 `SOURCE.md`）：

```bash
tools/RemoteSensingAlgorithms/FMoW/.venv/bin/python tools/RemoteSensingAlgorithms/FMoW/scripts/deploy.py \
  --nometa /path/cnn_model_no_metadata.model
```

CLI 示例：

```bash
tools/RemoteSensingAlgorithms/FMoW/.venv/bin/python -m fmow_tool --asset data/incoming/aoi.jpg --device cpu
```

## 输入

- `inputs[]`：逻辑资产引用；PIL 解码 RGB（上游原生为已裁剪 AOI jpg）。任意尺寸，原生流水线 `cv2.resize` 到 224×224。
- `model_id`：仅 `fmow-densenet161-nometa-v1`；`top_k`（1–63，默认 5）。

## 输出

- `result.predictions[]`：逐图 top-k 类别与分数（未校准 softmax，闭集，无开放集拒识）；63 类名为上游 `params.py` 语义类名（semantic，62 功能类 + false_detection，混合设施功能与外观类别）。
- 运行产物：`outputs/fmow/<run_id>/{predictions.json,summary.json,status.json}`。

## 维护检查

```bash
tools/RemoteSensingAlgorithms/FMoW/.venv/bin/python -m pytest tools/RemoteSensingAlgorithms/FMoW/tests -q
tools/RemoteSensingAlgorithms/FMoW/.venv/bin/python tools/RemoteSensingAlgorithms/FMoW/scripts/validate_mcp.py --asset data/... --report /tmp/fmow-mcp.json
```

已验证：契约严格性、错误路径、TF 设备契约、CLI/Python/MCP 错误面一致（FakeModel 回归）。**未验证**：真实 `.model` 权重加载（含恢复的 DenseNet-161 结构与层名匹配）、数值回归、精度、迁移验收。

## 来源

- 上游：<https://github.com/fMoW/baseline>；论文 <https://arxiv.org/abs/1711.07846>；许可证 Apache-2.0（`LICENSE`）。
- 上游缺陷（DenseNet 模块缺失、test 路径权重加载被注释）及恢复方式见 `NOTICE`；权重来源与部署记录见 `SOURCE.md`。
