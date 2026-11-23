# DPA 地表覆盖分割工具

上游方法：DPA（Dynamic Pseudo-label Assignment），五个中国城市的 24 类地表覆盖 U-Net 推理。本包为按《遥感工具封装标准 v3.0》封装的独立方法工具包，已迁移公共契约 `4.0`，登记于 `tools/registry.json`，通过统一服务发布。

## 功能

| 项 | 值 |
| --- | --- |
| 推理接口 | `dpa_predict_land_cover`（按城市 profile 输出逐像素 24 类分类图） |
| 查询接口 | `dpa_list_models`（五个城市 profile，只读） |
| 分类服务 | 统一服务 `everything-remote-sensing`（已登记，T09 完整支持） |
| 状态 | 契约测试全数通过；checkpoint 已部署并经真实影像GPU推理验证 |

三种调用面一致：`python -m dpa_tool`（CLI）、`dpa_tool.api`（Python）、`python -m dpa_tool.server`（MCP stdio 后端，由分类服务管理时使用）。

## 安装部署

```bash
uv sync --project tools/RemoteSensingAlgorithms/DPA --frozen --python 3.11
```

权重部署（验收阶段执行；推理不自动下载）：

```bash
# 从上游发布页下载五个城市权重后：
tools/RemoteSensingAlgorithms/DPA/.venv/bin/python tools/RemoteSensingAlgorithms/DPA/scripts/deploy.py \
  --wuhan /path/unet_wuhan.pth.tar --chengdu /path/unet_chengdu.pth.tar \
  --shanghai /path/unet_shanghai.pth.tar --beijing /path/unet_beijing.pth.tar \
  --guangzhou /path/unet_guangzhou.pth.tar
```

`deploy.py` 复制权重、计算 SHA-256 并写入 `weights/manifest.json`；推理每次调用严格校验清单。来源与获取入口见 `SOURCE.md`（维护侧）。

CLI 示例：

```bash
tools/RemoteSensingAlgorithms/DPA/.venv/bin/python -m dpa_tool --asset data/incoming/scene.tif --device cpu
```

## 输入

- `inputs[]`：`data/...`、`outputs/...` 或 `repo/...` 逻辑资产引用；原生读取器为 PIL 打开后 `convert('CMYK')`（4 通道）。上游读取器没有 NoData 策略，所有解码像素均参与推理。
- `model_id`：五个城市 profile 之一（wuhan/chengdu/shanghai/beijing/guangzhou，默认 wuhan）。chengdu、shanghai 按原生流水线内部先缩至 3/4（最近邻），分类图再按原生网格映射回输入尺寸。
- 其余通用字段（`device`、`output_dir`、`preview_limit`、`response_format`）遵循共享契约。

## 输出

- `result.maps[]`：每张输入一条，包含类别栅格（uint8，类别索引 0–23，输入网格，含 CRS 透传）、显示预览 PNG（上游 GID-24 色板，仅展示）、逐类像素计数与占比、完整 processing 记录。
- 读取武汉模型 `dpa-unet-wuhan-v1` 的栅格和 `class_counts[].class_index` 时，按 [GID-24 类别表](gid24_classes.json) 的 `id` 查中英文名称和预览色。例如 0 为工业区，1 为水田，11 为城镇住宅区，23 为机场。
- 上游将未标注像元记为背景。推理跳过背景通道 0，在模型通道 1–24 中取最大值，返回从 0 开始的类别索引。公开响应沿用 `dpa-gid24-opaque-v1` 并按编号返回计数，无逐像素置信度。
- 运行产物：`outputs/dpa/<run_id>/{predictions.json,summary.json,status.json}` 及上述工件；失败/取消不留下可消费的成功摘要。

## 维护检查

```bash
tools/RemoteSensingAlgorithms/DPA/.venv/bin/python -m pytest tools/RemoteSensingAlgorithms/DPA/tests -q
tools/RemoteSensingAlgorithms/DPA/.venv/bin/python tools/RemoteSensingAlgorithms/DPA/scripts/validate_mcp.py --asset data/... --report /tmp/dpa-mcp.json
```

方法测试覆盖契约严格性、错误路径、CLI/Python/MCP 错误面一致性、工件完整性与预览截断（FakeModel 回归）。武汉模型另有真实权重影像推理记录。模型权重及类别映射依据见 [SOURCE.md](SOURCE.md)。

## 来源

- 上游：<https://github.com/x-ytong/DPA>；论文 <https://arxiv.org/abs/2209.00727>；许可证 MIT（`LICENSE`）。
- 供应商化范围与本地修改见 `NOTICE`；权重来源、版本与部署记录见 `SOURCE.md`。
