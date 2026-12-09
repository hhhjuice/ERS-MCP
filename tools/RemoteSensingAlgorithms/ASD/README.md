# ASD 光谱影像异常分数推理

公共契约为 `4.0`，工具版本为 `4.0.0`。请求只保留分析操作参数，未知字段被拒绝，响应固定 JSON。设备、批量、预览数量和内存由部署环境配置，见 [共享契约](../../contracts/README.md)。模型与运行设备信息通过公开响应的 `model` 与 `runtime` 字段返回。


`asd_detect_anomalies` 通过统一服务 `everything-remote-sensing` 发布，工具版本 **4.0.0**，公共响应契约 **4.0**。固定模型为 `asd-spectral-anomaly-v1`，四份网络权重与正常背景统计量在部署阶段准备；调用方只提供待推理影像。

正式 MCP、CLI、Python 仅提供样本推理，不提供训练、背景拟合、真值对比、阈值选择或精度评估。分数表示相对冻结正常背景的偏离程度，不是异常概率，不判定具体异常类型，也不输出二值异常区域。

## 安装与调用

Linux x86_64，独立 Python 3.11 环境。先按 [组件清单](../../../RS-Weights/ASD/manifest.json) 将全部五项资产部署到仓库根 `RS-Weights/ASD/`，再从仓库根执行：

```bash
uv sync --project tools/RemoteSensingAlgorithms/ASD --frozen --python 3.11
export ERS_DATA_ROOT="$PWD/data"
export ERS_OUTPUT_ROOT="$PWD/outputs"

uv run --project tools/RemoteSensingAlgorithms/ASD --frozen python -m asd_tool predict \
  --asset data/incoming/observation.tif
```

数据和输出根也可按[统一服务说明](../../../mcp_server/README.md)使用本机配置。推理不下载资源，不读取候选方法工作区或开发归档。可迁移部署需保留本方法目录、仓库根 `RS-Weights/ASD/`、共享契约和注册表，再按锁文件重建环境；单独安装代码 wheel 不会携带权重或背景。

MCP 请求示例：

```json
{
  "inputs": [
    {
      "path": "data/incoming/observation.tif",
      "object_id": "observation-1"
    }
  ]
}
```

Python 使用相同参数：

```python
from asd_tool import detect_anomalies

response = detect_anomalies(
    inputs=[{"path": "data/incoming/observation.tif"}],
)
```

CLI 支持 `predict --input-json request.json`；控制文件及 `inputs[].path` 均支持本机绝对路径或可选 `data_root` 相对路径（包括 `data/...` 与 `outputs/...`），拒绝路径穿越（`..`）、`repo/...` 内部引用、相对路径的根外符号链接及未知参数。固定模型不能通过请求更换。

部署变量 `RS_TOOL_DEVICE` 支持 `auto|cpu|cuda:N`；auto在CUDA可用时选cuda:0，否则选CPU，显式设备失败不自动切换。CPU默认4线程，可用部署环境变量 `RS_TOOL_CPU_THREADS` 设置。GPU使用float32并关闭TF32。后端在持续连接内按设备缓存模型，调用串行执行。

## 输入与科学边界

- 读取器按实际内容解码多波段栅格，至少需要111波段，选择**零基 `[110,70,33]`**；无需调用方预转换。ENVI输入指向二进制影像并保留配套头文件。
- 存储值先转float32，再双线性缩放至256×256；不额外除以255、裁剪或标准化。网络保持三个尺度 `[0.5,1.0,2.0]` 和原生nearest插值。
- 不额外限制扩展名、原始整数/浮点dtype、121×121尺寸或274波段。可解码不代表科学适用性已验证。
- 已验证输入为121×121、274波段浮点影像，所选波长约641.409、552.947、471.120 nm，使用既定正常森林背景。其他波段含义、辐射数值域、空间尺度和背景条件的适用性未验证；波长缺失或不匹配会提示。
- 原读取路径不应用scale/offset，也不按NoData掩膜删改预测。本工具保留这些行为，报告真实元信息、有效范围及 `observed/partially_observed/unobservable`。全不可观测影像仍可能产生数值分数，不能将其当作有效观测证据。
- 缺失、不可靠或仅有GCP/RPC的地理参考不阻止像素推理；地理成果仅在可靠仿射CRS下生成。输出非有限，或恒定分数导致归一化无定义时，返回结构化错误。

## 成果与分数含义

`result.maps` 每行对应一幅输入，`total_count` 是分数图数量。部署变量 `RS_TOOL_PREVIEW_LIMIT` 范围0–100，只限制返回行数，完整成果始终保留。

| 成果 | 内容 |
|---|---|
| `predictions.json` | 完整类型化结果、逐图物理元信息与成果引用 |
| `summary.json`、`status.json` | 公共响应摘要与最终状态；仅成功标记允许消费成果 |
| `*-scores.npz` | `raw_model`、`normalized_model`、`raw_native`、`normalized_native`、`valid_native` |
| `*-distance.tif` | 原图尺寸float32异常距离；可靠地理参考存在时沿用其网格，否则不附地理定位 |
| `*-preview.png` | 选定波段显示图与异常距离热图 |
| `*-processing.json` | 物理元信息、数值处理、归一化范围与坐标说明 |

`raw_model` 是256×256 Mahalanobis距离，越大越偏离背景，逐图原始分数不受其他输入影响。`normalized_model` 对本次请求的全部模型网格像素统一min/max，保留上游两次反转及float32舍入，因此跨请求不具备统一校准尺度。

`raw_native` 双线性回映至原图大小，不增加真实观测细节；`normalized_native` 按相同min/max直接缩放回映分数。`valid_native` 是三个选中波段的源掩膜交集，未用于修改分数。TIFF不将质量掩膜写为分数NoData，使用时应同时查阅NPZ有效范围及逐图观测状态。

预览仅作显示拉伸：选定波段采用2%–98%分位显示，热图按逐图原始分数范围着色并标注数值范围。定量数组不变。成果引用附SHA-256与字节数；中断可能留有部分文件，但不会发布成功摘要，强制终止时状态可能停留在running。

完整契约见[输入Schema](../../contracts/schemas/asd_detect_anomalies.input.schema.json)与[输出Schema](../../contracts/schemas/asd_detect_anomalies.output.schema.json)。

## 验收与维护

2026-10-16完成CPU与H100 `cuda:1` 的真实源码对照、Python/CLI/MCP一致性、取消/超时恢复和隔离迁移验收。五幅原始影像及八类边界输入的同设备分数最大差为0；全部请求场景的CPU/GPU归一化最大差为 `4.24385071e-5`，低于固定 `1e-4` 门槛。迁移后两设备与原部署逐值一致。

[验收报告与复跑命令](../../../docs/候选方法复现结果记录/ASD/mcp-v1/README.md)记录当前源码、环境和资产摘要。推理与接口可用性不等于跨域精度或完整任务验收。上游出处与许可见[NOTICE](NOTICE)、[LICENSE](LICENSE)；维护脚本位于 `tests/`，不随公开接口wheel发布。

当前4.0验证入口是本方法 `tests/test_*.py` 的契约回归与统一网关公开测试。历史 `tests/acceptance`、独立部署/迁移验收脚本及其报告保留原契约和原设备条件，尚未全部迁移至4.0，不作为本轮已复跑通过的证明；本轮不进行标注对比或精度评分。
