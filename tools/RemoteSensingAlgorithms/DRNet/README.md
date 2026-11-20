# DRNet 细粒度旋转目标检测工具 4.0.0

公共契约为 `4.0`，工具版本为 `4.0.0`。请求只保留分析操作参数，未知字段被拒绝，响应固定 JSON。设备、批量、预览数量和内存由部署环境配置，见 [共享契约](../../contracts/README.md)。模型、权重和运行设备证据只写维护侧 `RS_TOOL_AUDIT_ROOT`，不进入公开响应或完整成果。


## 功能

在光学 RGB 场景影像中检测飞机、船舶、车辆及场地设施等目标，提供 37 个细类和 5 个固定父类映射。工具名为 `drnet_detect_oriented_objects`，通过统一服务 `rs_benchmark_mcp` 发布，并提供 CLI 和 Python 接口。

场景推理对齐已归档 DRNet 源码的 `inference_detector_by_patches`，采用 1024×1024 窗口、824 像素步长、比例 1、批量 1 和 IoU=0.1 的原生旋转 NMS。窗口、补边、缩放和坐标回映直接沿用源实现。父类为结果展示用的固定映射，不干预模型原生粗细类筛选，不提供独立层级概率或开放集拒识。

正式 MCP、CLI 和 Python 接口仅提供样本推理，不发布源仓库的训练或测试评估接口。`scripts/validate_*.py` 属于维护验收流程，不是公开工具操作。

## 安装部署

使用 Linux x86_64、uv 和独立 Python 3.11 环境；锁定 PyTorch 2.0.0+cu118、MMCV-full 1.7.2。部署时须携带 `.wheels/mmcv_full-1.7.2-cp311-cp311-linux_x86_64.whl`。现有 [安装脚本](scripts/install.sh) 与 [原生依赖构建脚本](scripts/build_mmcv.py) 面向 H100（sm_90），构建需 GCC/G++ 11；其他 GPU 架构需调整构建配置并重新验证。

在仓库根目录执行：

```bash
uv sync --project tools/RemoteSensingAlgorithms/DRNet --frozen --python 3.11
export RS_BENCHMARK_DATA_ROOT="$PWD/data"
export RS_BENCHMARK_OUTPUT_ROOT="$PWD/outputs"
mkdir -p "$RS_BENCHMARK_DATA_ROOT" "$RS_BENCHMARK_OUTPUT_ROOT"
```

部署前将模型权重放入仓库根 `RS-Weights/DRNet/epoch_12.pth`，字节数与 SHA-256 须匹配 [权重清单](../../../RS-Weights/DRNet/manifest.json)。推理时校验权重，不自动下载，也不依赖 `methods/`。

CLI 调用示例：

```bash
uv run --project tools/RemoteSensingAlgorithms/DRNet --frozen python -m drnet_tool \
  --asset data/incoming/scene.tif
```

Python 入口为 `drnet_tool.detect_oriented_objects(**arguments)`；MCP 客户端配置见 [统一服务安装与接入](../../../mcp_server/README.md)。

## 输入

每次接收一张影像，使用源代码相同的 `mmcv.imread` 默认彩色解码；文件是否可输入由原解码器决定，不额外检查扩展名、源波段数、dtype 或颜色标记。RGBA、灰度、16 位等文件可直接提交，由该读取器按自身规则转换。彩色解码可能丢弃 alpha、复制灰度通道或改变数值域，不代表定量传感器数据得到无损保留，也不代表多光谱等跨域输入的精度已验证。目标尺度和外观仍须支持细类辨识。

`result.image.dtype`、尺寸、`decoded_channels` 为解码后数组属性；`result.image.source` 独立保留可读取的源波段数、dtype、颜色解释、scale/offset、NoData 和有效像素数。`rgb_bands` 仅在可确认源 RGB 波段时填写，不能确定时为空。源掩膜和透明区域仅作质量说明，不跳过推理或删除检测，`skipped_nodata_tiles` 为 0。仅 RPC/GCP、无 CRS 或无效地理参考仍返回原生像素结果，附说明并省略不可靠的地理成果。

```json
{
  "inputs": [
    {
      "path": "data/incoming/scene.tif"
    }
  ],
  "score_threshold": 0.05,
  "visualize": true
}
```

`inputs[].path` 使用 `data/...` 或 `outputs/...` 逻辑资产引用，拒绝绝对路径、根外跳转和越界符号链接。部署变量 `RS_TOOL_DEVICE` 接受 `auto|cpu|cuda:N`，自动模式优先 GPU，显式 CUDA 失败时返回错误。完整参数见 [输入 Schema](../../contracts/schemas/drnet_detect_oriented_objects.input.schema.json)。

## 输出

- `result.detections`：细类、固定父类、得分、旋转框 `bbox_cxcywha` 和闭合多边形 `polygon_pixels`。框使用原图像素、LE90 约定，角度为像素轴顺时针弧度；`label_id` 是模型本地标签标识。
- `artifacts` 中 `native_predictions` 指向 JSON 外层长度 37 的数组，每组为该原生类别的 N×6 行 `[cx,cy,width,height,angle_radians,score]`，保留原类序及行序，不受预览截断影响。结构化检测是同一数组的逐项序列化，可附加展示父类和地理几何。
- 有有效 CRS 与仿射变换时，附源 CRS 几何及 WGS84 经度、纬度 GeoJSON；无可靠地理参考时仅输出像素几何。另保存切片处理记录，并可生成 JPEG 预览。
- 默认最多预览 20 个检测，部署变量 `RS_TOOL_PREVIEW_LIMIT` 可设为 0–100；`total_count`、`returned_count`、`preview_truncated` 表示预览完整性。`artifacts` 引用完整 `predictions.json` 等成果，附字节数与 SHA-256；运行目录的 `status.json` 记录成功、失败或取消。

零检测不能直接证明目标不存在；结合 `result.image.source.valid_pixels` 与质量提示判断可观测性，保留源代码忽略掩膜时的预测。CPU/GPU 结果可能存在数值差异。

## 4.0.0 契约迁移

响应契约为 `schema_version=4.0`，维护侧模型标识为 `drnet-oriented-objects-v1`，标签集为 `aerial-object-types-v1`。检测 `label_id` 使用该标签集命名空间；训练来源仅在维护材料保留。权重、原生 37 类索引顺序、切片和数值推理沿用 3.0.0。网关错误响应也使用发布的 4.0.0 工具版本。

历史验证与边界见 [契约 3.0 记录](../../../docs/候选方法复现结果记录/contract-v3-2026-10-15/README.md)。

## 历史 3.0.0 行为迁移

取消旧版三波段 uint8 源文件限制、均值补边、NoData 跳窗及中心点过滤，恢复本地源仓库的补边、预处理和类别筛选。原实现将类别 33 同时纳入两个逆向筛选组，本版本保留这一行为，不混入旧版封装的筛选修复；展示父类仍按细类固定映射。预测数量和数值可能与 2.0.0 不同，应使用本地源码重新生成同设备基线。

本地源码 revision 与当前工作区文件摘要见 [源码快照](build-info/upstream-source.json)。正式工具不依赖 `methods/`，旧复现记录保持历史属性；原生行为的既有对照结果见 [3.0.0 验收记录](../../../docs/候选方法复现结果记录/DRNet/upstream-native-v3/README.md)。

## 维护检查

`tests/` 保存不依赖上游工作区的工具回归；公共目录校验统一使用仓库根的 `scripts/validate_benchmark_catalogs.py`。安装与原生组件重建保留在 `scripts/install.sh`、`scripts/build_mmcv.py`，部署必须携带 `.wheels/` 中锁定的 MMCV wheel。

源码一致性检查集中在 `scripts/validate_runtime.py`：先对 1×1、40×48、1100×1900 三种合成影像比较预处理张量和合并结果，再执行同设备真实影像对照，结果均写入验收报告。通过 `--method-source` 指定上游归档，`--source-python` 指定原方法环境，缺少源码会明确失败。归档目录保留 `methods/DRNet` 的尾部结构，以兼容源仓库的模块导入。

`scripts/validate_mcp.py` 提供单影像服务检查；`scripts/validate_interfaces.py` 检查带地理参考 RGBA 输入的 Python/CLI/MCP 一致性及独立迁移。统一服务的共享契约、MCP 公开接口和受管后端生命周期回归在仓库根执行：

```bash
mcp_server/.venv/bin/python -m pytest tools/contracts/tests mcp_server/tests -q
```

该命令不替代真实权重推理或模型精度验收。历史构建和测试记录见 [迁移记录](../../../docs/候选方法复现结果记录/DRNet/tool-migration/README.md)，不作为当前版本复测结果。

## 来源

- 上游实现：[54wb/DRNet](https://github.com/54wb/DRNet)，基于 OpenMMLab MMRotate；官方权重下载地址及摘要见 [权重清单](../../../RS-Weights/DRNet/manifest.json)。
- 代码来源与本地改动见 [NOTICE](NOTICE)，代码许可见 [LICENSE](LICENSE)（Apache-2.0）。
- 既有复现与 CPU/H100 验证见 [DRNet 记录](../../../docs/候选方法复现结果记录/DRNet/README.md) 和 [契约 2.0 验收记录](../../../docs/候选方法复现结果记录/MCP-v2/README.md)；工程验收不等于跨域精度达标。

当前4.0验证入口是本方法 `test_*.py` 的契约回归和本轮 Harness 前向运行。历史 `tests/acceptance`、独立部署/迁移验收脚本及其报告保留原契约和原设备条件，尚未全部迁移至4.0，不作为本轮已复跑通过的证明；本轮不进行标注对比或精度评分。
