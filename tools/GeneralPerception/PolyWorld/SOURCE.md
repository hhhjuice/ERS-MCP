# PolyWorld 维护侧来源与版本

本文件供维护审计，不进入 MCP 发现、公开响应或被评智能体输入。

- 上游：<https://github.com/zorzi-s/PolyWorldPretrainedNetwork>，commit `cc3d3ea43750b2085bc71a7e62889526d853b624`，论文 <https://arxiv.org/abs/2111.15491>。
- 保留上游 `LICENSE` 原文；包含署名要求和学术用途限制，分发与商业部署需另行核对授权。
- 原预训练标签来源 CrowdAI Mapping Challenge；来源目录仅供维护审计，不是正式输入契约。
- 模型标识 `polyworld-building-outline-single-v1`，推理版本 `single-image-train-bn-reset-1.0.0`，预处理版本 `rgb320-single-image-v1`。
- 与历史复现的区别：每次只前向一张影像，保持 `.train()`；每张推理前及结束后恢复加载时的 BatchNorm buffers；删除尾批合并，不再把不同影像用于同一批统计。新版本不能沿用历史 batch=6 精度。
- 上游模块的 CUDA 硬编码已参数化，包内导入调整；缩放、归一化、顶点匹配及 300 空间解码保持上游算法。公开坐标按宽高回映，不舍入；原生退化闭合环保留并标注质量。

| 组件角色 | 上游文件名 | 部署文件名 |
|---|---|---|
| backbone | `polyworld_backbone` | `RS-Weights/PolyWorld/backbone.pt` |
| segmentation_head | `polyworld_seg_head` | `RS-Weights/PolyWorld/vertex_head.pt` |
| matching | `polyworld_matching` | `RS-Weights/PolyWorld/matching.pt` |

部署路径相对于仓库根，精确字节数及 SHA-256 以 [集中权重清单](../../../RS-Weights/PolyWorld/manifest.json) 为准。文件由部署阶段准备，不提交大型二进制；推理既不读取 `methods/`，也不查找开发归档或自动下载。

公共目录 4.0.0 移除旧建筑轮廓相关任务 T12 后，维护注册表已清理对应任务引用，工具继续提供二维建筑候选轮廓，不自动改挂其他任务。该历史 T12 与目录 6.0.0 的 T12（对象空间关系/场景图）含义不同。没有原生实例置信度、可靠孔洞恢复或完整实例分割任务成果。当前映射以维护注册表为准，旧目录调整见 [4.0.0 迁移记录](../../../docs/benchmark构建方法/benchmark-catalog-migration-2026-10-20.md)，当前编号见[6.0.0 调整记录](../../../docs/benchmark构建方法/rs-benchmark-tool-dataset-task-element-map-2026-11-11.md#七-2026-11-12-任务编号调整)。
