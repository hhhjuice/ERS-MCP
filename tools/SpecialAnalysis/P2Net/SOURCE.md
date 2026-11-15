# 来源与迁移说明（维护侧）

- 方法：P²Net / Push-and-Pull Network，Contrastive Learning for Fine-grained Ship Classification in Remote Sensing Images，TGRS 2022。
- 上游：https://github.com/WindVChen/Push-and-Pull-Network
- 源码提交：`951abf903b3e1515d4e6d4754e0dc8106a00822d`。
- `p2net_tool/model.py` 保留上游 `utils/PPNetBulider.py` 模型实现；`preprocessing.py` 提取上游 `customResize`，移除训练增强与数据划分导入。
- 源代码采用上游 MIT 许可，版权声明见本目录 `LICENSE`。该代码许可不替代数据及权重各自的来源条款。
- 四组权重从本地已复现的官方 checkpoint 归档复制；契约 3.0 使用语义化部署文件名，字节和 SHA-256 不变。原文件名、来源及原始清单保存在 [迁移元数据](../../../docs/候选方法复现结果记录/contract-v3-2026-10-15/source-metadata/p2net-migration.json) 与同目录的 `P2Net/` 快照，正式运行不读取这些维护资料。
- 类别表来自已核对的作者 ImageFolder 划分，与历史复现结果 `class_to_idx` 一致。FGSC-23 原始目录仅含数字，公共词表按该固定顺序使用匿名类别名并声明语义未核实；FGSCR-42 公共词表仅去掉编号前缀，不改类别对应关系。原目录拼写与映射保留在维护资料。
- 迁移增加独立推理核心、设备校验、单模型缓存、CLI、MCP、Python 接口及回归评测；固定 FP32 和原双视图前向行为。
- 模型安装保留已验证的 CUDA 12.4 依赖组合，MCP 固定为官方 Python SDK 2.3.0。uv 将环境重新建立在工具目录，未直接搬运带旧绝对路径的虚拟环境。

正式推理入口为本工具。原方法仓库及历史 CPU/GPU 结果保留为溯源档案。
