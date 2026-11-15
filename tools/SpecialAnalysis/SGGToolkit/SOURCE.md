# SGG-ToolKit 维护侧来源与版本

本文件供维护审计，不进入 MCP 发现、公开响应或被评智能体输入。

- 上游：<https://github.com/Zhuzi24/SGG-ToolKit>，本地复现工作区 `methods/SGG-ToolKit`（上游 HEAD `a58e2d5`，工作树干净），论文 <https://arxiv.org/abs/2406.09410>（STAR 数据集与 RPCM/CAC 方法）。
- 许可证：上游 README 徽章标注 Apache-2.0，但仓库未附 LICENSE 文件；再分发前需与作者核对。

## 供应商化范围

- `maskrcnn_benchmark/`：上游代码拷贝，含 RPCM 关系头。上游随库的两个 55KB PPG 剪枝自编码器先验 `best_model_HBB.pth` / `best_model_OBB.pth` 在 2026-11-11 验收中补录到集中权重清单；其值与固定上游提交 `a58e2d5` 的文件逐字节相同，加载路径改为经共享解析器核验并注入 `cfg.OUTPUT_DIR` 的中央方法目录，不再从 Python 源码目录读权重。
- `lib_mmdet/`：上游拷贝；上游 INSTALL 要求以其替换安装的 mmdet 2.26（HBB SGG 路径）。
- `configs/`、`scripts/`（上游 `Scripts/` 参考命令）、`UPSTREAM_README.md`、`METRICS.md`。
- 未拷贝：`mmrote_RS`（OBB 路径 mmrotate 分支）、`mmdetection_RS`、`csrc_backup`、`demo`、`docker`、`Setup.ipynb`、训练数据与 STAR 标注。

## 引擎环境（0.2.0 已构建）与部署适配 diff

引擎栈：uv 托管 CPython 3.10、torch 2.0.0+cu118、本地构建 mmcv-full 1.7.2（CUDA 11.8 工具链、sm_90+PTX、gcc-11，构建脚本 `scripts/build_mmcv.py`，版本记录 `build-info/mmcv-build.json`）、mmdet 2.28.2（PyPI，运行时经 `sys.path` 优先加载包内 `lib_mmdet`）、编译版 `maskrcnn_benchmark._C`（torch 2.0 移植补丁见下）。SOURCE.md 原计划的 torch 1.13.1+cu117 适配未采用：mmcv 官方预编译轮子不含 sm_90，H100 需本地编译，故与 DRNet 工具一致选择 torch 2.0.0+cu118 配方。

对上游 vendored 源码的最小适配（均已就地修改并在此登记）：

1. `maskrcnn_benchmark/csrc`：`AT_CHECK`→`TORCH_CHECK`；THC 辅助（`THCudaCheck`/`THCCeilDiv`/`THCudaMalloc`/`THCudaFree`/THC 头文件）替换为 ATen/c10 等价（`AT_CUDA_CHECK`、`at::ceil_div`、`CUDACachingAllocator`、`ATen/cuda/Atomic.cuh`）；`Tensor::data<T>()`→`data_ptr<T>()`；`.type().is_cuda()`→`.is_cuda()`。新增 `maskrcnn_benchmark/setup.py`（上游仓库根构建文件未拷贝，按其结构重建，`packages=[]` 仅构建扩展）。
2. `apex/`：新增最小推理 shim（`amp.float_function` 恒等装饰器）；上游仅训练用 AMP，冻结 fp32 推理不受影响。
3. `maskrcnn_benchmark/modeling/roi_heads/relation_head/sema_filter.py`：`SF_list.json` 张量索引补 `device=heads.device`（torch 2.0 设备检查）。该过滤器在本 profile 经 `Sema_F False` 关闭。
4. `lib_mmdet/mmdet/models/detectors/faster_rcnn.py`：删除对不存在模块 `two_stage_RS_HBB_small` 的未使用 import（上游自身副本亦无此行）。
5. 权重加载：发布检查点先于 vendored 代码把两个 PPG 自编码器命名为 `CF/CF_HBB`，`sgg_tool/runtime.py` 加载时重映射为 `PPG/PPG_HBB`（其权重独立来自包内 `best_model_HBB.pth`，重映射保证训练版加载）。
6. 数据管线：上游 `VGDataset` 强依赖 STAR HDF5 真值；`sgg_tool/runtime.py` 以一个内缩 1/8 的全图哑元框直接驱动 vendored 管线（该框同时提供上游 batch() 所需的 resize 比例因子），统计先验由集中部署的冻结缓存承载（`Sema_F False`/`PREDICT_USE_BIAS False` profile 下先验数值不参与推理）。
7. 设备：上游前向遍布 `.cuda()` 硬编码；工具层面以 `CUDA_VISIBLE_DEVICES` 把请求 GPU 映射为进程内 cuda:0，CPU 请求返回结构化 `DEVICE_UNAVAILABLE`（记录为部署限制，不改写上游数值路径）。
8. 2026-11-11：配置所需的本地词向量缺失时提前返回部署错误，阻断上游 urllib 下载回退；从已校验归档准备 200d/300d 向量并记录派生哈希。两份遗漏的原始剪枝先验纳入清单并按原值加载，未改变自编码器、主模型或前向计算。首次失败、迁移回归及修复后真实 MCP 推理证据见维护侧验收记录。

未完成边界（后续验收项）：

- 与上游 py3.8/torch 1.7.1 环境的同设备 SGDet 数值对照（上游 conda 环境未在本机复建）。
- 48 对象类 / 58 关系类语义词表的验收审核（当前公开输出为位置占位；上游 48 类名单已随检查点 meta 进入统计缓存）。
- PredCls/SGCls（给定真值框/类别）诊断轨未封装。

## 权重（集中部署）

| 组件角色 | 部署文件名 | 来源 |
| --- | --- | --- |
| checkpoint-sgg-hbb | `weights/rpcm_hbb_sgdet.pth` | HF `Zhuzi24/STAR_OBJ_REL_WEIGHTS` 的 HBB RPCM SGDet 检查点 |
| detector-hbb | `weights/hbb_swin_l_obd.pth` | 同仓库 `Pretrained_Obj/HBB_swin_L_OBD.pth`（Swin-L 检测器） |
| glove-embeddings | `weights/glove.6B.200d.zip`（解压至 `weights/glove/`） | 同仓库 glove.zip |
| pruning-autoencoder-hbb | `RS-Weights/SGGToolkit/best_model_HBB.pth` | 上游 `a58e2d5` 随库文件，SHA-256 `4a5a7e6ec1a7126dc3d5e9e7083615fac0cd21c82349e8719433e383d24be1b9` |
| pruning-autoencoder-obb | `RS-Weights/SGGToolkit/best_model_OBB.pth` | 上游 `a58e2d5` 随库文件，SHA-256 `c2607bdce81cb2c4c5ea782be3d0a32441e26a5156f974bc1c8e7325938007e0` |

权重未部署：`weights/manifest.json` 由 `scripts/deploy.py` 部署时生成；推理每次调用严格校验。

## 维护侧任务支持（登记前的维护结论）

T12（对象空间关系/场景图）候选：SGDet 模式影像端到端三元组；PredCls/SGCls（给定框/类别）属诊断轨未封装；58 关系词表为特定场景体系，先验关系不等于影像证据。该任务已随本包验收登记进公共任务目录，工具-任务映射与部分支持边界记录于 registry.json（partial：opaque 词表、未校准分数）。目录 5.5.0 及此前登记编号为 T14；2026-11-12 随目录 6.0.0 调整为 T12。
