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
- PredCls/SGCls（给定真值框/类别）诊断轨未封装。

## HBB SGDet 的类别编号

`sgg-rpcm-hbb-sgdet-v1` 使用 STAR 作者标注归档中的 `STAR-SGG-dicts-with-attri.json`。本地归档的 SHA-256 与作者发布的 `eb6f78ad3db29a4d98c5645267f2885113f12208a12d753f3324369cdd626f9c` 一致。词表中的 `en` 逐项保留原字典的字符串，`zh` 为本仓库翻译。两组正反向映射分别覆盖对象 1–48、谓词 1–58。[STAR 标注归档](https://huggingface.co/datasets/Zhuzi24/STAR/blob/7b746149c67c0c0ba36c0309f7344452dcdd2b9c/STAR_SGG_Annotation.zip) · [权重、字典指纹和全部词条](star_hbb_classes.json)

- 静态读取本地 RPCM 和 Swin-L 两个检查点的 `data.pkl`，两份 `meta.CLASSES` 的 48 个前景类均逐位匹配 STAR 的 `idx_to_label[1..48]`。HBB 引擎用 `pos_HBB = [48, 0, …, 47]` 将检测器末列的背景移到第 0 列，关系后处理输出的 `pred_labels` 已使用 STAR 编号。公开结果中的 `class-NN` 直接取此标签。[HBB 引擎](maskrcnn_benchmark/modeling/detector/two_stage_RS_HBB.py) · [输出编码](sgg_tool/runtime.py)
- 训练配置选用 `STAR_with_attribute_train`。加载器给背景分配 0，并按 `predicate_to_idx` 的数值排列谓词。RPCM 检查点中 `rel_embed.weight` 有 59 行，包含背景。后处理保留关系类别列序，工具逐行取 `pred_rel_scores[:, 1:]` 中最高分的列索引，再加 1 得到 `predicate-NN` 的编号。部署缓存里的 `predicate-01` 至 `predicate-58` 是占位文本。[训练配置](configs/e2e_relation_X_101_32_8_FPN_1x_trans_base.yaml) · [数据集路径](maskrcnn_benchmark/config/paths_catalog.py) · [字典加载](maskrcnn_benchmark/data/datasets/visual_genome.py) · [关系后处理](maskrcnn_benchmark/modeling/roi_heads/relation_head/inference.py)
- 上游辅助函数 `get_semantic_diversity` 的 `pred2idx` 在 32–41、56–58 采用另一顺序。当前 RPCM 用训练好的 `rel_embed.weight` 的行生成谓词得分列。按上游 `rel_vectors` 和 GloVe 300 维向量从标注字典重建各项初始嵌入，与检查点同编号前景行的余弦相似度均高于 0.9974。`parallelly` 与 `isolatedly` 在 GloVe 中缺词，1/2 和 12/13 两组各自共享初始向量，其确切编号可由标注字典和有向三元组核对。[辅助函数](maskrcnn_benchmark/modeling/roi_heads/relation_head/utils_prototype.py) · [词向量初始化](maskrcnn_benchmark/modeling/roi_heads/relation_head/utils_motifs.py) · [RPCM 输出](maskrcnn_benchmark/modeling/roi_heads/relation_head/roi_relation_predictors.py)
- 用原字典解码 `STAR-SGG-with-attri.h5` 的对象标签、谓词和有序对象对，再与同包 `STAR_relationships_v1.json` 的主体名称、谓词、客体名称逐行核对。1,273 张影像的 401,366 条关系全部一致，覆盖 58 个谓词。首条记录由对象类 1 指向对象类 8，谓词 1 对应 `ship → parallelly docked at → dock`。

## 权重（集中部署）

| 组件角色 | 部署文件名 | 来源 |
| --- | --- | --- |
| checkpoint-sgg-hbb | `RS-Weights/SGGToolkit/rpcm_hbb_sgdet.pth` | HF `Zhuzi24/STAR_OBJ_REL_WEIGHTS` 的 `LHBB_RPCM_SGDet.pth` |
| detector-hbb | `RS-Weights/SGGToolkit/hbb_swin_l_obd.pth` | 同仓库 `HBB_swin_L_OBD.pth`（Swin-L 检测器） |
| glove-embeddings | `RS-Weights/SGGToolkit/glove.6B.200d.zip` | 同仓库 `glove.zip`，本地 300 维核验使用 `RS-Weights/SGGToolkit/glove/glove.6B.300d.pt` |
| pruning-autoencoder-hbb | `RS-Weights/SGGToolkit/best_model_HBB.pth` | 上游 `a58e2d5` 随库文件，SHA-256 `4a5a7e6ec1a7126dc3d5e9e7083615fac0cd21c82349e8719433e383d24be1b9` |
| pruning-autoencoder-obb | `RS-Weights/SGGToolkit/best_model_OBB.pth` | 上游 `a58e2d5` 随库文件，SHA-256 `c2607bdce81cb2c4c5ea782be3d0a32441e26a5156f974bc1c8e7325938007e0` |

本次核验的 RPCM 与 Swin-L 检查点 SHA-256 均与集中部署清单和作者权重仓库的文件指纹一致。[部署清单](../../../RS-Weights/SGGToolkit/manifest.json) · [上游权重](https://huggingface.co/Zhuzi24/STAR_OBJ_REL_WEIGHTS/tree/fd8ba0c2b80054d12e834c2e0031b13a84696ea6)

## 维护侧任务支持（登记前的维护结论）

T12（对象空间关系/场景图）采用 SGDet 模式从影像预测三元组。公共接口保留位置编号，已核验的 HBB SGDet 模型可通过本包词表解读。联合分数未经校准，预测的关系仍需结合影像核对。工具登记在公共任务目录中，`registry.json` 记录部分支持的边界。目录 5.5.0 及此前登记编号为 T14，2026-11-12 随目录 6.0.0 调整为 T12。
