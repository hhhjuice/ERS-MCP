# HiFRD-SegFormer 维护侧来源

- 代码：<https://github.com/xfxzwyzwy/HiFRD-Segformer>；仓库当前无独立 LICENSE 文件。
- 权重：GitHub Release `v1.0.0` 的 `model_hierarchical_decoder_seed2024.zip`，包含 fold0–fold4 五个 checkpoint。
- 数据：GitHub Release `v1.0.0` 的 `hifrd_samples.zip`，Training samples and masks，约 718 MB；上游明确未发布全部原始遥感大图。
- 本地权重：`RS-Weights/HiFRD-SegFormer/fold0.pt` 至 `fold4.pt`。
- 本地数据：`RS-Dataset/data/hifrd_segformer/`。
- 类别：背景、已安装光伏屋顶、金属坡屋顶、非金属平屋顶。
- 预处理：RGB → ImageNet 标准化；512×512 窗口，256 像素重叠；五折概率平均。
- 科学边界：像素级可见外观分类，不输出屋顶实例、建筑轮廓或经验证的建筑材料；原论文的行政面积统计不作为工具精度声明。
- 许可是当前正式注册前的主要阻断项：上游代码/数据/权重未声明许可证。
