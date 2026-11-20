# MSTAR SCA-CoNet 维护侧来源

- 代码：<https://github.com/zhenbiny/MSTAR-Radar-Target-Recognition>，MIT。
- 权重：`artifacts/checkpoints/sca_conet_best.pth`，2,270,073 B，SHA-256 `d9f18b7053785536132176ce5263a5389ab70f23274396612d2e119d4c80f130`。
- 数据：MSTAR-SOC 十类切片，2,747 训练样本、2,425 测试样本；本地路径 `RS-Dataset/data/mstar_sca_conet/MSTAR-SOC`。
- 本地权重：`RS-Weights/MSTAR-SCA-CoNet/best.pth`。
- 类别顺序取排序后的目录名：2S1、BMP2、BRDM_2、BTR70、BTR_60、D7、T62、T72、ZIL131、ZSU_23_4。
- 预处理：Pillow 灰度转换、128×128 双线性缩放、除以 255。模型不包含训练或自动下载逻辑。
- 科学边界：SAR 目标切片闭集分类；不代表整景检测、真实目标身份确认或跨传感器泛化。
