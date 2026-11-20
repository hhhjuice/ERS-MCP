# Damage-TriageFormer 维护侧来源

- 工具 1.1.0：新增与原图逻辑引用严格绑定的 BasicOperations GeometryLayer/1.0 像素层支持，像素几何完整导出为带 frame 的 JSON。缺失的 CRS/affine 不补造；地理图层仍要求真实 CRS。任意输入属性与 source_ids 不写入预测产物。
- 模型仍为 `damagetriage-crop-dinov3-vitl16-v1` / `1.0.0`，权重、裁片上下文、最小面积与引擎预处理不变。维护侧来源与损伤真值不能作为自主输入；新接口的实际 MCP 推理验收独立于轻量测试记录。

- 代码：<https://github.com/YimingXiao98/Damage-TriageFormer>，修订 `ec61370037c1432203d4ad471f3990c514f93b44`，MIT。
- 权重：<https://huggingface.co/Ymx1025/DamageTriageFormer-model>，`best.pth`，1,212,667,437 B，SHA-256 `49761e951f52d7ee14eaf9f7f4e4d8a81e5daaaee04d285dd55004076bcf9430`，CC-BY-NC-4.0。
- 数据：<https://huggingface.co/datasets/Ymx1025/DamageTriage-Bench>，7,472 个 1024×1024 灾后影像和损伤掩膜，CC-BY-NC-4.0。
- DINOv3 ViT-L/16 架构配置：<https://huggingface.co/xycheni/facebook-dinov3-vitl16-pretrain-lvd1689m/blob/main/config.json>；官方基础权重仓库人工审批门控（`gated=manual`），正式推理不加载基础权重，只加载本地完整微调 checkpoint。
