# TornadoNet 维护侧来源

- 代码：<https://github.com/crumeike/TornadoNet>，MIT。
- 数据：<https://huggingface.co/datasets/crumeike/tornadonet-datasets>，ungated，CC-BY-4.0；3,333 张街景图、8,890 个建筑实例。
- 权重：<https://huggingface.co/crumeike/tornadonet-checkpoints> 的 `tornadonet-rtdetr-l-ordinal-psi0.5-k1/best.pt`，66,304,502 B，SHA-256 `7b5665048683fbf2080d5be3cf2c971031acbba1f72891b5c854bb5db94140ae`。
- 本地权重：`RS-Weights/TornadoNet/tornadonet_rtdetr_l_ordinal_best.pt`。
- 本地数据：`RS-Dataset/data/tornadonet/TornadoNet`。
- 类别顺序：DS1-Slight、DS2-Moderate、DS3-Extensive、DS4-Complete、DS0-Undamaged；工具另行输出 0–4 的 damage_level。
- 预处理：RGB 解码，896×896 推理尺寸。
- 科学边界：街景二维框检测与可见损伤类型；不输出建筑 footprint，不代替结构鉴定。
