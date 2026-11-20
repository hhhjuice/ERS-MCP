# Prithvi-EO-2.0 维护侧来源与版本

本文件仅供维护审计，不进入工具发现、公开响应或被评智能体提示。

- 框架：<https://github.com/torchgeo/terratorch>，运行时锁定 PyPI `terratorch==0.99.8`，Apache-2.0。
- 洪水权重：<https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11>，修订 `91ce9d38086a80b078a192b374df758b8855b732`，Apache-2.0。
- 火烧权重：<https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars>，修订 `a3f2c410e45b8ac7417976614528a872f024d831`，Apache-2.0。
- 洪水数据：Sen1Floods11 公开 GCS 桶 `gs://sen1floods11`，当前手工标注子集位于 `v1.1/data/flood_events/HandLabeled/`。
- 火烧数据：<https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars>，修订 `1864285e25010d346a842e4f068b1a1d4248ed6d`，CC-BY-4.0。
- 本地开发数据：`RS-Dataset/data/prithvi/`。模型仓库示例瓦片只用于设备/链路验收，不承担精度结论。
- 兼容性：TerraTorch 0.99.8 要求 `segmentation-models-pytorch==0.4.0`；0.5 及以上改变了 U-Net 解码器参数，会破坏官方火烧配置。
