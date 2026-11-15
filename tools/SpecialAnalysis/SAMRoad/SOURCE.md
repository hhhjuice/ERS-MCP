# SAM-Road 维护侧来源与版本

本文件仅供维护审计，不进入工具发现、公开响应或被评智能体提示。

- 上游代码：<https://github.com/htcr/sam_road>，提交 `04b67c503f120ecff2b2dc5a2041ea6d300e306a`，MIT。
- SAM 子模块：<https://github.com/htcr/segment-anything-road>。
- 权重：<https://huggingface.co/congrui/sam_road>，仓库修订 `b9adfc81f144077ec025d6b7e62fe7a5d004f789`，MIT。
  - `cityscale_vitb_512_e10.ckpt`
  - `spacenet_vitb_256_e10.ckpt`
- 骨干：<https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth>。
- 本地开发工作区：`methods/SAM-Road`；正式包只保留推理所需模型、图提取和 SAM 子集，不依赖该工作区。
- 处理数据来源：RNGDet++ 当前公开替代入口 <https://cloud.tsinghua.edu.cn/d/d32cb7d4b19046ed9a42/>。CityScale 原 Google Drive 链接已失效，不再作为部署入口。
- 原始 SpaceNet：`s3://spacenet-dataset/`；处理版布局仍以公开替代入口的 `data.zip` / `RGB_1.0_meter_full.zip` 为准。

## 维护修复记录

- 2026-11-11：修复封装运行时在裁片仅有 2–16 个节点时的邻域张量宽度不一致。按上述冻结上游 [`inferencer.py` 第 158–171 行](https://github.com/htcr/sam_road/blob/04b67c503f120ecff2b2dc5a2041ea6d300e306a/inferencer.py#L158-L171) 恢复 `MAX_NEIGHBOR_QUERIES + 1` 固定宽度查询，去除自身后将 KDTree 缺失邻居 sentinel 标为无效，并以自身索引安全补位。无效补位不进入边汇总；单节点和零节点仍可形成零边图。此修复恢复上游邻域规则，未更改权重、模型计算、阈值或请求/响应语义，契约版本保持不变。
- 回归使用真实图点提取、Rtree、SciPy KDTree 和运行时汇总，仅以轻量替身替代昂贵网络；覆盖 0/1/2/6/16/17/18 个节点、距离约束及混合裁片批次。真实权重 MCP 重跑证据由维护侧批次验收另行记录。
