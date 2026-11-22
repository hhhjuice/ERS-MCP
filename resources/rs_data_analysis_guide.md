# 遥感数据分析流程指引

本指引描述在 `everything-remote-sensing` 服务上完成一次遥感数据分析的通用流程。它不指定任何工具—任务对应关系：是否适用某个工具，始终由实际数据条件与该工具公开的用途、输入要求及限制判断。

每次分析先自主枚举本案 `data/` 中的匿名观测及必要配套文件，通过 `connect_mcp(name="everything-remote-sensing")` 连接服务并等待连接结果，再通过 `read_mcp_resource(server="everything-remote-sensing", uri=...)` 获取 `rs://catalogs/global-element-list`（全要素清单）、`rs://catalogs/task-set`（任务集）与 `rs://schemas/data-analysis-result`（数据分析结果 Schema）。本指引通过 `get_mcp_prompt(server="everything-remote-sensing", name="rs_data_analysis_guide")` 获取。文件枚举结果若被截断，应按子目录或文件模式继续检查；资源或提示词页面若返回 `truncated=true`，保持其他参数不变，以 `offset=next_offset` 续读至 `end=true`，不能只使用首页。

## 1. 输入数据类型判断

- 主动调用适用的基础工具检查工作区实际影像与原生配套文件，获取尺寸、波段、数值域、有效掩膜、地理参考等信息，并核实传感器、GSD 与质量信息是否有可靠依据。文件头探查不等于像素统计；局部窗口或显示图的范围不得冒充完整观测范围。
- 自行判断物理数据类型与观测集合；颜色显示不能替代定量观测，透明度不作为观测波段，重采样不产生新的真实细节。
- 区分非复数 SAR 观测与保留复数相位的 SAR 产品；非复数 SAR 需记录幅度或功率、定标量、线性或 dB 编码及处理级别，复数产品不得冒充幅度或功率图。
- 头文件声明不等于已验证的标定，不因数值范围推断反射率；无法确认的采集时间或处理历史保持未知，不得臆测。

### 保存输入基础属性

最终 `input` 直接保存主资产 `asset` 和基础属性。每个属性均须出现，未知用 `null`；数值不得写成解释性语句。所有属性描述实际输入主资产的完整范围，窗口、显示拉伸或派生图不能代替原始输入。

以下仅示意结构，数值须由本次实际观测确定：

```json
{
  "asset": "data/observation.tif",
  "physical_type": "optical_rgb",
  "format": "GTiff",
  "companion_files": [],
  "width": 1024,
  "height": 768,
  "stored_band_count": 3,
  "observed_band_count": 3,
  "band_semantics": ["red", "green", "blue"],
  "wavelengths": null,
  "dtype": "uint8",
  "value_range": null,
  "physical_quantity": null,
  "unit": null,
  "scale": [1, 1, 1],
  "offset": [0, 0, 0],
  "nodata": [null, null, null],
  "valid_mask": "none",
  "observation_state": null,
  "grid": null,
  "resolution": null,
  "crs": "none",
  "georeference": "none"
}
```

- `format` 使用大小写敏感的实际驱动格式标识，例如 `PNG/JPEG/GTiff/ENVI/BMP/GIF/WEBP/JP2OpenJPEG/HDF5/netCDF/NPY/NPZ`；其他格式保留原生驱动标识，不按扩展名猜测。`dtype` 使用小写 NumPy 存储类型名称，如 `bool/uint8/int8/uint16/int16/uint32/int32/uint64/int64/float16/float32/float64/complex64/complex128`，不带字节序前缀，不使用 `Byte/Float32` 等别名。
- 观测波段排除 alpha。语义、scale、offset、NoData 数组按存储通道排序；波长数组按观测波段排序，单位为纳米。
- `value_range` 是整景有效观测波段存储值的最小值与最大值；未完成整景判断就保留未知。
- `companion_files=[]` 表示确认没有配套文件；路径仅使用本案 `data/...`，不重复主资产。NoData 外层 `null` 表示未知，数组内 `null` 表示该波段未声明 NoData。
- `valid_mask` 描述掩膜声明类型，`observation_state` 描述数值有效范围；两者不能替代云、遮挡、传感器质量或正常背景判断。
- `grid` 为原生仿射系数 `[a,b,c,d,e,f]`，`resolution` 为 `{x,y,unit}`，单位保留 `metre/degree/pixel`；默认单位仿射不证明地理参考。`crs="none"` 表示确认未声明 CRS，未知填 `null`；定位可靠性使用 `none/unverified/verified`。
- 首份 partial 草稿可以把尚未确认的属性全部设为 `null`，随后更新。

## 2. 全要素提取

- 按全要素清单与任务集逐一检查可观测内容，将可确认的要素用目录概念、观测状态、对象数量、对象位置和原生成果引用记录。每个对象分配本次提交内唯一的 ID；对象 ID 由你自行命名。
- 对象几何使用原始主影像像素坐标，字段为 `type/coordinates/frame/unit`，固定 `frame="source_pixel", unit="pixel"`。`point` 坐标为 `[x,y]`；`line` 为两个端点 `[[x1,y1],[x2,y2]]`；`polygon` 为至少三个顶点的平面数组；`multipolygon` 为多个这种顶点数组。这里 polygon 不使用额外的 GeoJSON 环层级。窗口或裁片坐标须回映至原图。无法定位的预测对象可填 `geometry=null`，仍计入 `count`。
- 在预算内尽量覆盖完整影像；影像过大时分区观察并检查各区域。工具生成的显示图可通过 `read_image` 查看，不支持直接查看的文件应先取得合适的显示成果。
- 相同实体在不同窗口和分类层级间去重；属性、部件、损伤与变化不能重复计为新实体。

## 3. 细粒度任务规划

- 基于已观察要素与物理条件规划细粒度分析任务，先记录计划，随证据更新。每条对象任务的 `target_object_id` 指向一个 `elements[].objects[].id`；同一任务用于多个对象时分别记录。整景任务显式填写 `target_object_id=null`，仅表示整幅主影像，不能表示对象未知或省略目标。
- 层级类别识别引用包含实际类别、父类或词表信息的分类或检测原生成果。类别路径只采用可读取资料或实际结果提供的父子分类关系；部件关系不能代替父子类别，不补全未经支持的层级。
- 按最深可信概念记录；不能确认类别时 `element_id` 可为 null。证据不足时明确标注，不用生成内容充当观测真值。
- 如实区分独立推理与固定映射，不虚构逐层分数或拒识能力。

## 4. 工具选择与执行

- 完成服务连接后，依据返回的工具目录和系统注入的实际工具 Schema 选择调用，无需调用独立枚举接口。是否适用始终依据各工具实际能力、物理输入要求与限制判断，本服务不提供路由。
- 模型或配置发现不等于执行推理；如工具提供此类接口，按需要检查其公开配置、输入约束和设备能力，并核实实际执行响应。已发现工具不证明所需权重或运行条件已经满足。
- 检查完整响应与成果文件，必要时复核定位、原图坐标回映与数值一致性；工具摘要可能被截断，预览数量不能当作完整数量。
- 执行失败、取消与空结果分开记录；失败不得包装为成功空结果。

## 5. 结果汇总

- 严格遵循上述数据分析结果 Schema。取得首批真实证据后，尽早使用 `write_file` 将如实反映当前进展的 `partial` 初稿写入 `outputs/forward-result.json`；取得新成果或发现错误后更新该文件。
- 使用 `structured-input-v3`，顶层只填写 `status`、`input`、`elements` 和 `tasks`。每个要素分组填写唯一 `id`、目录概念 `element_id`、观测状态 `state`、`artifacts`、`count` 和 `objects`。每个对象填写 `id/geometry`；`count` 必须等于对象数组长度，`state=observed` 时至少一个对象，其他状态使用 `count=0, objects=[]`。每个任务填写 `task_id`、`target_object_id`、`status` 与 `artifacts`。目标须引用对象 ID，不能引用分组 ID 或目录概念 ID；整景目标显式为 `null`，不可缺键。
- 要素和任务的 `artifacts` 均为逻辑资产路径字符串数组，例如 `["outputs/result.json"]`，允许空数组；引用必须对应实际存在的 `data/...` 输入或 `outputs/...` 成果。不得使用绝对路径或 `repo/...` 作为提交中的资产引用。
- Schema 未定义的物理依据、处理历史、限制和未完成原因，可另存为实际的 `outputs/...` 补充成果，由相关要素或任务的 `artifacts` 引用，并在最终答复中说明；不要向提交添加未定义字段。
- 如实选择状态，区分未观察、未发现候选、证据不足、不可观测、不适用、未执行和执行失败。
- 不得用伪造、宿主补写或无实际分析的空壳冒充完成。完成前回读实际文件，给出简明完成情况和成果入口。
- 只做当前观测的一次自主分析，不计算精度、完整率或评分，不寻找标注或标准答案，也不追加询问。为最终保存和结束答复留出余量；剩余资源不足时停止扩展分析，如实保存当前成果、未完成部分及原因。

## 证据纪律（附）

- 零检测不证明不存在；分数未经校准不解释为概率；闭集分类不等于身份验证或开放集拒识。
- 执行成功不等于结果正确；预览不等于完整成果；同 shape 不等于同网格。
- 无可靠地理参考时只输出像素域几何与单位，不伪造米制或地理坐标。
- 连续背景偏离分数不自动等同于已经验证的异常对象。
