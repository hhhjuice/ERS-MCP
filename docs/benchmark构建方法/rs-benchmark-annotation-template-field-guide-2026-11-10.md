# RS-BenchMark 标注模板字段说明

日期：2026-11-10；修订：2026-11-11。当前版本为 `rs-dataset-annotation/3.1`，配套 `structured-input-v3` 与 `rs-eval-1.1`。以仓库 [template.json](../../scripts/rs_evaluation/annotation_templates/template.json)、[schema.json](../../scripts/rs_evaluation/annotation_templates/schema.json) 为规范；本机 RS-Dataset 中的模板必须通过显式迁移同步，不能假定已经升级。

标注只供维护侧使用。计分内容仅 `input/elements/tasks`；不设置审核状态或替代状态，不从人员和时间推导计分资格。结构验证不证明已经标全或科学正确，来源标注仍需核实；参考和工具映射不能进入被评 Agent 的输入、工具发现或公共目录。

## 1. 顶层字段

| 字段 | 类型／取值 | 含义 |
| --- | --- | --- |
| `schema_version` | 固定 `rs-dataset-annotation/3.1` | 标注契约版本。 |
| `sample_id` | 非空字符串 | 维护样本身份，与清单一致。 |
| `package_id` | `pkg_` 加32位小写十六进制 | 连接匿名运行案例与样本的稳定包身份，不可重建猜测。 |
| `input` | 对象 | 实际待评主资产的 asset 加完整22项属性，其中仅8项进入D0。 |
| `elements` | 数组，草稿允许null | 按公共概念分组的对象，提供D1及任务目标。 |
| `tasks` | 数组，草稿允许null | 唯一任务对象组合，提供D2必需任务和算法清单。 |
| `provenance` | 对象 | 原始资产、哈希、完整元数据、来源报告及观测组。 |
| `review` | 对象 | 编制者、核验者、时间与许可，仅溯源。 |

旧版 coverage、task_opportunities、task_annotations、细类词表和父对象关系不进入3.0计分结构；旧原始资料保留维护归档，必要来源证据可存provenance.source_annotations，不在评分时补真值。

## 2. input：实际输入和22项属性

`input` 与公开结果同结构，各键均显式保存，未知按字段定义填null。asset用于绑定，不计分。属性描述完整实际待评资产，不能拿裁片或显示图代替；本版每案一份主影像及必要配套，多主观测不能任意挑一幅。

| 字段 | 类型／取值 | 含义与规则 | 进入D0 |
| --- | --- | --- | --- |
| `asset` | `data/...`逻辑引用 | 实际主观测，不能是绝对路径或根外跳转。 | 否 |
| `physical_type` | 四枚举或null | optical_rgb、optical_multispectral、sar_detected、sar_complex。光谱型不另设高光谱枚举。 | 是 |
| `format` | 非空无空白标识或null | 大小写敏感实际驱动名，如PNG/JPEG/GTiff/ENVI；不能按扩展名猜测。 | 是 |
| `companion_files` | 唯一data逻辑引用数组或null | 必要原生配套文件，排除主资产；[]表示确认没有。 | 否 |
| `width` | 正整数或null | 完整主影像列数，布尔值/数字字符串不算整数。 | 是 |
| `height` | 正整数或null | 完整主影像行数。 | 是 |
| `stored_band_count` | 正整数或null | 存储通道数，包含存在的alpha。 | 是 |
| `observed_band_count` | 正整数或null | 排除alpha的观测波段数，不得超过存储通道数。 | 是 |
| `band_semantics` | 按存储顺序的标识/null数组，或null | 每存储通道一个语义；未知通道可用内层null。 | 否 |
| `wavelengths` | 正数数组或null | 每观测波段一个波长，单位纳米，不含alpha。 | 否 |
| `dtype` | 规范存储类型标识或null | 小写NumPy名，如uint8/float32/complex64，无字节序前缀。 | 是 |
| `value_range` | `[min,max]`或null | 整幅有效观测波段实际存储值域，非理论dtype范围、非显示拉伸。 | 否 |
| `physical_quantity` | 标识或null | 有证据的物理量，不根据数值范围臆测反射率。 | 否 |
| `unit` | 标识或null | 物理量单位，不能确认时null。 | 否 |
| `scale` | 数组或null | 按存储通道排列的scale。 | 否 |
| `offset` | 数组或null | 按存储通道排列的offset。 | 否 |
| `nodata` | 按通道的数值/null/特殊字符串数组，或null | 外层null为未知，内层null为该通道未声明；非有限声明写NaN/Infinity/-Infinity字符串。 | 否 |
| `valid_mask` | none/alpha/nodata/internal/external/mixed或null | 输入的掩膜声明类型；不是维护NPY文件引用，也不是目标掩膜。 | 是 |
| `observation_state` | all_valid/partially_valid/no_valid_pixels或null | 数值有效性，不能代替云、遮挡或正常背景判断。 | 否 |
| `grid` | 6数值数组或null | `[a,b,c,d,e,f]`，x=a×列+b×行+c，y=d×列+e×行+f；无声明不填默认单位仿射。 | 否 |
| `resolution` | `{x,y,unit}`或null | x/y为正数，unit为metre/degree/pixel，角度间距不等于米制GSD。 | 否 |
| `crs` | 规范标识或null | 如EPSG:32650；none表示确认无声明，null表示未知。 | 否 |
| `georeference` | none/unverified/verified或null | 地理定位可靠性；CRS声明本身不证明已验证。 | 否 |

format规范示例还包括BMP/GIF/WEBP/JP2OpenJPEG/HDF5/netCDF/NPY/NPZ；其他格式保留原生驱动拼写。dtype规范名包括bool、uint8/int8、uint16/int16、uint32/int32、uint64/int64、float16/float32/float64、complex64/complex128；不使用Byte/Float32等别名归一化。类型和交叉约束以公开Schema及标注校验器为准。

D0固定分母8，字符串与枚举精确比较，整数不接受布尔值或数字字符串；显式参考null与预测null匹配，缺键不同。参考缺键是维护错误，不能删分母。其余14项保留但不计分，未知、遗漏或错误只进入契约/流程诊断，不单独使D3错误。详见[D0说明](../../scripts/rs_evaluation/D0.md)。

## 3. elements：概念分组和对象

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `element_id` | 公共概念ID | 如ship/building，每个概念一组。它不再表示实例身份。 |
| `count` | 非负整数 | 必须恰好等于objects长度，不能用大致数量或布尔值。 |
| `objects` | 数组 | 该概念的对象集合。 |
| `objects[].id` | 非空字符串 | 样本内全局唯一对象身份，供tasks目标引用。 |
| `objects[].geometry` | 几何，草稿允许null | 原始实际输入主影像像素域的位置；正式冻结要求有效且可匹配，不能用修复后猜测几何替代来源。 |

```json
{"element_id":"ship","count":1,"objects":[{"id":"ship_1","geometry":{"type":"point","coordinates":[12,18],"frame":"source_pixel","unit":"pixel"}}]}
```

预测对象ID由Agent自行命名，与标注ID属于独立命名空间。D1只有概念相同且位置匹配才算TP，并固定该一对一映射供D2使用。面IoU≥0.5，点距离≤2像素，线允许交换端点后最大端点距离≤2像素。最大匹配数优先，几何相似度择优，同分确定性处理。

预测端保留分组id/state/artifacts，并允许geometry=null；未定位、错类、错位、重复等对象不能产生TP。count非法/不一致或对象ID重复的相关显式对象仍保留为未匹配预测。P/R/F1以百分比报告，双方为空均100%，只有一侧为空均0%。数量不另设得分。

## 4. tasks：任务与对象组合

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `task_id` | 公共任务ID | 任务自身目标，不按方法或来源组织。 |
| `target_object_id` | 对象ID或显式null，必填 | 非空引用本样本objects[].id；null仅表示整幅主影像，不能表示未知对象或任意对象。 |
| `required` | 布尔值 | true进入D2发现和解决的两个固定分母；false保存可选任务。 |
| `required_tools` | 非空工具ID数组 | 对应目标范围内列出算法必须全部成功调用；仅维护侧，不公开给被评Agent。 |
| `required_tool_parameters` | 可选对象，工具ID→`{model_id}` | 只能约束已列入required_tools的工具；多模型接口正式冻结前必须显式选择模型，按冻结的输入Schema核验。不可填写输入路径、设备、任意阈值或来源路由。 |

```json
{"task_id":"T01","target_object_id":"ship_1","required":true,"required_tools":["p2net_classify_ships"]}
```

例如在独立观测与事件资料支持洪水任务时，可填写 `required_tool_parameters={"prithvi_segment_anomalies":{"model_id":"prithvi-flood-v2"}}`。火烧模型成功不能满足该要求。Pix2Poly、DPA、SAMRoad、SatMAE 等多模型接口也须在参考中明确选择；不能从数据集名称或模型默认值推导参考答案。所需模型未明确的记录仍可作为草稿保存。

编辑校验、迁移和冻结共用维护校验：工具必须为已登记算法，支持任务、目标概念和输入物理类型。注册表的 `physical_types` 只表达粗粒度兼容范围，不能替代真实波段、物理量、尺度、视角及ROI条件。非空对象目标按其概念校验；整景目标不要求工具支持图中每一种无关概念。来源关系表中的语义关联不自动改写注册映射或标注真值。

同一(task_id,target_object_id)不得重复，同任务两个对象要分别记录。预测任务没有required/required_tools，使用task_id/target_object_id/status/artifacts；目标须引用对象而非分组或概念。completed/partial/not_executed/failed表示提出任务，经过D1目标映射后比较才计发现；负面适用性状态不算发现。同名对象ID而位置不匹配不能命中，不同ID而真实对象匹配可以命中。

解决独立于最终任务发现：只检查本case当前尝试中覆盖目标的所需算法全部成功调用；不读取算法成果文件质量。整景调用可支持其中多个对象，局部裁片只能支持完整覆盖的目标，不能满足null整景任务；派生输入须由成功操作记录追溯。外层ToolMessage success不代表内层算法成功，完整MCP审计优先。只有开始无成功结束不计成功；登记文件缺失/损坏/漂移/冲突属于维护错误而非Agent漏调用。无必需任务时两项为100%，但报告显示零分母。

批量调用逐输入追溯范围；联合时序组仍超出单主观测评价范围。模型选择取显式请求或冻结契约默认值，响应存在相应标识时须一致。DamageTriage仅认可`scored`记录：整数输入框与目标框需唯一对应并完整覆盖目标，`skipped`、未返回或无法确认对应的记录不得给目标或整景加分。当前证据未提供完整footprint多边形时采用保守框关联，不读取损伤预测文件补证明。

## 5. geometry：原图像素域

| 字段 | 取值 | 含义 |
| --- | --- | --- |
| `type` | point/line/polygon/multipolygon | 几何类型，点/线/面不互换。 |
| `coordinates` | 随类型变化的数字数组 | x对应列方向，y对应行方向。 |
| `frame` | 固定source_pixel | 窗口、裁片或显示图坐标须回映原主影像。 |
| `unit` | 固定pixel | 不填写米制或经纬度几何。 |

| 类型 | coordinates |
| --- | --- |
| point | `[x,y]` |
| line | `[[x1,y1],[x2,y2]]`，严格两个端点。 |
| polygon | `[[x1,y1],[x2,y2],[x3,y3],...]`，至少三个顶点。 |
| multipolygon | 多个上述polygon顶点数组组成的数组。 |

这是项目既有坐标结构，不是含独立环/孔洞层级的完整GeoJSON格式。参考需有有限数值、位于主影像范围且几何有效；不做自动闭合、纠正自交、修复边界或身份猜测。无效来源几何保留归档并阻止新参考切换，而不能静默转成金标准。

## 6. provenance：来源与实际输入绑定

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `source_image` / `source_image_sha256` | 来源路径文字/64位小写十六进制 | 原始来源定位与字节指纹。 |
| `readiness_report` / `readiness_report_sha256` | 路径文字/哈希 | 草稿创建依据及版本，仅溯源，评分不从中补参考。 |
| `primary_asset` | `{path,sha256}` | 原始主资产路径相对数据集容器，身份/哈希须与清单一致。 |
| `companion_assets` | `{path,sha256}`数组 | 必要原生配套，如ENVI头文件；确认无配套为[]。 |
| `source_metadata` | 对象 | 完整原始元数据，至少width/height/bands/dtype，允许保留其他真实字段，不能用裁片或准备后元数据覆盖。 |
| `observation_group_id` | 非空字符串或null | 真实关联观测的分组；无分组按包独立，不能仅按数据来源分组。 |
| `evaluated_asset_sha256` | 可选哈希 | 当实际待评主资产经过转换时，显式绑定其字节；同时事先填写对应八项参考。未转换时复用primary_asset哈希。 |
| `source_annotations` | 可选对象 | 旧标签、结构线、掩膜等维护来源记录，仅溯源，不进入计分。 |

扩充报告适配保留`source_annotations.source_record`的完整原记录、上游哈希、准备过程和限制；`evidence_assets`登记`sources/...`下原报告与标签副本的相对路径和SHA-256，冻结时复核。入库前发生RGB合并或AOI裁剪时，`source_image/source_image_sha256/source_metadata`明确绑定直接入库观测，上游成员与哈希另存源记录；不得拿裁片哈希冒充上游整图哈希。同质dtype数组可转为标量存储类型，原数组仍保留；异构数组拒绝自动归一。

准备过程删除alpha、改格式或重采样不能在评分时自动改答案；必须事先准备与实际输入绑定的参考。ENVI配套匿名化继续要求真实保真映射。来源掩膜路径assets/...相对标注目录，零值不能推定为正常背景。路径、指纹、元数据绑定冲突在冻结前拒绝；不能只改样本JSON而不更新对应维护绑定。

## 7. review：人员、日期与许可

annotator、reviewer、reviewed_at、license均为非空字符串或null。日期可如实保存带时区ISO 8601值；未确认许可保持null。它们不表示评分状态，也不能替代或推导审核状态。姓名和日期存在与否不改变D0–D3，不用创建虚假记录来允许评分。

## 8. 草稿、空集合与迁移

null按字段解释，不能自动等同[]。elements/tasks=null或草稿geometry=null表示尚无依据填写，正式投影/冻结拒绝未完成参考。显式[]表示已填写的空集合，仍须以真实完整观测为依据，零检测本身不证明不存在。

模板SAMPLE、全零哈希、元数据宽高1是占位内容，必须替换为真实绑定。大多数对象禁止额外字段，source_metadata/source_annotations允许相应扩展，但不能把附加资料自动用于评分。

2.0/3.0→3.1先dry-run生成固定计划与问题，再核对后显式apply；相同任务对象组合才能合并，required和所需工具按并集保留。未知局部目标不可降为null整景任务，不能修复来源几何或宣称partial已穷尽。先验证全部草稿和哈希，再整体切换，失败保留原现场；旧JSON和资产归档只读。默认迁移目标3.1，显式target-version2.0只供历史维护。具体命令见[scripts指南](../../scripts/README.md#初始化迁移与核验)。

本机25份是否完成升级以实际迁移报告为准，不能从新模板存在推断已完成迁移。旧2.0字段和审核状态仅在历史归档保留，不作为当前评分回退。D3只检查八属性、对象和必需任务是否全对；工程验证不替代来源完整性核实、真实科学评分或隐藏测试。完整规则见[四维评价方案](rs-benchmark-five-dimension-evaluation-plan-2026-10-26.md)。
