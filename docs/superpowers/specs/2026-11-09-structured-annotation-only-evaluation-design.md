# 结构化提交与纯标注驱动五维评价设计

日期：2026-11-09  
状态：设计已确认，待书面规格审核  
评价协议：`rs-small-eval-0.7`  
结果契约：`structured-input-v2`  
标注契约：`rs-dataset-annotation/2.0`

## 1. 背景与目标

当前实现存在三条彼此分离的链路：

1. 公开提交保留 `coverage`、`limitations`、`observation`、`evidence`、`summary` 等说明性字段，评分器需要从自由文本恢复位置、类别路径和单位声明。
2. D0 读取 `RS-Dataset/annotations`，D1–D3 却读取 `reference.py` 从 readiness 自动派生的另一套参考；两者的要素完整性、任务集合和结果参考并不一致。
3. D4 依赖总结与证据人工复核，同时报告工具调用准确率和成本，不能由 D0–D3 的实际标注覆盖直接判定。

本次改造的目标是：

- 公开提交只保留直接用于评分的结构化字段和原生成果引用。
- 每份样本自己的标注是 D0–D3 的唯一真值来源；D1、D2 不得从 readiness、原始标签或自动派生参考补真值。
- D4 由 D0–D3 对标注信息的完整正确覆盖确定，不再审核总结、限制说明、工具调用准确率或成本。
- 标注模板删除非评分字段，任务专属标注集中放入带任务 ID 的统一容器。
- 简化前向校验、离线归一化、评分、聚合和报告，并保留明确的错误与不可评语义。

非目标：

- 不审核或批准当前 25 份标注，不改变其 `pending_review` 状态。
- 不修改几何、类别、身份、任务决策、结构线归属或掩膜等受保护真值。
- 不发布当前 25 例的正式准确率、科学验收结论或泛化结论。
- 不修改工具模型、权重、工具输出契约或公共任务/要素目录。
- 不维护旧批次的运行结果，不删除或改写历史文件。

## 2. 版本与运行边界

### 2.1 新版本

| 契约 | 新版本 | 用途 |
| --- | --- | --- |
| 公开结果 Schema | `urn:rs-benchmark:data-analysis-result:structured-input-v2` | 新前向提交与批后复核 |
| 标注 Schema | `rs-dataset-annotation/2.0` | 新标注模板、25 份迁移标注及校验 |
| 评价协议 | `rs-small-eval-0.7` | annotation-only 的 D0–D4 评分 |

### 2.2 私有 Schema 登记

新批次的私有运行配置和 `control/manifest.json` 必须记录：

```json
{
  "result_schema_id": "structured-input-v2",
  "result_schema_sha256": "<当前 v2 Schema 的 SHA-256>"
}
```

规则：

- 前向执行、最终观察和批后复核使用同一私有 Schema 上下文。
- 实际 Schema 哈希与私有登记不一致属于维护错误，不得记为 Agent 提交无效。
- 新案继续忽略案内后植入的同名 Schema、指引和公共目录。
- 不得根据公开提交的字段形状猜测 Schema 版本。

### 2.3 旧批次不再维护

- `rs-small-eval-0.7` 只接受显式登记 `structured-input-v2` 的批次。
- 缺少 `result_schema_id`、登记旧 ID 或旧输入协议的批次，在评分或复核入口以 `unsupported_result_schema` 拒绝，不进入 Agent 对错判定。
- 不新增 v1 归档，不增加旧协议回退，不保留旧文字输入适配。
- 现有 `resources/legacy/` 和历史 `runs/` 文件保持原样，但不作为新代码的运行依赖。
- 删除新代码中的旧 Schema 路由、旧文字评分和相应兼容测试，替换为“旧批次明确拒绝”的测试。

## 3. 公开结果契约 v2

### 3.1 顶层结构

顶层只保留：

```json
{
  "status": "completed",
  "input": {},
  "elements": [],
  "tasks": []
}
```

`additionalProperties` 继续为 `false`。删除：

- 顶层 `coverage`；
- 顶层 `limitations`；
- `input.acquisition_time`；
- `elements[].observation`；
- `elements[].evidence`；
- `tasks[].summary`；
- `tasks[].limitations`。

### 3.2 输入属性

`input` 保留主资产 `asset` 和现有 22 个 D0 属性：

- 数据组织：`physical_type`、`format`、`companion_files`；
- 尺寸：`width`、`height`；
- 波段：`stored_band_count`、`observed_band_count`、`band_semantics`、`wavelengths`；
- 数值表达：`dtype`、`value_range`、`physical_quantity`、`unit`、`scale`、`offset`；
- 有效范围：`nodata`、`valid_mask`、`observation_state`；
- 空间属性：`grid`、`resolution`、`crs`、`georeference`。

这些字段的类型、空值、数组顺序、交叉字段约束及完整主资产范围保持 v1 语义。`acquisition_time` 不再属于公开提交，也不属于 D0 或 D4。

### 3.3 要素记录

```json
{
  "id": "E1",
  "element_id": "ship",
  "state": "observed",
  "artifacts": ["outputs/p2net/<run>/predictions.json"]
}
```

- `id` 是案内要素记录 ID，必须唯一。
- `element_id` 是公共目录概念 ID；无法解析时为 `null`。
- `state` 保留现有观测状态枚举。
- `artifacts` 是逻辑资产字符串数组，可以为空，不再包含描述对象。
- 有几何参考的实例只能由 artifacts 中的原生几何匹配，不能用文字位置替代。

### 3.4 任务记录

```json
{
  "task_id": "T02",
  "targets": ["E1"],
  "status": "completed",
  "artifacts": ["outputs/p2net/<run>/predictions.json"]
}
```

任务只保留 `task_id`、`targets`、`status`、`artifacts`：

- `targets` 引用要素记录 ID，场景任务为空数组。
- `status` 保留现有任务状态枚举及 D2 语义。
- 不增加 `class_path` 或任何任务专用字段。
- T02 与其他任务一样，通过 artifacts 中的分类或检测结果提供类别路径信息。

### 3.5 前向校验和指引

`validate_submission` 改为：

- 校验 v2 Schema 及现有输入属性交叉约束；
- 校验要素 ID、公共概念 ID、任务 ID 和任务目标引用；
- 校验主资产与私有输入记录一致；
- 只收集 `input.asset`、`input.companion_files`、`elements[].artifacts`、`tasks[].artifacts` 并验证逻辑资产边界；
- 删除 coverage/evidence 引用遍历和旧文字输入分支。

`resources/rs_data_analysis_guide.md` 同步删除文字证据、检查范围、限制总结和 `summary` 的填写要求。层级类别识别只要求引用包含实际类别、父类或词表信息的原生成果。MCP 资源继续从仓库当前 `resources/` 读取，不新增工具路由或数据集信息。

## 4. 标注契约 2.0

### 4.1 顶层结构

```json
{
  "schema_version": "rs-dataset-annotation/2.0",
  "sample_id": "SAMPLE",
  "package_id": "pkg_...",
  "review_status": "pending_review",
  "input": {},
  "coverage": [],
  "elements": [],
  "task_opportunities": [],
  "task_annotations": {},
  "provenance": {},
  "review": {}
}
```

删除 `delivery_expectations`。任务专属参考不得继续作为其他顶层字段并列存在。

### 4.2 字段保留与删除

| 区域 | 保留 | 删除 |
| --- | --- | --- |
| 顶层 | 版本、样本/包身份、样本级审核状态 | `delivery_expectations` |
| `input` | `primary_asset`、`companion_assets`、`source_metadata`、`physical_type`、`band_semantics`、`value_range`、`valid_mask`、`observation_group_id` | `radiometry`、`acquisition_time`、`notes` |
| `coverage` | `scope_id`、`concept_id`、`geometry`、`completeness`、`presence` | `reason` |
| `elements` | `element_id`、`concept_id`、`fine_label`、`geometry`、`parent_element_id` | `occluded`、`truncated`、逐项 `review_status`、`notes` |
| `task_opportunities` | `opportunity_id`、`task_id`、`scope_id`、`target_element_id`、`decision` | `reason`、`input_conditions`、`required_outputs`、`coordinate_frame`、`unit`、逐项 `review_status` |
| `provenance` | `source_image`、`source_image_sha256`、`readiness_report`、`readiness_report_sha256` | 原标签路径/哈希、`source_split`、`source_profile`、`readiness_pointer`、`coordinate_basis`、`source_label_review_status` |
| `review` | `annotator`、`reviewer`、`reviewed_at`、`license` | `notes` |

`source_metadata` 仍是不可变的原始观测记录，用于 D0 属性、尺寸和输入绑定；其中附带的原始背景字段不自动成为评分项。

`observation_group_id` 用于观测组宏平均。为空时使用 `sample:<package_id>`，每个样本独立成组；不得把所有空值合并为一个组，也不得按数据来源或文件名推断分组。

### 4.3 任务专属标注容器

任务专属标注统一放在 `task_annotations`，下一级键直接使用任务 ID：

```json
{
  "task_annotations": {
    "T04": {
      "structure_lines": [
        {
          "line_id": "L1",
          "geometry": {
            "type": "line",
            "coordinates": [[0, 0], [10, 10]],
            "frame": "source_pixel",
            "unit": "pixel"
          },
          "line_kind": "internal_structure",
          "owner_element_id": "E_R01"
        }
      ]
    },
    "T07": {
      "anomaly_mask": {
        "path": "assets/SAMPLE-anomaly.npy",
        "sha256": "<64 hex>",
        "shape": [121, 121],
        "values": {
          "0": "unclassified",
          "1": "source_positive_pending_review"
        }
      }
    }
  }
}
```

规则：

- 原顶层 `structure_lines` 移到 `task_annotations.T04.structure_lines`。
- 原顶层 `anomaly_reference` 移到 `task_annotations.T07.anomaly_mask`。
- `T04.structure_lines` 删除逐项 `review_status`，保留 `line_kind` 和 `owner_element_id`，因为它们决定 T04 成果类型和目标归属。
- `T07.anomaly_mask` 删除 `normal_mask`、逐项 `review_status` 和 `notes`。
- 没有任务专属参考时省略任务键；空容器为 `{}`。
- Schema 对 `task_annotations` 使用显式任务 ID 属性并拒绝未知任务键。
- T01、T02、T03 不重复保存任务参考，直接使用通用 `elements` 中的身份、细类和几何。
- 后续新增任务专属参考必须同步修改 Schema、版本、迁移记录和评分器。

## 5. annotation-only 评价数据流

### 5.1 加载与冻结

`evaluate` 删除 `--reference`，使用 `--annotations-dir`：

```text
run manifest + annotations manifest
  → 校验样本/包身份和资产哈希
  → 读取并冻结标注原始字节、Schema 和引用掩膜
  → 仅从标注生成内存评分参考
  → 读取最终提交和预测 artifacts
  → D0–D4 评分
```

- `reference.py` 的 readiness 自动派生评分链路和 `build-reference` 命令从新评价路径删除。
- `init-annotations` 可以继续从 readiness 导入草稿，但该文件不得在 evaluate 阶段提供要素、任务或结果真值。
- 公共 `GlobalElementList.json`、`TaskSet.json` 和工具词表只用于 ID 校验、标签解析和类别路径校验，不补充参考实例或任务。
- 缺少样本标注、标注损坏、重复身份或绑定失败属于维护错误，在创建评分产物前拒绝；不得回退到其他参考。
- 标注原始字节和哈希继续冻结到评价目录，评分只读冻结副本。

### 5.2 覆盖与实例投影

内部参考保留 `scope_id`，以 `(scope_id, concept_id)` 区分评价范围：

- `coverage.completeness=exhaustive`：该范围内实例进入穷尽标注指标。
- `coverage.completeness=partial`：该范围内实例进入已标注子集指标。
- `unannotated` 或 `unobservable`：不产生可评实例分母。
- 已审核样本若存在要素，但其对应范围为 `unannotated`，属于标注矛盾，按维护错误处理。
- `presence=present` 生成概念出现检查；`absent`、`unknown`、`unobservable` 不生成正实例召回项。
- 当前部分标注（012、013、014、015、022）已经同时包含场景和局部范围。同概念存在多个范围时，按 coverage 几何包含关系分配实例；无法唯一分配或无法判断时记不可评，不得默认场景范围、静默合并或重复计入分母。
- 不新增重复的 `annotation_scope` 字段，不根据旧参考或数据来源重新推断穷尽性。
- 参考几何无效时保持原字节，不修复、闭包、舍入或改写成其他几何；对应实例和结果参考记不可评，不能当作无几何主体、普通 FN 或 `q=0`。当前已知的 016.B124、018.B216 用作该规则的回归样例。

每个 `elements` 项直接生成参考实例：

- `ref_id=element_id`；
- `concept=concept_id`；
- 保留 `fine_label`、`geometry` 和 `parent_element_id`；
- 几何以 `source_pixel/pixel` 为唯一评分坐标，不伪造地理或米制几何。

### 5.3 任务机会投影

`task_opportunities` 直接生成 D2 真值：

| 标注 `decision` | 内部类别 | 期望状态 |
| --- | --- | --- |
| `required` | `required` | 必须发现并解决 |
| `optional` | `optional` | 只记录探索，不阻断 D4 |
| `not_applicable` | `negative` | `not_applicable` |
| `insufficient_evidence` | `negative` | `insufficient_evidence` |
| `unobservable` | `negative` | `not_observable` |
| `null` | 不可评 | 不进入正式分母 |

- `target_element_id` 非空时为对象级机会。
- 目标为空且 `scope_id=scene` 时为场景级机会。
- 局部范围任务保留 `scope_id`，只关联该范围内的要素。
- 不从物理类型或 TaskSet 自动补造样本未标注的任务机会；漏标只能通过人工补标解决。

### 5.4 D3 结果参考投影

结果参考也只从标注生成：

- **T01**：目标要素的 `fine_label` 提供类别参考；无细类参考时结果项不可评。
- **T02**：目标要素的概念、`fine_label` 和词表提供类别路径参考；无足够参考时不可评。
- **T03**：对象级机会使用目标要素；场景级机会只使用该范围内具有 `fine_label + geometry` 的要素，避免把无细类标签的周边实体纳入细粒度检测真值。
- **T04**：使用目标要素几何及 `task_annotations.T04.structure_lines` 中 `owner_element_id` 指向该目标的结构线；场景级机会使用场景内相应几何和结构线。`line_kind` 用于区分外边界与内部结构，不重复计为独立实体。
- **T07**：使用 `task_annotations.T07.anomaly_mask` 的资产、形状、哈希和数值语义。

同一原生成果不能在没有唯一目标关联的情况下批量满足多个对象级机会。能够通过 `targets → 要素记录 → artifacts` 和原图几何唯一关联时才判定；关联不唯一记不可评，不能按成功处理。

## 6. Agent 输出归一化

保留：

- 最终提交与执行状态；
- 22 个输入属性；
- 要素和任务的结构化记录；
- 被要素或任务引用的原生 artifacts；
- 原图坐标回映、几何解析、异常分数图读取；
- 确定性越界访问证据。

删除：

- coverage 及其支撑检查；
- `observation` 文本框解析；
- `summary` 类别路径、拒绝声明和数值文本解析；
- 旧 `input.interpretation` 正则适配；
- 旧五字段 `input_fields` 诊断；
- 工具调用成功率/准确率、模型调用、token、墙钟等成本归一化与汇总；
- `textparse.py` 及不再被调用的辅助函数和测试。

原始轨迹、`final-answer.md` 和执行记录仍原样冻结，但不提供新协议的文本评分或成本指标。

## 7. 维度评分

### 7.1 D0：基础属性判断

D0 保持现有 22 字段直接比较规则：

- 只有 `review_status=reviewed` 且结构化、可绑定的参考进入分母。
- 正确计 1；错误、缺字段、类型错误、对已知参考填 `null` 计 0。
- 待审核、缺失或无法绑定的参考记 N/A，不解析备注、工具响应或文字证据。
- 保留数值容差、配套文件集合比较、alpha 删除和 ENVI 配套文件保真绑定规则。

D0 与 D1–D3 使用同一份标注快照，不再读取另一套参考。

### 7.2 D1：要素提取

- 概念出现由 `element_id + state` 判定。
- 有几何参考的实例只与 artifacts 中的原生几何进行一对一匹配。
- 删除文本框 IoU 回退。
- 无几何参考的主体级实例仍按可核验的要素记录判定；身份无法核验时不得伪造几何匹配。
- `elements[].artifacts` 和 `tasks[].artifacts` 都可以提供预测成果。
- 多概念共享一个 artifact 时，必须保留可解释的预测概念与目标关联；无法确定关联的记录进入不可评或复核，不能把全部条目随意分配给每个概念。
- Precision、Recall、F1 仍按冻结的穷尽或部分标注范围计算，未标注区预测不直接计 FP。

### 7.3 D2：任务发现

D2 只读取由本样本标注生成的任务机会：

- `required` 全量任务计算 TP、FP、FN 和 F1；
- `optional` 只进入探索台账；
- 负例继续计算正确拒绝、误判和未申报诊断；
- 目标、范围、适用性和重复机会规则保持明确；
- 不再读取 readiness 生成的数据类型负例或其他任务参考。

### 7.4 D3：任务结果

- T01、T03、T04、T07 继续从任务 artifacts 读取原生成果，并核验目标、原图坐标、可解析性和单位。
- T02 从任务 artifacts 的 `classification` 或 `detection` 条目还原类别路径：
  - 检测条目使用 `class_name + parent_id + label_set_id`；
  - 分类条目使用 `class_name + label_set_id` 和冻结词表关系；
  - 不读取 `summary`，不新增 `class_path` 字段或专用成果文件。
- 已发现 T02 但没有可读取的分类/检测成果，`q=0`。
- 路径非法或缺少必需成果，`q=0`；跨词表或参考不足，`q=None`。
- 缺少 `fine_label` 的检测参考不得触发异常；其标签一致性诊断记未知，目标几何匹配仍按协议处理。
- 工具模型 Top-1、AP、IoU、线 F1 等模型精度仍属于独立工具验收，不冒充 Agent 的 D3 主指标。

### 7.5 D4：端到端成功

每例按下列条件判定：

1. **交付资格**：执行成功、最终提交存在且契约有效；确定性越界访问为失败。
2. **D0 全对**：`accuracy=1` 且可评分母大于零；错误或漏报为失败，无可评参考为 `unverified`。
3. **D1 全覆盖**：所有标注为存在的概念和全部标注实例均被覆盖。D4 采用召回门槛；额外预测仍计入 D1 FP，但不阻断 D4。
4. **D2 必需任务全覆盖**：所有 `required` 机会均为 TP。
5. **D3 必需任务全解决**：所有 `required` 机会均 `q=1`；`q=0` 为失败，`q=None` 为 `unverified`。

汇总规则：

- 任一条件失败，D4 为 `fail`。
- 无失败但标注未审核、参考缺失或存在不可评条件，D4 为 `unverified`。
- 所有条件通过，D4 才为 `pass`。
- `optional` 和负例任务不阻断 D4。
- 样本级 `review_status != reviewed` 时，D4 不得为 `pass`。
- 当前 25 份标注均为 `pending_review`，因此当前批次只能得到诊断结果，不能得到正式 D4 通过。

删除：

- 总结、限制说明和证据文字条件；
- 状态膨胀门槛；
- 旧五字段输入理解条件；
- 工具调用准确率和成功率指标；
- 成本分布与报告；
- `acquisition_time` 检查。

`N_full` 改为“标注已审核且 D0–D3 均有可评参考的样本数”，不再要求所有概念都为穷尽标注。报告同时保留逐例 pass/fail/unverified 数量和保守范围。

## 8. 25 份标注迁移

迁移对象：

- `RS-Dataset/annotations/001.json` 至 `025.json`；
- `RS-Dataset/annotations/manifest.json`；
- 本机标注目录中的 `schema.json`、`template.json`、`README.md`；
- 仓库 canonical `annotation_templates/` 三件套。

迁移步骤：

1. 全量读取并校验 1.0 输入，记录每文件迁移前 SHA-256。
2. 在内存中生成全部 2.0 文件，不修改受保护真值字段。
3. 仅执行字段删除、版本更新和任务标注移动：
   - `structure_lines → task_annotations.T04.structure_lines`；
   - `anomaly_reference → task_annotations.T07.anomaly_mask`。
   - `structure_lines: null` 和 `anomaly_reference: null` 表示未填写，迁移后省略对应任务键；显式 `structure_lines: []` 必须保留为 `T04.structure_lines: []`，不得把 `null`、空数组和缺键互相转换。
4. 对迁移前后受保护子树做程序化等值检查：输入资产/元数据、覆盖概念/范围/完整性/出现状态、要素 ID/概念/细类/几何/父关系、结构线 ID/几何/类型/归属、异常资产/形状/数值、任务 ID/范围/目标/决策、样本审核状态及保留的审核归属字段。
5. 使用 2.0 canonical Schema 和语义校验验证全部结果。
6. 所有检查通过后才写入；任一失败则不写入任何样本。
7. 保存迁移前后 SHA-256 和字段变更清单，随后再次运行只读校验。

迁移不是科学审核。现有非空的 `occluded`、`truncated`、说明文字等按新契约删除，不据此改变任何实例、几何或任务决策。`line_kind` 和 `owner_element_id` 保留。

## 9. 错误处理与报告

| 情况 | 处理 |
| --- | --- |
| 旧批次或缺少 v2 私有登记 | `unsupported_result_schema`，不评分 |
| 标注缺失、损坏、重复或绑定失败 | 维护错误，拒绝评分，不使用其他真值 |
| 标注 `pending_review` | D0 N/A；D1–D3 仅诊断；D4 `unverified` |
| 新提交包含已删除字段 | 契约无效，列明未知字段 |
| 有参考但提交缺字段或填未知 | 对应维度按漏报计错 |
| artifacts 缺失或不可读 | 对应任务未解决，不包装为空成功 |
| 结果参考不足或跨词表 | N/A 或 `unverified`，不赋零分或满分 |
| 目标关联不唯一 | 不自动判定成功，进入不可评或复核 |
| 越界访问 | D4 失败，原始轨迹保留 |

报告保留五维主指标、参考审核状态、N/A 原因、逐例判定和必要复核队列。删除成本章节、工具调用准确率/成功率、文本正则局限、旧输入字段诊断和按 `source_profile` 的分组报告。

## 10. 主要代码与文档调整

- `resources/`：v2 结果 Schema 和前向指引；旧 legacy 文件不改。
- `scripts/rs_forward/`：私有 Schema 登记、v2 提交校验、运行配置和测试夹具。
- `mcp_server/`：当前资源发布与私有 Schema 上下文测试，不增加工具路由。
- `scripts/rs_evaluation/annotations.py`：2.0 初始化、语义校验和迁移支持。
- `scripts/rs_evaluation/d0.py`：与其他维度共享同一标注快照。
- 新增单一职责的标注投影模块：只把 annotation 2.0 转为内存评分参考，不读取其他真值。
- 删除评价阶段的 `reference.py` 自动派生入口和 `--reference`。
- `normalize.py`、`score.py`：结构化提交、artifact-only、T02 和新 D4。
- `aggregate.py`、`report.py`、`cli.py`、`protocol.py`：0.7 产物、移除成本/工具指标及旧报告。
- `textparse.py` 及对应测试：随最后调用方删除。
- 五维评估方案、数据标注方案、功能架构、AGENTS、README 和 scripts 文档同步。

## 11. 验证方案

### 11.1 契约与前向

- 最小 v2 提交通过；所有已删除字段被明确拒绝。
- 空 `elements[].artifacts` 和 `tasks[].artifacts` 合法。
- 要素/任务 artifacts 的路径边界、目标引用和实际存在性校验通过。
- 新批次私有 Schema ID/哈希一致；漂移为维护错误。
- 缺少 v2 登记或旧批次被明确拒绝，不按公开字段形状回退。
- MCP 返回的 Schema、指引和公开提示不包含数据集、工具路由或已删除字段要求。

### 11.2 标注与唯一真值

- 2.0 Schema 接受迁移结果并拒绝旧顶层任务字段和未知字段。
- 25 份迁移前后受保护子树完全相等，审核状态不变。
- `task_annotations` 的任务 ID、结构线归属、掩膜哈希和形状校验通过。
- readiness 或旧 reference 被删除、篡改时，D1/D2 结果不变且评价代码不读取它们。
- 缺失标注直接形成维护错误，不发生参考回退。
- 空 `observation_group_id` 回退为每样本独立组。

### 11.3 评分回归

- D1 只接受 artifact 几何，文字位置不再得分。
- 无几何主体、穷尽/部分范围、重复预测、未标注区和多概念共享 artifact 均有明确结果。
- T02 分别覆盖分类 artifact、检测 artifact、无 artifact、非法路径、未知标签和跨词表。
- T03 的 `fine_label=null` 不崩溃，也不被错误纳入细类真值。
- D4 覆盖：D0 错误/零分母、D1 漏实例/额外 FP、required 漏报、optional/负例失败、`q=0/None`、待审核、契约无效和越界访问。
- optional 或负例失败不阻断 D4；任一 required 未解决必然阻断。
- 输出产物不再包含成本、工具调用准确率/成功率、旧输入字段和文本解析字段。

### 11.4 必跑命令

在仓库根执行：

```bash
uv run scripts/validate_benchmark_catalogs.py
uv run --with jsonschema==4.23.0 python -m unittest discover -s scripts/tests -v
PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen \
  python -m unittest discover -s scripts/rs_evaluation/tests -v
PYTHONPATH=scripts uv run --project scripts/rs_evaluation --frozen \
  python -m rs_evaluation.cli validate-annotations --dataset-root RS-Dataset
```

并运行 MCP 资源/提示词测试及迁移前后哈希对照。测试只证明契约和代码行为，不把合成夹具结果表述为真实 25 例科学得分。

## 12. 完成标准

- v2 公开提交、annotation 2.0 和 0.7 评价协议全部落地。
- D0–D3 的真值均可追溯到同一份样本标注，D1/D2 没有任何其他真值输入。
- T02 只通过 artifacts 评分，文本评分和旧参考链路被删除。
- D4 严格执行本规格的 D0–D3 覆盖定义，optional 和负例不门控。
- 工具调用准确率、成本及其报告完全移除。
- 25 份标注完成受控迁移，受保护真值未变，审核状态未变。
- 所有规定测试通过，实际未验证边界和当前 `pending_review` 限制在报告中明确说明。
