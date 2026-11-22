# Everything Remote Sensing 服务说明

本服务统一发布遥感分析工具、公共目录资源、数据分析结果 Schema 与数据分析提示词。实际工具范围、参数和限制以本次连接返回的工具目录与 Schema 为准。

- 工具发现：前向客户端通过 `connect_mcp(name="everything-remote-sensing")` 连接服务；等待连接结果后，在下一轮依据返回目录及已注入的工具 Schema 调用，无需独立枚举接口。是否适用由实际模态、波段、尺度、时间与类别语义判断，本服务不提供工具选择路由。
- 公共契约：资源 `rs://catalogs/global-element-list`（全要素清单）、`rs://catalogs/task-set`（任务集）与 `rs://schemas/data-analysis-result`（数据分析结果 Schema），每次分析先读取。
- 结果结构：`structured-input-v3` 保留完整 `input` 基础属性；要素分组显式保存 `count/objects`，每个对象提供唯一 `id` 和原图像素域 `geometry`（无法定位时为 `null`）。任务通过 `target_object_id` 引用对象，整景任务显式填写 `null`。
- 资产约定：本案输入与成果使用逻辑资产根 `data/`、`outputs/`，最终提交的资产引用也仅允许这两个根。`repo/` 仅用于工具明确提供的仓库逻辑资料，不是本案文件访问或提交的资产根；禁止绝对路径输入与根外跳转。
- 分析指引：每次分析获取并完整阅读提示词 `rs_data_analysis_guide`（输入数据类型判断 → 全要素提取 → 细粒度任务规划 → 工具选择与执行 → 结果汇总）。前向客户端使用 `get_mcp_prompt(server="everything-remote-sensing", name="rs_data_analysis_guide")`；读取资源或提示词若返回 `truncated=true`，保持其他参数不变，以 `offset=next_offset` 续读至 `end=true`。
- 执行边界：模型或配置发现只说明可选能力，不代表已经完成推理；实际执行须满足返回契约中的输入、设备和部署条件。
- 证据纪律：区分未观察、未发现候选、证据不足、不可观测、不适用与执行失败；预览不等于完整成果；分数语义以各工具契约为准。
