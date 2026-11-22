# Streamable HTTP 与远程文件传输实施计划

目标是让没有共享磁盘的客户端上传遥感资产、调用现有 MCP 工具并下载完整产物。用户选择了独立的 HTTP 流式文件传输。网关继续使用仓库锁定的 MCP Python SDK、现有后端和 4.0 响应契约。

## 实施与验证

- [x] 在 `mcp_server/ers_mcp/file_transfer.py` 实现文件传输。在 `mcp_server/tests/test_file_transfer.py` 验证同名并发上传、大小上限、中断清理和下载范围。收到完整请求后才发布 `data/uploads/<id>/<filename>`，返回逻辑路径、大小和 SHA-256。通过 `FileTransfers.artifact_link` 为工具声明的输出生成签名下载 URL。
- [x] 在 `mcp_server/ers_mcp/http.py` 接入 SDK 的 `streamable_http_app`，在 `server.py` 复用现有处理器。通过 HTTP 专用资源 `rs://transfers/http` 提供上传说明和地址，在成功的工具结果中附加 MCP `resource_link`。验证 Origin、Host、公开 URL 和网关生命周期。用官方客户端实际上传影像、调用基础操作并下载核对产物。
- [x] 在 `mcp_server/ers_mcp/__main__.py` 与客户端配置脚本提供传输选择。覆盖 stdio 默认值和远程 URL，更新网关及仓库 README，列明部署边界、流式传输示例和下载链接有效期。
- [x] 在仓库锁定环境运行共享契约、网关、维护脚本测试和目录校验。核对真实 stdio 和 HTTP 客户端的结果。

## 接口约定

`create_http_app(gateway, *, host, port, public_base_url, max_upload_bytes)` 返回包含 `/mcp`、`/uploads` 和 `/artifacts/…` 的应用。默认绑定 `127.0.0.1:8000`，单文件上限为 1 GiB，可在启动时调整。公开基址由部署配置确定。同一实例服务一个受信任工作区，远程生产部署通过反向代理为所有路由提供 HTTPS 和认证。

客户端读取 `rs://transfers/http`，向返回的 `upload_url` 发送带 `filename` 查询参数的 POST，将二进制文件作为请求体。HTTP 201 的 JSON 包含 `path`、`size_bytes` 和 `sha256`。工具沿用原有资产参数。结构化结果保留既有 Schema，客户端从同一结果的 `content` 获取产物链接。

带旁车文件的格式使用回执的 `companion_upload_url` 向同组追加不同名文件。ENVI 数据和头文件通过真实元数据工具验证。下载 URL 绑定发布文件身份，响应从已校验的同一个句柄读取，包括 Range 请求。早于 `resource_link` 的协议版本在文本块内接收链接。
