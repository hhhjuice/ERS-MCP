# ERS MCP 服务

Everything Remote Sensing 的 MCP 服务标识为 `everything-remote-sensing`，面向通用 MCP 客户端提供工具型遥感分析服务，支持 stdio 和 Streamable HTTP 两种传输协议，使用公共响应契约 **4.0**。完整部署包含 12 个基础操作、12 个算法执行接口和 3 个模型查询接口。网关按部署配置启动受管后端，并在全部选中的后端就绪后提供服务。

stdio 模式仅暴露工具接口（不暴露 Prompt 或业务 Resource），由客户端拉起本地进程。Streamable HTTP 模式先在服务端启动网关，再由客户端连接其 `/mcp` 端点，并额外暴露 `rs://transfers/http` 资源用于远程文件上传与产物下载。

## 安装

在仓库根目录安装网关，然后列出注册表中的运行时 ID、项目目录和工具数。查看清单只需网关环境。

```bash
uv sync --project mcp_server --frozen
bash mcp_server/run.sh --list-runtimes
```

按清单中的目录安装要启用的后端。以下命令安装共享基础后端。

```bash
uv sync --project tools/BasicOperations --frozen
```

完整部署需要安装全部后端。在 Linux 上可以直接用清单中的目录执行同步。

```bash
set -o pipefail
bash mcp_server/run.sh --list-runtimes | tail -n +2 | cut -f2 | xargs -r -d '\n' -n1 uv sync --frozen --project
```

从旧布局升级时，在 `tools/RemoteSensingAlgorithms/<方法名>/` 准备各方法所需的原生组件，并按新路径同步环境。已有 `gateway.runtimes` 配置可继续使用原运行时 ID。FLAIR、SatMAE、DPA、FMoW、MSTAR-SCA-CoNet 和 TornadoNet 已于 2026-12-04 移除，运行时 ID `flair`、`satmae`、`dpa`、`fmow`、`mstar_sca_conet`、`tornadonet` 不再有效；仍列出它们的配置会在启动时被网关以 `Unknown runtime ID` 拒绝。

使用 `--registry` 指定自定义注册表时，把顶层 `schema_version` 从 `3.0` 改为 `4.0`，仅包含基础工具的清单也需要更新版本号。基础工具继续使用 `basic`。将算法条目的 `perception` 和 `analysis` 分类改为 `algorithm`，并把相应运行时的 `directory` 改为新方法路径。

每个方法的 `pyproject.toml` 和 `uv.lock` 定义 Python 与依赖版本。算法权重和冻结统计量按部署清单准备，完整安装后可用 `mcp_server/.venv/bin/python scripts/validate_tool_weights.py` 检查资产。部分方法还需要适配的原生组件。[权重部署清单](../RS-Weights/README.md) · [DRNet 安装](../tools/RemoteSensingAlgorithms/DRNet/README.md) · [SGG-ToolKit 引擎构建](../tools/RemoteSensingAlgorithms/SGGToolkit/README.md#引擎环境构建)

## 选择后端

省略 `gateway.runtimes` 时使用全量配置。轻量部署在 `mcp_server/roots.local.toml` 中列出要启用的运行时 ID，例如只发布 12 个基础工具。

```toml
[gateway]
runtimes = ["basic_shared"]
```

配置支持一个或多个 ID。空列表、重复、未知或没有绑定工具的 ID 会导致配置错误。选中后端启动失败时，可在客户端的 stderr 日志中查看对应的运行时和原因。修改配置后重启服务。

## 配置资产目录

默认输入数据根目录为仓库根下的 `RS-Data/data/`，处理结果统一写入 `RS-Data/outputs/`。stdio 和 Streamable HTTP 均从仓库根解析默认路径。首次部署时运行以下命令创建目录。

```bash
mkdir -p RS-Data/data RS-Data/outputs
```

首次创建本机配置时可复制模板。如果已经配置了后端，直接编辑现有文件的 `[paths]` 段。

```bash
cp mcp_server/roots.example.toml mcp_server/roots.local.toml
```

编辑 `[paths]` 中的 `data_root`、`output_root`。相对路径以 TOML 所在目录为基准；指定自定义 `data_root` 而省略 `output_root` 时，使用该数据根下的 `tool-results/`。本机配置已被 Git 忽略。

手动启动和客户端配置生成器均优先使用 `--config`（相对当前工作目录），其次使用 `ERS_CONFIG`（相对仓库根），最后查找 `mcp_server/roots.local.toml`。`ERS_ROOT` 可指定部署仓库。`ERS_DATA_ROOT` 和 `ERS_OUTPUT_ROOT` 覆盖 TOML 中的值，其中的相对路径以配置目录为基准，没有配置文件时以仓库根为基准。

## 配置客户端

生成通用 MCP 客户端的 JSON 配置：

```bash
mcp_server/.venv/bin/python mcp_server/scripts/client_config.py --format json
```

将输出的 `mcpServers` JSON 合并到客户端的 MCP 配置文件并重启客户端。建议工具调用超时不少于 **660 秒**。仓库位置或环境变量覆盖项改变后请重新生成配置；仅修改 `roots.local.toml` 时重启客户端即可。请将生成的本机配置保留在本地。

## 手动启动

仅调试时在仓库根目录运行：

```bash
bash mcp_server/run.sh
```

服务通过 stdio 通信并占用前台终端，按 Ctrl+C 停止。手动启动不读取生成的客户端配置，可显式传入 `--config mcp_server/roots.local.toml`。

## Streamable HTTP 与远程文件传输

在服务器上选择后端并启动网关。默认监听 `127.0.0.1:8000`，协议端点为 `/mcp`。同一进程中的客户端共享已启动的后端和部署配置的资产目录。

```bash
bash mcp_server/run.sh --transport streamable-http --host 127.0.0.1 --port 8000
```

从另一台机器访问回环服务时，可在客户端运行 `ssh -N -L 8000:127.0.0.1:8000 user@server`。然后在客户端生成 JSON 格式的 HTTP 端点配置：

```bash
mcp_server/.venv/bin/python mcp_server/scripts/client_config.py \
  --format json --transport streamable-http --url http://127.0.0.1:8000/mcp
```

**上传与下载**使用普通 HTTP 二进制请求。MCP 的 `tools/call` 返回结构化分析结果和标准 `resource_link`。客户端可以按需下载文件，也能把一个工具返回的 `outputs/...` 直接用于下一次调用。[MCP 传输规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http) · [工具结果中的资源链接](https://modelcontextprotocol.io/specification/2026-07-28/server/tools#resource-links)

1. 通过 MCP `resources/read` 读取 `rs://transfers/http`。其中的 `upload_url` 是本服务的文件上传地址，`max_upload_bytes` 是单文件上限，默认 1 GiB，可用 `--max-upload-bytes` 调整。
2. 向 `upload_url` 发送 POST，用 `filename` 查询参数指定文件名，使用 `Content-Type: application/octet-stream` 发送原始字节。HTTP 201 回执给出 `path`（如 `data/uploads/<id>/scene.tif`）、`size_bytes`、`sha256` 和 `companion_upload_url`。对于 ENVI 等多文件栅格，将 `.hdr`、外部掩膜或世界文件按原文件名 POST 到主文件回执的 `companion_upload_url`，全部完成后再调用工具。同组内同名文件返回 HTTP 409。独立影像分别从 `upload_url` 上传。
3. 使用工具声明的参数传入回执的 `path`，例如 `{"inputs":[{"path":"data/uploads/<id>/scene.tif"}]}`。成功响应的 `structuredContent` 遵循原工具的输出 Schema。按 `content` 中的资源链接下载文件，并用 `artifacts` 中的大小和 SHA-256 校验。下载支持 GET、HEAD 和 Range。

协商到 `2025-03-26` 的早期客户端可从第一个文本块读取 JSON 处理结果，并从后续文本块的 JSON 读取产物的 `uri`。自 `2025-06-18` 起，MCP 可以直接返回结构化结果和 `resource_link` 内容块。[MCP 版本变更说明](https://modelcontextprotocol.io/specification/2025-06-18/changelog)

下面的 Python 示例在客户端上传影像、生成第一波段的 PNG 预览并下载。将示例保存为 `remote_preview.py`，在安装了 `mcp==2.3.0` 的客户端环境运行 `python remote_preview.py http://127.0.0.1:8000/mcp scene.tif preview.png`。源文件和下载目标都是客户端的本地路径。

```python
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import anyio
import httpx2
from mcp import Client


async def chunks(path):
    async with await anyio.open_file(path, "rb") as stream:
        while block := await stream.read(1024 * 1024):
            yield block


async def run(endpoint, source, destination):
    async with Client(endpoint, read_timeout_seconds=660) as mcp, httpx2.AsyncClient(timeout=660) as files:
        resource = await mcp.read_resource("rs://transfers/http")
        transfer = json.loads(resource.contents[0].text)
        receipt = await files.post(transfer["upload_url"], params={"filename": Path(source).name},
                                   headers={"Content-Type": "application/octet-stream"}, content=chunks(source))
        receipt.raise_for_status()
        result = await mcp.call_tool("pillow_render_raster_view", {
            "inputs": [{"path": receipt.json()["path"]}], "bands": [1],
        })
        if result.is_error:
            raise RuntimeError(result.content[0].text)
        print(json.dumps(result.structured_content, ensure_ascii=False))
        preview = next(a for a in result.structured_content["artifacts"] if a["role"] == "preview")
        link = next(item for item in result.content if item.type == "resource_link" and item.description == preview["path"])
        with TemporaryDirectory(dir=Path(destination).resolve().parent) as folder:
            temporary = Path(folder) / "preview.png"
            digest = hashlib.sha256()
            async with files.stream("GET", link.uri) as response:
                response.raise_for_status()
                async with await anyio.open_file(temporary, "wb") as output:
                    async for block in response.aiter_bytes():
                        digest.update(block)
                        await output.write(block)
            if digest.hexdigest() != preview["sha256"] or temporary.stat().st_size != preview["size_bytes"]:
                raise ValueError("下载的预览文件未通过完整性校验")
            temporary.replace(destination)


asyncio.run(run(*sys.argv[1:]))
```

**一个实例对应一个受信任的共享工作区。** Streamable HTTP 模式默认强制启用受限策略（`ERS_INPUT_POLICY=confined`），将所有工具输入严格限制在实例配置的 `data_root`（`data/...` 或省略前缀的 `data_root` 相对路径）与 `output_root`（`outputs/...`）之内，拒绝宿主机绝对路径；远端客户端须先通过 `rs://transfers/http` 上传文件再调用工具。为互不信任的用户部署独立实例和独立资产根。已发布的产物按只读文件使用，上传文件与产物由部署方按保留策略清理。产物删除或替换后原下载链接失效。伴随文件上传地址和产物下载链接均在网关进程退出后失效。

通过反向代理对外提供服务时，使用 `--public-base-url https://ers.example.org/rs` 指定客户端实际可达的基址。监听通配地址也需要这个参数。让代理在 `/rs` 下转发 `/mcp`、`/uploads`、`/uploads/…` 和 `/artifacts/…`，剥离前缀，保留公开 Host，并为所有路由提供 HTTPS 与访问控制。在 MCP 授权部署中由代理验证访问令牌并提供受保护资源元数据。代理应允许流式请求体和 SSE 响应，并按最大影像大小及工具运行时间配置限额。[MCP 授权规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization)

## 输入路径与公共响应

- 本地 stdio / CLI / Python 模式下，工具输入支持通用本地 POSIX 绝对路径（例如 `/path/to/scene.tif`，禁止访问 `repo` 仓库内部路径）以及可选的 `data_root` 相对路径（包括不带前缀的相对路径如 `incoming/scene.tif`，或 `data/...`、`outputs/...` 逻辑引用）。Streamable HTTP 模式下强制 `ERS_INPUT_POLICY=confined`，输入仅限于配置好的 `data_root` 与 `output_root`。两种模式均禁止 `..` 路径穿越、`repo/...` 内部路径、根内越界符号链接、URL Scheme 及未展开的 `~`。
- Streamable HTTP 远程上传文件仍统一写入 `data_root/uploads/<id>/<filename>`；所有工具输出产物仍统一写入 `output_root`（即 `outputs/<method>/<run_id>/...`），并在 Streamable HTTP 下返回可校验下载的 `resource_link`。
- 网关和后端仅使用标准 Python 日志输出运行状态，不再创建独立的私有审计目录或记录批次变量。
- 公开请求仅含操作参数。部署参数使用 `RS_TOOL_DEVICE`、`RS_TOOL_PREVIEW_LIMIT`、`RS_TOOL_BATCH_SIZE`、`RS_TOOL_MAX_MEMORY_MB`，输出目录由资产根配置。
- 公共响应使用 `schema_version=4.0`。响应信封（`Envelope`）直接包含 `model` 和 `runtime` 字段：算法执行工具返回 `model`（模型/权重标识）与 `runtime`（实际设备、GPU、耗时等）；基础操作工具返回 `runtime`（`model` 为 `null`）；模型查询工具和失败响应的 `model` 与 `runtime` 为 `null`。各工具独立声明 `tool_version`，可通过 `tools/list` 的输出 Schema 或仓库快照查询。[工具 Schema](../tools/contracts/schemas/)

## 维护与验收

修改工具归属或新增后端时，更新[注册表](../tools/registry.json)。网关中的 `server.py` 绑定 MCP 请求，`gateway.py` 选择运行时并路由工具，`backend.py` 负责子进程握手、调用队列、重连与关闭。[网关源码](ers_mcp/) · [共享契约与资产路径](../tools/contracts/README.md)

```bash
mcp_server/.venv/bin/python -m pytest tools/contracts/tests mcp_server/tests -q
```

这组测试覆盖共享契约、网关生命周期、真实 stdio 公开接口，以及通过 HTTP 上传、调用和下载产物的全过程。完整验收需要准备全部已注册后端。仅安装基础后端时可以单独验证两种传输。

```bash
mcp_server/.venv/bin/python -m pytest mcp_server/tests/test_public_mcp.py -k basic_deployment -q
mcp_server/.venv/bin/python -m pytest mcp_server/tests/test_streamable_http.py mcp_server/tests/test_file_transfer.py -q
```

修改公开工具定义后，从实际后端重新导出快照。该命令默认使用完整注册表，`[gateway].runtimes` 仅用于服务部署。

```bash
mcp_server/.venv/bin/python mcp_server/scripts/export_schemas.py
```

模型权重推理和精度有各自的验收条件。原项目的部署和设备记录可查阅[历史合并验证](../docs/候选方法复现结果记录/pr9-merge-2026-11-11/README.md)。
