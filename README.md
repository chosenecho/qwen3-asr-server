# qwen3-asr-server

面向大规模音视频资料的高性能 Qwen3-ASR 转录服务。当前实现重点是 AMD RX 7800 XT 上的 Qwen3-ASR-1.7B 与 Qwen3-ForcedAligner-0.6B 常驻推理。

**2026-12-27 正式结项，进入维护阶段。** 维护基线为 AMD 单卡 M5 5.2。见[完成范围与暂缓事项](DEVELOPMENT_PLAN.md)、[局限与重启开发条件](PRD.md#maintenance)和[联合验收](../qwen3-asr-pipeline/docs/TRANSCRIPT_CONTRACT.md#s5-p6-review)。

## 当前状态

- M1 推理基线、M2 单卡 Worker、M3 长音频与时间戳优化已完成。
- M4 异步流水线与全局调度无限期搁置。M5 5.2 单 Worker 异步 HTTP 服务已通过 [实机和 Pipeline 验收](docs/M5.md)。Pipeline 0.2.0 默认协商局部降级，未显式申请的请求仍严格处理。
- NVIDIA 路线暂缓，目前只维护和验证 AMD 路线。
- `app/amd/` 是当前可运行的单卡 Worker。输入为已经切好的 16 kHz 单声道浮点 PCM，每段不超过 32 秒，输出转录文本和逐词时间戳。
- 默认启用 40 毫秒双重对齐。使用 `--no-dual-align` 可关闭第二次对齐并提高速度。
- `--file` 接受完整音视频文件，默认在每个 28 秒目标切点前后 2 秒内搜索停顿。
- AMD 服务入口为 `python -m app.amd`。`app/main.py` 和 `app/worker.py` 保留为旧 FastAPI 与 vLLM 基线。

实测结果见 [M1–M3 结果汇总](docs/RESULTS.md)。

## AMD 异步服务

在 ROCm 环境中准备模型、FFmpeg 和 [服务依赖](requirements.txt)。设置 `API_KEYS`、`DATA_DIR` 和 `PORT`，运行 `python -m app.amd /path/to/model-root --serve`。服务只监听本机回环地址。共享算力机已部署 [按需启动脚本](deploy/amd-worker.sh)，操作见 [M5 使用与验收](docs/M5.md)。

服务提供健康检查、提交、查询、取消和删除五个接口，见[接口表](DEVELOPMENT_PLAN.md)和 [5.2 协商规则](docs/TRANSCRIPT_CONTRACT_PLAN.md#partial-wire)。独立 `asr` CLI 按文件逐个提交，启用自动语言检测。服务端默认上传上限为 500 MiB，解码时长上限为 8 小时。完成、失败或取消后清理输入，终态记录保留至调用删除接口。

## 独立 Worker

在已配置 ROCm PyTorch、Transformers、模型和音频依赖的 Linux 环境中运行。

### 完整文件

安装 FFmpeg 和 [服务依赖](requirements.txt)，确保 `ffmpeg` 在 PATH 中。模型根目录下需有 `asr/` 和 `fa/`。

```bash
python -m app.amd /path/to/model-root --file /path/to/video.mp4
```

命令将完整 JSON 写到标准输出，包含全文、字幕段和词级时间戳（秒）。语言由切片的模型标签汇总，缺少有效标签时返回 `unknown`。独立 `--file` 使用严格对齐。解码或推理失败时以非零状态退出，不输出部分结果。

处理期间需要临时 WAV 空间，每小时约 115 MB。默认时长上限为 8 小时，沿用 `MAX_ASYNC_AUDIO_SEC` 和 `TEMP_DIR` 配置。任务结束后清理临时 WAV，保留原始文件。

### 已切好的短片段

```bash
printf '%s\n' \
  '["/path/a.wav","/path/b.wav"]' \
  '["/path/c.wav"]' |
  python -m app.amd /path/to/model-root
```

`model-root` 下需要有 `asr/` 和 `fa/` 两个模型目录。每行输入一个 WAV 路径数组，每行返回对应结果和统计信息。环境准备与完整复现实验见 [benchmarks/m2/README.md](benchmarks/m2/README.md) 和 [benchmarks/m3/README.md](benchmarks/m3/README.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [PRD.md](PRD.md) | 产品目标、核心能力和设计原则 |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 目标架构、当前实现边界和技术选型 |
| [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md) | 已完成结果、暂停事项和剩余工作 |
| [docs/RESULTS.md](docs/RESULTS.md) | M1–M3 关键数据、默认值和已知限制 |
| [AGENTS.md](AGENTS.md) | 仓库开发原则 |
| [benchmarks/m1/README.md](benchmarks/m1/README.md) | 推理基线复现 |
| [benchmarks/m2/README.md](benchmarks/m2/README.md) | 单卡 Worker 与负载复现 |
| [benchmarks/m3/README.md](benchmarks/m3/README.md) | 长音频与时间戳复现 |

## Modal 异步转写

在仓库根目录用 Modal CLI 运行 `modal deploy -m deploy.modal_jobs`。沿用同步部署的模型卷和 API 密钥 Secret，另设受 Modal 代理鉴权保护的任务入口。可通过部署环境变量 `ASR_JOBS_APP`、`ASR_JOBS_LABEL`、`ASR_JOBS_LANGUAGE` 设置应用名、端点标签和固定语言，语言留空时自动识别。应用名区分缓存和任务存储，升级时保持一致。

Pipeline 通过健康检查协商 `chunk_upload_v1`。每次提交独立分配上传标识，分块和合并均验证 SHA-256，最多 500 MiB。Worker 在推理响应成功返回时记录 UTC 完成时间，轮询不改时间。此入口支持 5.2 局部对齐协商。先升级分块客户端，再升级服务端。缺省严格对齐，只有客户端显式申请、服务端回显且至少保留一个有效对齐片时，才可交付局部降级结果。与 AMD 后端共用切片边界规则，末词结束超出半个对齐刻度以内时修正并记录，禁止修正越界起点或内部词。任务结果依赖 Modal FunctionCall 的保留期，请及时取回。原同步入口保持独立。
