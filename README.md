# qwen3-asr-server

在单机 NVIDIA GPU 上运行 Qwen3-ASR。短音频可同步转写，长录音可提交后台任务、查询进度并导出 SRT/VTT 字幕。每张 GPU 启动一个独立推理进程。

## 用 Docker Compose 启动

宿主机需要 Linux、NVIDIA 驱动、NVIDIA Container Toolkit 和 Docker Compose v2。先下载识别与时间戳对齐模型，再复制配置模板：

```bash
python -m pip install modelscope
python scripts/download_models.py --source modelscope --output-dir ./models
cp .env.example .env
```

在 `.env` 中替换 `API_KEYS` 示例密钥。单卡设 `GPU_IDS=0`，双卡设 `GPU_IDS=0,1`。显存、上传大小和任务配额见[配置模板](.env.example)。

```bash
docker compose up -d --build
curl http://127.0.0.1:8000/health
```

模型加载完成后，健康检查应返回 `readiness: true`。后端默认仅监听宿主机回环端口。需要通过 Nginx 对外提供 HTTP 服务时，运行 `docker compose --profile proxy up -d`。

## 转写音频

将 `ASR_API_KEY` 环境变量设为刚配置的密钥，在 `sample.wav` 所在目录运行：

```bash
curl http://127.0.0.1:8000/v1/asr/transcribe \
  -H "Authorization: Bearer $ASR_API_KEY" -F 'file=@sample.wav'
```

长录音使用[异步客户端](scripts/test_client.py)提交、轮询并保存字幕：

```bash
python scripts/test_client.py meeting.m4a --base-url http://127.0.0.1:8000 \
  --api-key "$ASR_API_KEY" --save-srt meeting.srt
```

OpenAI 客户端可使用 `http://127.0.0.1:8000/v1` 作为 `base_url`，模型名默认为 `qwen3-asr-1.7b`。服务启动后可在[本地 API 文档](http://127.0.0.1:8000/docs)查看接口、表单字段和响应结构。

## 运维与测试

- Compose 将任务数据库保存在宿主机 `./data`。升级前备份该目录。服务重启会将未完成的任务标为失败，需要重新提交。
- 裸机部署需要 Python 3.12、ffmpeg、libsndfile1、`qwen-asr[vllm]` 和 [Python 依赖](requirements.txt)。将 `.env` 中的模型路径指向本地权重，再运行 `uvicorn app.main:app --workers 1`。上传和作业配额由这个 API 进程统一管理。
- [Modal 部署模板](deploy/modal_app.py)提供同步和 OpenAI 转写。部署前创建含 `API_KEYS` 的 `qwen-api-key` Secret。默认代理鉴权还要求请求携带 `Modal-Key` 和 `Modal-Secret`。
- 无 GPU 开发环境可安装 ffmpeg，执行 `python -m pip install -r requirements-dev.txt`，再运行 `python -m pytest`。

代码采用 [MIT 许可证](LICENSE)。模型权重遵循各自的上游许可。
