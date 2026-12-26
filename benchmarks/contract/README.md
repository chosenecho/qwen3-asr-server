# S4 / S5 实机验证

[实施计划](../../docs/TRANSCRIPT_CONTRACT_PLAN.md)和[联合验收表](../../../qwen3-asr-pipeline/docs/TRANSCRIPT_CONTRACT.md#joint-acceptance)规定验收口径。脚本仅用于独占的 Linux M5 实验服务，不随生产服务启动。

## 配对运行

保存基线源码包、候选代码摘要、权重清单和环境版本。在已配置 M5 依赖、权重及 API_KEYS 的环境中执行。每轮使用空数据目录、独立日志和仅回环可达的端口。两边使用同一份观测脚本。切换版本时先确认没有活动任务，再关闭上一服务。

```bash
export DATA_DIR="$trial/data" ASR_BENCH_LOG="$trial/events.jsonl" PORT=19787
mkdir -p "$DATA_DIR"
PYTHONPATH="$checkout:$PYTHONPATH" python "$tools/observe.py" "$model_root" --serve
```

`checkout` 指向本轮 Server 源码根目录，`tools` 指向本目录。每次先发一个预热请求并等待完成。用[安装后的 CLI](../../../qwen3-asr-pipeline/benchmarks/contract/README.md)顺序执行固定目录，每轮使用新的输出目录。按旧、新顺序至少交替五对。每个服务可以包含预热和其他请求，配对用 CLI 日志中的 POST 任务 ID 定位相应事件。每个任务应只读取一次完成响应。勿混入重试、故障注入或更换音轨的场景。

```bash
args=()
for i in 1 2 3 4 5; do
  args+=(--pair "$root/old$i/events.jsonl" "$root/old$i/cli.json" "$root/new$i/events.jsonl" "$root/new$i/cli.json")
done
python "$tools/compare.py" "${args[@]}" > "$root/comparison.json"
```

`compare.py` 核对时长、词数、前向计数、各阶段批次及上限，拒绝失败或重试。另按上传 SHA-256 和结果逐项核对文本、词、时间与字幕，独立核对权重、精度和配置。观察线以两组中位数之比计算，`review` 为真时分析复测。

若 `compare.py` 因批量上限不同拒绝整组，保留拒绝原因。按[契约 A.2](../../../qwen3-asr-pipeline/docs/TRANSCRIPT_CONTRACT.md#comparison-rules)另用 `measure` 和原始事件逐任务核对输入、PCM、模型、切点、实际分批组成及顺序、前向、重试、正文与时间。只有配置上限变化而实际分批等条件一致时，才可另报同批结果，不能记为原工具通过。实际分批不同则单列差异。

- `file.elapsed` 覆盖解码至合并，`stages` 和 Worker 计时为主机墙钟，含调度开销。前向计数来自两个模型的 PyTorch 钩子。峰值显存沿用 Worker 统计，RSS 为进程累计峰值。
- `commit` 含结果编码和入库。`get.lookup` 为回读，`ready` 为开始响应前耗时，`seconds` 还含发送。它们互相包含，客户端网络时间也覆盖服务端处理。日志包含任务 ID，应留在受控目录。
- 回退演练先冻结提交，用 SQLite backup 生成一致副本，检查完整性。在独立副本上分别运行旧服务和换版本的新服务。核对完成时间、结果原文和任务执行次数。旧 HTTP 视图可能隐藏扩展，禁止反写归档。重启后另发新任务确认新环境生效。

## P5 解码证据

仅在独立的 E08a 服务启动前设置 `ASR_BENCH_PCM=1`。观测脚本在切片规划前流式读取本次已解码 WAV 的样本区，记录连续单声道 16 kHz PCM16 的 SHA-256、帧数和读取用时。单 Worker 串行实验按执行次序关联 `pcm` 和 `file` 事件。遇到失败按任务日志核实，禁止把前一任务的 PCM 归给下一任务。读回时间包含在 `elapsed`，不混入一般性能基线。正常服务不启用该脚本。

原轨、复制件、服务端校验使用相同的 FFmpeg 构建、选轨、声道和采样率。不同构建分别记账。B 的默认配置触发[真实对齐越界](../../docs/TRANSCRIPT_CONTRACT_PLAN.md#p5-alignment)，保留失败记录。另设 `CHUNK_TARGET_SEC=27` 与 `CHUNK_SEARCH_EXPAND_SEC=1` 的对照组只在组内比较，并核对实际响应中的参数。

## S5 局部降级

按 [E21–E26](../../../qwen3-asr-pipeline/docs/TRANSCRIPT_CONTRACT.md#partial-gates)固定任务请求位。直送和 CLI 分别创建新任务，使用同一上传件、切片配置和预热条件，验证两端均明确请求并收到 5.2 能力。另用未协商客户端验证严格路径。旧服务仅使用隔离的旧库，不接管新任务。

比较结果时从独立观测记录核对每个切片的最终识别正文与主路时间。核对欠缺时间的切片号、原因、两级有效词表、调整记录及完整时钟。对比实际前向须使用模型钩子，批次数不能替代前向次数。对完成任务记录解码、合并、持久化与回读，B 的旧失败记录仅代表提前终止的成本。

组合恢复只在隔离服务注入。先让某片主路越界，再于辅助路入口注入 OOM，核对废弃轮次标记不进入结果。分别验证重试无缺口、换片越界、拆批、耗尽、排队取消与下一任务。生产部署复核用已有短 PCM 窗口，禁止在正式服务注入故障。
