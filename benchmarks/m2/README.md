# M2 · AMD 单卡 Worker

仅处理已切分的 16 kHz 单声道音频，每段 0–32 秒（不含 0）。输入一个 JSON 数组占一行，每行独立返回结果，时间戳为片段内的秒数。进程常驻，串行处理各行。长音频切分由 M3 负责。

使用 [M1](../m1/README.md) 的 Python 3.12、PyTorch 2.9.1 ROCm 7.2 和 Transformers 5.27.1 环境。以下命令从已准备好 `env/`、`asr/`、`fa/` 和验证集的 M1 工作目录执行。将 SERVER 指向 Server 仓库根目录，RX 7800 XT 共享算力机通过 pc run 串行运行。

```bash
export PYTHONPATH="$SERVER:$SERVER/benchmarks/m1"
export HSA_ENABLE_DXG_DETECTION=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3
export MIOPEN_FIND_MODE=FAST TOKENIZERS_PARALLELISM=false TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
printf '%s\n' '["a.wav","b.wav"]' '["b.wav","a.wav"]' | env/bin/python -m app.amd .
```

默认启用 M1 的变长注意力、预留 KV 和 channels-last，依赖锁定版本的内部接口。`--standard` 可关闭这三项并将识别上限改为 64。两个模式均使用 FP16、16 条分组编码和贪心解码。达到 256 个新词元时返回错误，避免输出截断文本。

## 性能与质量对照

```bash
mkdir -p m2
env/bin/python "$SERVER/benchmarks/m2/profile_m1.py" --count 409 --pairs 128:8 --encoder 16 --prefetch --varlen --sort-asr --channels-last --reserve --name m2/profile
env/bin/python "$SERVER/benchmarks/m2/run_worker.py" --name m2/full --repeat 2
env/bin/python "$SERVER/benchmarks/m2/run_worker.py" --mixed --name m2/mixed
env/bin/python "$SERVER/benchmarks/m2/run_worker.py" --mixed --regroup --name m2/regroup
```

剖析只运行一个计时轮次，预热后清空计数。编码器的 GPU 事件区间包含卷积和可能的等待，不能与各卷积耗时相加。Future 等待是主线程等待预取的墙钟时间。

实验开关 `--regroup` 在原分组按每组最长音频补齐后的总时长超过实际时长 1.2 倍时启用。每累计至少 1,024 条或到达尾批，按识别文本是否含汉字及音频时长排序对齐，再按原位置还原。阈值和分组策略尚在评估，不使用语料的语言标签。

Worker 测量从内存 PCM 开始，包含输入检查、组批、预取、识别、对齐和结果校验。每轮输出原始结果和 `*.metrics.json` 汇总。顶层 asr_s 按总耗时减去对齐阶段计算，含调度开销，worker.asr_s 单列识别阶段。wait_s 已包含在阶段耗时内。混排使用固定随机种子 42，仍按片段 ID 与首轮全量基线核对。

## 连续请求与显存验证

沿用以上环境与工作目录。每组启动一个 Worker，预热一次，组内请求连续执行，最后统一评分。输出目录须为新目录。已归档的 load-memory 为修正前数据，现版执行 memory 对应 load-adaptive。

```bash
for case in pairs memory lengths stream; do
    env/bin/python "$SERVER/benchmarks/m2/load.py" "$case" "m2/load-$case" || exit 1
done
env/bin/python "$SERVER/benchmarks/m2/summarize_load.py" \
    m2/load-pairs m2/load-memory m2/load-lengths m2/load-stream > load-results.json
```

- pairs 使用 42 和 87 两个种子打乱全部 803 条，按原分组、重组、重组、原分组执行。积压阈值统一为 1,024，隔离对齐分组影响。核对每对识别文本一致。
- memory 在一个进程内反复处理最长 128 条。只修改该进程的 PyTorch 分配器上限，每轮前清理空闲缓存，观察不限额、11 GiB、9 GiB、11 GiB、恢复不限额。上限包括模型，不等于其他进程实际占卡。
- lengths 将最短和最长各 128 条交替执行三次。stream 从按时长排序的语料每三条抽一条，取前 256 条，交错拆为 16、64、256 条每请求，各处理同一集合一次。
- 整组速度包含请求间隔及额度设置，分组速度按总音频秒数除以各次 Worker 墙钟耗时之和。质量与 M1 首轮同一子集比较。over_240ms 为分词一致且任一词边界相对偏移超过 240 ms 的片段次数。
