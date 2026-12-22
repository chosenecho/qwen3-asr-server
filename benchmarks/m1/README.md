# AMD M1 复现

在已有 ROCm PyTorch 的 Python 3.12 环境中，将本目录复制到独立的 Linux 工作目录。模型与语料只保存在工作目录。共享 GPU 上通过算力机任务队列串行执行推理。

```bash
bash setup.sh --vllm
export HSA_ENABLE_DXG_DETECTION=1 HF_HUB_OFFLINE=1
export MIOPEN_FIND_MODE=FAST OMP_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
env/bin/python bench.py --pairs 8:8,16:16,4:4 --repeat 2 --name fp16
env/bin/python bench.py --pairs 16:8,32:8 --repeat 3 --name sweep
env/bin/python bench.py --dtype bfloat16 --pairs 16:8,8:8 --repeat 2 --name bf16
env/bin/python bench.py --compile both --pairs 16:8 --repeat 2 --name compiled
env/bin/python compare.py fp16-8-8-0.json fp16-*.json sweep-*.json bf16-*.json
```

- 默认从 FLEURS 中文普通话和美式英文验证集各取前 16 条，语言内按时长排序。使用 `--count 409` 覆盖两组全部 803 条。保持对比双方输入一致。
- `--pairs` 指定识别和对齐的批次。每组先预热一批，计时前后同步 GPU。首轮仍可能包含新形状的编译与选型开销。
- 从内存中的 16 kHz 音频开始，计入特征处理、全部识别、文本解码、对齐和时间戳解码。排除模型加载、文件读写、评分、HTTP 和长音频切片。峰值显存仅统计 PyTorch 已分配张量，CPU 秒为进程累计时间。
- 中文 CER 和英文 WER 使用 NFKC、大小写归一与去标点，中文去空格。对齐比较只覆盖分词一致的片段，报告匹配数量和起止点绝对偏移。FLEURS 无词级时间真值。
- `setup.sh --vllm` 额外准备 vLLM 使用的原格式权重。双模型运行时，vLLM 的识别进程独立分配显存，因此脚本记录的峰值张量和 CPU 时间仅覆盖主进程，不可与纯 Transformers 的整进程占用直接比较。

## vLLM ROCm

在独立的 ROCm vLLM 环境中安装 librosa、soundfile、jiwer。当前机器沿用已安装的 0.31.0+rocm723。WSL2 环境下关闭该进程的 ROCprofiler 注册，避免因缺少 KFD 拓扑而退出。

```bash
export ROCPROFILER_REGISTER_ENABLED=0 VLLM_TARGET_DEVICE=rocm VLLM_WORKER_MULTIPROC_METHOD=spawn
export MIOPEN_FIND_MODE=FAST OMP_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
vl/bin/python run_vllm.py
vl/bin/python bench.py --vllm --pairs 32:8,32:4 --repeat 2 --name dual
env/bin/python compare.py fp16-8-8-0.json dual-*.json
```

第一条 Python 命令单测识别，第二条让两个模型同卡常驻，关闭前缀和多模态处理器缓存。识别批次表示每次送入 vLLM 的片段数，引擎内部并发上限由 `--seqs` 控制，默认 16。

## 完整验证集

使用相同的离线数据、批次和上面的环境变量，串行运行两种配置。vLLM 先在 CPU 构建对齐模型，再初始化引擎，最后将对齐模型移入同一张显卡，避免同名配置注册冲突。

```bash
env/bin/python bench.py --count 409 --pairs 32:8 --name allhf
vl/bin/python bench.py --vllm --count 409 --pairs 32:8 --name allvl
env/bin/python compare.py allhf-32-8-0.json allvl-32-8-0.json
```

## 第二轮 AMD 优化

使用与首轮相同的音频、模型版本、FP16、贪心解码和 256 Token 上限。所有命令在已准备好的独立工作目录内串行执行，运行前保留首轮的 `allhf-32-8-0.json`。本机共享任务脚本在进入目录后取消了 LD_LIBRARY_PATH 的覆盖。

```bash
export HSA_ENABLE_DXG_DETECTION=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3
export MIOPEN_FIND_MODE=FAST TOKENIZERS_PARALLELISM=false
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
env/bin/python bench.py --count 409 --pairs 64:8 --encoder 16 --name r2full
env/bin/python bench.py --count 409 --pairs 64:8 --encoder 16 --prefetch --repeat 2 --name r2pref
env/bin/python bench.py --count 409 --pairs 64:8 --encoder 16 --gpu-mel --channels-last --repeat 2 --name r2layout
env/bin/python audit.py allhf-32-8-0.json r2full-*.json r2pref-*.json r2layout-*.json
```

- `--encoder 16` 把每批最多 64 条的编码工作拆为最多 16 条一组，按特征掩码裁去整块尾部填充。解码仍由 Transformers generate 完成。
- `--prefetch` 只提前准备下一批特征，队列容量为一。预取和线程池的生命周期均计入本轮耗时。
- `--gpu-mel` 调用 HF 特征提取器的 GPU 实现。`--channels-last` 只转换卷积权重布局。
- `--batch-windows` 和 `--graph` 分别试验带掩码的窗口合批和静态 KV 缓存单步图重放。两者依赖当前 Transformers 内部接口，仅供离线基准使用。
- `audit.py` 按语料键匹配，核验文件、参考文本、音频时长、速度和错误率。只在完整集合上比较正式成绩，按片段统计错误数增减。时间戳偏移仅比较分词完全相同的片段。

## 第三轮全量复现

沿用第二轮环境变量和基线文件。以下命令独立预热，按顺序执行。

```bash
run_trial() {
    env/bin/python bench.py --count 409 --encoder 16 --prefetch --name "$@"
}
run_trial r3big --pairs 96:16
run_trial r3flash --pairs 64:8 --varlen
run_trial r3graph --pairs 64:16 --varlen --graph
run_trial r3wide --pairs 96:16 --varlen
run_trial r3sort --pairs 128:16 --varlen --sort-duration --channels-last --repeat 2
run_trial r3cl --pairs 96:16 --varlen --channels-last --repeat 2
run_trial r3kv --pairs 128:8 --varlen --sort-duration --reserve --repeat 2
run_trial r3restore --pairs 128:8 --varlen --sort-asr --channels-last --reserve --repeat 2
env/bin/python audit.py allhf-32-8-0.json r2pref-*.json r3*.json > round3-results.json
```

- `--varlen` 将音频窗口边界直接传给 PyTorch 的变长 Flash Attention，依赖当前 ROCm、PyTorch 和 Transformers 版本。
- `--sort-duration` 在读入语料时跨语言按时长排序。相比之下，`--sort-asr` 在计时内排序，识别后还原顺序，对齐分组与基线相同。
- `--reserve` 使用 Transformers 动态缓存接口，每层预留 96 个位置，用完后扩容。仅用于单批贪心解码，仍以 256 个新词元为上限。
