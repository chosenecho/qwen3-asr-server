# M3 · 连续录音质量对照

使用与 [M2](../m2/README.md) 相同的 ROCm 环境、模型与算力机队列。数据源为 [AISHELL-4 测试集](https://huggingface.co/datasets/AISHELL/AISHELL-4) 的 S_R004S03C01 和 [TED-LIUM 长音频验证集](https://huggingface.co/datasets/distil-whisper/tedlium-long-form) 的 8 场演讲。下载脚本固定文件版本与 SHA256。原始音频、参考文本和逐词结果留在独立工作目录。

## 复现

在 M1 工作目录下创建 m3 子目录。SERVER 指向 Server 仓库，复用已准备好的 env、asr、fa。依赖包括 FastAPI、NumPy、soundfile、PyArrow、Jiwer、Silero VAD 6.3、ONNX Runtime 1.32.0。实测直接使用 wheel 内的 ONNX 模型和 CPU 执行器，音频读写由 soundfile 完成。

```bash
mkdir -p m3 && cd m3
export PYTHONPATH="$PWD/deps:$SERVER:$SERVER/benchmarks/m1"
export HSA_ENABLE_DXG_DETECTION=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export MIOPEN_FIND_MODE=FAST TOKENIZERS_PARALLELISM=false TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
M3="$SERVER/benchmarks/m3"
../env/bin/python "$M3/fetch.py"
../env/bin/python "$M3/prepare.py"
export HF_HUB_OFFLINE=1
../env/bin/python "$M3/replay.py" --prefix inputs --channels channel0 mean peak
../env/bin/python "$M3/replay.py" --prefix sweep fixed energy vad vad26
../env/bin/python "$M3/repair.py" sweep-fixed.json repaired-fixed.json
../env/bin/python "$M3/score_long.py" inputs-*.json sweep-*.json repaired-fixed.json > summary.json
```

## 口径

- 全部源音频原生 16 kHz。中文会议切片对照固定第 1 声道。声道实验使用完全相同的第 1 声道 VAD 切点，仅比较第 1 声道、8 声道均值、整条第 1 声道峰值缩放至 0.95。
- 固定切片每 20 秒切一次。低能量与 Silero VAD 在标称切点前后 3 秒搜索，VAD 无合适停顿时回退到低能量。26 秒方案最大片长不超过 32 秒。切点连续且覆盖全部样本，不用标注决定切点。
- 按录音拼回全文，再用 M1 文本规范化和 Jiwer 计算 CER/WER。中文参考按五轨非空发言起点排序，去除非语音标记。英文为八场演讲的总编辑数除以总参考词数。边界重复候选仅统计相邻片段首尾完全相同且至少 4 字或 3 词的情况，不直接判定为幻觉。
- 空文本保留片段位置并跳过对齐。异常时间戳先将该段单独重对齐，仍失败则在原始实验中标记。局部修复只尝试替换出错片段右端的切点，按 VAD 停顿重识别相邻两段。正式 Worker 保持严格校验。
- 中文时间指标只比较所有方案共同命中的发言边界。取规范化首尾各 6 个字符，要求在参考和对齐文本中都只出现一次，计算与 TextGrid 发言起止点的绝对偏移。没有逐词真值。空白、越界和零时长词单列。
- 速度计入从内存取片、识别、逐词对齐、异常重对齐和时间轴还原。排除模型加载、预热、源文件解码、离线切点搜索、文件读写和评分。修复组额外计入局部音频读取与重识别，不含独立进程模型冷启动。

## 第二轮 · 中文长录音

沿用上面的环境，在独立的 m3 目录运行。expand.py 并行下载、校验和切片，后续三个推理程序依次独占同一张卡。评分仅需 CPU，可先传入已完成的文件。重跑时使用空目录，避免混用不同批次。

```bash
../env/bin/python "$M3/expand.py"
../env/bin/python "$M3/replay.py" --prefix limits --manifest expanded.json 20 26 16 24 28 30
../env/bin/python "$M3/contrast.py" pad250 prev24 pad500 prev64 pad1000
../env/bin/python "$M3/recheck.py"
../env/bin/python "$M3/replay.py" --prefix repeat --manifest expanded.json 28 20
../env/bin/python "$M3/assess.py" limits-*.json compare-*.json repeat-*.json > round2.json
```

- 四场 AISHELL-4 会议均用第 1 声道。按起点排序所有非空发言，整场计分，再按参考字数加权。两场 S 录音几乎无人同时发言，L、M 两场多人同时发言较多，分别汇总。参考发言的先后顺序会影响多人同时说话时的字错率。
- 切片时长为标称值，16 至 26 秒组搜索前后 3 秒，28 和 30 秒组分别搜索前后 2 秒和 1 秒，以满足 32 秒上限。所有对照组沿用 20 秒组的切点。
- pad 数字为每侧扩展的毫秒数。按词时间中点归属原片段，恰好落在切点的词归右段。control-pad0 用相同方式从对齐词拼回文本。invalid_windows 检查整段对齐，invalid_words 检查保留词在实际输入窗口内且起点不倒退，cross_core 另计越过原切点的词。
- prev 数字为同一录音上一片第一遍识别文本的末尾字符数。首段、断点和空白后清空。只用上一片的结果，第二遍输出不回灌。two_pass_rtfx 包含两遍推理。new_prefix_matches 统计改变后前四字在前文出现的片段，仅作疑似复述提示。
- guard 是用两遍已有结果做的离线对照。当前片新增与上片第一遍末尾相同的连续四字或更多时，整片退回第一遍。guard-full 另外恢复从非空变空的片段，guard-vad 只在 Silero 检出语音时恢复这类空白。三种对照均不看参考文本，速度沿用两遍实测，不含离线筛选。
- 生成达到 256 个词元且未结束时，仅将该片在中部低能量处拆短重识别，再做整片对齐。errors_avoided 对比保留截断草稿时的整场编辑数。重叠组按词合并，无法直接代入草稿。recheck 另对两侧词距切点均不超过 80 毫秒的片段，在距原点 0.3 至 1.5 秒的范围内寻找低能量位置。仅当新结果非空、时间有效且不再紧贴切点时替换，不用标注筛选。
- recheck 同时扫描各片长组中相邻片段的起点倒退，单独输出 compare-time 结果。两类重切分开评估。repeat 反转两个候选的运行顺序，changed 按片统计规范化文本差异，words_identical 比较对齐词及起止时间。
- round 对起点倒退另做离线修正。只有前片越界的尾词均为零时长且越界不超过对齐模型的一个时间步长时，才将其移回原切点。保留原始结果和修正后的独立评分。
- 第二轮的六字时间匹配还要求整场文本编辑对齐确认位置，避免相近句子误配。共同边界随参与比较的组别变化，跨轮不可直接比较。最终结论见[结果汇总](../../docs/RESULTS.md)。

## 第三轮 · 时间戳

heldout.py 取 AISHELL-4 另外四场完整会议，movies.py 下载两段 Wikimedia Commons 中文访谈的 240p WebM，使用 ffprobe 校验视频和音轨，再用 FFmpeg 转成 16 kHz 单声道浮点音频。视频没有逐词参考，只报告结构和速度。

```bash
../env/bin/python heldout.py
../env/bin/python replay.py --manifest heldout.json --prefix hold 20 28
../env/bin/python movies.py
../env/bin/python replay.py --manifest movies.json --prefix movie 20 28
../env/bin/python phase.py heldout.json hold-28.json hold-20.json --shifts 20 40 60
../env/bin/python phase.py movies.json movie-28.json movie-20.json --shifts 20 40 60
../env/bin/python evaluate_timing.py > round3.json
```

phase.py 在同一片音频前面增加 20、40、60 毫秒静音，只重新做强制对齐，不重跑识别。fuse_times 取原结果与 40 毫秒结果的逐点中位数。display_times 只在已有静音间隔中扩展字幕显示区间，不修改识别时间戳。
