# 单卡 4 GB 模式

在网页“设置”中勾选“单卡 4 GB 显存模式”，保存并重启服务；取消勾选即可恢复普通模式。这个选项独立于自动/手动启动配置。

命令行也可以启用：

```sh
CUDA_VISIBLE_DEVICES=5 acemusic serve --models /path/to/ACE-Music-V1-Flash --vram-4gb
```

原生 Windows 可在 PowerShell 中启动：

```powershell
acemusic service start --models .\models --vram-4gb
```

Python 入口支持同名参数；也可以设置 `ACEMUSIC_VRAM_4GB=1`。每个实例只使用 `CUDA_VISIBLE_DEVICES` 选中的一张卡，LM 和音频模型共用该卡的一个 CUDA 进程/上下文。这里的 GB 按十进制计算：4,000,000,000 字节，比 4 GiB 更严格。

Linux 实测环境为 CUDA 13、PyTorch 2.14.0、vLLM 0.34.0、nvCOMP 6.1 和 NVIDIA H20。原生 Windows 使用项目锁定的 Windows vLLM 与 CUDA 13。两种平台的托管 vLLM 环境都会安装 nvCOMP 6.1。手动环境可执行 `uv pip install --python /path/to/python nvidia-libnvcomp-cu13==6.1.0.15`。权重使用原始 BF16 `lm/`、`dit/` 和 `decoder/`。

## 如何节省显存

- LM 矩阵以无损格式存储，每次计算前恢复原始 BF16 位模式，再使用 vLLM 原来的矩阵乘法。固定宽度指数编码保留全部符号和尾数，异常值保留原始 16 位；压缩不合适的矩阵使用 nvCOMP ANS。加载时逐矩阵检查逐位恢复结果。
- Windows 将较大的压缩矩阵保留在锁页主存，在对应的 BF16 计算前传入 GPU，以降低模型装载的整卡显存峰值。CUDA 驱动在切换阶段时保留虚拟地址，恢复后可继续回放原 CUDA Graph。
- 全词表的 embedding 保留在主存。支持 AVX512 BF16、至少 32 个计算线程的 CPU 用原 BF16 权重计算完整输出头；其他机器使用分块 GPU 输出头。没有删减词表，也没有通过屏蔽 token 节省内存。
- LM 和音频阶段交替占用同一 GPU。暂停 LM 后，保存全部 vLLM 内存池，包括 KV、循环状态和 CUDA Graph 相关数据；恢复时保持原地址。不会使用丢弃 KV 的普通 sleep 调用。
- DiT 的 12 个 block 按需交换，两个文本编码器分别加载，DiT 与音频解码器轮流驻留。FP32 解码器还分开驻留共享前缀与双声道分支；明确设置的解码精度会保留。
- 音频调用临时恢复独立音频进程原有的矩阵乘法精度和 cuDNN SDPA 设置，防止继承 vLLM 的全局设置；调用结束后恢复 LM 设置。

默认循环深度仍为 2，支持原来的 1/2/3；上下文仍为 24,576 token，采样参数、16 步 midpoint、48 kHz 双声道及解码窗口均保留。预填充按 64 token 调度，属于分块执行，不是截短上下文。歌词、ABC、整曲生成、重做、暂停/恢复及并发请求沿用原接口。主存占用和 PCIe 传输会增加。

CPU 输出头的速度取决于 CPU 带宽、BF16 指令和线程数。`ACEMUSIC_4GB_CPU_HEAD=0` 可选择无损 GPU 分块输出头；这只是性能选择，不改变完整词表计算。

## 可复现实测

测试脚本位于 `src/tools/dev/`：

- `benchmark_4gb.py`：包含模型冷启动的一次性生成。
- `accept_4gb_service.py`：实际 Rust HTTP/CLI 服务，分别记录预热和常驻生成，附加歌词/ABC、重做、整曲、双请求并发、暂停和恢复验收。
- `check_4gb_audio.py`：使用同一保存状态重放 DiT/解码器，`--shared` 包含真实 LM 进程和已驻留的内存池，`--latent` 单独对比解码器。

例如，先 `cargo build --locked`，再用实际推理环境运行（两次是各自单卡的独立服务）：

```sh
/path/to/inference/python src/tools/dev/accept_4gb_service.py --gpu 0 --port 18085 --mode baseline --models /path/to/models --out /path/to/baseline-evidence
/path/to/inference/python src/tools/dev/accept_4gb_service.py --gpu 5 --port 18084 --mode 4gb --models /path/to/models --out /path/to/4gb-evidence --exercise
```

所有测试实例均设置单张可见 GPU；在不同卡上同时执行的是独立实验。显存使用 NVML v2 的整卡 `used`，包括 CUDA 上下文、启动、编译和生成；常驻验收每 2 ms 采样，一次性生成每 10 ms 采样。驱动报告的独立 `reserved` 不算程序分配，口径与 `nvidia-smi memory.used` 一致。采样峰值不等同于对所有硬件、所有输入的数学上限。

实测机器为 8 张 H20 的服务器，CPU 为双路 AMD EPYC 9K84；保留原 GPU 3 服务，使用其他卡进行独立实验。这里是在大显存卡上测到程序占用低于 4 GB；没有物理 4 GB 卡可供验证，不能据此承诺其他架构和驱动上的峰值及速度。

完整原始日志、NVML 采样和生成文件保存在测试机 `<EVIDENCE_DIR>`，不提交音乐文件和模型权重。最终测量汇总见本目录的 `results.json`。

原生 Windows 11 另在 RTX 5060（8 GB）上实测，使用 BF16 原权重、Windows vLLM 0.33.0 和同一随机种子。启动和预热整卡峰值为 3,490,709,504 字节，20 秒及约 60 秒正式生成的整卡峰值均为 3,497,000,960 字节。20 秒测试与权重主存卸载前的 BF16 参考相比，原始浮点 PCM 和导出的 WAV 均逐字节一致。约 60 秒的测试生成并导出用时 312.2 秒。峰值包含 Windows 桌面占用。

2026-12-15 常驻服务实测（相同描述、seed 42；预热完成后从 CLI 发起请求，计时包括生成与 FLAC 导出）：

| 请求时长 | 普通模式 | 单卡 4 GB 模式 | 时间比 | 低显存模式实际音频时长 |
| --- | ---: | ---: | ---: | ---: |
| 3 分钟 | 38.080 s | 98.977 s | 2.60 倍 | 179.68 s |
| 5 分钟 | 62.823 s | 163.170 s | 2.60 倍 | 299.92 s |

普通模式使用 GPU 0，整卡峰值 13,221,101,568 字节；低显存模式使用 GPU 5，包含启动及以上两次生成、歌词/ABC、重做和整曲生成的峰值 3,635,478,528 字节。普通/低显存服务预热分别为 55.823 / 83.793 秒，单独计时，不混入常驻生成时间。采样可能自然提前输出结束 token，所以音频时长略小于请求时长；没有截短 3/5 分钟能力。

GPU 6 的共享进程 299.04 秒整曲重放峰值 3,566,272,512 字节；GPU 4 的原 FP32 解码器重放峰值同为 3,566,272,512 字节；GPU 1 的循环深度 3、6 秒冷启动生成峰值 3,725,656,064 字节；GPU 6 的 GPU 分块输出头、6 秒冷启动生成峰值 3,901,816,832 字节。后两项是配置冒烟验证，不用它们推断长曲耗时。

最终独立功能验收 `native-exercises-verified` 全部通过：歌词/ABC 23.980 秒，重做 13.708 秒，整曲模式 21.755 秒；两首 90 秒请求并发，第一首暂停时第二首继续并完成，第一首恢复生成后得到 89.96 秒音频。包括启动、全部功能及并发暂停恢复的整卡峰值为 3,639,672,832 字节。此轮因新的编译缓存首次使用而预热 123.622 秒，独立保留该记录。

网页开关另做了真实浏览器验收：实际取消勾选并点击“保存并重启”，等待普通模式 ready；再实际勾选并保存，等待 4 GB 模式 ready。两次均检查保存值与运行配置一致，最终保留开启状态。原始记录为 `web-toggle-live.json`，未拦截保存请求。

还在 GPU 6 补测了 668 词歌词加 ABC 的 300 秒请求：实际输出 293.12 秒（模型自然结束）、48 kHz 双声道；整卡峰值 3,606,118,400 字节，包含冷启动、规划、ABC 和音频导出的总耗时 272.514 秒。所有采样有限，按 5 秒分块检查没有 RMS 低于 `1e-5` 的静音块。该测试与 GPU 5 上独立的网页重启验证同时运行，不能拿总耗时与上表常驻生成时间直接相比。歌词夹具已提交到 `src/tools/dev/fixtures/vram_4gb_lyrics.txt`，可用 `benchmark_4gb.py --duration 300 --abc --lyrics-file src/tools/dev/fixtures/vram_4gb_lyrics.txt --caption "Female vocal acoustic pop with piano and guitar"`（补上常规的 gpu/mode/models/out 参数）复测。

## 数值与回归检查

对保存的 7,476 个音乐 token（299.04 秒）使用相同条件、seed 和 16 步采样，实际共享 LM 进程生成的 latent `[7476,128]`、PCM `[14353920,2]` 与普通 PyTorch 实现逐位一致，最大绝对误差均为 0，SNR 为无穷大。该次整卡峰值为 3,566,272,512 字节。这验证固定输入的音频计算；CPU/GPU 输出头的浮点归约及不同预填充分块不保证相同 seed 最终采样出逐 token 相同的歌曲。

显式 `ACEMUSIC_DECODER_HALF=0` 的 FP32 解码器使用完全相同的 `[128,128]` latent 对比，共享前缀/分支分开驻留后，`[245760,2]` PCM 仍逐位一致，最大误差为 0。短输入的不同 SDPA 算法并不保证整个 DiT 重放逐位一致，不能将该解码器对比推广成所有输入、所有硬件的逐样本一致承诺。

显卡回归覆盖全部 65,536 个 BF16 位模式的 ANS 恢复、指数编码异常值、CUDA Graph 重放和原矩阵乘法一致性。音频设置恢复、异常后恢复、一次音频窗口只交接一次、辅助转谱保留精度转 CPU、设置持久化和网页开关也有回归检查。

主观试听是独立验收项。用户已于 2026-12-15 检查试听包并反馈“我看过了没问题”，人工验收已确认；数值检查的范围仍按以上记录说明。

必需检查已执行：Rust build/test/clippy、CLI compatibility、service、HTTP parity、完整 Python unittest、网页 Node 测试、显卡回归、CLI 文档与 uv.lock 检查。完整 Python 检查的 3 项错误（CPU 模型测试误选已安装的 GPU-only FLA）和 HTTP parity 的 2 项失败（FLAC 固定哈希、历史列表排序）均在保留的基线提交的独立工作树和基线二进制上复现。基线原为 `5b17b88`，按用户要求更改提交作者后为 `3689e92`，代码树相同。未修改这些原有测试的预期来掩盖失败。详细计数与日志名见 `results.json`。

8080 部署模板和启停说明见 [deployment_8080.md](deployment_8080.md)。
