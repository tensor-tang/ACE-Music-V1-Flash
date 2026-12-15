"""Measure an entire generation's single-card NVML peak, including cold startup.

Run in the inference environment. Every invocation uses exactly one GPU. Concurrent
invocations on *different* GPUs are independent baseline/optimized experiments.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pynvml


def inference_environment(gpu):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[3])
    site = Path(sys.prefix) / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    libraries = [site / "torch/lib", *sorted((site / "nvidia").glob("*/lib"))]
    env["LD_LIBRARY_PATH"] = ":".join(map(str, libraries)) + ":" + env.get("LD_LIBRARY_PATH", "")
    env.pop("ACEMUSIC_LOW_VRAM", None)
    env.pop("ACEMUSIC_VRAM_4GB", None)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--mode", choices=("baseline", "4gb"), required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--duration", type=int, default=6)
    parser.add_argument(
        "--caption",
        default="Instrumental melodic piano and acoustic guitar, warm bass, gentle drums, expressive evolving melody, studio recording.",
    )
    parser.add_argument("--lyrics-file", type=Path)
    parser.add_argument("--abc", action="store_true")
    parser.add_argument("--whole-song", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)

    def device_memory():
        # NVML v1 includes the driver's 586 MiB reserved pool on this H20; v2
        # separates it, matching nvidia-smi's memory.used. CUDA contexts still count.
        return pynvml.nvmlDeviceGetMemoryInfo(handle, version=pynvml.nvmlMemory_v2)

    initial = device_memory().used
    if initial > 64 * 2**20:
        raise RuntimeError(f"GPU {args.gpu} is not idle: {initial} bytes allocated")
    env = inference_environment(args.gpu)
    command = [
        sys.executable,
        "-m",
        "acemusic.generate",
        "--backend",
        "pytorch",
        "--lm-backend",
        "vllm",
        "--models",
        str(args.models.resolve()),
        "--out",
        str((args.out / "songs").resolve()),
        "--caption",
        args.caption,
        "--duration",
        str(args.duration),
        "--seed",
        "42",
    ]
    if args.mode == "4gb":
        command.append("--vram-4gb")
    else:
        command += ["--kv-cache-memory-bytes", str(1024**3), "--gpu-memory-utilization", "0.20"]
    if args.whole_song:
        command.append("--whole-song")
    if args.lyrics_file is not None:
        command += ["--lyrics", args.lyrics_file.read_text(encoding="utf-8")]
    if args.abc:
        command.append("--abc")
    readings = []
    stop = threading.Event()
    start = time.monotonic()

    def sample():
        while not stop.is_set():
            readings.append([round(time.monotonic() - start, 4), device_memory().used])
            stop.wait(0.01)

    monitor = threading.Thread(target=sample)
    monitor.start()
    try:
        with (args.out / "generation.log").open("w") as logfile:
            process = subprocess.Popen(command, stdout=logfile, stderr=subprocess.STDOUT, env=env)
            code = process.wait()
    finally:
        stop.set()
        monitor.join()
    peak = max(reading[1] for reading in readings)
    result = dict(
        mode=args.mode,
        gpu=args.gpu,
        gpu_name=pynvml.nvmlDeviceGetName(handle),
        gpu_uuid=pynvml.nvmlDeviceGetUUID(handle),
        requested_seconds=args.duration,
        command=command,
        exit_code=code,
        wall_seconds=round(time.monotonic() - start, 3),
        peak_device_bytes=peak,
        peak_device_mib=round(peak / 2**20, 2),
        below_4gb=peak <= 4_000_000_000,
        initial_device_bytes=initial,
        driver_reserved_bytes=device_memory().reserved,
        sampling_interval_seconds=0.01,
        includes_cold_start=True,
    )
    (args.out / "memory.json").write_text(json.dumps(readings))
    (args.out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    pynvml.nvmlShutdown()
    return code or (2 if args.mode == "4gb" and not result["below_4gb"] else 0)


if __name__ == "__main__":
    sys.exit(main())
