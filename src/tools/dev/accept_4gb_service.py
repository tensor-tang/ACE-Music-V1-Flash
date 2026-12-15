"""Native HTTP/CLI acceptance, measuring resident generation separately from warmup."""

import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.request
import urllib.error
from pathlib import Path

import pynvml
from benchmark_4gb import inference_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("baseline", "4gb"), required=True)
    parser.add_argument("--durations", type=int, nargs="*", default=[180, 300])
    parser.add_argument("--exercise", action="store_true")
    parser.add_argument("--keep-running", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    binary = root / "target/debug/acemusic"
    args.out.mkdir(parents=True, exist_ok=True)
    config = args.out / "config/acemusic"
    config.mkdir(parents=True, exist_ok=True)
    (config / "settings.json").write_text(json.dumps({"launch": {"mode": "auto", "vram_4gb": args.mode == "4gb"}}))
    env = inference_environment(args.gpu)
    host = f"http://127.0.0.1:{args.port}"
    env.update(
        ACEMUSIC_PYTHON=sys.executable,
        ACEMUSIC_HOST=host,
        XDG_CONFIG_HOME=str(args.out / "config"),
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
    )
    commands = [
        str(binary),
        "serve",
        "--backend",
        "pytorch",
        "--lm-backend",
        "vllm",
        "--models",
        str(args.models),
        "--out",
        str(args.out / "library"),
        "--port",
        str(args.port),
    ]
    if args.mode == "baseline":
        commands += ["--precision", "bf16", "--kv-cache-memory-bytes", str(1024**3), "--gpu-memory-utilization", "0.2"]
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)
    samples, records = [], []
    stop = threading.Event()
    started = time.monotonic()

    def monitor():
        while not stop.is_set():
            used = pynvml.nvmlDeviceGetMemoryInfo(handle, version=pynvml.nvmlMemory_v2).used
            samples.append([round(time.monotonic() - started, 4), used])
            stop.wait(0.002)

    def http(path, data=None):
        request = urllib.request.Request(
            host + path,
            data=None if data is None else json.dumps(data).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=10) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            message = error.read().decode(errors="replace")
            # A batch is admitted before the engine creates its first event file.
            # The regular client retries this short startup interval too.
            if "/events?" in path and error.code == 400 and "No such file" in message:
                return {"events": []}
            raise RuntimeError(f"{path}: {error.code}: {message}") from error

    def wait(predicate):
        deadline = time.monotonic() + 900
        while not predicate():
            if time.monotonic() > deadline:
                raise TimeoutError("Acceptance condition was not reached")
            time.sleep(0.2)

    def call(label, arguments):
        begin = time.monotonic()
        result = subprocess.run(
            [str(binary), *map(str, arguments)], env=env, cwd=root, capture_output=True, timeout=1800
        )
        record = {"label": label, "seconds": round(time.monotonic() - begin, 3), "exit_code": result.returncode}
        records.append(record)
        (args.out / f"{label}.stdout").write_bytes(result.stdout)
        (args.out / f"{label}.stderr").write_bytes(result.stderr)
        (args.out / "timings.json").write_text(json.dumps(records, indent=2))
        print(json.dumps(record), flush=True)
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace"))
        return json.loads(result.stdout)

    thread = threading.Thread(target=monitor)
    thread.start()
    process = None
    success = False
    try:
        with (args.out / "service.log").open("w") as logfile:
            process = subprocess.Popen(
                commands, env=env, cwd=root, stdout=logfile, stderr=logfile, start_new_session=True
            )
        deadline = time.monotonic() + 900
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"Service exited: {process.returncode}; see service.log")
            try:
                info = http("/api/info")
                if info.get("readiness") == "failed":
                    raise RuntimeError(f"Service warmup failed: {info}")
                if info.get("readiness") == "ready":
                    break
            except (OSError, ValueError):
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("Service warmup did not finish")
            time.sleep(0.2)
        records.append({"label": "warmup", "seconds": round(time.monotonic() - started, 3)})
        launch = http("/api/launch")
        (args.out / "launch.json").write_text(json.dumps(launch, indent=2))
        if args.mode == "4gb" and launch.get("applied", {}).get("vram_4gb") is not True:
            raise AssertionError(f"Saved one-click setting was not applied: {launch}")
        caption = "Instrumental melodic piano and acoustic guitar, warm bass, gentle drums, expressive evolving melody, studio recording."
        for duration in args.durations:
            call(
                f"warm-{duration}s",
                [
                    "run",
                    caption,
                    "--duration",
                    duration,
                    "--seed",
                    42,
                    "-o",
                    args.out / f"warm-{duration}s.flac",
                    "--json",
                ],
            )
        if args.exercise:
            song = call(
                "lyrics-abc",
                [
                    "run",
                    "Warm acoustic folk with expressive female vocals and piano",
                    "--lyrics",
                    "[Verse]\nMorning light across the sea\nA quiet song comes back to me\n[Chorus]\nWe keep the music in our hearts",
                    "--duration",
                    30,
                    "--abc",
                    "--seed",
                    43,
                    "-o",
                    args.out / "lyrics-abc.flac",
                    "--json",
                ],
            )
            call("retake", ["retake", song["id"], "--at", 5, "--seed", 44, "-o", args.out / "retake.flac", "--json"])
            call(
                "whole-song",
                [
                    "run",
                    caption,
                    "--duration",
                    30,
                    "--whole-song",
                    "--seed",
                    45,
                    "-o",
                    args.out / "whole-song.flac",
                    "--json",
                ],
            )
            batch = http(
                "/api/sessions",
                {"caption": "Instrumental jazz piano", "duration": 90, "seed": 1131, "batch": 2, "concurrency": 2},
            )
            ids = batch["batch"]
            wait(lambda: len(http("/api/info")["running"]) == 2)
            cursor = 0

            def heard_audio():
                nonlocal cursor
                events = http(f"/api/sessions/{ids[0]}/events?since={cursor}")["events"]
                if events:
                    cursor = int(events[-1]["seq"])
                return any(event["event"] == "audio" for event in events)

            wait(heard_audio)
            paused = call("concurrent-pause", ["pause", ids[0], "--json"])
            assert paused["status"] == "paused"
            wait(lambda: http(f"/api/sessions/{ids[1]}")["status"] == "complete")
            resumed = call("concurrent-resume", ["resume", ids[0], "-o", args.out / "resumed.flac", "--json"])
            assert resumed["seconds"] > 30
        success = True
    finally:
        if process is not None and (not args.keep_running or not success):
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        stop.set()
        thread.join()
        peak = max((row[1] for row in samples), default=0)
        report = {
            "success": success,
            "mode": args.mode,
            "gpu": args.gpu,
            "peak_device_bytes": peak,
            "below_4gb": peak <= 4_000_000_000,
            "timings": records,
            "service_pid": process.pid if process is not None else None,
            "service_url": host,
            "sampling_interval_seconds": 0.002,
            "kept_running": args.keep_running and success,
        }
        (args.out / "result.json").write_text(json.dumps(report, indent=2))
        (args.out / "memory.json").write_text(json.dumps(samples))
        print(json.dumps(report, indent=2), flush=True)
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
