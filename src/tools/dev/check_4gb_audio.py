"""Replay identical music tokens, conditioning and seed across audio memory modes."""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from benchmark_4gb import inference_environment


def worker(args):
    import numpy as np
    import torch

    from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
    from acemusic.backend.pytorch.dit import AceMusicFlashDiT
    from acemusic.backend.pytorch.worker import take_turns

    if args.mode == "4gb":
        os.environ["ACEMUSIC_VRAM_4GB"] = "1"
    snapshot = np.load(args.snapshot, allow_pickle=False)
    metadata = json.loads(str(snapshot["metadata"]))
    state, options = metadata["state"], metadata["options"]
    tokens = state["music_tokens"][: args.frames]
    if args.latent is not None:
        import shutil

        shutil.copyfile(args.latent, args.out / "latent.npy")
    if args.shared:
        from acemusic.pipeline import Pipeline

        commands = {
            "lm": [sys.executable, "-m", "acemusic.backend.pytorch.lm", "--checkpoint", str(args.models / "lm")],
            "audio": [
                sys.executable,
                "-m",
                "acemusic.backend.pytorch.worker",
                "--dit",
                str(args.models / "dit"),
                "--decoder",
                str(args.models / "decoder"),
            ],
        }
        reference = args.out / "reference.npy"
        np.save(reference, np.empty((0, 128), np.float32))
        pipeline = Pipeline(commands, args.out / "logs", quiet=True)
        try:
            metrics = (
                {}
                if args.latent is not None
                else pipeline.call_audio(
                    "dit",
                    {
                        "music_tokens": tokens,
                        "condition": state["condition"],
                        "reference": str(reference),
                        "out": str(args.out / "latent.npy"),
                        "seed": options["seed"],
                        "redo": False,
                        "steps": options["steps"],
                        "sampler": options["sampler"],
                        "full_context": args.frames > 768,
                    },
                )
            )
            pipeline.call_audio("decoder", {"latent": str(args.out / "latent.npy"), "out": str(args.out / "audio.npy")})
        finally:
            pipeline.close()
        (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        return
    if args.latent is not None:
        decoder = AceMusicFlashAudioDecoder(args.models / "decoder", "cuda")
        latent = torch.from_numpy(np.load(args.latent)).cuda()
        np.save(args.out / "audio.npy", decoder.decode(latent).float().cpu().numpy())
        return
    dit = AceMusicFlashDiT(args.models / "dit", "cuda")
    decoder = AceMusicFlashAudioDecoder(args.models / "decoder", "cuda")
    if args.mode == "4gb":
        dit, decoder = take_turns(dit, decoder, torch.device("cuda"))
    with torch.inference_mode():
        latent, metrics = dit.generate(
            tokens,
            state["condition"],
            np.empty((0, 128), np.float32),
            seed=options["seed"],
            steps=options["steps"],
            sampler=options["sampler"],
            full_context=args.frames > 768,
        )
        np.save(args.out / "latent.npy", latent.float().cpu().numpy())
        audio = decoder.decode(latent)
        np.save(args.out / "audio.npy", audio.float().cpu().numpy())
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--mode", choices=("baseline", "4gb"), required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=768)
    parser.add_argument("--latent", type=Path, help="Compare decoder modes using exactly the same saved latent")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--shared", action="store_true", help="Include the real LM pools and shared GPU context")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args)
    else:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)
        samples = []
        stop = threading.Event()

        def monitor():
            while not stop.is_set():
                samples.append(pynvml.nvmlDeviceGetMemoryInfo(handle, version=pynvml.nvmlMemory_v2).used)
                stop.wait(0.002)

        thread = threading.Thread(target=monitor)
        thread.start()
        started = time.monotonic()
        command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker"]
        try:
            with (args.out / "replay.log").open("w") as logfile:
                result = subprocess.run(
                    command, env=inference_environment(args.gpu), stdout=logfile, stderr=subprocess.STDOUT
                )
        finally:
            stop.set()
            thread.join()
            pynvml.nvmlShutdown()
        report = {
            "exit_code": result.returncode,
            "peak_device_bytes": max(samples),
            "seconds": round(time.monotonic() - started, 3),
            "shared": args.shared,
            "below_4gb": max(samples) <= 4_000_000_000,
        }
        (args.out / "result.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
