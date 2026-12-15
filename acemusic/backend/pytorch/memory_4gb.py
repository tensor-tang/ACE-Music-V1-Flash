"""Lossless single-GPU memory scheduling; never changes weights or sampling."""

import os
from pathlib import Path
from time import perf_counter, sleep


def enabled():
    return os.environ.get("ACEMUSIC_VRAM_4GB") == "1"


def storage_format(threads=None):
    """The AOT cache and the loader must agree on the encoded tensor layout."""
    threads = int(os.environ.get("OMP_NUM_THREADS", "1")) if threads is None else threads
    return "packed" if os.environ.get("ACEMUSIC_4GB_CPU_HEAD") != "0" and threads >= 32 else "ans"


def cache_bytes(depth):
    """Keep the full 24,576-token context at every supported loop depth."""
    return {1: 336, 2: 432, 3: 544}[depth] * 2**20


def limit_allocations(parked_bytes=0):
    """Cap allocator residency on larger test/production cards, including parked pools.

    Leave 1 GB for the CUDA context, loaded kernels and libraries. On a physical
    small card, the driver is the limit: Torch counts parked virtual allocations
    as resident and cannot apply this fraction there.
    """
    import torch

    total = torch.cuda.get_device_properties(0).total_memory
    if total > 6 * 2**30:
        budget = 3_100_000_000 if os.environ.get("ACEMUSIC_4GB_CPU_HEAD") == "0" else 3_000_000_000
        torch.cuda.set_per_process_memory_fraction(min(1.0, (budget + parked_bytes) / total))


class PreserveCacheWorker:
    """vLLM worker extension: preserve *all* pools, including recurrent and KV state.

    Ordinary vLLM sleep discards KV state. This RPC instead backs up every tagged
    allocation and restores its original virtual address, keeping captured graphs valid.
    The caller must stop scheduling with pause_generation(mode="keep") first.
    """

    def park_music_memory(self):
        import torch
        from vllm.device_allocator import get_mem_allocator_instance

        torch.cuda.synchronize()
        allocator = get_mem_allocator_instance()
        tags = tuple({entry.tag for entry in allocator.pointer_to_data.values()})
        allocator.sleep(offload_tags=tags)
        torch.cuda.empty_cache()
        # Torch also counts cuMem's released virtual segments. Account for all
        # such reservations so that its limiter describes *audio residency*.
        limit_allocations(torch.cuda.memory_reserved())

    def restore_music_memory(self):
        import torch
        from vllm.device_allocator import get_mem_allocator_instance

        if torch.cuda.get_device_properties(0).total_memory > 6 * 2**30:
            torch.cuda.set_per_process_memory_fraction(1.0)
        get_mem_allocator_instance().wake_up()
        torch.cuda.synchronize()

    def run_music_audio(self, request):
        """Run audio in the same CUDA context, after parking the complete LM pools."""
        import torch

        # vLLM chooses 'high' globally. The original independent audio process uses
        # Torch's 'highest' default; sharing a context must not enable TF32 for it.
        precision = torch.get_float32_matmul_precision()
        cudnn_sdp = torch.backends.cuda.cudnn_sdp_enabled()
        torch.set_float32_matmul_precision("highest")
        # Importing vllm.platforms.cuda disables cuDNN SDPA globally as well.
        torch.backends.cuda.enable_cudnn_sdp(True)
        try:
            return self._run_music_audio(request)
        finally:
            torch.set_float32_matmul_precision(precision)
            torch.backends.cuda.enable_cudnn_sdp(cudnn_sdp)

    def _run_music_audio(self, request):
        import torch

        from ..audio import audio_handler
        from .audio_decoder import AceMusicFlashAudioDecoder
        from .dit import AceMusicFlashDiT
        from .worker import take_turns

        if not hasattr(self, "_music_audio"):
            device = torch.device("cuda", torch.cuda.current_device())
            # Parked cuMem pools retain their virtual allocations. Torch's fraction
            # limiter counts those as still resident and would reject valid audio
            # allocations even on an otherwise empty 4 GB device.
            with torch.inference_mode():
                dit = AceMusicFlashDiT(Path(request["dit_assets"]), device)
                decoder = AceMusicFlashAudioDecoder(Path(request["decoder_assets"]), device)
                dit, decoder = take_turns(dit, decoder, device)
            self._music_audio = torch.inference_mode()(
                audio_handler(
                    dit,
                    decoder,
                    backend="pytorch",
                    to_array=lambda values: torch.from_numpy(values).to(device),
                    to_numpy=lambda values: torch.as_tensor(values).float().cpu().numpy(),
                )
            )
            return {"ready": "audio", "backend": "pytorch", "device": str(device)}
        return self._music_audio(request)


def acknowledge(path, error=None, result=None):
    """A separate acknowledgment avoids competing with the LM's streaming pipe reader."""
    target = Path(path)
    temporary = target.with_suffix(".tmp")
    import json

    temporary.write_text(error or (json.dumps(result) if result is not None else "ok"), encoding="utf-8")
    deadline = perf_counter() + 2
    while True:
        try:
            temporary.replace(target)
            return
        except PermissionError:
            if perf_counter() >= deadline:
                raise
            sleep(0.005)


class BlockSwap:
    """Upload selected decoder blocks only for their forward, retaining exact host weights."""

    def __init__(self, layers, device, count=12):
        from .residency import Resident

        self.modules = list(layers[:count])
        self.residents = []
        self.hooks = []
        for layer in self.modules:
            resident = Resident(layer, device)
            resident.leave()
            self.residents.append(resident)
            self.hooks.append(layer.register_forward_pre_hook(lambda module, args, r=resident: r.enter()))
            self.hooks.append(
                layer.register_forward_hook(lambda module, args, output, r=resident: r.leave(), always_call=True)
            )
