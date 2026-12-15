"""GPU regressions opt in with ACEMUSIC_TEST_CUDA=1 on an otherwise idle card."""

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from unittest.mock import Mock, call, patch

from acemusic.backend.pytorch.memory_4gb import cache_bytes, enabled, storage_format


class MemorySwitch(unittest.TestCase):
    def test_handoff_retries_a_temporarily_locked_acknowledgement(self):
        from acemusic.backend.pytorch.memory_4gb import acknowledge
        from acemusic.pipeline import Pipeline

        with TemporaryDirectory() as work:
            pipeline = Pipeline.__new__(Pipeline)
            pipeline.logs = Path(work)
            worker = Mock()
            worker.process.poll.return_value = None
            worker.send.side_effect = lambda request: acknowledge(request["ack"])
            pipeline.workers = {"lm": worker}
            real_replace = Path.replace
            locked = iter((True, False))

            def replace(source, target):
                if next(locked):
                    raise PermissionError("acknowledgement locked during publication")
                return real_replace(source, target)

            with (
                patch.object(Path, "replace", autospec=True, side_effect=replace),
                patch.object(Path, "read_text", side_effect=(PermissionError("acknowledgement locked"), "ok")),
            ):
                pipeline.control_memory("park")
            self.assertEqual(list(pipeline.logs.iterdir()), [])

    def test_aot_storage_profile_distinguishes_incompatible_encoded_shapes(self):
        for threads in (1, 31, 32, 64):
            for requested in ("0", "1"):
                with patch.dict(os.environ, {"OMP_NUM_THREADS": str(threads), "ACEMUSIC_4GB_CPU_HEAD": requested}):
                    expected = "packed" if requested != "0" and threads >= 32 else "ans"
                    self.assertEqual(storage_format(), expected)
                    self.assertEqual(storage_format(threads), expected)

    def test_audio_uses_the_original_precision_and_restores_lm_setting_on_error(self):
        import torch

        from acemusic.backend.pytorch.memory_4gb import PreserveCacheWorker

        worker = PreserveCacheWorker()
        before = torch.get_float32_matmul_precision()
        cudnn_sdp = torch.backends.cuda.cudnn_sdp_enabled()
        try:
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.enable_cudnn_sdp(False)

            def fail(request):
                self.assertEqual(torch.get_float32_matmul_precision(), "highest")
                self.assertTrue(torch.backends.cuda.cudnn_sdp_enabled())
                raise RuntimeError("audio failed")

            worker._run_music_audio = fail
            with self.assertRaisesRegex(RuntimeError, "audio failed"):
                worker.run_music_audio({})
            self.assertEqual(torch.get_float32_matmul_precision(), "high")
            self.assertFalse(torch.backends.cuda.cudnn_sdp_enabled())
        finally:
            torch.set_float32_matmul_precision(before)
            torch.backends.cuda.enable_cudnn_sdp(cudnn_sdp)

    def test_auxiliary_score_transcription_keeps_its_precision_on_cpu(self):
        from acemusic.cover.sheetsage2_runner import device_name

        torch = Mock()
        torch.cuda.is_available.return_value = True
        with patch.dict(os.environ, {"ACEMUSIC_VRAM_4GB": "1"}):
            self.assertEqual(device_name(torch), "cpu")
        torch.cuda.is_available.assert_not_called()

    def test_one_handoff_covers_dit_and_both_decoder_packets(self):
        from acemusic.pipeline import Pipeline, one_audio_handoff

        pipeline = Pipeline.__new__(Pipeline)
        pipeline.memory_4gb = True
        pipeline.audio = RLock()
        pipeline.control_memory = Mock()
        worker = Mock()
        pipeline.workers = {"dit": worker, "decoder": worker}

        @one_audio_handoff
        def render(pipeline):
            pipeline.call_audio("dit", {"music_tokens": [1]})
            pipeline.call_audio("decoder", {"first_piece": True})
            pipeline.call_audio("decoder", {"pcm_start": 1})

        render(pipeline)
        self.assertEqual(pipeline.control_memory.call_args_list, [call("park"), call("restore")])
        self.assertEqual(worker.call.call_count, 3)
        self.assertEqual(pipeline.memory_batch_depth, 0)
        worker.call.side_effect = RuntimeError("audio failed")
        with self.assertRaisesRegex(RuntimeError, "audio failed"):
            render(pipeline)
        self.assertEqual(pipeline.memory_batch_depth, 0)
        self.assertEqual(pipeline.control_memory.call_args_list[-1], call("restore"))

    def test_cache_scales_with_logical_visits_instead_of_cutting_context(self):
        self.assertLess(cache_bytes(1), cache_bytes(2))
        self.assertLess(cache_bytes(2), cache_bytes(3))

    def test_switch_does_not_enable_itself_or_accept_arbitrary_values(self):
        for value, wanted in (("", False), ("0", False), ("1", True), ("true", False)):
            with self.subTest(value=value), patch.dict(os.environ, {"ACEMUSIC_VRAM_4GB": value}):
                self.assertEqual(enabled(), wanted)


@unittest.skipUnless(os.environ.get("ACEMUSIC_TEST_CUDA") == "1", "requires an explicitly selected CUDA test card")
class LosslessWeights(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "requires native Windows CUDA")
    def test_windows_allocator_restores_the_original_graph_addresses_and_data(self):
        import torch
        from vllm.device_allocator import get_mem_allocator_instance

        from acemusic.backend.pytorch.windows_cumem import install

        install()
        pool = get_mem_allocator_instance()
        with pool.use_memory_pool("weights"):
            values = torch.arange(4096, device="cuda", dtype=torch.float32)
            output = torch.empty_like(values)
        expected = values.cpu() * 2
        original_address = values.data_ptr()
        graph = torch.cuda.CUDAGraph()
        with pool.cudagraph_pool() as graph_pool, torch.cuda.graph(graph, pool=graph_pool):
            output.copy_(values * 2)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(output.cpu(), expected))

        pool.sleep(offload_tags=("weights", "cudagraph"))
        self.assertTrue(all(data.is_asleep for data in pool.pointer_to_data.values()))
        pool.wake_up()
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(values.data_ptr(), original_address)
        self.assertTrue(torch.equal(output.cpu(), expected))
        del graph, output, values
        pool.release_pools()

    def test_packed_exponents_restore_escapes_and_replay_exactly(self):
        import torch

        from acemusic.backend.pytorch.lossless import PackedBF16Weight, restored

        weight = torch.randn(1024, 1024, dtype=torch.bfloat16, device="cuda")
        weight.flatten()[:4] = torch.tensor([0.0, -0.0, 1e-30, -1e-30], dtype=weight.dtype, device="cuda")
        encoded = PackedBF16Weight(weight)
        self.assertTrue(torch.equal(restored(encoded).view(torch.int16), weight.view(torch.int16)))
        self.assertLess(encoded.ratio, 0.8)

    def test_every_bfloat16_bit_pattern_round_trips(self):
        import torch

        from acemusic.backend.pytorch.lossless import ExactWeight, restored

        original = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(256, 256)
        encoded = ExactWeight(original)
        actual = restored(encoded).cpu().view(torch.int16)
        self.assertTrue(torch.equal(actual, original.view(torch.int16)))

    def test_graph_replay_and_matmul_preserve_the_reference(self):
        import torch

        from acemusic.backend.pytorch.lossless import ExactWeight, restored

        torch.manual_seed(42)
        weight = torch.randn(1024, 1024, dtype=torch.bfloat16, device="cuda")
        activation = torch.randn(1, 1024, dtype=torch.bfloat16, device="cuda")
        encoded = ExactWeight(weight)
        if sys.platform == "win32":
            encoded.offload()
            self.assertTrue(encoded.encoded.is_pinned())
        reference = torch.nn.functional.linear(activation, weight)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                result = torch.nn.functional.linear(activation, restored(encoded, activation))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = torch.nn.functional.linear(activation, restored(encoded, activation))
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(result, reference))
        self.assertLess(encoded.ratio, 0.8)
