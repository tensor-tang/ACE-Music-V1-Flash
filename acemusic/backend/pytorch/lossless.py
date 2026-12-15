"""Bit-exact BF16 weight storage using nvCOMP ANS, not quantization.

Weights are restored to their original BF16 bits before the ordinary matrix multiply.
The low-level asynchronous API uses Torch's current stream and can be CUDA-graphed.
"""

import ctypes as C
import hashlib
import os
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl


class CompressOptions(C.Structure):
    _fields_ = [
        ("kind", C.c_int),
        ("dtype", C.c_int),
        ("subchunks", C.c_uint8),
        ("states", C.c_uint8),
        ("histogram", C.c_uint8),
        ("compact", C.c_uint8),
        ("reserved", C.c_char * 52),
    ]


class DecompressOptions(C.Structure):
    _fields_ = [
        ("backend", C.c_int),
        ("dtype", C.c_int),
        ("subchunks", C.c_uint8),
        ("states", C.c_uint8),
        ("validate", C.c_uint8),
        ("reserved", C.c_char * 53),
    ]


@triton.jit
def _pointers(table, data, stride: tl.constexpr, count: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.arange(0, BLOCK)
    tl.store(table + index, data.to(tl.uint64) + index * stride, index < count)


@triton.jit
def _variable_pointers(table, data, offsets, count: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.arange(0, BLOCK)
    offset = tl.load(offsets + index, index < count, 0)
    tl.store(table + index, data.to(tl.uint64) + offset, index < count)


@triton.jit
def _unpack_bf16(packed, output, count: tl.constexpr, base: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    low = tl.load(packed + index, index < count, 0).to(tl.uint16)
    pair = tl.load(packed + count + index // 2, index < count, 0).to(tl.uint16)
    exponent = ((pair >> ((index % 2) * 4)) & 15).to(tl.int32) + base
    bits = ((low & 127) | ((low & 128) << 8) | (exponent << 7)).to(tl.uint16)
    tl.store(output + index, bits.to(tl.bfloat16, bitcast=True), index < count)


@triton.jit
def _restore_exceptions(indices, bits, output, count: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    target = tl.load(indices + index, index < count, 0)
    value = tl.load(bits + index, index < count, 0).to(tl.uint16)
    tl.store(output + target, value.to(tl.bfloat16, bitcast=True), index < count)


_library = None
_weights = {}


class PackedBF16Weight:
    """Fixed-width lossless exponent coding, with exact out-of-range exceptions.

    A common exponent interval uses four bits; sign and mantissa use eight.
    Escapes retain the original 16 bits. There is no rounding or quantization.
    """

    def __init__(self, weight, *, name=None):
        self.shape = tuple(weight.shape)
        self.device = torch.device("cuda", torch.cuda.current_device())
        bits = weight.detach().cpu().contiguous().view(torch.int16).to(torch.int32) & 65535
        bits = bits.flatten()
        exponents = (bits >> 7) & 255
        self.base = int(exponents.max()) - 14
        escapes = exponents < self.base
        positions = escapes.nonzero().flatten()
        if positions.numel() > bits.numel() // 20:
            raise ValueError("Exponent range is better represented with ANS")
        low = ((bits & 127) | ((bits >> 8) & 128)).to(torch.uint8)
        codes = torch.where(escapes, 15, exponents - self.base).to(torch.uint8)
        if codes.numel() % 2:
            codes = torch.cat((codes, torch.zeros(1, dtype=torch.uint8)))
        packed = codes[::2] | (codes[1::2] << 4)
        self.encoded = torch.cat((low, packed)).to(self.device)
        self.exception_indices = positions.to(device=self.device, dtype=torch.int32)
        self.exception_bits = bits[positions].to(device=self.device, dtype=torch.int16)
        self.count = bits.numel()
        self.key = (
            len(_weights)
            if name is None
            else int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little") % 2**63
        )
        _weights[self.key] = self
        actual = self.decode().cpu().view(torch.int16).flatten()
        if not torch.equal(actual, bits.to(torch.int16)):
            raise RuntimeError("Packed BF16 round trip changed original weight bits")
        size = self.encoded.numel() + positions.numel() * 6
        self.ratio = size / (2 * self.count)

    def offload(self):
        self.encoded = self.encoded.cpu().pin_memory()

    def decode(self, encoded=None):
        encoded = self.encoded if encoded is None else encoded
        result = torch.empty(self.shape, device=self.device, dtype=torch.bfloat16)
        _unpack_bf16[(triton.cdiv(self.count, 1024),)](encoded, result, self.count, self.base, 1024)
        if self.exception_bits.numel():
            _restore_exceptions[(triton.cdiv(self.exception_bits.numel(), 256),)](
                self.exception_indices, self.exception_bits, result, self.exception_bits.numel(), 256
            )
        return result


def library():
    global _library
    if _library is None:
        import nvidia.libnvcomp

        relative = "bin/nvcomp64_6.dll" if sys.platform == "win32" else "lib64/libnvcomp.so.6"
        path = Path(nvidia.libnvcomp.__file__).parent / relative
        _library = C.CDLL(str(path))
        ptr, size = C.c_void_p, C.c_size_t
        _library.nvcompBatchedANSCompressGetMaxOutputChunkSize.argtypes = [size, CompressOptions, C.POINTER(size)]
        _library.nvcompBatchedANSCompressGetTempSize.argtypes = [
            size,
            size,
            CompressOptions,
            C.POINTER(size),
            size,
            ptr,
        ]
        _library.nvcompBatchedANSCompressAsync.argtypes = [
            ptr,
            ptr,
            size,
            size,
            ptr,
            size,
            ptr,
            ptr,
            CompressOptions,
            ptr,
            ptr,
        ]
        _library.nvcompBatchedANSDecompressGetTempSize.argtypes = [
            size,
            size,
            DecompressOptions,
            C.POINTER(size),
            size,
            ptr,
        ]
        _library.nvcompBatchedANSDecompressAsync.argtypes = [
            ptr,
            ptr,
            ptr,
            ptr,
            size,
            ptr,
            size,
            ptr,
            DecompressOptions,
            ptr,
            ptr,
        ]
    return _library


def check(code):
    if code:
        raise RuntimeError(f"nvCOMP lossless codec failed: status {code}")


class ExactWeight:
    CHUNK = 256 * 1024

    def __init__(self, weight, *, verify=True, name=None):
        if weight.dtype != torch.bfloat16 or weight.ndim != 2:
            raise ValueError(f"Lossless ANS storage expects a BF16 matrix, got {weight.dtype} {tuple(weight.shape)}")
        self.shape = tuple(weight.shape)
        self.device = torch.device("cuda", torch.cuda.current_device())
        raw = weight.detach().contiguous().to(self.device)
        total = raw.numel() * raw.element_size()
        self.count = triton.cdiv(total, self.CHUNK)
        comp = CompressOptions(dtype=10, states=2)
        self.opts = DecompressOptions(dtype=10, states=2)
        lib = library()
        max_size, temp_size = C.c_size_t(), C.c_size_t()
        stream = torch.cuda.current_stream().cuda_stream
        check(lib.nvcompBatchedANSCompressGetMaxOutputChunkSize(self.CHUNK, comp, C.byref(max_size)))
        check(lib.nvcompBatchedANSCompressGetTempSize(self.count, self.CHUNK, comp, C.byref(temp_size), total, stream))
        self.sizes = torch.tensor(
            [min(self.CHUNK, total - i * self.CHUNK) for i in range(self.count)], dtype=torch.int64, device=self.device
        )
        raw_ptrs = torch.empty(self.count, dtype=torch.int64, device=self.device)
        compressed = torch.empty((self.count, max_size.value), dtype=torch.uint8, device=self.device)
        compressed_ptrs = torch.empty_like(raw_ptrs)
        compressed_sizes = torch.empty_like(self.sizes)
        status = torch.empty(self.count, dtype=torch.int32, device=self.device)
        scratch = torch.empty(temp_size.value, dtype=torch.uint8, device=self.device)
        _pointers[(1,)](raw_ptrs, raw, self.CHUNK, self.count, triton.next_power_of_2(self.count))
        _pointers[(1,)](compressed_ptrs, compressed, max_size.value, self.count, triton.next_power_of_2(self.count))
        check(
            lib.nvcompBatchedANSCompressAsync(
                raw_ptrs.data_ptr(),
                self.sizes.data_ptr(),
                self.CHUNK,
                self.count,
                scratch.data_ptr(),
                temp_size.value,
                compressed_ptrs.data_ptr(),
                compressed_sizes.data_ptr(),
                comp,
                status.data_ptr(),
                stream,
            )
        )
        lengths = compressed_sizes.cpu().tolist()
        if status.count_nonzero().item():
            raise RuntimeError("Lossless weight compression failed")
        # Each compressed chunk starts on a 16-byte boundary.
        self.offsets = [0]
        for length in lengths:
            self.offsets.append(self.offsets[-1] + triton.cdiv(length, 16) * 16)
        self.encoded = torch.empty(self.offsets[-1], dtype=torch.uint8, device=self.device)
        for i, length in enumerate(lengths):
            self.encoded[self.offsets[i] : self.offsets[i] + length].copy_(compressed[i, :length])
        self.compressed_sizes = compressed_sizes
        self.offset_tensor = torch.tensor(self.offsets[:-1], dtype=torch.int64, device=self.device)
        self.compressed_ptrs = torch.tensor(
            [self.encoded.data_ptr() + offset for offset in self.offsets[:-1]], dtype=torch.int64, device=self.device
        )
        self.output_ptrs = torch.empty_like(raw_ptrs)
        self.actual_sizes = torch.empty_like(self.sizes)
        self.status = status
        check(
            lib.nvcompBatchedANSDecompressGetTempSize(
                self.count, self.CHUNK, self.opts, C.byref(temp_size), total, stream
            )
        )
        self.scratch = torch.empty(temp_size.value, dtype=torch.uint8, device=self.device)
        self.key = (
            len(_weights)
            if name is None
            else int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little") % 2**63
        )
        _weights[self.key] = self
        if verify:
            restored = self.decode()
            if not torch.equal(restored.view(torch.int16), raw.view(torch.int16)):
                raise RuntimeError("Lossless weight round trip changed BF16 bits")
        self.ratio = self.encoded.numel() / total

    def offload(self):
        self.encoded = self.encoded.cpu().pin_memory()

    def decode(self, encoded=None):
        encoded = self.encoded.to(self.device, non_blocking=True) if encoded is None else encoded
        if self.encoded.device.type == "cpu":
            _variable_pointers[(1,)](
                self.compressed_ptrs, encoded, self.offset_tensor, self.count, triton.next_power_of_2(self.count)
            )
        result = torch.empty(self.shape, dtype=torch.bfloat16, device=self.device)
        _pointers[(1,)](self.output_ptrs, result, self.CHUNK, self.count, triton.next_power_of_2(self.count))
        check(
            library().nvcompBatchedANSDecompressAsync(
                self.compressed_ptrs.data_ptr(),
                self.compressed_sizes.data_ptr(),
                self.sizes.data_ptr(),
                self.actual_sizes.data_ptr(),
                self.count,
                self.scratch.data_ptr(),
                self.scratch.numel(),
                self.output_ptrs.data_ptr(),
                self.opts,
                self.status.data_ptr(),
                torch.cuda.current_stream().cuda_stream,
            )
        )
        return result


@torch.library.custom_op("acemusic_lossless::restore", mutates_args=())
def restore(encoded: torch.Tensor, anchor: torch.Tensor, key: int, rows: int, columns: int) -> torch.Tensor:
    weight = _weights[key]
    return weight.decode(encoded.to(weight.device, non_blocking=True))


@restore.register_fake
def _restore_fake(encoded, anchor, key, rows, columns):
    return torch.empty((rows, columns), dtype=torch.bfloat16, device=anchor.device)


def restored(weight, anchor=None):
    # The activation dependency prevents a compiler from hoisting all decoded
    # matrices to the start of the graph and retaining the complete BF16 model.
    encoded = weight.encoded
    if anchor is None or sys.platform != "win32":
        encoded = encoded.to(weight.device, non_blocking=True)
    return restore(encoded, encoded if anchor is None else anchor, weight.key, *weight.shape)


_installed = False
_tables = {}
_linears = {}


def install_vllm():
    """Keep the native vLLM backbone and ordinary BF16 GEMMs, replacing only storage."""
    global _installed
    if _installed:
        return
    library()  # Fail before loading models if the optional dependency is absent.
    from .memory_4gb import storage_format
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    linear_create = UnquantizedLinearMethod.create_weights
    linear_process = UnquantizedLinearMethod.process_weights_after_loading
    linear_apply = UnquantizedLinearMethod.apply
    embedding_create = UnquantizedEmbeddingMethod.create_weights

    def create_linear(self, *args, **kwargs):
        with torch.device("cpu"):
            linear_create(self, *args, **kwargs)

    def create_embedding(self, *args, **kwargs):
        with torch.device("cpu"):
            embedding_create(self, *args, **kwargs)

    def process_linear(self, layer):
        if layer.weight.ndim != 2 or layer.weight.numel() < 65536:
            layer.weight.data = layer.weight.data.to("cuda")
            linear_process(self, layer)
            return
        identity = id(layer.weight)
        if identity not in _linears:
            # Preserve vLLM's shape-specific skinny GEMM dispatch. Storage changes
            # must not silently replace the released native multiply kernels.
            linear_process(self, layer)
            use_packed = storage_format(torch.get_num_threads()) == "packed"
            if use_packed:
                try:
                    _linears[identity] = PackedBF16Weight(layer.weight, name=layer.prefix)
                except ValueError:
                    _linears[identity] = ExactWeight(layer.weight, name=layer.prefix)
            else:
                _linears[identity] = ExactWeight(layer.weight, name=layer.prefix)
            if sys.platform == "win32" and layer.weight.numel() >= 8 * 1024**2:
                # Windows desktop and the WDDM driver leave less room for cold-start
                # scratch. Keep the largest lossless payloads in pinned host memory
                # and transfer them at the same activation-dependent decode point.
                _linears[identity].offload()
            layer.weight.data = torch.empty(0, dtype=layer.weight.dtype, device="cpu")
        layer.exact_weight = _linears[identity]

    def apply_linear(self, layer, x, bias=None):
        if not hasattr(layer, "exact_weight"):
            return linear_apply(self, layer, x, bias)
        weight = restored(layer.exact_weight, x)
        return self._gemm_impl(layer, x, weight, bias)

    def process_embedding(self, layer):
        identity = id(layer.weight)
        if identity not in _tables:
            host = layer.weight.detach().cpu()
            cpu_bf16 = getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)()
            requested = os.environ.get("ACEMUSIC_4GB_CPU_HEAD")
            use_cpu = requested != "0" and cpu_bf16 and torch.get_num_threads() >= 32
            chunks = None if use_cpu else []
            if chunks is not None:
                for index, piece in enumerate(host.split(16384)):
                    chunk = ExactWeight(piece, name=f"{layer.prefix}.{index}")
                    if index < 8:
                        chunk.offload()
                    chunks.append(chunk)
            _tables[identity] = (host, chunks)
            layer.weight.data = torch.empty(0, dtype=host.dtype, device="cpu")
        layer.exact_table = _tables[identity]

    def embed(self, layer, input_):
        host, _ = layer.exact_table
        return torch.nn.functional.embedding(input_.cpu(), host).to(input_.device)

    def apply_head(self, layer, x, bias=None):
        host, chunks = layer.exact_table
        if chunks is None:
            # On a many-core BF16 CPU, reading the unchanged host table is faster
            # than uploading it over PCIe. Every row is still scored in BF16.
            return torch.nn.functional.linear(x.cpu(), host, None if bias is None else bias.cpu()).to(x.device)
        # Every vocabulary row is scored. No token masking or vocabulary reduction.
        pieces = []
        offset = 0
        for chunk in chunks:
            rows = chunk.shape[0]
            piece_bias = None if bias is None else bias[offset : offset + rows]
            pieces.append(torch.nn.functional.linear(x, restored(chunk, x), piece_bias))
            offset += rows
        return torch.cat(pieces, dim=-1)

    UnquantizedLinearMethod.create_weights = create_linear
    UnquantizedLinearMethod.process_weights_after_loading = process_linear
    UnquantizedLinearMethod.requires_device_loading = False
    UnquantizedLinearMethod.apply = apply_linear
    UnquantizedEmbeddingMethod.create_weights = create_embedding
    UnquantizedEmbeddingMethod.process_weights_after_loading = process_embedding
    UnquantizedEmbeddingMethod.requires_device_loading = False
    UnquantizedEmbeddingMethod.embedding = embed
    UnquantizedEmbeddingMethod.apply = apply_head
    _installed = True
