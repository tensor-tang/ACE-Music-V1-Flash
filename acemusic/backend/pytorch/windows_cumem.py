"""Back vLLM's existing sleep allocator with the native Windows CUDA driver."""

import ctypes as C
import logging
from contextlib import contextmanager
from dataclasses import dataclass


log = logging.getLogger(__name__)
address_t = C.c_uint64
size_t = C.c_size_t
DEVICE = 1
PINNED = 1
READ_WRITE = 3


class Location(C.Structure):
    _fields_ = [("type", C.c_int), ("id", C.c_int)]


class AllocationProperties(C.Structure):
    _fields_ = [
        ("type", C.c_int),
        ("handle_types", C.c_int),
        ("location", Location),
        ("win32_metadata", C.c_void_p),
        ("allocation_flags", C.c_uint64),
    ]


class Access(C.Structure):
    _fields_ = [("location", Location), ("flags", C.c_int)]


@dataclass
class Allocation:
    device: int
    size: int
    address: int
    physical: int | None = None


class WindowsCuMem:
    def __init__(self):
        self.driver = C.WinDLL("nvcuda.dll")
        self.allocations = {}
        self.primary_contexts = {}
        self.callbacks = []
        self.get_context = self.bind("cuCtxGetCurrent", C.POINTER(C.c_void_p))
        self.get_device = self.bind("cuCtxGetDevice", C.POINTER(C.c_int))
        self.retain_context = self.bind("cuDevicePrimaryCtxRetain", C.POINTER(C.c_void_p), C.c_int)
        self.push_context = self.bind("cuCtxPushCurrent_v2", C.c_void_p)
        self.pop_context = self.bind("cuCtxPopCurrent_v2", C.POINTER(C.c_void_p))
        self.get_granularity = self.bind(
            "cuMemGetAllocationGranularity", C.POINTER(size_t), C.POINTER(AllocationProperties), C.c_int
        )
        self.reserve = self.bind("cuMemAddressReserve", C.POINTER(address_t), size_t, size_t, address_t, C.c_uint64)
        self.create = self.bind(
            "cuMemCreate", C.POINTER(address_t), size_t, C.POINTER(AllocationProperties), C.c_uint64
        )
        self.map = self.bind("cuMemMap", address_t, size_t, size_t, address_t, C.c_uint64)
        self.set_access = self.bind("cuMemSetAccess", address_t, size_t, C.POINTER(Access), size_t)
        self.unmap = self.bind("cuMemUnmap", address_t, size_t)
        self.release = self.bind("cuMemRelease", address_t)
        self.free_address = self.bind("cuMemAddressFree", address_t, size_t)
        self.bind("cuInit", C.c_uint)(0)

    def bind(self, name, *argument_types):
        function = getattr(self.driver, name)
        function.argtypes = argument_types
        function.restype = C.c_int

        def check(status, _function, _arguments):
            if status:
                raise RuntimeError(f"{name} failed with CUDA driver status {status}")
            return status

        function.errcheck = check
        return function

    @contextmanager
    def context(self, device):
        current, ordinal = C.c_void_p(), C.c_int()
        self.get_context(C.byref(current))
        if current.value is not None:
            self.get_device(C.byref(ordinal))
            if ordinal.value == device:
                yield
                return
        if device not in self.primary_contexts:
            primary = C.c_void_p()
            self.retain_context(C.byref(primary), device)
            self.primary_contexts[device] = primary
        self.push_context(self.primary_contexts[device])
        try:
            yield
        finally:
            self.pop_context(C.byref(current))

    def allocate(self, size, device):
        properties = AllocationProperties(PINNED, 0, Location(DEVICE, device))
        granularity, pointer = size_t(), address_t()
        with self.context(device):
            self.get_granularity(C.byref(granularity), C.byref(properties), 0)
            alignment = granularity.value
            size = ((size + alignment - 1) // alignment) * alignment
            self.reserve(C.byref(pointer), size, 0, 0, 0)
        data = Allocation(device, size, pointer.value)
        self.allocations[pointer.value] = data
        try:
            self.create_and_map((device, size, pointer.value, 0))
        except BaseException:
            self.free(data)
            raise
        return data

    def create_and_map(self, handle):
        device, size, address, _ = handle
        data = self.allocations[address]
        properties = AllocationProperties(PINNED, 0, Location(DEVICE, device))
        access = Access(Location(DEVICE, device), READ_WRITE)
        physical = address_t()
        with self.context(device):
            self.create(C.byref(physical), size, C.byref(properties), 0)
            try:
                self.map(address, size, 0, physical, 0)
                try:
                    self.set_access(address, size, C.byref(access), 1)
                except BaseException:
                    self.unmap(address, size)
                    raise
            except BaseException:
                self.release(physical)
                raise
        data.physical = physical.value

    def unmap_and_release(self, handle):
        _, _, address, _ = handle
        data = self.allocations[address]
        if data.physical is not None:
            with self.context(data.device):
                self.unmap(address, data.size)
                self.release(data.physical)
            data.physical = None

    def free(self, data):
        self.unmap_and_release((data.device, data.size, data.address, 0))
        with self.context(data.device):
            self.free_address(data.address, data.size)
        del self.allocations[data.address]

    def pluggable_allocator(self, on_allocate, on_free):
        import torch

        @C.CFUNCTYPE(C.c_void_p, C.c_ssize_t, C.c_int, C.c_void_p)
        def malloc(size, device, _stream):
            try:
                data = self.allocate(size, device)
                on_allocate((data.device, data.size, data.address, 0))
                return data.address
            except Exception:
                log.exception("Windows CUDA virtual allocation failed")
                return None

        @C.CFUNCTYPE(None, C.c_void_p, C.c_ssize_t, C.c_int, C.c_void_p)
        def free(pointer, _size, _device, _stream):
            try:
                data = self.allocations.get(pointer)
                if data is not None:
                    # vLLM may already have trimmed the physical memory, or parked the pool.
                    allocator = on_free.__self__
                    if pointer in allocator.pointer_to_data:
                        if allocator.pointer_to_data[pointer].is_asleep:
                            allocator.pointer_to_data.pop(pointer)
                        else:
                            on_free(pointer)
                    self.free(data)
            except Exception:
                log.exception("Windows CUDA virtual allocation could not be released")

        self.callbacks.append((malloc, free))
        allocator = torch._C._cuda_customAllocator(C.cast(malloc, C.c_void_p).value, C.cast(free, C.c_void_p).value)
        return torch.cuda.memory._CUDAAllocator(allocator)


def install():
    from vllm.device_allocator import cumem

    if cumem.cumem_available:
        return

    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    backend = WindowsCuMem()
    cumem.libcudart = CudaRTLibrary()
    cumem.get_pluggable_allocator = backend.pluggable_allocator
    cumem.create_and_map = backend.create_and_map
    cumem.unmap_and_release = backend.unmap_and_release
    cumem.cumem_available = True
