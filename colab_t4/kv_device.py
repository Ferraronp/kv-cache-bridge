"""CUDA bridge bindings. Buffers contain KV, the Python side holds addresses and metadata."""
from contextlib import contextmanager
import ctypes as C
from pathlib import Path
from time import perf_counter

PTR = C.c_void_p
SIZE = C.c_size_t
SIGNATURES = {
    "init": [],
    "uuid": [PTR],
    "versions": [C.POINTER(C.c_int), C.POINTER(C.c_int)],
    "alloc": [SIZE, C.POINTER(PTR), PTR],
    "open": [PTR, C.POINTER(PTR)],
    "close": [PTR],
    "free": [PTR],
    "begin": [C.c_char_p, C.POINTER(PTR)],
    "copy": [PTR, PTR, PTR, SIZE],
    "end": [PTR, C.POINTER(C.c_float)],
    "download": [PTR, PTR, SIZE],
    "fill": [PTR, C.c_int, SIZE],
    "load_quant": [C.c_char_p],
    "quant": [PTR, PTR, PTR, SIZE, C.c_int],
    "upload_probe": [PTR, PTR, SIZE],
}


class Device:
    def __init__(self, library):
        self.lib = C.CDLL(str(Path(library).resolve()))
        self.lib.kv_error.restype = C.c_char_p
        for name, arguments in SIGNATURES.items():
            method = getattr(self.lib, f"kv_{name}")
            method.argtypes = arguments
            method.restype = C.c_int
        self.call("init")
        identity = C.create_string_buffer(33)
        self.call("uuid", identity)
        self.uuid = identity.value.decode()
        driver, runtime = C.c_int(), C.c_int()
        self.call("versions", C.byref(driver), C.byref(runtime))
        self.versions = {"uuid": self.uuid, "cuda_driver": driver.value, "cuda_runtime": runtime.value}

    def call(self, name, *args):
        if getattr(self.lib, f"kv_{name}")(*args):
            detail = self.lib.kv_error().decode()
            raise RuntimeError(f"kv_{name}: {detail}")

    @contextmanager
    def allocate(self, size, handle_path):
        ptr, handle = PTR(), C.create_string_buffer(64)
        self.call("alloc", size, C.byref(ptr), handle)
        try:
            Path(handle_path).write_bytes(handle.raw)
            yield ptr.value
        finally:
            self.call("free", ptr)

    @contextmanager
    def opened(self, handle_path, expected_uuid):
        with self.open_handle(Path(handle_path).read_bytes(), expected_uuid) as pointer:
            yield pointer

    def export_range(self, ptr, size):
        export = self.lib.kv_export_range
        export.argtypes = [PTR, SIZE, PTR, C.POINTER(SIZE), C.POINTER(SIZE)]
        export.restype = C.c_int
        handle = C.create_string_buffer(64)
        offset, capacity = SIZE(), SIZE()
        self.call("export_range", ptr, size, handle, C.byref(offset), C.byref(capacity))
        return handle.raw, offset.value, capacity.value

    @contextmanager
    def open_handle(self, data, expected_uuid):
        if self.uuid != expected_uuid:
            raise RuntimeError(f"CUDA device UUID differs: {self.uuid} vs {expected_uuid}")
        if len(data) != 64:
            raise ValueError("Invalid CUDA IPC memory handle size")
        ptr = PTR()
        self.call("open", C.create_string_buffer(data), C.byref(ptr))
        try:
            yield ptr.value
        finally:
            self.call("close", ptr)

    @contextmanager
    def phase(self, name, metrics, *, quant=False):
        phase = PTR()
        start = perf_counter()
        self.call("begin", name.encode(), C.byref(phase))
        try:
            if quant:
                yield lambda dst, src, count, dtype: self.call("quant", phase, dst, src, count, dtype)
            else:
                yield lambda dst, src, length: self.call("copy", phase, dst, src, length)
        finally:
            elapsed = C.c_float()
            self.call("end", phase, C.byref(elapsed))
            metrics.update(cuda_event_ms=elapsed.value, wall_ms=(perf_counter() - start) * 1000)

    @contextmanager
    def live_phase(self, name, metrics):
        convert = self.lib.kv_convert_live
        convert.argtypes = [PTR, PTR, PTR, SIZE, C.c_int, C.c_int]
        convert.restype = C.c_int
        phase = PTR()
        start = perf_counter()
        self.call("begin", name.encode(), C.byref(phase))
        try:
            yield lambda dst, src, values, span, src_type, dst_type: (
                self.call("copy", phase, dst, src, span) if src_type == dst_type
                else self.call("convert_live", phase, dst, src, values, src_type, dst_type)
            )
        finally:
            elapsed = C.c_float()
            self.call("end", phase, C.byref(elapsed))
            metrics.update(cuda_event_ms=elapsed.value, wall_ms=(perf_counter() - start) * 1000)

    def download(self, ptr, size):
        host = C.create_string_buffer(size)
        self.call("download", host, ptr, size)
        return host.raw
