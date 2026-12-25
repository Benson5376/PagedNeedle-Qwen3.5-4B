"""Small CUDA Driver/NVRTC backend for PagedNeedle inference, including Windows.

All kernels are built from the local CUDA source. Buffer sizes and offsets are bytes.
No framework context, compiler subprocess or external kernel library is required.
"""

import ctypes as ct
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ptr, integer, size = ct.c_void_p, ct.c_int, ct.c_size_t
ref = ct.byref


def nvrtc_library():
    if os.name == "nt":
        folders = [ROOT / ".localdeps" / "nvidia" / "cuda_nvrtc" / "bin"]
        for env in ("CUDA_PATH", "CUDA_HOME"):
            if env in os.environ:
                folders.append(Path(os.environ[env]) / "bin")
        folders += [Path(p) / "nvidia" / "cuda_nvrtc" / "bin" for p in sys.path if p]
        for folder in folders:
            for dll in sorted(folder.glob("nvrtc64_*.dll"), reverse=True):
                if ".alt." not in dll.name:
                    nv = ct.WinDLL(str(dll.resolve()))
                    nv.builtins = [
                        ct.WinDLL(str(p.resolve()))
                        for p in folder.glob("nvrtc-builtins64_*.dll")
                        if ".alt." not in p.name
                    ]
                    return nv
    else:
        for root in [ROOT / ".localdeps"] + [Path(p) for p in sys.path if p]:
            for path in (root / "nvidia" / "cuda_nvrtc" / "lib").glob("libnvrtc.so*"):
                return ct.CDLL(str(path))
        for name in ["libnvrtc.so", "libnvrtc.so.12", "libnvrtc.so.13"]:
            try:
                return ct.CDLL(name)
            except OSError:
                continue
    raise RuntimeError("NVIDIA NVRTC not found. See README.md for local setup.")


def compile_source(source, arch):
    nv = nvrtc_library()
    prog = ptr()
    rc = nv.nvrtcCreateProgram(ref(prog), source, b"qwen35.cu", 0, None, None)
    if rc:
        raise RuntimeError("nvrtcCreateProgram", rc)
    try:
        flags = [f"--gpu-architecture=compute_{arch}".encode(), b"--std=c++14"]
        rc = nv.nvrtcCompileProgram(prog, len(flags), (ct.c_char_p * len(flags))(*flags))
        n = size()
        nv.nvrtcGetProgramLogSize(prog, ref(n))
        log = ct.create_string_buffer(n.value)
        nv.nvrtcGetProgramLog(prog, log)
        if rc:
            raise RuntimeError("NVRTC", rc, log.value.decode(errors="replace"))
        if nv.nvrtcGetPTXSize(prog, ref(n)):
            raise RuntimeError("nvrtcGetPTXSize")
        ptx = ct.create_string_buffer(n.value)
        if nv.nvrtcGetPTX(prog, ptx):
            raise RuntimeError("nvrtcGetPTX")
        return ptx
    finally:
        nv.nvrtcDestroyProgram(ref(prog))


class Buffer:
    def __init__(self, dev, nbytes):
        self.dev = dev
        self.size = int(nbytes)
        self.handle = ptr()
        dev.check(dev.api.cuMemAlloc_v2(ref(self.handle), size(self.size)))
        dev.live += self.size
        dev.peak = max(dev.peak, dev.live)

    def at(self, offset=0):
        if not 0 <= offset < self.size or not self.handle.value:
            raise IndexError("device offset")
        return ptr(self.handle.value + int(offset))

    def put(self, x, offset=0):
        x = np.ascontiguousarray(x)
        if x.nbytes + offset > self.size:
            raise ValueError("upload past allocation")
        self.dev.check(
            self.dev.api.cuMemcpyHtoD_v2(self.at(offset), ptr(x.ctypes.data), size(x.nbytes))
        )
        return self

    def read(self, shape, dtype=np.float32, offset=0):
        out = np.empty(shape, dtype)
        if out.nbytes + offset > self.size:
            raise ValueError("download past allocation")
        self.dev.synchronize()
        self.dev.check(
            self.dev.api.cuMemcpyDtoH_v2(ptr(out.ctypes.data), self.at(offset), size(out.nbytes))
        )
        return out

    def zero(self, offset, count):
        if offset + count > self.size:
            raise ValueError("clear past allocation")
        self.dev.check(
            self.dev.api.cuMemsetD8Async(self.at(offset), 0, size(count), self.dev.stream)
        )

    def close(self):
        if self.handle.value:
            self.dev.api.cuMemFree_v2(self.handle)
            self.handle.value = None
            self.dev.live -= self.size

    def __del__(self):
        self.close()


class CudaGraph:
    def __init__(self, dev, build):
        self.dev, self.exec = dev, ptr()
        api = dev.api
        g = ptr()
        dev.check(api.cuStreamBeginCapture_v2(dev.stream, 1))
        try:
            build()
        finally:
            dev.check(api.cuStreamEndCapture(dev.stream, ref(g)))
        try:
            dev.check(api.cuGraphInstantiateWithFlags(ref(self.exec), g, ct.c_ulonglong(0)))
        finally:
            api.cuGraphDestroy(g)

    def launch(self):
        self.dev.check(self.dev.api.cuGraphLaunch(self.exec, self.dev.stream))

    def __del__(self):
        if self.exec.value:
            self.dev.api.cuGraphExecDestroy(self.exec)


class Device:
    def __init__(self, index=0):
        self.api = api = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
        self.check(api.cuInit(0))
        self.ctx, self.stream, self.module = ptr(), ptr(), ptr()
        self.check(api.cuDevicePrimaryCtxRetain(ref(self.ctx), index))
        self.check(api.cuCtxSetCurrent(self.ctx))
        self.check(api.cuStreamCreate(ref(self.stream), 0))
        name, major, minor, version = ct.create_string_buffer(256), integer(), integer(), integer()
        self.check(api.cuDeviceGetName(name, 256, index))
        self.check(api.cuDeviceComputeCapability(ref(major), ref(minor), index))
        self.check(api.cuDriverGetVersion(ref(version)))
        self.name, self.driver = name.value.decode(), version.value
        self.arch = major.value * 10 + minor.value
        # PTX for Ampere works on later GPUs with an appropriate CUDA driver.
        self.target = min(86, self.arch)
        source = (ROOT / "src" / "qwen35.cu").read_bytes()
        ptx = compile_source(source, self.target)
        self.check(api.cuModuleLoadData(ref(self.module), ptx))
        self.kernels = {}
        self.live = self.peak = self.launches = 0

    def check(self, code):
        if code:
            s = ct.c_char_p()
            self.api.cuGetErrorString(code, ref(s))
            raise RuntimeError("CUDA %d: %s" % (code, s.value))

    def memory(self):
        free, total = size(), size()
        self.check(self.api.cuMemGetInfo_v2(ref(free), ref(total)))
        return free.value, total.value

    def synchronize(self):
        self.check(self.api.cuStreamSynchronize(self.stream))

    def upload(self, arr):
        return Buffer(self, arr.nbytes).put(arr)

    def alloc(self, nbytes):
        return Buffer(self, nbytes)

    def launch(self, name, grid, block, *args):
        if name not in self.kernels:
            fn = ptr()
            self.check(self.api.cuModuleGetFunction(ref(fn), self.module, name.encode()))
            self.kernels[name] = fn
        if isinstance(grid, int):
            grid = (grid, 1)
        vals = [
            a.handle
            if isinstance(a, Buffer)
            else a
            if isinstance(a, ptr)
            else ct.c_float(a)
            if isinstance(a, float)
            else integer(int(a))
            for a in args
        ]
        params = (ptr * len(args))(*(ct.addressof(v) for v in vals))
        self.check(
            self.api.cuLaunchKernel(
                self.kernels[name],
                int(grid[0]),
                int(grid[1]),
                1,
                block,
                1,
                1,
                0,
                self.stream,
                params,
                None,
            )
        )
        self.launches += 1

    @contextmanager
    def timed(self):
        begin, end = ptr(), ptr()
        api = self.api
        self.check(api.cuEventCreate(ref(begin), 0))
        self.check(api.cuEventCreate(ref(end), 0))
        out = {}
        try:
            self.check(api.cuEventRecord(begin, self.stream))
            yield out
            self.check(api.cuEventRecord(end, self.stream))
            self.check(api.cuEventSynchronize(end))
            ms = ct.c_float()
            self.check(api.cuEventElapsedTime(ref(ms), begin, end))
            out["ms"] = ms.value
        finally:
            api.cuEventDestroy_v2(begin)
            api.cuEventDestroy_v2(end)
