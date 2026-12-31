# Copyright 2026 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
"""Private native interface for the SageGP dense FP4 backend. No runtime compilation."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
from struct import Struct

import torch

from ..native import ImageUnavailable, load_image

_DIRECTORY = Path(__file__).resolve().parent
_PACK = Struct("=5Q3ifQ")
_VALUE = Struct("=3Q3ifQ")
_DENSE = Struct("=5Q6i6f")


class _Launch:
    """Pass one packed argument buffer to cuLaunchKernel on PyTorch's current stream."""
    def __init__(self, module, name, threads, size, shared=0):
        self.module = module
        self.function = module.function(name)
        self.threads = threads
        self.shared = shared
        self.size = C.c_size_t(size)
        if shared:
            module.check(module.driver.cuFuncSetAttribute(self.function, 8, shared))

    def __call__(self, x, y, stream, packed):
        # CU_LAUNCH_PARAM_BUFFER_POINTER, address, BUFFER_SIZE, &size, END.
        # Both the parameter array and its contents live until the driver returns.
        args = (C.c_void_p * 5)(1, C.cast(C.c_char_p(packed), C.c_void_p), 2, C.addressof(self.size), 0)
        self.module.check(self.module.launch_kernel(self.function, x, y, 1, self.threads, 1, 1,
                                                    self.shared, C.c_void_p(stream), None, args))


class _Kernels:
    def __init__(self, packing, dense):
        self.packing, self.dense = packing, dense

    @lru_cache(None)
    def packer(self, name):
        return _Launch(self.packing, name, 128, _PACK.size)

    @lru_cache(None)
    def encoder(self, name):
        return _Launch(self.packing, name, 256, _VALUE.size)

    @lru_cache(None)
    def core(self, name):
        wide = name.startswith("wide")
        shared = 74368 if wide else 55680 + {"prefix": 16384, "suffix": 16384, "suffix128": 32768}.get(name, 0)
        return _Launch(self.dense, name, 384 if wide else 512, _DENSE.size, shared)

    def pack(self, x, mean, signs, spread, output, mode, order, control, stream):
        n, h = x.shape[1:3]
        name = "query" if mean is None else "key" + order
        self.packer(name+str(mode))((n+63)//64, h, stream, _PACK.pack(
            x.data_ptr(), mean.data_ptr() if mean is not None else 0, signs.data_ptr(),
            spread.data_ptr(), output.data_ptr(), n, h, output.stride(0), 1./6, control))
        torch.autograd.graph.increment_version(output)

    def encode(self, v, packed, anchor, trials, weight, order, control, stream):
        n, h = v.shape[1:3]
        blocks = (n+63)//64
        self.encoder("value"+order+str(trials))(blocks, h, stream, _VALUE.pack(
            v.data_ptr(), packed.data_ptr(), anchor.data_ptr(), n, h, blocks, weight, control))
        torch.autograd.graph.increment_version(packed)

    def attention(self, name, q, k, v, original, out, ratio, stream, split=False):
        n, h = out.shape[1:3]
        wide = name.startswith("wide")
        payload = _DENSE.pack(q.data_ptr(), k.data_ptr(), v.data_ptr(), original.data_ptr(), out.data_ptr(),
                              n, n, h, (n+127)//128, (n+63)//64, 0, 0., ratio, 1., 1.58, 52., 6.8)
        if split:
            self.core(name+"_p")(3, h, stream, payload)
            self.core(name+"_v")((n+191)//192-3, h, stream, payload)
        elif wide:
            self.core(name)((n+127)//128, h//2, stream, payload)
        else:
            self.core(name)((n+191)//192, h, stream, payload)
        torch.autograd.graph.increment_version(out)


@lru_cache(None)
def kernels(device):
    capability = torch.cuda.get_device_capability(device)
    if capability not in ((12, 0), (12, 1)):
        return None
    suffix = "_sm_%d%da.cubin" % capability
    images = [_DIRECTORY / (unit + suffix) for unit in ("packing", "dense")]
    if not all(path.is_file() for path in images):
        return None
    try:
        return _Kernels(*(load_image(device, path) for path in images))
    except ImageUnavailable:
        return None

