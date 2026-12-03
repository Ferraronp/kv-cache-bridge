"""Probe the CUDA toolchain and FlashInfer RoPE JIT on the selected GPU."""
import sys

from colab_t4.config import SUPPORTED_SMS



def check_toolchain():
    import os, sys, shutil, subprocess, json, importlib.metadata as md
    from pathlib import Path
    import torch
    from torch.utils.cpp_extension import CUDA_HOME as TORCH_CUDA_HOME

    def binary_probe(value):
        if not value: return None
        try:
            cp=subprocess.run([str(value),'--version'],capture_output=True,text=True,timeout=12)
            return {'path':str(value),'exit':cp.returncode,'version':(cp.stdout+'\n'+cp.stderr)[-1500:]}
        except Exception as e:
            return {'path':str(value),'error':repr(e)}

    ninja=shutil.which('ninja')
    assert ninja is not None, f'ninja executable not in PATH={os.environ.get("PATH")!r}'
    cuda_roots=[]
    for root in [os.getenv('CUDA_HOME'),os.getenv('CUDA_PATH'), TORCH_CUDA_HOME, '/usr/local/cuda']:
        if root and root not in cuda_roots: cuda_roots.append(root)
    nvcc=shutil.which('nvcc')
    for root in cuda_roots:
        p=Path(root)/'bin/nvcc'
        if not nvcc and p.is_file(): nvcc=str(p)
    print(json.dumps({
        'python':sys.executable,'path':os.environ.get('PATH'),
        'gpu':torch.cuda.get_device_name(0), 'sm':torch.cuda.get_device_capability(),
        'torch_version':torch.__version__, 'torch_cuda':torch.version.cuda,
        'flashinfer_python':md.version('flashinfer-python'),
        'ninja_python':md.version('ninja'),
        'ninja':binary_probe(ninja),'nvcc':binary_probe(nvcc),
        'cuda_roots':cuda_roots, 'MAX_JOBS':os.getenv('MAX_JOBS')},
        indent=2),flush=True)
    assert torch.cuda.get_device_capability() in SUPPORTED_SMS
    # Если NVCC отсутствует, JIT скажет, какое расположение CUDA оно ожидало.


def check_rope():
    import sys,time,os
    import torch
    print('RoPE JIT smoke: torch',torch.__version__,'cuda',torch.version.cuda,
          'GPU',torch.cuda.get_device_name(0),flush=True)
    t0=time.monotonic()
    from flashinfer.rope import get_rope_module
    module=get_rope_module()
    print('RoPE JIT LOAD_OK',str(type(module)),
          'seconds',round(time.monotonic()-t0,2),flush=True)


if __name__ == "__main__":
    {"toolchain": check_toolchain, "rope": check_rope}[sys.argv[1]]()
