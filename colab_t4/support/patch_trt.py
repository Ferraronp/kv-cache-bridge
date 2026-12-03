"""Apply the pinned SM75 compatibility patches to a verified wheel."""
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path

PATCHES=[
 dict(name='rmsnorm',path='tensorrt_llm/_torch/modules/rms_norm.py',
      orig='1c4c154b094dba88b1f5c97ead73705ea13492a4951aa31774ab81c44a087e16',
      old='''        elif IS_FLASHINFER_AVAILABLE and not is_nvfp4_marlin_enabled(
        ) and hidden_states.dtype in (torch.float16, torch.bfloat16):''',
      new='''        elif (IS_FLASHINFER_AVAILABLE and get_sm_version() != 75
              and not is_nvfp4_marlin_enabled()
              and hidden_states.dtype in (torch.float16, torch.bfloat16)):'''),
 dict(name='mpi_allgather',path='tensorrt_llm/_utils.py',
      orig='a13c11ee729c3715b784f6e9a8a3882d560cefd36480da42d1a284f7f58c68fa',
      old='''def mpi_allgather(obj):
    return mpi_comm().allgather(obj) if ENABLE_MULTI_DEVICE else obj''',
      new='''def mpi_allgather(obj):
    return mpi_comm().allgather(obj) if ENABLE_MULTI_DEVICE else [obj]'''),
 dict(name='qknorm',path='tensorrt_llm/_torch/modules/qk_norm_attention.py',
      orig='dd3dda7b8e5cd788e5ae5eb659e4c8c8702630d8e45af7c2c22423e9ec7e0aab',
      old='''        self.fuse_qk_norm_rope = fuse_qk_norm_rope''',
      new='''        fuse_qk_norm_rope = (fuse_qk_norm_rope
                             and torch.cuda.get_device_capability() != (7, 5))
        self.fuse_qk_norm_rope = fuse_qk_norm_rope'''),
]
patches=PATCHES
d=importlib.metadata.distribution('tensorrt-llm')
assert d.version=='1.3.0rc20'
res={}
for p in patches:
    path=Path(d.locate_file(p['path']))
    backup=path.with_name(path.name+'.sm75-original')
    raw=path.read_bytes()
    known=hashlib.sha256(raw).hexdigest()==p['orig']
    if known:
        original=raw
    else:
        if not backup.is_file() or hashlib.sha256(backup.read_bytes()).hexdigest()!=p['orig']:
            raise RuntimeError('Unknown original/patched source, refuse to modify: '+str(path))
        original=backup.read_bytes()
    text=original.decode()
    assert text.count(p['old'])==1, 'Patch anchor mismatch: '+p['name']
    new=text.replace(p['old'],p['new'],1).encode()
    ast.parse(new.decode())
    if not known and raw!=new:
        raise RuntimeError('Unexpected external modifications: '+str(path))
    if known:
        backup.write_bytes(original)
        path.write_bytes(new)
    res[p['name']]={'status':'applied' if known else 'already_applied',
                   'source':str(path),'patched_sha256':hashlib.sha256(new).hexdigest()}
print(json.dumps(res,ensure_ascii=False))
