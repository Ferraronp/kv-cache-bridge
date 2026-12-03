"""Low-peak-RAM Gemma 4 E4B HF -> experimental W8A16 safetensors exporter.

Processes one source safetensors shard at a time, in <=16 MiB slices.
Writes the safetensors payload sequentially (never buffers large tensors/shards).
Resume is supported via per-shard source/output receipts; never overwrites original.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import time
import traceback


def out(*parts):
    print(*parts, flush=True)

out("exporter=streamed-v2, pid=", os.getpid())

import numpy as np
import torch
from safetensors import safe_open

SOURCE = Path(sys.argv[1])
TARGET = Path(sys.argv[2])
CHUNK_MIB = int(os.environ.get('GEMMA_EXPORT_CHUNK_MIB', '16'))
assert 1 <= CHUNK_MIB <= 64, 'GEMMA_EXPORT_CHUNK_MIB should be 1..64'
CHUNK_BYTES = CHUNK_MIB * 1024 * 1024
DTYPES = {
    'F16': (torch.float16, 2), 'BF16': (torch.bfloat16, 2),
    'F32': (torch.float32, 4), 'F64': (torch.float64, 8),
    'I8': (torch.int8, 1), 'U8': (torch.uint8, 1),
    'I16': (torch.int16, 2), 'I32': (torch.int32, 4),
    'I64': (torch.int64, 8), 'BOOL': (torch.bool, 1),
}
FLOATS = {'F16', 'BF16', 'F32', 'F64'}
RX = re.compile(r'^(?:model\.language_model\.|language_model\.|model\.)layers\.\d+\.'
                r'(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|'
                r'mlp\.(?:gate_proj|up_proj|down_proj))\.weight$')


def memory_info():
    cgroup = Path('/sys/fs/cgroup')
    current = cgroup/'memory.current'
    limit = cgroup/'memory.max'
    try:
        rss = int(Path('/proc/self/status').read_text().split('VmRSS:')[1].split()[0]) / 1024
    except Exception:
        rss = None
    return {
        'rss_mib': round(rss, 1) if rss is not None else None,
        'cgroup_current_mib': round(int(current.read_text()) / (1024**2), 1) if current.exists() else None,
        'cgroup_max_mib': round(int(limit.read_text()) / (1024**2), 1)
            if limit.exists() and limit.read_text().strip() != 'max' else None,
    }


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def serialized_tensor_spec(name, dtype, shape, origin=None, part=None):
    if dtype not in DTYPES:
        raise RuntimeError(f'Unsupported safetensors dtype {dtype} for {name}')
    n=1
    for d in shape:
        n *= int(d)
    return {'name':name, 'dtype':dtype, 'shape':list(shape), 'nbytes':n * DTYPES[dtype][1],
            'origin':origin or name, 'part':part or 'raw'}


def source_descriptors(handle):
    specs=[]
    converted=[]
    src_meta={}
    for name in sorted(handle.keys()):
        sl=handle.get_slice(name)
        sh=list(sl.get_shape()); dt=sl.get_dtype()
        if dt not in DTYPES:
            raise RuntimeError(f'Unrecognized source dtype {name}: {dt}')
        convert=bool(RX.fullmatch(name) and len(sh)==2 and dt in FLOATS)
        src_meta[name]={'shape':sh,'dtype':dt,'convert':convert}
        if convert:
            specs.append(serialized_tensor_spec(name,'I8',sh,origin=name,part='weight'))
            specs.append(serialized_tensor_spec(name[:-6]+'weight_scale','F16',[sh[0]],origin=name,part='scale'))
            converted.append(name)
        else:
            specs.append(serialized_tensor_spec(name,'F16' if dt in FLOATS else dt,sh))
    return specs,src_meta,converted


def get_chunk(slice_obj, start, stop, shape):
    if not shape:
        return slice_obj[:]
    return slice_obj[start:stop]


def blocks_for_shape(shape, output_bytes_per_element):
    if not shape:
        yield None
        return
    row_elements=1
    for d in shape[1:]:
        row_elements *= d
    # For an FP32 intermediary and multiple temporary arrays, bound effective memory.
    per_row=max(1, row_elements*max(4,output_bytes_per_element))
    rows=max(1, CHUNK_BYTES//per_row)
    for start in range(0,shape[0],rows):
        yield (start,min(start+rows,shape[0]))


def write_tensor_chunks(f, handle, spec, src_meta, scale_cache):
    name=spec['origin']; orig=src_meta[name]
    sl=handle.get_slice(name); sh=orig['shape']; dtype=spec['dtype']
    start_at=f.tell()
    if spec['part']=='scale':
        cached=scale_cache.pop(name,None)
        if cached is None:
            raise RuntimeError(f'Missing quantization scales for {name}')
        arr=cached.numpy()
        f.write(arr.tobytes(order='C'))
        del arr,cached
    elif spec['part']=='weight':
        scales=torch.empty((sh[0],),dtype=torch.float16)
        for start,stop in blocks_for_shape(sh,1):
            piece=sl[start:stop]
            rows=piece.float()
            max_abs=rows.abs().amax(dim=1)
            scale=(max_abs/127.0).half().clamp_min(torch.finfo(torch.float16).tiny)
            quant=(rows / scale.float()[:,None]).round().clamp(-127,127).to(torch.int8)
            f.write(quant.contiguous().numpy().tobytes(order='C'))
            scales[start:stop]=scale
            del piece,rows,max_abs,scale,quant
        scale_cache[name]=scales
    else:
        if not sh:
            # Scalars are tiny; safe_open.get_tensor supports scalar while get_slice indexing may not.
            piece=handle.get_tensor(name)
            if dtype=='F16': piece=piece.to(torch.float16)
            f.write(piece.contiguous().numpy().tobytes())
            del piece
        else:
            for start,stop in blocks_for_shape(sh,DTYPES[dtype][1]):
                piece=sl[start:stop]
                if dtype=='F16': piece=piece.to(torch.float16)
                f.write(piece.contiguous().numpy().tobytes(order='C'))
                del piece
    written=f.tell()-start_at
    if written!=spec['nbytes']:
        raise RuntimeError(f'{spec["name"]}: wrote {written}, expected {spec["nbytes"]}')


def write_safetensors_shard(src,dst,descriptors,src_meta):
    data_header={'__metadata__':{'format':'pt'}}
    offset=0
    for spec in descriptors:
        nbytes=spec['nbytes']
        data_header[spec['name']]={'dtype':spec['dtype'],'shape':spec['shape'],
                                   'data_offsets':[offset,offset+nbytes]}
        offset+=nbytes
    header=json.dumps(data_header,separators=(',',':'),ensure_ascii=False).encode('utf-8')
    header+=b' ' * (-len(header)%8)
    tmp=dst.with_suffix(dst.suffix+'.partial')
    tmp.unlink(missing_ok=True)
    with tmp.open('wb') as fout, safe_open(src,framework='pt',device='cpu') as inp:
        fout.write(struct.pack('<Q',len(header)))
        fout.write(header)
        scale_cache={}
        for n,spec in enumerate(descriptors):
            write_tensor_chunks(fout,inp,spec,src_meta,scale_cache)
            if spec['part']=='scale' or (n+1)%20==0:
                fout.flush()
                out('  tensor',n+1,'/',len(descriptors),spec['name'][:100],memory_info())
        if scale_cache:
            raise RuntimeError('Orphaned scale_cache tensors: '+str(list(scale_cache)))
        fout.flush()
        os.fsync(fout.fileno())
    size=tmp.stat().st_size
    expected=8+len(header)+offset
    if size!=expected: raise RuntimeError(f'{dst}: final size {size} != expected {expected}')
    # Verify safetensors reader can parse this shard before publishing it.
    with safe_open(tmp,framework='pt',device='cpu') as check:
        actual=set(check.keys())
        needed={s['name'] for s in descriptors}
        if actual!=needed: raise RuntimeError('safetensors header round-trip mismatch')
    tmp.replace(dst)
    return size


def main():
    if not SOURCE.is_dir() or not (SOURCE/'config.json').is_file():
        raise FileNotFoundError('Source HF model is incomplete: '+str(SOURCE))
    config=json.loads((SOURCE/'config.json').read_text())
    textcfg=config.get('text_config',config)
    if textcfg.get('model_type')!='gemma4_text' and config.get('model_type')!='gemma4':
        raise RuntimeError('Not a Gemma4 model: '+str((textcfg.get('model_type'), config.get('model_type'))))
    if config.get('quantization_config'):
        raise RuntimeError('Already-quantized source not supported')
    shards=sorted(SOURCE.glob('*.safetensors'))
    if not shards:
        raise FileNotFoundError('No safetensors shards in '+str(SOURCE))
    TARGET.mkdir(exist_ok=True,parents=True)
    RECEIPTS=TARGET/'_receipts'
    RECEIPTS.mkdir(exist_ok=True)
    for p in SOURCE.iterdir():
        if p.is_file() and p.suffix in ('.json','.jinja','.txt','.model') and 'safetensors.index' not in p.name:
            shutil.copy2(p,TARGET/p.name)
    for obj in (config,textcfg):
        obj['torch_dtype']='float16';obj['dtype']='float16'
    (TARGET/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    quant={'producer':{'name':'kv_cache_bridge_gemma4_streamed','version':'2'},
           'quantization':{'quant_algo':'W8A16','kv_cache_quant_algo':None,
           'exclude_modules':['lm_head','*vision*','*audio*','*embed*','*per_layer*',
                              '*layer_scalar*','*norm*']}}
    (TARGET/'hf_quant_config.json').write_text(json.dumps(quant,indent=2)+'\n')
    weight_map={}; output_sizes={}; total_bytes=0; converted=[]
    for i,src in enumerate(shards,1):
        out('SHARD',i,'/',len(shards),src.name,'bytes',src.stat().st_size, memory_info())
        with safe_open(src,framework='pt',device='cpu') as inp:
            specs,src_meta,conv=source_descriptors(inp)
        if not specs:
            continue
        dst=TARGET/src.name
        receipt=RECEIPTS/(src.name+'.json')
        source_stamp={'source_size':src.stat().st_size,'source_mtime_ns':src.stat().st_mtime_ns}
        skip=False
        if dst.is_file() and receipt.is_file():
            saved=json.loads(receipt.read_text())
            skip=(saved.get('script_version')==2
                  and all(saved.get(k)==v for k,v in source_stamp.items())
                  and saved.get('output_size')==dst.stat().st_size
                  and saved.get('output_sha256')==digest_file(dst))
        if skip:
            out('  ✓ verified/resumed shard',src.name)
        else:
            wrote=write_safetensors_shard(src,dst,specs,src_meta)
            receipt.write_text(json.dumps({'script_version':2,**source_stamp,
                'output_size':wrote,'output_sha256':digest_file(dst)},indent=2)+'\n')
            out('  ✓ wrote',dst.name,'output_MiB',round(wrote/1024**2,2))
        for spec in specs:
            if spec['name'] in weight_map:
                raise RuntimeError('Duplicate tensor across shards: '+spec['name'])
            weight_map[spec['name']]=src.name
            total_bytes+=spec['nbytes']
        output_sizes[src.name]=dst.stat().st_size
        converted.extend(conv)
        gc.collect()
    if not converted: raise RuntimeError('No Gemma4 linears matched; nothing was quantized')
    (TARGET/'model.safetensors.index.json').write_text(json.dumps({
        'metadata':{'total_size':total_bytes},'weight_map':weight_map
    },indent=2)+'\n')
    receipt={'status':'experimental_w8a16_export',
        'script_version':'streamed-v2','converted_linear_tensors':len(converted),
        'samples':converted[:12], 'model_tensor_bytes':total_bytes,
        'files':output_sizes,'source_repo':os.environ.get('GEMMA_ORIGINAL_HF_REPO'),
        'warning':'Experimental HF Gemma4 W8A16; numerical correctness and TRT model loading not verified.'}
    (TARGET/'complete.json').write_text(json.dumps(receipt,indent=2)+'\n')
    out(json.dumps(receipt,indent=2))

try:
    main()
except BaseException:
    traceback.print_exc()
    raise
