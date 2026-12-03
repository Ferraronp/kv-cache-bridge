#!/usr/bin/env python3
"""Streaming CT int8 pack-quantized -> TRT-LLM rc20 ModelOpt W8A16 HF.

This is an experimental conversion. Every transformed linear undergoes a CPU
numerical comparison against the source dequantized weights. It does not change
TensorRT-LLM code and never attempts GPU/CPU model offload.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from huggingface_hub import hf_hub_download, model_info

from colab_t4.config import sha256
from colab_t4.kv_layout import save_json

HF_SOURCE = 'Bekten/gemma-4-E4B-it-W8A16'
COPY_FILES = ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja',
              'generation_config.json', 'special_tokens_map.json',
              'added_tokens.json', 'processor_config.json')
TEXT_PREFIX = 'model.language_model.'
CHECKPOINT_KIND = 'CT_PACK8_TO_TRTLLM_W8A16_TEXTONLY_V1'

def eligible_key(k):
    return k.startswith(TEXT_PREFIX) or k == 'lm_head.weight'

def unpack_int8(packed, shape):
    """Compressed-tensors pack_quantized 8-bit has offset +128 before little-endian packing.

    verified against compressed_tensors.compressors.pack_quantized.helpers
    source for num_bits=8, packed_dim=1 (CPU little-endian Colab).
    """
    if packed.dtype != torch.int32 or packed.ndim != 2:
        raise ValueError(f'Expected int32 packed [out,ceil(in/4)], got {packed.dtype} {tuple(packed.shape)}')
    out, inp = map(int, shape)
    if packed.shape[0] != out or packed.shape[1] != math.ceil(inp / 4):
        raise ValueError(f'Packed shape mismatch: {tuple(packed.shape)} != {(out, math.ceil(inp/4))}')
    if sys.byteorder != 'little':
        raise RuntimeError('Only little-endian Intel/AMD Linux supported')
    enc = packed.contiguous().view(torch.uint8).reshape(out, -1)[:, :inp]
    return (enc.to(torch.int16) - 128).to(torch.int8).contiguous()

def decode_and_convert(packed, scales, orig_shape, *, dequant_only, tolerance=0.12):
    # Original orientation for HF is [out_features, in_features].
    weight = unpack_int8(packed, orig_shape)
    out, inp = weight.shape
    scales = scales.float()
    if scales.numel() == out:
        scales = scales.reshape(out, 1)
        layout = 'channel'
    elif scales.ndim == 2 and scales.shape[0] == out and inp % scales.shape[1] == 0:
        layout = f'group{inp//scales.shape[1]}'
    else:
        raise ValueError(f'Unsupported weight_scale for {tuple(weight.shape)}: {tuple(scales.shape)}')
    if not torch.isfinite(scales).all() or (scales < 0).any():
        raise ValueError('Non-finite / negative scales')
    # Groupwise sources are not algebraically compatible with a one-scale-per-row kernel.
    # Requantize from dequantized int8*group_scales, report normalized RMSE.
    if layout != 'channel':
        repeat = inp // scales.shape[1]
        # Allocate only one transformed projection at a time, never full model.
        source_float = weight.float() * scales.repeat_interleave(repeat, dim=1)
    else:
        source_float = weight.float() * scales
    if dequant_only:
        return {'weight':source_float.to(torch.float16).contiguous()}, dict(
            mode='dequantize_fp16',layout=layout,relative_rmse=0.,shape=[out,inp])
    if layout == 'channel':
        output_weight = weight
        output_scales = scales.reshape(out)
        approximation = output_weight.float() * output_scales.float().reshape(out,1)
    else:
        output_scales = (source_float.abs().amax(dim=1) / 127).clamp_min(1e-12)
        output_weight = torch.round(source_float/output_scales[:,None]).clamp(-127,127).to(torch.int8)
        approximation = output_weight.float()*output_scales[:,None]
    # Conversion uses FP16 scales, matching TRT-LLM mixed precision kernel.
    output_scales = output_scales.to(torch.float16)
    if not torch.isfinite(output_scales).all() or (output_scales <= 0).any():
        raise ValueError('FP16 weight scales overflow/underflow')
    approximation = output_weight.float() * output_scales.float().reshape(out,1)
    sqdiff = (source_float - approximation).square().mean()
    reference = source_float.square().mean().clamp_min(1e-20)
    rel_rmse = (sqdiff/reference).sqrt().item()
    if not math.isfinite(rel_rmse) or rel_rmse > tolerance:
        raise RuntimeError(f'Requantization quality guard: relative RMSE {rel_rmse:.5g} > {tolerance}; {layout}, shape={out}x{inp}')
    return {'weight':output_weight.contiguous(),'weight_scale':output_scales.contiguous()}, dict(
        mode='pack8_to_trt_w8a16',layout=layout,relative_rmse=round(rel_rmse,7),shape=[out,inp])

def conversion_config(src_config):
    if src_config.get('model_type') != 'gemma4' or not isinstance(src_config.get('text_config'),dict):
        raise RuntimeError('Expected official composite Gemma4 config with text_config')
    q = src_config.get('quantization_config') or {}
    if q.get('format') != 'pack-quantized':
        raise RuntimeError('Expected compressed-tensors pack-quantized checkpoint')
    groups=q.get('config_groups') or {}
    if not groups or len(groups)!=1:
        raise RuntimeError('Only one CT group is supported')
    group=next(iter(groups.values()))
    w=group.get('weights') or {}
    if (w.get('num_bits') != 8 or w.get('type') != 'int' or
        w.get('symmetric') is not True or group.get('input_activations') is not None):
        raise RuntimeError(f'Expected symmetric INT8 weight-only, got {w} and input_activations={group.get("input_activations")}')
    cfg = dict(src_config['text_config'])
    cfg['model_type']='gemma4_text'
    cfg['architectures']=['Gemma4ForCausalLM']
    cfg['dtype']='float16'
    cfg.pop('quantization_config',None)
    # TRT-LLM expects torch_dtype fp16 for the dense-only model runtime.
    cfg['torch_dtype']='float16'
    cfg.setdefault('tie_word_embeddings',src_config.get('tie_word_embeddings',False))
    return cfg, {'source_weight_strategy':w.get('strategy'),'source_group_size':w.get('group_size')}

def copy_hf_file(repo,revision,name,out,token):
    try:
        p=Path(hf_hub_download(repo_id=repo,filename=name,revision=revision,token=token))
    except Exception as exc:
        print('Optional HF file not found:',name,type(exc).__name__,flush=True)
        return False
    target=out/name
    shutil.copyfile(p,target)
    return True

def run(args):
    repo=args.source; dest=Path(args.dest).resolve();dest.mkdir(parents=True,exist_ok=True)
    token=os.environ.get('HF_TOKEN') or None
    info=model_info(repo_id=repo,token=token)
    revision=info.sha
    index_path=hf_hub_download(repo_id=repo,revision=revision,filename='model.safetensors.index.json',token=token)
    config_path=hf_hub_download(repo_id=repo,revision=revision,filename='config.json',token=token)
    src_index=json.loads(Path(index_path).read_text())
    src_config=json.loads(Path(config_path).read_text())
    cfg,source_quant=conversion_config(src_config)
    src_map=src_index['weight_map']
    keys={k:v for k,v in src_map.items() if eligible_key(k)}
    if not keys or not any(k.endswith('.weight_packed') for k in keys):
        raise RuntimeError('HF index has no matching packed Gemma4 text weights')
    used_files=sorted(set(keys.values()))
    if any(not re.fullmatch(r'model-\d{5}-of-\d{5}\.safetensors',n) for n in used_files):
        raise RuntimeError('Unexpected shard filenames in HF index')
    source_size = src_index.get('metadata',{}).get('total_size',None)
    free=shutil.disk_usage(dest).free
    if free < args.min_free_gib*(1<<30):
        raise RuntimeError(f'Not enough Colab disk: {free/(1<<30):.1f} GiB free; requires >= {args.min_free_gib} GiB before download')
    previous = dest/'conversion_complete.json'
    if previous.is_file():
        obj=json.loads(previous.read_text())
        if obj.get('source_revision')==revision and obj.get('format')==CHECKPOINT_KIND and (dest/'model.safetensors.index.json').is_file():
            idx=json.loads((dest/'model.safetensors.index.json').read_text())
            files=set(idx['weight_map'].values())
            if all((dest/f).is_file() and (dest/f).stat().st_size>100 for f in files):
                print('Reusing existing converted checkpoint:',dest,flush=True)
                return
        raise RuntimeError('Existing destination completion marker is for different revision / incomplete files: '+str(dest))
    if list(dest.glob('trt-model-*.safetensors')) or (dest/'model.safetensors.index.json').exists():
        raise RuntimeError('Partial conversion directory exists; remove only '+str(dest)+' and rerun. No blind overwrite.')
    print(json.dumps({'event':'source_preflight','repo':repo,'revision':revision,
        'quant':source_quant,'source_shards':used_files,'total_model_bytes':source_size,
        'text_keys':len(keys),'drive_output':str(dest)},ensure_ascii=False),flush=True)
    save_json(Path(args.receipt),{'status':'converting','source':repo,'source_revision':revision,
        'source_quant':source_quant,'shards':used_files,'text_keys':len(keys)})
    # Checkpoint metadata tells which layers are KV-shared in the TRT-LLM model.
    kv_start = int(cfg.get('num_hidden_layers',0))-int(cfg.get('num_kv_shared_layers',0))
    attention_k_eq_v=bool(cfg.get('attention_k_eq_v',False))
    layer_types=cfg.get('layer_types') or []
    output_map={}
    run_stats={'quantized':0,'dequantized_q_only':0,'unquantized':0,'duplicated_k_eq_v':0,'max_requant_rmse':0.0,'source_scales':{},'source_shards':used_files}
    # Lightweight per-shard output files keep peak host RAM bounded.
    output_shard_counter=0
    buffer={};buffer_bytes=0
    flush_limit=args.flush_mib*(1<<20)
    def flush():
        nonlocal buffer,buffer_bytes,output_shard_counter
        if not buffer:return
        output_shard_counter+=1
        name=f'trt-model-{output_shard_counter:05d}.safetensors'
        tmp=dest/(name+'.part')
        save_file(buffer,str(tmp),metadata={'format':'pt','producer':'ct-w8a16-streaming-converter'})
        tmp.replace(dest/name)
        for k in buffer:output_map[k]=name
        print('Wrote',name,round((dest/name).stat().st_size/(1<<20),1),'MiB',len(buffer),'tensors',flush=True)
        buffer={};buffer_bytes=0
        gc.collect()
    def put(key,value):
        nonlocal buffer,buffer_bytes
        if key in output_map or key in buffer:
            raise RuntimeError('Duplicate converted key: '+key)
        v=value.contiguous()
        data_bytes=v.numel()*v.element_size()
        if buffer and buffer_bytes+data_bytes>flush_limit:flush()
        buffer[key]=v;buffer_bytes+=data_bytes
        if buffer_bytes>=flush_limit:flush()
    for ix,filename in enumerate(used_files,1):
        t0=time.monotonic()
        path=hf_hub_download(repo_id=repo,revision=revision,filename=filename,token=token)
        print(f'Processing {ix}/{len(used_files)} {filename}',flush=True)
        with safe_open(path,framework='pt',device='cpu') as src:
            names=set(src.keys()); shard_keys=sorted([k for k,v in keys.items() if v==filename])
            pending_groups=set()
            for key in shard_keys:
                if key.endswith('.weight_packed'):
                    pending_groups.add(key[:-len('.weight_packed')])
            for base in sorted(pending_groups):
                required=[base+s for s in ('.weight_packed','.weight_scale','.weight_shape')]
                missing=[x for x in required if x not in keys]
                if missing:
                    raise RuntimeError(f'Packed group {base} missing from HF index: {missing}')
                # HF's sharding can put a projection's scale and packed weight in
                # *different* files (confirmed for Gemma4 layer 23); fetch only
                # those specific side tensors from their owning source shard.
                def load_member(member):
                    if member in names:
                        return src.get_tensor(member)
                    other_name=keys[member]
                    other_path=hf_hub_download(repo_id=repo,revision=revision,
                        filename=other_name,token=token)
                    with safe_open(other_path,framework='pt',device='cpu') as other:
                        if member not in other.keys():
                            raise RuntimeError(f'Key {member} not found in indexed shard {other_name}')
                        return other.get_tensor(member)
                packed=load_member(required[0]);scale=load_member(required[1]);shape=load_member(required[2]).reshape(-1).tolist()
                if len(shape)!=2:
                    raise ValueError(f'Expected 2-D weight: {base} -> {shape}')
                m=re.match(r'model\.language_model\.layers\.(\d+)\.self_attn\.q_proj$',base)
                dequant_only=bool(m and kv_start>0 and int(m.group(1))>=kv_start)
                result,meta=decode_and_convert(packed,scale,shape,
                    dequant_only=dequant_only,tolerance=args.max_relative_rmse)
                prefix=base.replace(TEXT_PREFIX,'model.',1) if base.startswith(TEXT_PREFIX) else base
                for field,v in result.items():put(prefix+'.'+field,v)
                run_stats['quantized' if not dequant_only else 'dequantized_q_only']+=1
                run_stats['max_requant_rmse']=max(run_stats['max_requant_rmse'],meta['relative_rmse'])
                run_stats['source_scales'][meta['layout']]=run_stats['source_scales'].get(meta['layout'],0)+1
                # For K=V full attention layers absent V projection in original,
                # TRT-LLM mapper duplicates .weight but not .weight_scale;
                # ensure both are present for W8A16 fused QKV loading.
                km=re.match(r'model\.language_model\.layers\.(\d+)\.self_attn\.k_proj$',base)
                if km and attention_k_eq_v and int(km.group(1))<len(layer_types) and layer_types[int(km.group(1))]=='full_attention':
                    vp=base.rsplit('k_proj',1)[0]+'v_proj'
                    if vp+'.weight_packed' not in keys and vp+'.weight' not in keys:
                        dup=vp.replace(TEXT_PREFIX,'model.',1)
                        for field,v in result.items():put(dup+'.'+field,v)
                        run_stats['duplicated_k_eq_v']+=1
                del packed,scale,shape,result
            for key in shard_keys:
                if any(key.endswith(s) for s in ('.weight_packed','.weight_scale','.weight_shape')):
                    continue
                if key.endswith(('.input_max','.input_min','.output_max','.output_min')):
                    continue
                if key not in names:raise RuntimeError('Missing key in actual shard: '+key)
                val=src.get_tensor(key)
                dest_key=key.replace(TEXT_PREFIX,'model.',1) if key.startswith(TEXT_PREFIX) else key
                if val.is_floating_point():
                    # Runtime is FP16; avoid carrying BF16 weights into FP16 layers.
                    val=val.to(torch.float16)
                put(dest_key,val)
                run_stats['unquantized']+=1
                del val
        flush()
        print('Processed',filename,'in',round(time.monotonic()-t0,1),'seconds',flush=True)
        gc.collect()
    if run_stats['quantized']<100:
        raise RuntimeError(f'Suspiciously few W8A16 text weights: {run_stats["quantized"]}')
    if not any(k.endswith('embed_tokens.weight') for k in output_map):
        raise RuntimeError('Missing token embedding weights!')
    if not any(k.endswith('embed_tokens_per_layer.weight') for k in output_map):
        raise RuntimeError('Missing PLE weights!')
    if len(output_map)<400:
        raise RuntimeError('Too few output tensors: '+str(len(output_map)))
    # ModelOpt legacy metadata recognized by pinned TensorRT-LLM.
    quant_config={'producer':{'name':'modelopt','version':'ct-bridge-1'},'quantization':{
        'quant_algo':'W8A16','kv_cache_quant_algo':None,
        'exclude_modules':['lm_head','model.embed_tokens','model.embed_tokens_per_layer',
                           're:model\\.layers\\.[0-9]+\\.per_layer_.*',
                           'model.per_layer_model_projection']}}
    save_json(dest/'hf_quant_config.json',quant_config)
    save_json(dest/'config.json',cfg)
    save_json(dest/'model.safetensors.index.json',{'metadata':{'total_size':sum((dest/f).stat().st_size for f in set(output_map.values()))},'weight_map':output_map})
    files_copied=[name for name in COPY_FILES if copy_hf_file(repo,revision,name,dest,token)]
    report={'status':'converted_unverified_runtime','format':CHECKPOINT_KIND,'source':repo,
        'source_revision':revision,'source_config_sha256':sha256(config_path),
        'files_copied':files_copied,'stats':run_stats,'output_tensors':len(output_map),
        'output_shards':output_shard_counter,'output_size_gib':round(sum((dest/f).stat().st_size for f in set(output_map.values()))/(1<<30),2),
        'target':str(dest),'notes':['CPU-only streaming tensor conversion','No TRTLLM runtime validation yet','Groupwise source scales requantized per-channel if encountered; check relative RMSE']}
    save_json(dest/'conversion_complete.json',report)
    save_json(Path(args.receipt),report)
    print(json.dumps({'event':'conversion_complete',**report},ensure_ascii=False),flush=True)

def selftest():
    # Deterministic algebra check of CT's +128 packing semantics without HF network.
    source=torch.tensor([[127,-128,-1,0,23,45,89,100],[-2,2,-55,55,100,101,102,103]],dtype=torch.int8)
    unsigned=source.to(torch.int32)+128
    encoded=torch.zeros((2,2),dtype=torch.int32)
    for i in range(8):
        encoded[:,i//4] |= unsigned[:,i] << ((i%4)*8)
    assert torch.equal(unpack_int8(encoded,source.shape),source),'pack8 offset/layout mismatch'
    result,meta=decode_and_convert(encoded,torch.tensor([.003,.02]),source.shape,dequant_only=False)
    assert torch.equal(result['weight'],source) and meta['relative_rmse']<.002
    result2,meta2=decode_and_convert(encoded,torch.tensor([[.003,.004],[.02,.01]]),source.shape,dequant_only=False)
    assert result2['weight'].shape==source.shape and meta2['layout']=='group4'
    print(json.dumps({'status':'converter_cpu_math_passed','tests':['unpack_offset128','per_channel','group_requant']},ensure_ascii=False),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--selftest',action='store_true')
    ap.add_argument('--source',default=HF_SOURCE)
    ap.add_argument('--dest')
    ap.add_argument('--receipt')
    ap.add_argument('--flush-mib',type=int,default=384)
    ap.add_argument('--min-free-gib',type=int,default=27)
    ap.add_argument('--max-relative-rmse',type=float,default=.12)
    args=ap.parse_args()
    if args.selftest:
        selftest();return
    if not args.dest or not args.receipt:
        ap.error('--dest and --receipt are required unless --selftest')
    run(args)

if __name__=='__main__':
    main()
