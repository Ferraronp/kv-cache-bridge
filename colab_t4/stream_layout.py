"""Controls and GPU placement shared by the continuous workers."""
from contextlib import contextmanager, nullcontext
from fcntl import LOCK_EX, flock

from .bench_layout import make_control
from .kv_layout import export_layout
from .resident_layout import prompt_ids
from .gemma_ipc_prompt import SAVED_PROMPT_IDS

FP16 = ("f16", "f16")
TAG_TOKENS = tuple(dict.fromkeys(SAVED_PROMPT_IDS[4:-5]))[:16]
TAG_START, TAG_WIDTH = 4, 8


def stream_prompt(length, request_id):
    if not 0 <= request_id < len(TAG_TOKENS) ** TAG_WIDTH:
        raise ValueError("Continuous request ID is out of range")
    ids = list(prompt_ids(length, request_id))
    for position in range(TAG_START, TAG_START + TAG_WIDTH):
        request_id, digit = divmod(request_id, len(TAG_TOKENS))
        ids[position] = TAG_TOKENS[digit]
    return ids


def prompt_tag(ids):
    return tuple(ids[TAG_START:TAG_START + TAG_WIDTH])


def write_prompt(directory, slot, ids, streams=1):
    folder = directory / f"slot-{slot}"
    folder.mkdir(exist_ok=True)
    record = {"prompt_ids": ids, "length": len(ids), "bytes": export_layout(len(ids))[1], "first_token": 0, "offset": 0}
    (folder / "request.bin").write_bytes(make_control(record, FP16, streams=streams))


@contextmanager
def exclusive_llama_cache(directory):
    # Serialized reference mode for the same private-stream layout.
    with (directory / "llama-cache.lock").open("ab") as lock:
        flock(lock, LOCK_EX)
        yield


def cache_guard(directory, isolated):
    return nullcontext() if isolated else exclusive_llama_cache(directory)
