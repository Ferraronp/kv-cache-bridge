"""Install the adapter into the pinned llama.cpp source without a CUDA dependency in libllama."""
from pathlib import Path
import sys

sources = Path(__file__).resolve().parent
tree = Path(sys.argv[1])
src = tree / "src"
header = src / "llama-context.h"
implementation = src / "llama-context.cpp"


def insert_before(path, anchor, addition, marker):
    text = path.read_text()
    if marker in text:
        if addition not in text:
            raise RuntimeError(f"An unexpected external KV patch is installed in {path}")
        return
    if text.count(anchor) != 1:
        raise RuntimeError(f"Expected one patch anchor in {path}")
    path.write_text(text.replace(anchor, addition + anchor), encoding="utf-8")


insert_before(
    header, "    size_t state_seq_set_data(",
    "    bool state_seq_external(llama_seq_id, const uint8_t *, size_t, size_t,\n"
    "                            int (*)(void *, void *, size_t, size_t), void *);\n",
    "bool state_seq_external(",
)
insert_before(
    implementation, "size_t llama_context::state_seq_set_data(",
    (sources / "llama_reader.inc").read_text() + "\n",
    'extern "C" LLAMA_API bool llama_state_seq_external(',
)
