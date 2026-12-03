"""Download model weights from the isolated TensorRT interpreter."""
import json
import os
from pathlib import Path
import sys

from huggingface_hub import HfApi, hf_hub_download, snapshot_download


def download_hf(repo, revision, dest):
    path = snapshot_download(repo_id=repo, revision=revision, local_dir=dest,
                             token=os.getenv("HF_TOKEN") or None,
                             allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"])
    print("HF source:", path, flush=True)


def download_gguf(repo, revision, name, cache, receipt):
    token = os.getenv("HF_TOKEN") or None
    info = HfApi(token=token).model_info(repo, revision=revision, files_metadata=True)
    remote = next(item for item in info.siblings if item.rfilename == name)
    path = Path(hf_hub_download(repo, name, revision=info.sha, token=token, local_dir=Path(cache) / info.sha))
    if remote.size is not None and remote.size != path.stat().st_size:
        raise RuntimeError("GGUF size differs from Hugging Face metadata")
    Path(receipt).write_text(json.dumps({"file": str(path), "repo": repo,
                                        "revision": info.sha, "size": path.stat().st_size}))


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    {"hf": download_hf, "gguf": download_gguf}[mode](*args)
