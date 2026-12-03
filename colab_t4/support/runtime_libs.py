"""Print shared-library directories from the TensorRT Python environment."""
import json
from pathlib import Path
import site

directories = []
for root in map(Path, site.getsitepackages()):
    directories.extend(str(p) for p in root.glob("nvidia/*/lib") if p.is_dir())
    directories.extend(str(p.parent) for p in root.glob("tensorrt*/**/libnvinfer.so*"))
    if (root / "torch/lib").is_dir():
        directories.append(str(root / "torch/lib"))
print(json.dumps(list(dict.fromkeys(directories))))
