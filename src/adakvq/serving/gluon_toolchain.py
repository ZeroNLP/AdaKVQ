"""Fingerprint the actual isolated compiler, without importing it in vLLM."""

import hashlib
from pathlib import Path


def fingerprint(root):
    package = Path(root) / "triton"
    files = {}
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if not path.is_file() or not (path.suffix in (".py", ".so", ".bc") or path.name == "ptxas"):
            continue
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(chunk)
        name = str(path.relative_to(package))
        files[name] = sha.hexdigest()
        digest.update(name.encode() + b"\0" + sha.digest())
    assert "_C/libtriton.so" in files and "backends/nvidia/bin/ptxas" in files
    return dict(root=str(Path(root).resolve()), sha256=digest.hexdigest(), files=files)
