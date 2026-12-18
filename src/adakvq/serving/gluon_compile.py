"""Compile only, in an isolated Triton 3.6 process. No engine package imports."""

import hashlib
import json
import re
import sys
from pathlib import Path
import triton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource
from .gluon_abi import ABI_VERSION, POINTER_NAMES, POINTER_TYPES, CONSTANT_NAMES
from .gluon_attention import partial_gluon


def main():
    request_path, output = map(Path, sys.argv[1:])
    request = json.loads(request_path.read_text())
    assert triton.__version__ == request["compiler_version"] == "3.6.0"
    assert Path(triton.__file__).resolve() == Path(request["compiler_root"]) / "triton/__init__.py"
    assert request["abi"] == ABI_VERSION
    abi_source = Path(__file__).with_name("gluon_abi.py").read_bytes()
    assert hashlib.sha256(abi_source).hexdigest() == request["abi_sha256"]
    assert tuple(partial_gluon.arg_names) == POINTER_NAMES + CONSTANT_NAMES
    source = Path(__file__).with_name("gluon_attention.py").read_bytes()
    assert hashlib.sha256(source).hexdigest() == request["kernel_sha256"]
    constants = dict(zip(CONSTANT_NAMES, request["constants"], strict=True))
    signature = dict(zip(POINTER_NAMES, POINTER_TYPES, strict=True))
    signature.update({name: "constexpr" for name in CONSTANT_NAMES})
    assert len(request["pointer_alignment"]) == len(POINTER_NAMES)
    assert all(a in (1, 16) for a in request["pointer_alignment"])
    attrs = {
        (i,): [["tt.divisibility", 16]]
        for i, alignment in enumerate(request["pointer_alignment"])
        if alignment == 16
    }
    src = GluonASTSource(partial_gluon, signature, constants, attrs)
    compiled = triton.compile(
        src,
        target=GPUTarget("cuda", request["arch"], 32),
        options={"num_warps": 1, "num_stages": 1, "enable_fp_fusion": False},
    )
    metadata = compiled.metadata._asdict()
    # These implicit ABI arguments are passed as null by the old launcher.
    assert metadata["global_scratch_size"] == metadata["profile_scratch_size"] == 0
    assert not metadata["launch_cooperative_grid"] and not metadata["launch_pdl"]
    assert metadata["num_ctas"] == 1
    # Triton 3.2 requires explicit dimensions even for the single-CTA case.
    metadata["cluster_dims"] = [1, 1, 1]
    ptx = compiled.asm["ptx"]
    entry = re.search(r"\.visible\s+\.entry\s+\w+\s*\((.*?)\)", ptx, re.S).group(1)
    assert len(re.findall(r"\.param\s+\.u64\s+", entry)) == len(POINTER_NAMES) + 2
    assert len(re.findall(r"\.param\s+", entry)) == len(POINTER_NAMES) + 2
    artifacts = {
        "kernel.cubin": compiled.asm["cubin"],
        "kernel.ptx": ptx.encode(),
        "kernel.json": json.dumps(metadata, default=lambda x: x.__dict__).encode(),
    }
    hashes = {}
    for name, data in artifacts.items():
        (output / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    manifest = {
        "request": request,
        "files": hashes,
        "implicit_arguments": ["global_scratch_null", "profile_scratch_null"],
    }
    (output / "manifest.tmp").write_text(json.dumps(manifest, indent=2))
    (output / "manifest.tmp").replace(output / "manifest.json")


if __name__ == "__main__":
    main()
