"""Launch Triton 3.6 Gluon kernels through the Triton 3.2 CUDA runtime."""

import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
import triton
from triton.runtime import driver
from .gluon_abi import ABI_VERSION, POINTER_TYPES, CONSTANT_NAMES
from .gluon_toolchain import fingerprint


class LoadedCubin:
    def __init__(self, out, metadata):
        self.metadata = SimpleNamespace(**metadata)
        signature = {i: dtype for i, dtype in enumerate((*POINTER_TYPES, "*u8", "*u8"))}
        src = SimpleNamespace(signature=signature, constants={})
        self.launcher = driver.active.launcher_cls(src, self.metadata)
        self.device = driver.active.get_current_device()
        self.module, self.function, self.n_regs, self.n_spills = driver.active.utils.load_binary(
            metadata["name"], (out / "kernel.cubin").read_bytes(), metadata["shared"], self.device
        )
        self.packed_metadata = (metadata["num_warps"], 1, metadata["shared"], 1, 1, 1)

    def __getitem__(self, grid):
        def run(*pointers):
            stream = driver.active.get_current_stream(self.device)
            self.launcher(
                *grid, stream, self.function, self.packed_metadata, None, None, None, *pointers
            )

        return run


class GluonCubin:
    def __init__(self):
        self.loaded = {}
        source_dir = Path(__file__).resolve().parent
        self.source_root = source_dir.parents[1]
        self.kernel_sha = hashlib.sha256(
            (source_dir / "gluon_attention.py").read_bytes()
        ).hexdigest()
        self.compiler_sha = hashlib.sha256(
            (source_dir / "gluon_compile.py").read_bytes()
        ).hexdigest()
        self.abi_sha = hashlib.sha256((source_dir / "gluon_abi.py").read_bytes()).hexdigest()
        self.toolchain = None
        project = Path(__file__).resolve().parents[3]
        self.compiler_root = Path(
            os.environ.get("ADAKVQ_GLUON_COMPILER", project / ".deps/triton-3.6.0")
        )
        self.cache = Path(os.environ.get("ADAKVQ_GLUON_CACHE", project / ".cache/gluon"))

    def __getitem__(self, grid):
        def run(
            *args,
            RAGGED=False,
            COLD_MASK=False,
            HIGH_ORDER=False,
            COLD_PREFETCH=False,
        ):
            pointers = args[: len(POINTER_TYPES)]
            constants = tuple(args[len(POINTER_TYPES) :]) + (
                RAGGED,
                COLD_MASK,
                HIGH_ORDER,
                COLD_PREFETCH,
            )
            device = pointers[0].device
            # Slices of the metadata buffer can have different pointer alignments.
            alignment = tuple(16 if t.data_ptr() % 16 == 0 else 1 for t in pointers)
            key = (device.index, constants, alignment)
            kernel = self.loaded.get(key)
            if kernel is None:
                assert triton.__version__ == "3.2.0", "Gluon cubin bridge is pinned to Triton 3.2.0"
                assert len(args) == len(POINTER_TYPES) + len(CONSTANT_NAMES) - 4
                assert device.type == "cuda" and device.index == torch.cuda.current_device()
                types = {
                    "*bf16": torch.bfloat16,
                    "*i32": torch.int32,
                    "*u8": torch.uint8,
                    "*fp32": torch.float32,
                }
                for tensor, dtype in zip(pointers, POINTER_TYPES, strict=True):
                    assert tensor.device == device and tensor.dtype == types[dtype]
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "Gluon cubin must be loaded by an eager step before graph capture"
                    )
                kernel = self.load(constants, torch.cuda.get_device_capability(device), alignment)
                self.loaded[key] = kernel
            kernel[grid](*pointers, None, None)
            return kernel

        return run

    def load(self, constants, capability, alignment):
        assert capability == (9, 0), "AdaKVQ requires a Hopper SM90 GPU"
        assert not os.getenv("TRITON_PTXAS_PATH"), (
            "External ptxas overrides are not supported by this pinned bridge"
        )
        if self.toolchain is None:
            self.toolchain = fingerprint(self.compiler_root)
        request = dict(
            abi=ABI_VERSION,
            compiler_version="3.6.0",
            arch=90,
            kernel_sha256=self.kernel_sha,
            compiler_helper_sha256=self.compiler_sha,
            abi_sha256=self.abi_sha,
            toolchain_sha256=self.toolchain["sha256"],
            compiler_root=self.toolchain["root"],
            constants=list(constants),
            pointer_alignment=list(alignment),
        )
        digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        cache = self.cache
        cache.mkdir(parents=True, exist_ok=True)
        toolchain_path = cache / ("toolchain-" + self.toolchain["sha256"] + ".json")
        if not toolchain_path.exists():
            # Content-addressed record; concurrent writers produce identical bytes.
            toolchain_path.write_text(json.dumps(self.toolchain, sort_keys=True, indent=2))
        out = cache / digest
        with (cache / (digest + ".lock")).open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            manifest_path = out / "manifest.json"
            if not manifest_path.exists():
                out.mkdir(exist_ok=True)
                spec = out / "request.json"
                spec.write_text(json.dumps(request, indent=2))
                compiler = self.compiler_root.resolve()
                assert (compiler / "triton").is_dir()
                env = os.environ.copy()
                env["PYTHONPATH"] = str(compiler) + os.pathsep + str(self.source_root)
                env["TRITON_CACHE_DIR"] = str(cache / "compiler-cache")
                command = [
                    sys.executable,
                    "-m",
                    "adakvq.serving.gluon_compile",
                    str(spec),
                    str(out),
                ]
                result = subprocess.run(command, env=env, capture_output=True, text=True)
                (out / "compile.log").write_text(result.stdout + result.stderr)
                if result.returncode:
                    raise RuntimeError(
                        f"Isolated Gluon compilation failed: {out / 'compile.log'}\n{result.stderr}"
                    )
            manifest = json.loads(manifest_path.read_text())
            assert manifest["request"] == request
            for name, digest in manifest["files"].items():
                assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
        metadata = json.loads((out / "kernel.json").read_text())
        assert metadata["global_scratch_size"] == metadata["profile_scratch_size"] == 0
        assert metadata["num_ctas"] == 1
        assert not metadata["launch_cooperative_grid"] and not metadata["launch_pdl"]
        return LoadedCubin(out, metadata)


partial_gluon_aot = GluonCubin()
