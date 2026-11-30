"""The pinned CUTLASS upstream content next to the GEMM bodies is hash-checked."""

from __future__ import annotations

import ast
import hashlib
import subprocess
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_cutlass_upstream_copy_is_unmodified():
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "vendor_cutlass.py"), "--check"],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_sm100_persistent_gemm_subclasses_the_unmodified_upstream_kernel():
    """The SM100 GEMM is no fork: it imports the checksum-pinned upstream
    module and only adds the table-phase entry point."""
    directory = ROOT / "src" / "megabake" / "bodies" / "cuda" / "sm100"
    module = ast.parse((directory / "cutlass_gemm.py").read_text())
    classes = {node.name: node for node in module.body if isinstance(node, ast.ClassDef)}
    kernel = classes["PersistentDenseGemmKernel"]
    assert [ast.unparse(base) for base in kernel.bases] == ["upstream.PersistentDenseGemmKernel"]
    assert [node.name for node in kernel.body if isinstance(node, ast.FunctionDef)] == ["table_kernel"]
    imports = [
        node for node in module.body
        if isinstance(node, ast.ImportFrom) and node.module == "cutlass_upstream" and node.level == 1
    ]
    assert imports and imports[0].names[0].name == "dense_gemm_persistent"


# Exact SHA-256 of every unmodified upstream file the GEMM bodies build on.
UPSTREAM_SHA256 = {
    "sm90/cutlass_upstream/dense_gemm_persistent.py": "65088a1fd7655ed46ad54fecd08e1461a334fb38f1b2d1da7cf252e465afc130",
    "sm100/cutlass_upstream/dense_gemm_persistent.py": "cd53bf21550498b238367473300f3363347b5557a3834d9321b2300c02e2e99d",
    "sm100/cutlass_upstream/fp16_gemm_0.py": "8f7a6c9572efbe65eb5b9d0321fd1aad0b5f8a6ee2aa138c15c8f71d397b4a07",
}


@pytest.mark.parametrize("relative", sorted(UPSTREAM_SHA256))
def test_upstream_sources_match_their_pinned_checksums(relative):
    path = ROOT / "src" / "megabake" / "bodies" / "cuda" / relative
    assert hashlib.sha256(path.read_bytes()).hexdigest() == UPSTREAM_SHA256[relative]


def test_hopper_hash_check_validates_every_record(monkeypatch, tmp_path):
    spec = spec_from_file_location("vendor_cutlass", ROOT / "tools" / "vendor_cutlass.py")
    vendor = module_from_spec(spec)
    spec.loader.exec_module(vendor)
    (tmp_path / "first.py").write_bytes(b"first")
    (tmp_path / "second.py").write_bytes(b"second")
    first_hash = hashlib.sha256(b"first").hexdigest()
    (tmp_path / "UPSTREAM").write_text(f"sha256: first.py {first_hash}\nsha256: second.py bad\n")
    monkeypatch.setattr(vendor, "UPSTREAM", tmp_path)
    monkeypatch.setattr(vendor, "SM100_FORKS", {})
    with pytest.raises(SystemExit, match="second.py was modified"):
        vendor.check_upstream()


@pytest.mark.parametrize("modify_header", [False, True])
@pytest.mark.parametrize("filename", ["fp16_gemm_0.py", "dense_gemm_persistent.py"])
def test_sm100_upstream_hash_check_rejects_modified_content(
    monkeypatch, tmp_path, modify_header, filename
):
    spec = spec_from_file_location("vendor_cutlass", ROOT / "tools" / "vendor_cutlass.py")
    vendor = module_from_spec(spec)
    spec.loader.exec_module(vendor)
    modified = tmp_path / filename
    source = (vendor.SM100_UPSTREAM / filename).read_bytes()
    modified.write_bytes(b"# changed\n" + source if modify_header else source + b"\n# changed\n")
    monkeypatch.setattr(vendor, "SM100_UPSTREAM", tmp_path)
    monkeypatch.setattr(vendor, "SM100_FORKS", {filename: vendor.SM100_FORKS[filename]})
    with pytest.raises(SystemExit, match="upstream .* modified"):
        vendor.check_upstream()
