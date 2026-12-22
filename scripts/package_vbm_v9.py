#!/usr/bin/env python3
"""Build a deterministic, offline source bundle for VBM v9 from committed HEAD."""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath

try:
    import tomllib
except ModuleNotFoundError:
    tomllib = None

FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
REQUIRED_FILES = (
    "vbm_v9/__init__.py",
    "vbm_v9/protocol.py",
    "vbm_v9/preview/__init__.py",
    "vbm_v9/preview/adapter.py",
    "lean_v8/lakefile.toml",
    "lean_v8/lean-toolchain",
    "lean_v8/VbmV8.lean",
    "scripts/build_lean_daemons.sh",
    "scripts/package_vbm_v9.py",
    "examples/vbm9_demo.py",
    "pyproject.toml",
)
ALLOW_PREFIXES = ("vbm_v9/", "lean_v8/", "tests/vbm_v9/")
EXEC_PATHS = frozenset({"scripts/build_lean_daemons.sh"})
FORBIDDEN_PARTS = frozenset(
    {
        ".git",
        ".lake",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".DS_Store",
    }
)
FORBIDDEN_SUFFIXES = frozenset(
    {
        ".olean",
        ".ilean",
        ".o",
        ".a",
        ".so",
        ".dylib",
        ".dll",
        ".exe",
        ".pyc",
        ".pyo",
        ".whl",
    }
)
BINARY_MAGICS = (
    b"\x7fELF",
    b"\xfe\xed\xfa\xce",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"!<arch>\n",
)


class BundleError(RuntimeError):
    """Raised when bundling preconditions or inputs fail validation."""


def _git(repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], input=stdin, capture_output=True
    )
    if proc.returncode != 0:
        detail = (
            proc.stderr.decode("utf-8", "replace").strip() or f"exit {proc.returncode}"
        )
        raise BundleError(f"git {' '.join(args)} failed: {detail}")
    return proc.stdout


def _read_pinned_tree(repo: Path) -> tuple[str, dict[str, tuple[str, str, str]]]:
    commit = (
        _git(repo, "rev-parse", "--verify", "HEAD^{commit}").decode("ascii").strip()
    )
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
        raise BundleError(f"Unexpected HEAD commit SHA: {commit!r}")
    entries: dict[str, tuple[str, str, str]] = {}
    for record in _git(repo, "ls-tree", "-r", "-z", "--full-tree", commit).split(
        b"\x00"
    ):
        if not record:
            continue
        meta, raw_path = record.split(b"\t", 1)
        mode, obj_type, oid = meta.decode("ascii").split(" ")
        entries[raw_path.decode("utf-8")] = (mode, obj_type, oid)
    return commit, entries


def _read_blobs(repo: Path, oids: list[str]) -> dict[str, bytes]:
    unique = sorted(set(oids))
    if not unique:
        return {}
    stdin = ("\n".join(unique) + "\n").encode("ascii")
    buf = io.BytesIO(_git(repo, "cat-file", "--batch", stdin=stdin))
    blobs: dict[str, bytes] = {}
    for oid in unique:
        parts = buf.readline().decode("ascii", "replace").strip().split()
        if len(parts) != 3 or parts[0] != oid or parts[1] != "blob":
            raise BundleError(f"Unexpected git blob header for {oid}")
        size = int(parts[2])
        data = buf.read(size)
        if len(data) != size or buf.read(1) != b"\n":
            raise BundleError(f"Truncated git blob for {oid}")
        blobs[oid] = data
    return blobs


def _read_pyproject_version(pyproject_src: bytes) -> str:
    try:
        text = pyproject_src.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BundleError(f"Invalid pyproject.toml: {exc}") from exc
    if tomllib is not None:
        try:
            project = tomllib.loads(text).get("project", {})
        except Exception as exc:
            raise BundleError(f"Invalid pyproject.toml: {exc}") from exc
        proj_ver = project.get("version") if isinstance(project, dict) else None
    else:
        proj_ver = None
        in_project = False
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("["):
                in_project = stripped == "[project]"
            elif in_project:
                match = re.fullmatch(r"""version\s*=\s*(['"])([^'"]+)\1""", stripped)
                if match:
                    proj_ver = match.group(2)
                    break
    if not isinstance(proj_ver, str) or not proj_ver:
        raise BundleError("pyproject.toml must define [project].version")
    return proj_ver


def parse_release_version(protocol_src: bytes, pyproject_src: bytes) -> str:
    try:
        tree = ast.parse(protocol_src.decode("utf-8"), filename="vbm_v9/protocol.py")
    except (UnicodeDecodeError, SyntaxError) as exc:
        raise BundleError(f"Cannot parse vbm_v9/protocol.py: {exc}") from exc
    values: list[ast.expr | None] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(
                isinstance(t, ast.Name) and t.id == "RELEASE_VERSION"
                for t in node.targets
            ):
                values.append(node.value)
        elif isinstance(node, ast.AnnAssign):
            if (
                isinstance(node.target, ast.Name)
                and node.target.id == "RELEASE_VERSION"
            ):
                values.append(node.value)
    if len(values) != 1:
        raise BundleError(
            "vbm_v9/protocol.py must define a single top-level literal RELEASE_VERSION"
        )
    value_node = values[0]
    if not isinstance(value_node, ast.Constant) or not isinstance(
        value_node.value, str
    ):
        raise BundleError(
            "RELEASE_VERSION in vbm_v9/protocol.py must be a string literal"
        )
    version = value_node.value
    if not re.fullmatch(r"[0-9][0-9A-Za-z._-]*", version) or ".." in version:
        raise BundleError(f"Invalid RELEASE_VERSION literal: {version!r}")
    proj_ver = _read_pyproject_version(pyproject_src)
    pep440_ver = re.sub(r"-dev\.(\d+)$", r".dev\1", version)
    if proj_ver not in {version, pep440_ver}:
        raise BundleError(
            f"pyproject.toml version {proj_ver!r} conflicts with RELEASE_VERSION {version!r}"
        )
    return version


def _is_allowed(path: str, release_note: str) -> bool:
    if (
        path.startswith(ALLOW_PREFIXES)
        or path in REQUIRED_FILES
        or path == release_note
        or path == "LICENSE"
    ):
        return True
    p = PurePosixPath(path)
    return (
        p.parent == PurePosixPath("examples")
        and p.name.startswith("vbm9_")
        and p.name.endswith(".py")
    )


def _validate_member(path: str, mode: str, obj_type: str, data: bytes) -> int:
    p = PurePosixPath(path)
    if (
        not p.parts
        or p.parts[0] == "/"
        or ".." in p.parts
        or "\n" in path
        or "\r" in path
    ):
        raise BundleError(f"Forbidden path in allowlist: {path}")
    if any(part in FORBIDDEN_PARTS for part in p.parts):
        raise BundleError(f"Forbidden path in allowlist: {path}")
    if obj_type != "blob" or mode not in ("100644", "100755"):
        raise BundleError(
            f"Non-regular git entry in allowlist: {path} ({mode} {obj_type})"
        )
    if p.suffix.lower() in FORBIDDEN_SUFFIXES or data.startswith(BINARY_MAGICS):
        raise BundleError(f"Compiled binary or cache artifact refused: {path}")
    return 0o100755 if path in EXEC_PATHS else int(mode, 8)


def _write_archive(
    target: Path, top_dir: str, payload: dict[str, tuple[bytes, int]]
) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(
        buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as zf:
        for path, (data, mode) in sorted(payload.items()):
            info = zipfile.ZipInfo(f"{top_dir}/{path}", date_time=FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (mode & 0xFFFF) << 16
            zf.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise BundleError(f"Refusing to overwrite existing output: {target}") from exc
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(buf.getvalue())
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def build_bundle(repo: Path, out_dir: Path) -> Path:
    if (out_dir.exists() or out_dir.is_symlink()) and not out_dir.is_dir():
        raise BundleError(f"Output path is not a directory: {out_dir}")
    commit, entries = _read_pinned_tree(repo)
    missing = [path for path in REQUIRED_FILES if path not in entries]
    if not any(path.startswith("tests/vbm_v9/") for path in entries):
        missing.append("tests/vbm_v9/**")
    if missing:
        raise BundleError(f"Missing critical committed inputs: {', '.join(missing)}")
    meta_paths = ("vbm_v9/protocol.py", "pyproject.toml")
    for meta_path in meta_paths:
        mode, obj_type, _ = entries[meta_path]
        if obj_type != "blob" or mode not in ("100644", "100755"):
            raise BundleError(f"{meta_path} must be a committed regular file")
    blobs = _read_blobs(repo, [entries[path][2] for path in meta_paths])
    version = parse_release_version(
        blobs[entries["vbm_v9/protocol.py"][2]],
        blobs[entries["pyproject.toml"][2]],
    )
    release_note = f"RELEASE-v{version}.md"
    if release_note not in entries:
        raise BundleError(f"Missing critical committed inputs: {release_note}")
    top_dir = f"vbm-inference-v{version}"
    target = out_dir / f"{top_dir}.zip"
    if target.exists() or target.is_symlink():
        raise BundleError(f"Refusing to overwrite existing output: {target}")
    selected = sorted(path for path in entries if _is_allowed(path, release_note))
    remaining_oids = [
        entries[path][2] for path in selected if entries[path][2] not in blobs
    ]
    blobs.update(_read_blobs(repo, remaining_oids))
    payload: dict[str, tuple[bytes, int]] = {}
    for path in selected:
        mode, obj_type, oid = entries[path]
        data = blobs[oid]
        payload[path] = (data, _validate_member(path, mode, obj_type, data))
    payload["SOURCE_COMMIT"] = (f"{commit}\n".encode("ascii"), 0o100644)
    sums = "".join(
        f"{hashlib.sha256(payload[p][0]).hexdigest()}  {p}\n" for p in sorted(payload)
    )
    payload["SHA256SUMS"] = (sums.encode("utf-8"), 0o100644)
    _write_archive(target, top_dir, payload)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package portable offline VBM v9 source bundle from git HEAD."
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="Output directory for the release zip."
    )
    parser.add_argument(
        "--repo",
        default=Path("."),
        type=Path,
        help="Git checkout path (default: current directory).",
    )
    args = parser.parse_args(argv)
    try:
        print(build_bundle(args.repo, args.out))
    except BundleError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
