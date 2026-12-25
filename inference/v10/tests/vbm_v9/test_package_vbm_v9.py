"""Offline tests for scripts/package_vbm_v9.py using disposable scratch git fixtures."""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUNDLER = ROOT / "scripts" / "package_vbm_v9.py"
GIT_ENV_STRIP = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
)


def _clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in GIT_ENV_STRIP}


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _write_file(
    root: Path, rel: str, content: str | bytes, executable: bool = False
) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    if executable:
        path.chmod(0o755)
    return path


def _make_fixture_repo(
    repo: Path,
    *,
    protocol_source: str = 'RELEASE_VERSION = "0.1.0-dev.9"\nraise RuntimeError("bundler must not execute protocol")\n',
    init_source: str = 'from .protocol import RELEASE_VERSION\nraise RuntimeError("bundler must not execute init")\n',
    pyproject_source: str = '[project]\nname = "vbm-inference"\nversion = "0.1.0.dev9"\n',
    omit: set[str] | None = None,
    extra_files: dict[str, str | bytes] | None = None,
) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "-c", "init.defaultBranch=main", "init", "-q")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "commit.gpgsign", "false")
    _git(repo, "config", "core.autocrlf", "false")

    files: dict[str, tuple[str | bytes, bool]] = {
        "vbm_v9/__init__.py": (init_source, False),
        "vbm_v9/protocol.py": (protocol_source, False),
        "vbm_v9/controller.py": ("def status() -> str:\n    return 'v9'\n", False),
        "vbm_v9/preview/__init__.py": ("from .adapter import render\n", False),
        "vbm_v9/preview/adapter.py": (
            "def render() -> str:\n    return 'preview'\n",
            False,
        ),
        "lean_v8/lakefile.toml": ('name = "vbm-v8"\nversion = "0.1.0"\n', False),
        "lean_v8/lean-toolchain": ("leanprover/lean4:v4.37.1\n", False),
        "lean_v8/VbmV8.lean": ("import VbmV8.Common\n", False),
        "lean_v8/VbmV8/Common.lean": ('def vbmTag : String := "v8-wire"\n', False),
        "tests/vbm_v9/test_runtime_smoke.py": (
            "def test_smoke():\n    assert True\n",
            False,
        ),
        "tests/vbm_v9/preview/test_preview_smoke.py": (
            "def test_preview():\n    assert True\n",
            False,
        ),
        "scripts/build_lean_daemons.sh": (
            "#!/usr/bin/env bash\nset -euo pipefail\necho build\n",
            True,
        ),
        "scripts/package_vbm_v9.py": (BUNDLER.read_bytes(), False),
        "examples/vbm9_demo.py": ("print('vbm9-demo')\n", False),
        "RELEASE-v0.1.0-dev.9.md": ("# VBM v0.1.0-dev.9\n", False),
        "pyproject.toml": (pyproject_source, False),
        "vbm_v8/__init__.py": ('RELEASE_VERSION = "0.1.0-dev.8"\n', False),
        "tests/vbm_v8/test_v8.py": ("def test_v8():\n    assert True\n", False),
        "RELEASE-v0.1.0-dev.8.md": ("# Old release\n", False),
        "scripts/run_baseline.py": ("print('unrelated')\n", False),
        "examples/vbm8_legacy.py": ("print('old')\n", False),
        "examples/vbm9_dir/nested.py": ("print('nested')\n", False),
        "data/raw.json": ("{}\n", False),
        ".gitignore": ("__pycache__/\n", False),
    }
    for rel in omit or set():
        files.pop(rel, None)
    for rel, content in (extra_files or {}).items():
        files[rel] = (content, False)

    for rel, (content, executable) in files.items():
        _write_file(repo, rel, content, executable=executable)

    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "fixture")
    return _git(repo, "rev-parse", "HEAD")


def _run_bundler(
    cwd: Path, out_dir: Path, script: Path = BUNDLER
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), "--out", str(out_dir)],
        cwd=cwd,
        env=_clean_env(),
        capture_output=True,
        text=True,
    )


def test_bundle_allowlist_checksums_exec_bit_and_no_untracked_leaks(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "clm-fixture"
    commit = _make_fixture_repo(
        repo, extra_files={"examples/vbm9_extra.py": "print('extra')\n"}
    )

    _write_file(repo, "vbm_v9/__pycache__/mod.cpython-313.pyc", b"\x00pyc")
    _write_file(repo, "vbm_v9/untracked_scratch.py", "SECRET = 'leak'\n")
    _write_file(
        repo, "lean_v8/.lake/build/bin/vbm-probe-daemon", b"\x7fELFbin", executable=True
    )
    _write_file(repo, "tests/vbm_v9/.pytest_cache/README.md", "cache\n")
    _write_file(
        repo,
        "vbm_v9/controller.py",
        "def status() -> str:\n    return 'dirty-uncommitted'\n",
    )

    out_dir = tmp_path / "dist"
    proc = _run_bundler(repo, out_dir)
    assert proc.returncode == 0, proc.stderr

    archive = out_dir / "vbm-inference-v0.1.0-dev.9.zip"
    assert archive.is_file()
    assert Path(proc.stdout.strip()) == archive

    top = "vbm-inference-v0.1.0-dev.9"
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        assert names == sorted(names)
        assert all(n.startswith(f"{top}/") for n in names)
        rel_names = {n.removeprefix(f"{top}/") for n in names}
        expected = {
            "RELEASE-v0.1.0-dev.9.md",
            "SHA256SUMS",
            "SOURCE_COMMIT",
            "examples/vbm9_demo.py",
            "examples/vbm9_extra.py",
            "lean_v8/VbmV8.lean",
            "lean_v8/VbmV8/Common.lean",
            "lean_v8/lakefile.toml",
            "lean_v8/lean-toolchain",
            "pyproject.toml",
            "scripts/build_lean_daemons.sh",
            "scripts/package_vbm_v9.py",
            "tests/vbm_v9/preview/test_preview_smoke.py",
            "tests/vbm_v9/test_runtime_smoke.py",
            "vbm_v9/__init__.py",
            "vbm_v9/controller.py",
            "vbm_v9/preview/__init__.py",
            "vbm_v9/preview/adapter.py",
            "vbm_v9/protocol.py",
        }
        assert rel_names == expected
        assert zf.read(f"{top}/SOURCE_COMMIT").decode("ascii") == f"{commit}\n"
        assert "dirty-uncommitted" not in zf.read(f"{top}/vbm_v9/controller.py").decode(
            "utf-8"
        )

        build_info = zf.getinfo(f"{top}/scripts/build_lean_daemons.sh")
        assert build_info.create_system == 3
        assert stat.S_IMODE(build_info.external_attr >> 16) == 0o755

        for info in zf.infolist():
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert str(tmp_path) not in info.filename

        sums_lines = zf.read(f"{top}/SHA256SUMS").decode("utf-8").splitlines()
        recorded = dict(line.split("  ", 1)[::-1] for line in sums_lines)
        assert set(recorded) == expected - {"SHA256SUMS"}
        for rel, digest in recorded.items():
            assert hashlib.sha256(zf.read(f"{top}/{rel}")).hexdigest() == digest


def test_bundle_is_byte_deterministic_across_checkouts(tmp_path: Path) -> None:
    repo_a = tmp_path / "checkout-alpha"
    _make_fixture_repo(repo_a)
    repo_b = tmp_path / "checkout-beta"
    _git(tmp_path, "clone", "-q", str(repo_a), str(repo_b))

    out_a = tmp_path / "out-a"
    out_b = tmp_path / "out-b"
    assert _run_bundler(repo_a, out_a).returncode == 0
    assert _run_bundler(repo_b, out_b).returncode == 0

    zip_a = out_a / "vbm-inference-v0.1.0-dev.9.zip"
    zip_b = out_b / "vbm-inference-v0.1.0-dev.9.zip"
    assert zip_a.read_bytes() == zip_b.read_bytes()


def test_refuses_existing_output_without_modifying_it(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_fixture_repo(repo)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    prior = out_dir / "vbm-inference-v0.1.0-dev.9.zip"
    prior.write_bytes(b"existing-archive")

    proc = _run_bundler(repo, out_dir)
    assert proc.returncode != 0
    assert "existing output" in proc.stderr.lower()
    assert prior.read_bytes() == b"existing-archive"

    file_as_out = tmp_path / "not-a-dir"
    file_as_out.write_bytes(b"file")
    assert _run_bundler(repo, file_as_out).returncode != 0
    assert file_as_out.read_bytes() == b"file"


@pytest.mark.parametrize(
    "missing_path",
    [
        "vbm_v9/__init__.py",
        "vbm_v9/protocol.py",
        "vbm_v9/preview/__init__.py",
        "vbm_v9/preview/adapter.py",
        "examples/vbm9_demo.py",
        "RELEASE-v0.1.0-dev.9.md",
        "pyproject.toml",
        "scripts/build_lean_daemons.sh",
        "lean_v8/lakefile.toml",
        "tests/vbm_v9/test_runtime_smoke.py",
    ],
)
def test_refuses_missing_critical_inputs(tmp_path: Path, missing_path: str) -> None:
    repo = tmp_path / "repo"
    omit = {missing_path}
    if missing_path.startswith("tests/vbm_v9/"):
        omit.add("tests/vbm_v9/preview/test_preview_smoke.py")
    _make_fixture_repo(repo, omit=omit)

    out_dir = tmp_path / "out"
    proc = _run_bundler(repo, out_dir)
    assert proc.returncode != 0
    assert not out_dir.exists()


@pytest.mark.parametrize(
    ("bad_protocol", "bad_pyproject"),
    [
        (
            "VERSION = '0.1.0-dev.9'\n",
            '[project]\nname = "vbm-inference"\nversion = "0.1.0.dev9"\n',
        ),
        (
            "RELEASE_VERSION = '0.1.0-' + 'dev.9'\n",
            '[project]\nname = "vbm-inference"\nversion = "0.1.0.dev9"\n',
        ),
        (
            "RELEASE_VERSION = '../escape'\n",
            '[project]\nname = "vbm-inference"\nversion = "../escape"\n',
        ),
        (
            'RELEASE_VERSION = "0.1.0-dev.9"\n',
            '[project]\nname = "vbm-inference"\nversion = "0.1.0.dev8"\n',
        ),
    ],
)
def test_refuses_invalid_or_conflicting_release_version(
    tmp_path: Path, bad_protocol: str, bad_pyproject: str
) -> None:
    repo = tmp_path / "repo"
    _make_fixture_repo(
        repo, protocol_source=bad_protocol, pyproject_source=bad_pyproject
    )
    proc = _run_bundler(repo, tmp_path / "out")
    assert proc.returncode != 0


def test_refuses_committed_compiled_binary_or_symlink(tmp_path: Path) -> None:
    repo_bin = tmp_path / "repo-bin"
    _make_fixture_repo(
        repo_bin, extra_files={"lean_v8/vbm-probe-daemon": b"\x7fELF\x02\x01\x01\x00"}
    )
    assert _run_bundler(repo_bin, tmp_path / "out-bin").returncode != 0

    repo_olean = tmp_path / "repo-olean"
    _make_fixture_repo(repo_olean, extra_files={"lean_v8/VbmV8.olean": b"olean"})
    assert _run_bundler(repo_olean, tmp_path / "out-olean").returncode != 0

    repo_sym = tmp_path / "repo-sym"
    _make_fixture_repo(repo_sym)
    (repo_sym / "vbm_v9" / "link.py").symlink_to("/etc/hosts")
    _git(repo_sym, "add", "vbm_v9/link.py")
    _git(repo_sym, "commit", "-q", "-m", "add symlink")
    assert _run_bundler(repo_sym, tmp_path / "out-sym").returncode != 0


def test_refuses_non_git_directory(tmp_path: Path) -> None:
    plain = tmp_path / "not-a-git-repo"
    plain.mkdir()
    proc = _run_bundler(plain, tmp_path / "out")
    assert proc.returncode != 0
