"""Python sandbox for the editor (the paper's harness/sandbox.py runs bubblewrap; this mirrors it).

Backends: macOS `sandbox-exec` or Linux `bwrap`. Both deny network, deny reading the project folder
(fp32 weights, .env) and allow writing only the run's work folder. The interpreter comes from
WSP_SANDBOX_PYTHON (a venv with numpy/scipy/... and WITHOUT minatar, so the game cannot be simulated).
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from wsp_lab.quantwsp.contracts import SandboxResult

OUTPUT_LIMIT = 20_000  # characters, as in the paper


def sandbox_python() -> str:
    default = Path.home() / ".cache" / "wsp_exp5" / "sandbox-venv" / "bin" / "python"
    return os.environ.get("WSP_SANDBOX_PYTHON", str(default))


def _cut(text: str) -> str:
    if len(text) <= OUTPUT_LIMIT:
        return text
    return text[:OUTPUT_LIMIT] + f"\n[output cut at {OUTPUT_LIMIT} characters]"


class _Base:
    def __init__(self, project_root: Path, python: str | None = None) -> None:
        self.project_root = Path(project_root).resolve()
        self.python = python or sandbox_python()
        if not Path(self.python).exists():
            raise FileNotFoundError(f"sandbox python not found: {self.python} (set WSP_SANDBOX_PYTHON)")

    def _command(self, script: Path, work: Path) -> list[str]:
        raise NotImplementedError

    def run(self, code: str, work_dir: str, timeout_s: int) -> SandboxResult:
        work = Path(work_dir).resolve()
        work.mkdir(parents=True, exist_ok=True)
        script = work / ".run.py"
        script.write_text(code)
        t0 = time.time()
        try:
            p = subprocess.run(self._command(script, work), cwd=work, capture_output=True, text=True,
                               timeout=timeout_s, env={"PATH": "/usr/bin:/bin", "HOME": str(work),
                                                       "MPLCONFIGDIR": str(work), "OMP_NUM_THREADS": "4"})
            out, code_ = (p.stdout or "") + (p.stderr or ""), p.returncode
            timed_out = False
        except subprocess.TimeoutExpired as e:
            out = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))
            out += f"\n[run stopped after {timeout_s} s]"
            code_, timed_out = -9, True
        finally:
            script.unlink(missing_ok=True)
        return SandboxResult(_cut(out), time.time() - t0, timed_out, code_)


class MacSandbox(_Base):
    def _profile(self, work: Path) -> str:
        tmp = Path(tempfile.gettempdir()).resolve()
        return "\n".join([
            "(version 1)", "(allow default)", "(deny network*)", "(deny file-write*)",
            f'(deny file-read* (subpath "{self.project_root}"))',
            f'(allow file-read* file-write* (subpath "{work}"))',
            f'(allow file-write* (subpath "{tmp}") (subpath "/private/var/folders") (subpath "/dev"))',
        ])

    def _command(self, script: Path, work: Path) -> list[str]:
        return ["sandbox-exec", "-p", self._profile(work), self.python, "-I", str(script)]


class LinuxSandbox(_Base):
    def _command(self, script: Path, work: Path) -> list[str]:
        py_root = str(Path(self.python).resolve().parents[1])
        return ["bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", "/usr", "/usr",
                "--ro-bind-try", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64", "--ro-bind-try", "/bin", "/bin",
                "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
                "--ro-bind", py_root, py_root, "--bind", str(work), str(work), "--proc", "/proc", "--dev", "/dev",
                "--tmpfs", "/tmp", "--chdir", str(work), self.python, "-I", str(script)]


def make_sandbox(project_root: Path) -> _Base:
    system = platform.system()
    if system == "Darwin" and shutil.which("sandbox-exec"):
        return MacSandbox(project_root)
    if system == "Linux" and shutil.which("bwrap"):
        return LinuxSandbox(project_root)
    raise RuntimeError("no sandbox backend: need macOS sandbox-exec or Linux bwrap (apt-get install bubblewrap)")
