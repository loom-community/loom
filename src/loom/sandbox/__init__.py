"""Small-process sandbox protocol with a Docker-compatible interface."""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class SandboxLimits:
    timeout: float = 30.0
    max_output: int = 1_000_000
    memory_mb: int | None = None

@dataclass(frozen=True)
class SandboxResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False

class Sandbox(Protocol):
    async def run(self, command: list[str], *, cwd: str | Path | None = None,
                  limits: SandboxLimits | None = None) -> SandboxResult: ...

class LocalSandbox:
    def __init__(self, allowed_paths: list[str | Path] = (), limits: SandboxLimits | None = None):
        self.allowed_paths = tuple(Path(p).resolve() for p in allowed_paths)
        self.limits = limits or SandboxLimits()

    def _check_cwd(self, cwd):
        path = Path(cwd).resolve() if cwd else (self.allowed_paths[0] if self.allowed_paths else Path(os.getcwd()).resolve())
        if self.allowed_paths and not any(path == p or p in path.parents for p in self.allowed_paths):
            raise PermissionError(f"path is not sandbox-allowed: {path}")
        return path

    async def run(self, command, *, cwd=None, limits=None):
        limits = limits or self.limits
        proc = await asyncio.create_subprocess_exec(*command, cwd=self._check_cwd(cwd),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(), limits.timeout)
        except TimeoutError:
            proc.kill(); await proc.wait()
            return SandboxResult(-1, "", "sandbox timeout", True)
        return SandboxResult(proc.returncode, out[:limits.max_output].decode(errors="replace"),
                             err[:limits.max_output].decode(errors="replace"))

class DockerSandbox(LocalSandbox):
    """Reserved adapter; deployments may replace execution with Docker."""
