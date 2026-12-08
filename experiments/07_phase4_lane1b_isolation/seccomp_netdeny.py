"""Exec a command under a seccomp-BPF filter that denies non-unix sockets (Lane 1B REPL boundary, #16947).

    python3 seccomp_netdeny.py CMD [ARG ...]

The filter (x86_64 only; anything else is killed) returns EACCES for
  - socket(domain != AF_UNIX)   -> no TCP/UDP/raw/netlink/packet sockets, so no network or DNS,
  - io_uring_setup              -> io_uring cannot open sockets behind the filter's back,
  - any x32-ABI syscall number  -> the x32 alias of socket() cannot bypass the number check,
and allows everything else. It is inherited across fork/exec and cannot be removed, so a REPL
started under it (and anything it spawns: curl, pip, a nested python) has no network, while it
still reaches the env/vLLM server over a unix socket. File and /proc/<pid>/environ access are
confined separately by running the REPL as a non-root uid.
"""

from __future__ import annotations

import ctypes
import os
import platform
import struct
import sys

AUDIT_ARCH_X86_64 = 0xC000003E
NR_SOCKET, NR_IO_URING_SETUP = 41, 425
X32_SYSCALL_BIT = 0x40000000
AF_UNIX = 1
EACCES = 13

LD_W_ABS, JEQ_K, JGE_K, RET_K = 0x20, 0x15, 0x35, 0x06
RET_ALLOW, RET_KILL_PROCESS = 0x7FFF0000, 0x80000000
RET_ERRNO = 0x00050000 | EACCES
PR_SET_NO_NEW_PRIVS, PR_SET_SECCOMP, SECCOMP_MODE_FILTER = 38, 22, 2


def program() -> list[tuple[int, int, int, int]]:
    # (code, jt, jf, k); jumps are relative to the next instruction. seccomp_data: nr@0, arch@4, args@16.
    return [
        (LD_W_ABS, 0, 0, 4),                      # 0  A = arch
        (JEQ_K, 1, 0, AUDIT_ARCH_X86_64),         # 1  x86_64 -> 3
        (RET_K, 0, 0, RET_KILL_PROCESS),          # 2  other arch: kill
        (LD_W_ABS, 0, 0, 0),                      # 3  A = nr
        (JGE_K, 6, 0, X32_SYSCALL_BIT),           # 4  x32 -> 11 deny
        (JEQ_K, 2, 0, NR_SOCKET),                 # 5  socket -> 8
        (JEQ_K, 4, 0, NR_IO_URING_SETUP),         # 6  io_uring_setup -> 11 deny
        (RET_K, 0, 0, RET_ALLOW),                 # 7  everything else
        (LD_W_ABS, 0, 0, 16),                     # 8  A = low 32 bits of args[0] (domain)
        (JEQ_K, 0, 1, AF_UNIX),                   # 9  AF_UNIX -> 10, else 11
        (RET_K, 0, 0, RET_ALLOW),                 # 10
        (RET_K, 0, 0, RET_ERRNO),                 # 11
    ]


def install() -> None:
    if platform.machine() not in ("x86_64", "AMD64"):
        raise SystemExit(f"seccomp_netdeny: unsupported arch {platform.machine()}")
    insns = program()
    buf = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *i) for i in insns))

    class SockFprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    prog = SockFprog(len(insns), ctypes.cast(buf, ctypes.c_void_p))
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS)")
    if libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.addressof(prog), 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_SECCOMP)")


if __name__ == "__main__":
    install()
    os.execvp(sys.argv[1], sys.argv[1:])
