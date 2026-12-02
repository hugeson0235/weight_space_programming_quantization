"""The paper's small `edits` language, applied to the integer grid of a QuantizedPolicy.

Statements (one per line; a list may continue over lines until its brackets close; '#' starts a comment):
    W1[12, 0] = 25          W1[0:6, 3] = [1, 0, -1, 0, 2, 0]      b1[0:4] = -10
    W2[0:2, 0:3] = [[1, -1, 5], [0, 2, 0]]                         W3[:, 2] *= 2   (also += and -=)
Values are in integer grid units. A non-integer result is rounded and counted; a result outside
[-qmax, qmax] is clipped and counted. A statement that cannot be read is skipped and reported.
Only the LAST ```edits block of a reply is read. The scales never change.
"""

from __future__ import annotations

import ast
import re

import numpy as np

from wsp_lab.quantwsp.contracts import TENSOR_NAMES, EditReport, QuantizedPolicy

_BLOCK_RE = re.compile(r"```edits[ \t]*\n(.*?)```", re.DOTALL)
_STMT_RE = re.compile(r"^\s*(W1|b1|W2|b2|W3|b3)\s*\[(.*?)\]\s*(=|\*=|\+=|-=)\s*(.+?)\s*$", re.DOTALL)
MAX_ABS_VALUE = 1e6


def last_edits_block(reply: str) -> str | None:
    blocks = _BLOCK_RE.findall(reply)
    return blocks[-1] if blocks else None


def split_statements(block: str) -> list[str]:
    """Join continuation lines until brackets balance; drop comments and blank lines."""

    out: list[str] = []
    buf = ""
    depth = 0
    for raw in block.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        buf = f"{buf} {line.strip()}" if buf else line.strip()
        depth += line.count("[") - line.count("]")
        if depth <= 0:
            out.append(buf)
            buf, depth = "", 0
    if buf:
        out.append(buf)
    return out


def _parse_index(text: str, ndim: int) -> tuple:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != ndim:
        raise ValueError(f"expected {ndim} indices, got {len(parts)}")
    idx: list = []
    for p in parts:
        if ":" in p:
            fields = [f.strip() for f in p.split(":")]
            if len(fields) > 3:
                raise ValueError(f"bad slice {p!r}")
            nums = [int(f) if f else None for f in fields]
            idx.append(slice(*nums))
        else:
            idx.append(int(p))
    return tuple(idx)


def _parse_value(text: str) -> np.ndarray:
    v = ast.literal_eval(text)
    arr = np.asarray(v, dtype=np.float64)
    if arr.dtype == object or not np.all(np.isfinite(arr)):
        raise ValueError("values must be finite numbers")
    if np.abs(arr).max(initial=0) > MAX_ABS_VALUE:
        raise ValueError("|value| > 1e6")
    return arr


def apply_edits(qp: QuantizedPolicy, reply: str) -> tuple[QuantizedPolicy, EditReport]:
    """Return a new QuantizedPolicy with the reply's last edits block applied, and a report."""

    q = {n: qp.q[n].astype(np.float64).copy() for n in TENSOR_NAMES}
    block = last_edits_block(reply)
    if block is None:
        return qp, EditReport(0, 0, ("no ```edits block found",), 0, 0, 0)

    stmts = split_statements(block)
    errors: list[str] = []
    applied = 0
    for s in stmts:
        m = _STMT_RE.match(s)
        if not m:
            errors.append(f"unreadable: {s[:80]}")
            continue
        name, idx_txt, op, val_txt = m.groups()
        try:
            idx = _parse_index(idx_txt, q[name].ndim)
            target = q[name][idx]
            val = _parse_value(val_txt)
            if val.ndim and val.shape != np.shape(target):
                raise ValueError(f"shape {val.shape} does not match target {np.shape(target)}")
            if op == "=":
                q[name][idx] = val
            elif op == "*=":
                q[name][idx] = target * val
            elif op == "+=":
                q[name][idx] = target + val
            else:
                q[name][idx] = target - val
            applied += 1
        except (ValueError, IndexError, SyntaxError, TypeError) as exc:
            errors.append(f"{s[:80]} -> {exc}")

    rounded = clipped = changed = 0
    new_q: dict[str, np.ndarray] = {}
    for n in TENSOR_NAMES:
        r = np.rint(q[n])
        rounded += int(np.count_nonzero(np.abs(q[n] - r) > 1e-9))
        c = np.clip(r, -qp.qmax, qp.qmax)
        clipped += int(np.count_nonzero(c != r))
        new_q[n] = c.astype(np.int32)
        changed += int(np.count_nonzero(new_q[n] != qp.q[n]))
    out = QuantizedPolicy(bits=qp.bits, q=new_q, scale=dict(qp.scale))
    return out, EditReport(len(stmts), applied, tuple(errors), changed, clipped, rounded)
