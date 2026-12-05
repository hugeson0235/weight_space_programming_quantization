"""Code put before every sandbox run (Exp8-style API over the integer grid).

<work>/original/ holds the quantized network as given (read-only by convention, re-written by the harness
before every run); <work>/state/ holds the edited network (the submitted edit).
"""

PRELUDE = r'''
import json as _json, os as _os
import numpy as np
_STATE = _os.path.join(_os.getcwd(), "state")
_ORIG = _os.path.join(_os.getcwd(), "original")
_GRID = _json.load(open(_os.path.join(_STATE, "grid.json")))
NAMES = ("W1", "b1", "W2", "b2", "W3", "b3")
SHAPES = {"W1": (600, 32), "b1": (32,), "W2": (32, 32), "b2": (32,), "W3": (32, 6), "b3": (6,)}
BITS = _GRID["bits"]
QMAX = _GRID["qmax"]
SCALE = dict(_GRID["scale"])
CHANNELS = ("player", "danger", "reward", "projectile", "trail", "gauge")
ACTIONS = ("no-op", "left", "up", "right", "down", "fire")

def inp(row, col, ch):
    """Input index of (row, column, channel)."""
    return (row * 10 + col) * 6 + ch

def load_original(name):
    """The integers of the network as given (int64 array)."""
    return np.load(_os.path.join(_ORIG, name + ".npy")).astype(np.int64)

def load(name):
    """The integers of your edited network (int64 array); equal to load_original until you save an edit."""
    return np.load(_os.path.join(_STATE, name + ".npy")).astype(np.int64)

def _whole_tensor_multiple(orig, a):
    nz = orig != 0
    if not nz.any() or np.array_equal(orig, a) or np.any(a[~nz] != 0):
        return False
    r = a[nz] / orig[nz]
    return bool(np.allclose(r, r[0]))

def save_edit(name, array):
    """Store your edited integers for one tensor: its shape, integer values in [-QMAX, QMAX].
    Refused: an edit that only multiplies the whole original tensor by one constant."""
    a = np.asarray(array)
    if name not in SHAPES:
        raise ValueError("unknown tensor " + repr(name))
    if a.shape != SHAPES[name]:
        raise ValueError(f"{name}: shape {a.shape}, expected {SHAPES[name]}")
    if not np.all(np.isfinite(a)) or not np.all(a == np.rint(a)):
        raise ValueError(f"{name}: values must be integers (grid units)")
    if np.abs(a).max(initial=0) > QMAX:
        raise ValueError(f"{name}: values must lie in [-{QMAX}, {QMAX}]")
    if _whole_tensor_multiple(load_original(name), a.astype(np.int64)):
        raise ValueError(f"{name}: refused: the edit only multiplies the whole tensor by a constant")
    np.save(_os.path.join(_STATE, name + ".npy"), a.astype(np.int32))

def values(name, original=False):
    """Real values = integers * scale (float64)."""
    return (load_original(name) if original else load(name)) * SCALE[name]
'''
