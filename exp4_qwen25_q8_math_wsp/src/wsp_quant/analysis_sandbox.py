"""Persistent, AST-interpreted CPU analysis for a weight-space editor.

This is deliberately not ``exec`` with a filtered globals dictionary.  Every
syntax node, attribute resolution, call, and assignment is interpreted here,
so Python object internals and ambient process capabilities are never exposed.
"""

from __future__ import annotations

import ast
import hashlib
import math
import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .structured_edits import ProposalRegistry


class SandboxError(ValueError):
    """A public, state-preserving rejection from the analysis interpreter."""


@dataclass(frozen=True, slots=True)
class _SafeCallable:
    name: str
    function: Callable[..., Any]

    def invoke(self, args: list[Any], kwargs: dict[str, Any]) -> Any:
        try:
            return self.function(*args, **kwargs)
        except SandboxError:
            raise
        except (ArithmeticError, IndexError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise SandboxError(f"{self.name} rejected the supplied arguments: {exc}") from exc


class _Facade:
    __slots__ = ("_name", "_exports")

    def __init__(self, name: str, exports: Mapping[str, Any]) -> None:
        self._name = name
        self._exports = dict(exports)

    def resolve(self, attribute: str) -> Any:
        try:
            return self._exports[attribute]
        except KeyError as exc:
            raise SandboxError(f"{self._name}.{attribute} is not allowlisted") from exc


def _shape_size(shape: Any) -> int:
    if isinstance(shape, (int, np.integer)) and not isinstance(shape, bool):
        values = (int(shape),)
    elif isinstance(shape, (tuple, list)):
        values = tuple(int(item) for item in shape)
    else:
        raise SandboxError("shape must be an integer or integer sequence")
    if any(item < 0 for item in values):
        raise SandboxError("negative dimensions are not permitted")
    return math.prod(values)


class _WeightsFacade(_Facade):
    def __init__(self, store: Any, descriptors: Sequence[Any], *, max_elements: int) -> None:
        self._store = store
        self._descriptors = {item.name: item for item in descriptors if item.editable}
        self._max_elements = max_elements
        super().__init__(
            "weights",
            {
                "names": _SafeCallable("weights.names", self.names),
                "info": _SafeCallable("weights.info", self.info),
                "full": _SafeCallable("weights.full", self.full),
                "slice": _SafeCallable("weights.slice", self.slice),
                "chunk": _SafeCallable("weights.chunk", self.chunk),
            },
        )

    def _descriptor(self, name: str) -> Any:
        if not isinstance(name, str):
            raise SandboxError("tensor name must be a string")
        try:
            descriptor = self._descriptors[name]
        except KeyError as exc:
            raise SandboxError("tensor is absent or not editable") from exc
        if len(descriptor.shape) != 2:
            raise SandboxError("analysis supports logical matrices only")
        return descriptor

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._descriptors))

    def info(self, name: str) -> Mapping[str, Any]:
        descriptor = self._descriptor(name)
        return {
            "name": descriptor.name,
            "shape": tuple(descriptor.shape),
            "storage_dtype": descriptor.storage_dtype,
            "logical_dtype": descriptor.logical_dtype,
            "quantization": dict(descriptor.quantization),
        }

    def full(self, name: str) -> np.ndarray:
        descriptor = self._descriptor(name)
        if descriptor.size > self._max_elements:
            raise SandboxError("logical tensor exceeds the analysis element ceiling")
        reader = getattr(self._store, "read_matrix", None)
        if callable(reader):
            value = np.asarray(reader(name), dtype=np.float32)
        else:
            value = np.empty(descriptor.size, dtype=np.float32)
            block = 65_536
            for start in range(0, descriptor.size, block):
                stop = min(start + block, descriptor.size)
                value[start:stop] = self._store.read_flat(name, range(start, stop))
            value = value.reshape(descriptor.shape)
        if tuple(value.shape) != tuple(descriptor.shape):
            raise SandboxError("store returned an invalid logical tensor shape")
        return np.ascontiguousarray(value)

    def slice(
        self,
        name: str,
        row_start: int,
        row_stop: int,
        column_start: int,
        column_stop: int,
    ) -> np.ndarray:
        descriptor = self._descriptor(name)
        rows, columns = descriptor.shape
        bounds = (row_start, row_stop, column_start, column_stop)
        if any(isinstance(item, bool) or not isinstance(item, (int, np.integer)) for item in bounds):
            raise SandboxError("slice bounds must be integers")
        if not 0 <= row_start < row_stop <= rows or not 0 <= column_start < column_stop <= columns:
            raise SandboxError("logical slice is empty or outside tensor bounds")
        if (row_stop - row_start) * (column_stop - column_start) > self._max_elements:
            raise SandboxError("logical slice exceeds the analysis element ceiling")
        matrix_reader = getattr(self._store, "read_matrix_slice", None)
        if callable(matrix_reader):
            return np.asarray(
                matrix_reader(name, row_start, row_stop, column_start, column_stop),
                dtype=np.float32,
            ).copy()
        width = columns
        indices = [
            row * width + column
            for row in range(row_start, row_stop)
            for column in range(column_start, column_stop)
        ]
        return np.asarray(self._store.read_flat(name, indices), dtype=np.float32).reshape(
            row_stop - row_start, column_stop - column_start
        )

    def chunk(self, name: str, start: int, count: int) -> np.ndarray:
        descriptor = self._descriptor(name)
        if any(isinstance(item, bool) or not isinstance(item, (int, np.integer)) for item in (start, count)):
            raise SandboxError("chunk start and count must be integers")
        if start < 0 or count <= 0 or count > self._max_elements or start + count > descriptor.size:
            raise SandboxError("logical chunk is empty or outside tensor bounds")
        return np.asarray(self._store.read_flat(name, range(start, start + count)), dtype=np.float32)


def _numpy_dtype(value: Any) -> Any:
    if value is None:
        return None
    allowed = {np.float32, np.float64, np.int32, np.int64, np.bool_}
    if value not in allowed:
        raise SandboxError("dtype is not allowlisted")
    return value


class AnalysisSession:
    """Stateful CPU-only numerical interpreter bound to one logical tensor store."""

    def __init__(
        self,
        store: Any,
        descriptors: Sequence[Any],
        proposals: ProposalRegistry,
        *,
        max_elements: int = 16_000_000,
        max_state_bytes: int = 768 * 1024 * 1024,
        max_source_chars: int = 24_000,
        max_ast_nodes: int = 2_000,
    ) -> None:
        if max_elements <= 0 or max_state_bytes <= 0:
            raise ValueError("analysis resource ceilings must be positive")
        self.proposals = proposals
        self.max_elements = max_elements
        self.max_state_bytes = max_state_bytes
        self.max_source_chars = max_source_chars
        self.max_ast_nodes = max_ast_nodes
        self._variables: dict[str, Any] = {}
        self._reserved: dict[str, Any] = {}
        weights = _WeightsFacade(store, descriptors, max_elements=max_elements)
        edits = _Facade(
            "edits",
            {
                name: _SafeCallable(f"edits.{name}", getattr(proposals, name))
                for name in ("sparse", "row", "column", "block", "rank_one", "direction")
            },
        )
        np_linalg = _Facade(
            "np.linalg",
            {
                "norm": _SafeCallable("np.linalg.norm", np.linalg.norm),
                "svd": _SafeCallable("np.linalg.svd", self._np_svd),
            },
        )
        np_facade = _Facade(
            "np",
            {
                "array": _SafeCallable("np.array", self._np_array),
                "asarray": _SafeCallable("np.asarray", self._np_array),
                "zeros": _SafeCallable("np.zeros", lambda shape, dtype=np.float32: self._np_fill(shape, 0, dtype)),
                "ones": _SafeCallable("np.ones", lambda shape, dtype=np.float32: self._np_fill(shape, 1, dtype)),
                "arange": _SafeCallable("np.arange", self._np_arange),
                "linspace": _SafeCallable("np.linspace", self._np_linspace),
                "abs": _SafeCallable("np.abs", np.abs),
                "sqrt": _SafeCallable("np.sqrt", np.sqrt),
                "log": _SafeCallable("np.log", np.log),
                "exp": _SafeCallable("np.exp", np.exp),
                "mean": _SafeCallable("np.mean", np.mean),
                "std": _SafeCallable("np.std", np.std),
                "sum": _SafeCallable("np.sum", np.sum),
                "min": _SafeCallable("np.min", np.min),
                "max": _SafeCallable("np.max", np.max),
                "matmul": _SafeCallable("np.matmul", np.matmul),
                "dot": _SafeCallable("np.dot", np.dot),
                "outer": _SafeCallable("np.outer", np.outer),
                "cosine": _SafeCallable("np.cosine", self._cosine),
                "concatenate": _SafeCallable("np.concatenate", np.concatenate),
                "stack": _SafeCallable("np.stack", np.stack),
                "where": _SafeCallable("np.where", np.where),
                "clip": _SafeCallable("np.clip", np.clip),
                "argsort": _SafeCallable("np.argsort", np.argsort),
                "linalg": np_linalg,
                "float32": np.float32,
                "float64": np.float64,
                "int32": np.int32,
                "int64": np.int64,
                "bool_": np.bool_,
            },
        )
        torch_linalg = _Facade(
            "torch.linalg",
            {
                "norm": _SafeCallable("torch.linalg.norm", torch.linalg.norm),
                "svd": _SafeCallable("torch.linalg.svd", self._torch_svd),
            },
        )
        torch_facade = _Facade(
            "torch",
            {
                "tensor": _SafeCallable("torch.tensor", self._torch_tensor),
                "as_tensor": _SafeCallable("torch.as_tensor", self._torch_tensor),
                "from_numpy": _SafeCallable("torch.from_numpy", self._torch_tensor),
                "zeros": _SafeCallable("torch.zeros", lambda shape, dtype=torch.float32: self._torch_fill(shape, 0, dtype)),
                "ones": _SafeCallable("torch.ones", lambda shape, dtype=torch.float32: self._torch_fill(shape, 1, dtype)),
                "arange": _SafeCallable("torch.arange", self._torch_arange),
                "matmul": _SafeCallable("torch.matmul", torch.matmul),
                "mm": _SafeCallable("torch.mm", torch.mm),
                "dot": _SafeCallable("torch.dot", torch.dot),
                "outer": _SafeCallable("torch.outer", torch.outer),
                "mean": _SafeCallable("torch.mean", torch.mean),
                "sum": _SafeCallable("torch.sum", torch.sum),
                "cosine_similarity": _SafeCallable("torch.cosine_similarity", torch.cosine_similarity),
                "linalg": torch_linalg,
                "float32": torch.float32,
                "float64": torch.float64,
                "int32": torch.int32,
                "int64": torch.int64,
                "bool": torch.bool,
            },
        )
        self._reserved = {
            "np": np_facade,
            "torch": torch_facade,
            "weights": weights,
            "edits": edits,
            "abs": _SafeCallable("abs", abs),
            "len": _SafeCallable("len", len),
            "min": _SafeCallable("min", min),
            "max": _SafeCallable("max", max),
            "round": _SafeCallable("round", round),
        }

    def _check_value(self, value: Any) -> Any:
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject or value.size > self.max_elements:
                raise SandboxError("array result exceeds the sandbox ceiling or has object dtype")
        elif isinstance(value, torch.Tensor):
            if value.device.type != "cpu" or value.requires_grad or value.numel() > self.max_elements:
                raise SandboxError("tensor must remain CPU-only, gradient-free, and bounded")
        elif isinstance(value, (list, tuple, dict)) and len(value) > 100_000:
            raise SandboxError("container result exceeds the sandbox ceiling")
        return value

    def _np_array(self, value: Any, dtype: Any = None) -> np.ndarray:
        result = np.asarray(value, dtype=_numpy_dtype(dtype))
        return self._check_value(result)

    def _np_fill(self, shape: Any, fill: int, dtype: Any) -> np.ndarray:
        if _shape_size(shape) > self.max_elements:
            raise SandboxError("requested array exceeds the sandbox ceiling")
        return np.full(shape, fill, dtype=_numpy_dtype(dtype))

    def _np_arange(self, *args: Any, dtype: Any = None) -> np.ndarray:
        result = np.arange(*args, dtype=_numpy_dtype(dtype))
        return self._check_value(result)

    def _np_linspace(self, start: Any, stop: Any, num: int = 50) -> np.ndarray:
        if isinstance(num, bool) or not isinstance(num, (int, np.integer)) or num > self.max_elements:
            raise SandboxError("linspace length exceeds the sandbox ceiling")
        return np.linspace(start, stop, int(num))

    @staticmethod
    def _np_svd(value: Any, full_matrices: bool = False, compute_uv: bool = True) -> Any:
        if full_matrices is not False:
            raise SandboxError("only reduced SVD is permitted")
        return np.linalg.svd(value, full_matrices=False, compute_uv=compute_uv)

    @staticmethod
    def _cosine(left: Any, right: Any) -> float:
        a = np.asarray(left, dtype=np.float64).reshape(-1)
        b = np.asarray(right, dtype=np.float64).reshape(-1)
        if a.size != b.size:
            raise SandboxError("cosine inputs must have equal size")
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        return 0.0 if denominator == 0 else float(np.dot(a, b) / denominator)

    @staticmethod
    def _torch_dtype(value: Any) -> torch.dtype:
        allowed = {torch.float32, torch.float64, torch.int32, torch.int64, torch.bool}
        if value not in allowed:
            raise SandboxError("torch dtype is not allowlisted")
        return value

    def _torch_tensor(self, value: Any, dtype: Any = torch.float32, device: str = "cpu", **kwargs: Any) -> torch.Tensor:
        if device != "cpu" or kwargs:
            raise SandboxError("torch tensors are CPU-only and do not accept extra options")
        result = torch.as_tensor(value, dtype=self._torch_dtype(dtype), device="cpu").detach()
        return self._check_value(result)

    def _torch_fill(self, shape: Any, fill: int, dtype: Any) -> torch.Tensor:
        if _shape_size(shape) > self.max_elements:
            raise SandboxError("requested tensor exceeds the sandbox ceiling")
        creator = torch.zeros if fill == 0 else torch.ones
        return creator(shape, dtype=self._torch_dtype(dtype), device="cpu", requires_grad=False)

    def _torch_arange(self, *args: Any, dtype: Any = torch.float32, device: str = "cpu") -> torch.Tensor:
        if device != "cpu":
            raise SandboxError("torch tensors are CPU-only")
        result = torch.arange(*args, dtype=self._torch_dtype(dtype), device="cpu")
        return self._check_value(result)

    @staticmethod
    def _torch_svd(value: Any, full_matrices: bool = False) -> Any:
        if full_matrices is not False:
            raise SandboxError("only reduced SVD is permitted")
        return torch.linalg.svd(value, full_matrices=False)

    def execute(self, source: str) -> Mapping[str, Any]:
        if not isinstance(source, str) or not source.strip():
            raise SandboxError("analysis source must be nonempty")
        if len(source) > self.max_source_chars:
            raise SandboxError("analysis source exceeds the character ceiling")
        try:
            tree = ast.parse(source, mode="exec")
        except SyntaxError as exc:
            raise SandboxError(f"invalid analysis syntax: {exc.msg}") from exc
        nodes = list(ast.walk(tree))
        if len(nodes) > self.max_ast_nodes:
            raise SandboxError("analysis source exceeds the AST-node ceiling")
        if not tree.body:
            raise SandboxError("analysis source must contain an expression or assignment")
        result: Any = None
        assigned: list[str] = []
        prior_variables = dict(self._variables)
        try:
            for statement in tree.body:
                if isinstance(statement, ast.Expr):
                    result = self._eval(statement.value)
                elif isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                    result = self._eval(statement.value)
                    assigned.extend(self._assign(statement.targets[0], result))
                else:
                    raise SandboxError(
                        "only expressions and plain name/tuple assignments are permitted; "
                        "imports, control flow, definitions, training loops, and mutation are forbidden"
                    )
                self._check_value(result)
            self._check_state_budget()
            summary = self._summarize(result)
        except Exception:
            self._variables = prior_variables
            raise
        return {
            "result": summary,
            "assigned": sorted(set(assigned)),
            "variables": sorted(self._variables),
            "state_bytes": self._state_bytes(),
        }

    def _eval(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (str, bytes)) and len(node.value) > 4096:
                raise SandboxError("literal exceeds the sandbox ceiling")
            if not isinstance(node.value, (str, bytes, int, float, bool, type(None))):
                raise SandboxError("literal type is not permitted")
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self._reserved:
                return self._reserved[node.id]
            try:
                return self._variables[node.id]
            except KeyError as exc:
                raise SandboxError(f"unknown analysis name: {node.id}") from exc
        if isinstance(node, ast.List):
            return self._check_value([self._eval(item) for item in node.elts])
        if isinstance(node, ast.Tuple):
            return tuple(self._eval(item) for item in node.elts)
        if isinstance(node, ast.Dict):
            if any(key is None for key in node.keys):
                raise SandboxError("dictionary expansion is forbidden")
            return self._check_value({self._eval(key): self._eval(value) for key, value in zip(node.keys, node.values, strict=True)})
        if isinstance(node, ast.UnaryOp):
            functions = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_, ast.Invert: operator.invert}
            function = functions.get(type(node.op))
            if function is None:
                raise SandboxError("unary operator is not permitted")
            return self._check_value(function(self._eval(node.operand)))
        if isinstance(node, ast.BinOp):
            functions = {
                ast.Add: operator.add,
                ast.Sub: operator.sub,
                ast.Mult: operator.mul,
                ast.Div: operator.truediv,
                ast.FloorDiv: operator.floordiv,
                ast.Mod: operator.mod,
                ast.Pow: operator.pow,
                ast.MatMult: operator.matmul,
            }
            function = functions.get(type(node.op))
            if function is None:
                raise SandboxError("binary operator is not permitted")
            left = self._eval(node.left)
            right = self._eval(node.right)
            if isinstance(left, (list, tuple, str, bytes)) or isinstance(right, (list, tuple, str, bytes)):
                raise SandboxError("container/string arithmetic is forbidden")
            try:
                return self._check_value(function(left, right))
            except (ArithmeticError, TypeError, ValueError, RuntimeError) as exc:
                raise SandboxError(f"binary operation failed: {exc}") from exc
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise SandboxError("chained comparisons are not permitted")
            functions = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
            function = functions.get(type(node.ops[0]))
            if function is None:
                raise SandboxError("comparison operator is not permitted")
            return self._check_value(function(self._eval(node.left), self._eval(node.comparators[0])))
        if isinstance(node, ast.Subscript):
            target = self._eval(node.value)
            if not isinstance(target, (np.ndarray, torch.Tensor, list, tuple, Mapping)):
                raise SandboxError("subscript target type is not permitted")
            return self._check_value(target[self._eval_subscript(node.slice)])
        if isinstance(node, ast.Attribute):
            return self._resolve_attribute(self._eval(node.value), node.attr)
        if isinstance(node, ast.Call):
            function = self._eval(node.func)
            if not isinstance(function, _SafeCallable):
                raise SandboxError("only allowlisted numerical calls are permitted")
            if any(keyword.arg is None for keyword in node.keywords):
                raise SandboxError("keyword expansion is forbidden")
            args = [self._eval(item) for item in node.args]
            kwargs = {str(item.arg): self._eval(item.value) for item in node.keywords}
            return self._check_value(function.invoke(args, kwargs))
        raise SandboxError(f"syntax node {type(node).__name__} is not permitted")

    def _eval_subscript(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Slice):
            return slice(
                None if node.lower is None else self._eval(node.lower),
                None if node.upper is None else self._eval(node.upper),
                None if node.step is None else self._eval(node.step),
            )
        if isinstance(node, ast.Tuple):
            return tuple(self._eval_subscript(item) for item in node.elts)
        return self._eval(node)

    def _resolve_attribute(self, value: Any, attribute: str) -> Any:
        if not attribute or attribute.startswith("_") or "__" in attribute:
            raise SandboxError("private and dunder attributes are forbidden")
        if isinstance(value, _Facade):
            return value.resolve(attribute)
        if isinstance(value, np.ndarray):
            if attribute in {"shape", "ndim", "size", "dtype"}:
                return getattr(value, attribute)
            methods = {
                "reshape", "flatten", "ravel", "transpose", "astype", "sum", "mean",
                "std", "min", "max", "argmax", "argmin", "copy",
            }
            if attribute in methods:
                return _SafeCallable(f"ndarray.{attribute}", getattr(value, attribute))
        if isinstance(value, torch.Tensor):
            if attribute in {"shape", "ndim", "dtype"}:
                return getattr(value, attribute)
            methods = {
                "reshape", "flatten", "ravel", "transpose", "permute", "sum", "mean",
                "std", "min", "max", "argmax", "argmin", "detach", "cpu", "numpy",
                "float", "double", "clone", "item",
            }
            if attribute in methods:
                return _SafeCallable(f"tensor.{attribute}", getattr(value, attribute))
        raise SandboxError(f"attribute {attribute} is not allowlisted for this value")

    def _assign(self, target: ast.AST, value: Any) -> list[str]:
        if isinstance(target, ast.Name):
            if target.id in self._reserved or target.id.startswith("_") or "__" in target.id:
                raise SandboxError("reserved/private analysis names cannot be assigned")
            self._variables[target.id] = self._check_value(value)
            return [target.id]
        if isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(value, (tuple, list)) or len(target.elts) != len(value):
                raise SandboxError("assignment unpacking length mismatch")
            names: list[str] = []
            for child, item in zip(target.elts, value, strict=True):
                names.extend(self._assign(child, item))
            return names
        raise SandboxError("only plain name or tuple assignment is permitted")

    def _state_bytes(self) -> int:
        total = 0
        seen: set[int] = set()
        for value in self._variables.values():
            identity = id(value)
            if identity in seen:
                continue
            seen.add(identity)
            if isinstance(value, np.ndarray):
                total += int(value.nbytes)
            elif isinstance(value, torch.Tensor):
                total += int(value.numel() * value.element_size())
            elif isinstance(value, (str, bytes, list, tuple, dict)):
                total += len(value)
            else:
                total += 64
        return total

    def _check_state_budget(self) -> None:
        if self._state_bytes() > self.max_state_bytes:
            raise SandboxError("persistent analysis state exceeds the byte ceiling")

    @staticmethod
    def _summarize(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            contiguous = np.ascontiguousarray(value)
            if np.issubdtype(contiguous.dtype, np.number) and not np.all(
                np.isfinite(contiguous)
            ):
                raise SandboxError("analysis produced a non-finite array")
            if contiguous.size <= 64:
                return {
                    "type": "array",
                    "shape": list(contiguous.shape),
                    "dtype": str(contiguous.dtype),
                    "values": contiguous.tolist(),
                }
            numeric = contiguous.astype(np.float64, copy=False)
            return {
                "type": "array_summary",
                "shape": list(contiguous.shape),
                "dtype": str(contiguous.dtype),
                "min": float(np.min(numeric)),
                "max": float(np.max(numeric)),
                "mean": float(np.mean(numeric)),
                "l2": float(np.linalg.norm(numeric.reshape(-1))),
                "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
            }
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Mapping):
            return {str(key): AnalysisSession._summarize(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            if len(value) > 64:
                return {"type": type(value).__name__, "length": len(value)}
            return [AnalysisSession._summarize(item) for item in value]
        if isinstance(value, (str, int, float, bool, type(None))):
            if isinstance(value, float) and not math.isfinite(value):
                raise SandboxError("analysis produced a non-finite scalar")
            return value
        return {"type": type(value).__name__}
