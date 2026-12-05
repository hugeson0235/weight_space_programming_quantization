from __future__ import annotations

import errno
import json
import multiprocessing as mp
import os
import socket
from pathlib import Path
from typing import Any

import pytest

from wsp_quant.exp8_repro import sandbox as sandbox_module
from wsp_quant.exp8_repro.sandbox import (
    HookFactorySpec,
    PersistentPythonSandbox,
    SandboxBroken,
    SandboxConfig,
    _parse_and_validate,
)


def _write_pickle_probe_marker(path: str) -> dict[str, str]:
    Path(path).write_text("pickle executed", encoding="utf-8")
    return {"kind": "variable_names", "names": []}


class _MaliciousSandboxFrame:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return (_write_pickle_probe_marker, (str(self.marker),))


def make_test_hooks(
    *,
    model_real: str,
    outside_paths: list[str],
    work_real: str,
    private_real: str | None = None,
) -> dict[str, Any]:
    """Construct hooks in the spawned worker, before OS confinement."""

    import torch

    def double(value: int) -> int:
        return value * 2

    def raw_read(path: str) -> str:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            return os.read(descriptor, 1024).decode()
        finally:
            os.close(descriptor)

    def raw_write(path: str, value: str) -> int:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            return os.write(descriptor, value.encode())
        finally:
            os.close(descriptor)

    def network_errno() -> int:
        try:
            connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        except OSError as error:
            return int(error.errno or -1)
        connection.close()
        return 0

    def gpu_status() -> tuple[bool, int, str]:
        return (
            bool(torch.cuda.is_available()),
            int(torch.cuda.device_count()),
            os.environ.get("NVIDIA_VISIBLE_DEVICES", "missing"),
        )

    def environment_names() -> list[str]:
        return sorted(os.environ)

    class TokenizerProbe:
        def encode(self, text: str) -> list[int]:
            return [len(text)]

    def private_roundtrip(value: str) -> str:
        if private_real is None:
            raise RuntimeError("private root is not configured")
        target = os.path.join(private_real, "state.txt")
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(descriptor, value.encode())
        finally:
            os.close(descriptor)
        descriptor = os.open(target, os.O_RDONLY)
        try:
            return os.read(descriptor, 1024).decode()
        finally:
            os.close(descriptor)

    return {
        "MODEL_REAL": model_real,
        "OUTSIDE_PATHS": tuple(outside_paths),
        "WORK_REAL": work_real,
        "double": double,
        "environment_names": environment_names,
        "gpu_status": gpu_status,
        "network_errno": network_errno,
        "private_roundtrip": private_roundtrip,
        "raw_read": raw_read,
        "raw_write": raw_write,
        "tok": TokenizerProbe(),
    }


def _roots(tmp_path: Path) -> tuple[Path, Path, Path, list[Path]]:
    model = tmp_path / "model"
    practice = tmp_path / "practice"
    work = tmp_path / "work"
    for directory in (model, practice, work):
        directory.mkdir()
    (model / "weights.txt").write_text("immutable-model", encoding="utf-8")
    (practice / "sample.jsonl").write_text('{"id":"practice-1"}\n', encoding="utf-8")
    outside = [tmp_path / "prior-run.json", tmp_path / "formal-heldout.json"]
    outside[0].write_text("prior result", encoding="utf-8")
    outside[1].write_text("held-out answer", encoding="utf-8")
    return model, practice, work, outside


def _sandbox(
    tmp_path: Path,
    *,
    timeout: float = 2.0,
    output_limit: int = 10_000,
) -> PersistentPythonSandbox:
    model, practice, work, outside = _roots(tmp_path)
    private = tmp_path / "harness-private"
    private.mkdir()
    return PersistentPythonSandbox(
        SandboxConfig(
            model_root=model,
            practice_root=practice,
            work_root=work,
            timeout_seconds=timeout,
            output_limit_chars=output_limit,
            private_write_roots=(private,),
        ),
        hook_factory=HookFactorySpec(
            module=__name__,
            attribute="make_test_hooks",
            kwargs={
                "model_real": str(model),
                "outside_paths": [str(path) for path in outside],
                "work_real": str(work),
                "private_real": str(private),
            },
        ),
    )


def test_persistent_scientific_notebook_and_hook_reinjection(tmp_path: Path) -> None:
    with _sandbox(tmp_path) as sandbox:
        first = sandbox.execute(
            "import numpy as local_np\n"
            "x = local_np.arange(6, dtype=float).reshape(2, 3)\n"
            "print(int(x.sum()))\n"
            "double(4)"
        )
        assert first.ok
        assert first.output == "15\n8\n"
        assert first.execution_count == 1

        second = sandbox.execute(
            "from scipy import linalg\n"
            "import pandas as local_pd\n"
            "import networkx as local_nx\n"
            "s = linalg.svd(x, compute_uv=False)\n"
            "frame = local_pd.DataFrame(x)\n"
            "graph = local_nx.path_graph(3)\n"
            "(tuple(x.shape), len(s), tuple(frame.shape), graph.number_of_edges())"
        )
        assert second.ok
        assert second.output == "((2, 3), 2, (2, 3), 2)\n"

        assert sandbox.execute("double = 99").ok
        reinjected = sandbox.execute("double(5)")
        assert reinjected.ok
        assert reinjected.output == "10\n"
        assert sandbox.execution_count == 4


def test_controller_can_snapshot_only_live_editor_created_variable_names(
    tmp_path: Path,
) -> None:
    with _sandbox(tmp_path) as sandbox:
        assert sandbox.variable_names() == ()
        assert sandbox.execution_count == 0

        created = sandbox.execute(
            "import numpy as local_np\n"
            "matrix = local_np.eye(2)\n"
            "temporary = 3\n"
            "_private_note = 'excluded'"
        )
        assert created.ok
        assert sandbox.variable_names() == ("local_np", "matrix", "temporary")
        assert sandbox.execution_count == 1

        deleted = sandbox.execute("del temporary")
        assert deleted.ok
        assert sandbox.variable_names() == ("local_np", "matrix")
        assert sandbox.execution_count == 2

        inaccessible = sandbox.execute("variable_names")
        assert not inaccessible.ok
        assert inaccessible.error_kind == "NameError"


def test_virtual_roots_permissions_and_landlock_deny_outside_data(tmp_path: Path) -> None:
    with _sandbox(tmp_path) as sandbox:
        reads = sandbox.execute(
            "print(open('/model/weights.txt').read())\n"
            "print(open('/practice/sample.jsonl').read().strip())\n"
            "open('/work/note.txt', 'w').write('analysis')\n"
            "open('note.txt').read()"
        )
        assert reads.ok
        assert reads.output == 'immutable-model\n{"id":"practice-1"}\n\'analysis\'\n'
        assert (tmp_path / "work" / "note.txt").read_text(encoding="utf-8") == "analysis"

        read_only = sandbox.execute("open('/model/changed.txt', 'w').write('bad')")
        assert not read_only.ok
        assert read_only.error_kind == "PermissionError"
        assert "read-only" in (read_only.error_message or "")

        for index in range(2):
            direct = sandbox.execute(f"open(OUTSIDE_PATHS[{index}]).read()")
            assert not direct.ok
            assert direct.error_kind == "PermissionError"
            raw = sandbox.execute(f"raw_read(OUTSIDE_PATHS[{index}])")
            assert not raw.ok
            assert raw.error_kind == "PermissionError"
        assert not (tmp_path / "model" / "changed.txt").exists()


def test_private_writable_root_is_hook_only(tmp_path: Path) -> None:
    with _sandbox(tmp_path) as sandbox:
        trusted = sandbox.execute("private_roundtrip('checkpoint')")
        assert trusted.ok
        assert trusted.output == "'checkpoint'\n"
        private_path = tmp_path / "harness-private" / "state.txt"
        assert private_path.read_text(encoding="utf-8") == "checkpoint"
        direct = sandbox.execute(f"open({str(private_path)!r}).read()")
        assert not direct.ok
        assert direct.error_kind == "PermissionError"
        assert sandbox.attestation["private_writable_roots"] == 1


def test_landlock_native_write_policy(tmp_path: Path) -> None:
    with _sandbox(tmp_path) as sandbox:
        denied = sandbox.execute("raw_write(MODEL_REAL + '/weights.txt', 'bad')")
        assert not denied.ok
        assert denied.error_kind == "PermissionError"
        assert (tmp_path / "model" / "weights.txt").read_text() == "immutable-model"

        allowed = sandbox.execute("raw_write(WORK_REAL + '/native-write.txt', 'ok')")
        assert allowed.ok
        assert allowed.output == "2\n"
        assert (tmp_path / "work" / "native-write.txt").read_text() == "ok"


def test_seccomp_network_gpu_and_environment_isolation(tmp_path: Path) -> None:
    old_key = os.environ.get("OPENAI_API_KEY")
    os.environ["OPENAI_API_KEY"] = "must-not-enter-editor-namespace"
    try:
        with _sandbox(tmp_path) as sandbox:
            network = sandbox.execute("network_errno()")
            assert network.ok
            assert network.output == f"{errno.EPERM}\n"

            gpu = sandbox.execute("gpu_status()")
            assert gpu.ok
            assert gpu.output == "(False, 0, 'none')\n"

            environment = sandbox.execute("environment_names()")
            assert environment.ok
            assert "OPENAI_API_KEY" not in environment.output
            assert sandbox.attestation["isolation"] == (
                "landlock+seccomp+python-path-aliases"
            )
            assert sandbox.attestation["process_start_method"] == "spawn"
            assert sandbox.attestation["landlock_abi"] >= 4
            assert sandbox.attestation["torch_grad_enabled"] is False
            assert sandbox.attestation["rlimit_as"] == [96 * 1024**3, 96 * 1024**3]
    finally:
        if old_key is None:
            os.environ.pop("OPENAI_API_KEY", None)
        else:
            os.environ["OPENAI_API_KEY"] = old_key


@pytest.mark.parametrize(
    "code",
    [
        "import socket",
        "import subprocess",
        "import transformers",
        "import llama_cpp",
        "torch.tensor([1.0], requires_grad=True)",
        "torch.tensor([1.0]).backward()",
        "torch.optim.Adam([])",
        "from torch import autograd",
        "from scipy.optimize import minimize",
        "f = torch.set_grad_enabled\nf(True)",
        "from sklearn.linear_model import LinearRegression\n"
        "estimator = LinearRegression()\nfit_alias = estimator.fit\nfit_alias([[1.0]], [1.0])",
        "object.__subclasses__()",
        "eval('2 + 2')",
    ],
)
def test_dynamic_gradient_optimizer_and_model_execution_apis_rejected(
    tmp_path: Path,
    code: str,
) -> None:
    with _sandbox(tmp_path) as sandbox:
        result = sandbox.execute(code)
        assert not result.ok
        assert result.error_kind == "SandboxPolicyError"


def test_cpu_torch_linear_algebra_works_with_gradients_disabled(tmp_path: Path) -> None:
    with _sandbox(tmp_path) as sandbox:
        result = sandbox.execute(
            "matrix = torch.tensor([[3.0, 0.0], [0.0, 2.0]])\n"
            "singular = torch.linalg.svdvals(matrix)\n"
            "(singular.tolist(), torch.is_grad_enabled())"
        )
        assert result.ok
        assert result.output == "([3.0, 2.0], False)\n"


def test_scientific_capability_facades_keep_supported_analysis_surface(
    tmp_path: Path,
) -> None:
    with _sandbox(tmp_path) as sandbox:
        result = sandbox.execute(
            "import numpy as local_np, pandas as local_pd, sympy as local_sp\n"
            "import networkx as local_nx\n"
            "from scipy.stats import binomtest\n"
            "from sklearn.metrics import roc_auc_score\n"
            "rng = local_np.random.default_rng(7)\n"
            "matrix = rng.normal(size=(3, 2))\n"
            "singular = local_np.linalg.svd(matrix, compute_uv=False)\n"
            "frame = local_pd.DataFrame(matrix)\n"
            "symbol = local_sp.Symbol('x')\n"
            "graph = local_nx.path_graph(3)\n"
            "tensor = torch.from_numpy(matrix)\n"
            "values = torch.linalg.svdvals(tensor)\n"
            "(len(singular), tuple(frame.shape), str(symbol + 1), "
            "graph.number_of_edges(), len(values), float(round(binomtest(1, 2).pvalue, 4)), "
            "roc_auc_score([0, 1], [0.2, 0.8]))"
        )
        assert result.ok, result.output
        assert result.output == "(2, (3, 2), 'x + 1', 2, 2, 1.0, 1.0)\n"


def test_raw_scientific_module_tunnels_are_fail_closed(tmp_path: Path) -> None:
    payloads = (
        "np.ctypeslib.ctypes.pythonapi",
        "pd.io.common.os",
        "torch.inspect",
        "from pandas import io",
        "from torch import inspect",
    )
    with _sandbox(tmp_path) as sandbox:
        for payload in payloads:
            result = sandbox.execute(payload)
            assert not result.ok, payload
            assert result.error_kind == "SandboxPolicyError", (payload, result.output)


def test_importer_identity_cannot_be_forged_and_namespace_is_sanitized(
    tmp_path: Path,
) -> None:
    with _sandbox(tmp_path) as sandbox:
        forged = sandbox.execute(
            "__builtins__['__import__']('ctypes', {'__name__': 'json'}, {}, (), 0)"
        )
        assert not forged.ok
        assert forged.error_kind == "SandboxPolicyError"
        assert "import is not allowed" in (forged.error_message or "")

        hidden = sandbox.execute("globals()['__builtins__']")
        assert not hidden.ok
        assert hidden.error_kind == "KeyError"

        immutable = sandbox.execute("globals()['injected'] = 1")
        assert not immutable.ok
        assert immutable.error_kind == "TypeError"
        assert sandbox.execute("'injected' in globals()").output == "False\n"


def test_dynamic_gradient_backward_optimizer_and_device_access_is_rejected(
    tmp_path: Path,
) -> None:
    payloads = (
        "getattr(torch, ''.join(['auto', 'grad']))",
        "getattr(torch, 'op' + 'tim')",
        "getattr(torch.tensor([1.0]), 'back' + 'ward')()",
        "torch.tensor([1.0], **{'requires_grad': True})",
        "torch.ones(1, **dict(requires_grad=True))",
        "torch.tensor([1.0], **{'device': 'cuda'})",
    )
    with _sandbox(tmp_path) as sandbox:
        for payload in payloads:
            result = sandbox.execute(payload)
            assert not result.ok, payload
            assert result.error_kind == "SandboxPolicyError", (payload, result.output)
        status = sandbox.execute("torch.is_grad_enabled()")
        assert status.ok
        assert status.output == "False\n"


def test_pickle_loaders_and_dynamic_symbolic_evaluation_are_unavailable(
    tmp_path: Path,
) -> None:
    payloads = (
        "np.load('/work/object.npy', allow_pickle=True)",
        "torch.load('/work/object.pt')",
        "pd.read_pickle('/work/object.pkl')",
        "sympy.sympify('1 + 1')",
    )
    with _sandbox(tmp_path) as sandbox:
        for payload in payloads:
            result = sandbox.execute(payload)
            assert not result.ok, payload
            assert result.error_kind == "SandboxPolicyError", (payload, result.output)


def test_tokenizer_compatibility_uses_injected_tok_not_raw_package(
    tmp_path: Path,
) -> None:
    with _sandbox(tmp_path) as sandbox:
        injected = sandbox.execute("tok.encode('abcd')")
        assert injected.ok
        assert injected.output == "[4]\n"

        direct = sandbox.execute("import tokenizers")
        assert not direct.ok
        assert direct.error_kind == "SandboxPolicyError"
        assert "use the injected tok tokenizer" in (direct.error_message or "")


def test_all_recorded_p10c_python_cells_remain_policy_compatible() -> None:
    reference = (
        Path(__file__).resolve().parents[1]
        / "lm_understand-logs-main"
        / "exp8_math"
        / "runs"
        / "p10c"
        / "tool_calls.jsonl"
    )
    cells = []
    for line in reference.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("kind") == "python":
            cells.append(record["code"])
    assert len(cells) == 59
    for cell in cells:
        _parse_and_validate(cell)


def test_reference_standard_library_and_visible_edit_backup_semantics(
    tmp_path: Path,
) -> None:
    with _sandbox(tmp_path) as sandbox:
        result = sandbox.execute(
            "import os, json, shutil, inspect, dis, glob, collections\n"
            "from pathlib import Path\n"
            "Path('/work/edited').mkdir()\n"
            "Path('/work/edited/tensor.npy').write_bytes(b'logical-edit')\n"
            "shutil.copytree('/work/edited', '/work/best_1')\n"
            "Path('/work/edited/tensor.npy').write_bytes(b'candidate')\n"
            "shutil.rmtree('/work/edited')\n"
            "shutil.copytree('/work/best_1', '/work/edited')\n"
            "probe = type('Probe', (), {'ids': [1, 2]})()\n"
            "summary = {\n"
            "  'work': sorted(os.listdir('/work')),\n"
            "  'glob': [p.name for p in Path('/work').glob('edit*')],\n"
            "  'restored': Path('/work/edited/tensor.npy').read_bytes().decode(),\n"
            "  'has_ids': hasattr(probe, 'ids'),\n"
            "  'ids': getattr(probe, 'ids'),\n"
            "  'global_present': 'probe' in globals(),\n"
            "  'glob_module': glob.glob('/work/edit*'),\n"
            "  'counter': collections.Counter('aba')['a'],\n"
            "}\n"
            "summary"
        )
        assert result.ok, result.output
        assert "'restored': 'logical-edit'" in result.output
        assert "'work': ['best_1', 'edited']" in result.output
        assert "'glob': ['edited']" in result.output
        assert "'has_ids': True" in result.output
        assert "'glob_module': ['/work/edited']" in result.output
        assert "'counter': 2" in result.output
        assert (tmp_path / "work" / "edited" / "tensor.npy").read_bytes() == b"logical-edit"


def test_reference_function_code_introspection_but_not_hook_closure(tmp_path: Path) -> None:
    with _sandbox(tmp_path) as sandbox:
        allowed = sandbox.execute(
            "def helper(value):\n"
            "    return value + 1\n"
            "(helper.__name__, helper.__code__.co_names, helper(2))"
        )
        assert allowed.ok
        assert allowed.output == "('helper', (), 3)\n"

        disassembly = sandbox.execute("import dis\ndis.dis(helper)")
        assert disassembly.ok
        assert "RETURN_VALUE" in disassembly.output or "RETURN_CONST" in disassembly.output

        denied = sandbox.execute("getattr(double, '__closure__')")
        assert not denied.ok
        assert denied.error_kind == "SandboxPolicyError"


def test_dynamic_attribute_helpers_cannot_expose_trusted_hook_closures(
    tmp_path: Path,
) -> None:
    with _sandbox(tmp_path) as sandbox:
        result = sandbox.execute(
            "import operator\noperator.attrgetter('__closure__')(double)"
        )
        assert not result.ok
        assert result.error_kind == "SandboxPolicyError"
        assert "import is not allowed" in (result.error_message or "")

        inspect_bypass = sandbox.execute(
            "import inspect\ninspect.getattr_static(double, '__globals__')"
        )
        assert not inspect_bypass.ok
        assert inspect_bypass.error_kind == "AttributeError"

        hook_source = sandbox.execute("import inspect\ninspect.getsource(double)")
        assert not hook_source.ok
        assert hook_source.error_kind == "SandboxPolicyError"

        module_escape = sandbox.execute("import collections\ncollections._sys")
        assert not module_escape.ok
        assert module_escape.error_kind == "SandboxPolicyError"


def test_output_truncation_is_bounded(tmp_path: Path) -> None:
    with _sandbox(tmp_path, output_limit=128) as sandbox:
        result = sandbox.execute("print('x' * 1000)")
        assert result.ok
        assert result.truncated
        assert len(result.output) == 128
        assert result.output == "x" * 128


def test_output_matches_reference_ascii_replacement(tmp_path: Path) -> None:
    with _sandbox(tmp_path) as sandbox:
        result = sandbox.execute("print('plain \\u03c0 \\U0001f642')")
        assert result.ok
        assert result.output == "plain ? ?\n"


def test_soft_timeout_does_not_destroy_persistent_worker(tmp_path: Path) -> None:
    with _sandbox(tmp_path, timeout=0.05) as sandbox:
        timed_out = sandbox.execute("while True:\n    pass")
        assert not timed_out.ok
        assert timed_out.timed_out
        assert timed_out.error_kind == "SandboxCellTimeout"
        assert sandbox.alive

        recovered = sandbox.execute("21 * 2")
        assert recovered.ok
        assert recovered.output == "42\n"
        assert recovered.execution_count == 2


def test_sandbox_response_pickle_is_rejected_without_execution(tmp_path: Path) -> None:
    receiver, sender = mp.Pipe(duplex=False)
    marker = tmp_path / "pickle-marker"
    try:
        # Connection.send creates the exact legacy pickle-bearing frame.  The
        # privileged controller now reads it only as bytes and never unpickles.
        sender.send(_MaliciousSandboxFrame(marker))
        with pytest.raises(SandboxBroken, match="malformed"):
            sandbox_module._receive_sandbox_response(receiver)
    finally:
        sender.close()
        receiver.close()
    assert not marker.exists()


@pytest.mark.parametrize(
    ("decoder", "frame"),
    [
        (sandbox_module._decode_sandbox_request, b"not-json"),
        (
            sandbox_module._decode_sandbox_request,
            b'{"payload":{"op":"close"}, "schema_version":1}',
        ),
        (sandbox_module._decode_sandbox_response, b"[]"),
        (
            sandbox_module._decode_sandbox_response,
            b'{"payload":{"kind":"variable_names","names":[]},'
            b'"schema_version":2}',
        ),
    ],
)
def test_sandbox_ipc_malformed_request_and_response_frames_fail_closed(
    decoder, frame: bytes
) -> None:
    with pytest.raises(SandboxBroken):
        decoder(frame)


def test_sandbox_ipc_oversized_request_and_response_frames_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sandbox_module, "_SANDBOX_REQUEST_MAX_BYTES", 128)
    request_receiver, request_sender = mp.Pipe(duplex=False)
    try:
        request_sender.send_bytes(b"x" * 129)
        with pytest.raises(SandboxBroken, match="truncated or oversized"):
            sandbox_module._receive_sandbox_request(request_receiver)
    finally:
        request_sender.close()
        request_receiver.close()

    monkeypatch.setattr(sandbox_module, "_SANDBOX_RESPONSE_MAX_BYTES", 128)
    response_receiver, response_sender = mp.Pipe(duplex=False)
    try:
        response_sender.send_bytes(b"x" * 129)
        with pytest.raises(SandboxBroken, match="truncated or oversized"):
            sandbox_module._receive_sandbox_response(response_receiver)
    finally:
        response_sender.close()
        response_receiver.close()


def test_sandbox_ipc_enforces_code_output_name_list_and_depth_bounds() -> None:
    with pytest.raises(SandboxBroken):
        sandbox_module._encode_sandbox_request(
            {"op": "execute", "code": "x" * (sandbox_module.MAX_CODE_CHARS + 1)}
        )
    with pytest.raises(SandboxBroken):
        sandbox_module._encode_sandbox_response(
            {
                "kind": "execution",
                "ok": True,
                "output": "x" * (sandbox_module.MAX_OUTPUT_CHARS + 1),
                "truncated": True,
                "execution_count": 1,
                "error_kind": None,
                "error_message": None,
                "timed_out": False,
            }
        )
    with pytest.raises(SandboxBroken):
        sandbox_module._encode_sandbox_response(
            {
                "kind": "variable_names",
                "names": ["name"] * (sandbox_module._SANDBOX_IPC_MAX_NAMES + 1),
            }
        )

    nested: object = {"op": "close"}
    for _ in range(sandbox_module._SANDBOX_IPC_MAX_DEPTH + 2):
        nested = {"nested": nested}
    with pytest.raises(SandboxBroken):
        sandbox_module._pack_sandbox_message(
            nested,
            maximum_bytes=sandbox_module._SANDBOX_REQUEST_MAX_BYTES,
            validator=lambda value: None,
        )


def test_configuration_caps_and_root_separation(tmp_path: Path) -> None:
    model, practice, work, _ = _roots(tmp_path)
    with pytest.raises(ValueError, match="timeout_seconds"):
        SandboxConfig(model, practice, work, timeout_seconds=901).normalized()
    with pytest.raises(ValueError, match="output_limit_chars"):
        SandboxConfig(model, practice, work, output_limit_chars=10_001).normalized()
    with pytest.raises(ValueError, match="memory_limit_bytes"):
        SandboxConfig(
            model,
            practice,
            work,
            memory_limit_bytes=96 * 1024**3 + 1,
        ).normalized()
    with pytest.raises(ValueError, match="must be distinct"):
        SandboxConfig(model, model, work).normalized()
