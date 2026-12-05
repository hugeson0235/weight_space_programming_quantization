from __future__ import annotations

import pytest

from wsp_quant.llama_offload_audit import (
    LlamaOffloadAuditError,
    parse_llama_cpp_cuda_offload_log,
)


def _valid_log() -> str:
    assignments = "".join(
        f"load_tensors: layer {layer:3d} assigned to device CUDA0, is_swa = 0\n"
        for layer in range(25)
    )
    return (
        assignments
        + "load_tensors: offloading 24 repeating layers to GPU\n"
        + "load_tensors: offloading output layer to GPU\n"
        + "load_tensors: offloaded 25/25 layers to GPU\n"
        + "load_tensors:        CUDA0 model buffer size =   521.25 MiB\n"
        + "load_tensors:          CPU model buffer size =   123.00 MiB\n"
        + "llama_context:      CUDA0 compute buffer size =   111.50 MiB\n"
        + "llama_context:  CUDA_Host compute buffer size =    12.00 MiB\n"
    )


def test_parser_requires_complete_cuda0_placement_and_returns_no_raw_log() -> None:
    evidence = parse_llama_cpp_cuda_offload_log(_valid_log())

    assert evidence["reported_offloaded_layers"] == 25
    assert evidence["reported_offloadable_layers"] == 25
    assert evidence["assigned_layer_ids"] == list(range(25))
    assert evidence["assigned_devices"] == ["CUDA0"]
    assert evidence["cuda_model_buffer_mib"] == 521.25
    assert evidence["cuda_compute_buffer_mib"] == 111.5
    assert evidence["preferred_cuda_buffer_fallbacks"] == 0
    assert evidence["raw_native_log_retained"] is False
    assert all("log" not in key or key in {"evidence_source", "raw_native_log_retained"} for key in evidence)


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        ("offloaded 24/25 layers to GPU", "full 25/25"),
        ("layer  24 assigned to device CPU,", "outside CUDA0"),
        ("CUDA_Host model buffer size", "positive CUDA0 model"),
        ("CUDA_Host compute buffer size", "positive CUDA0 compute"),
    ],
)
def test_parser_rejects_incomplete_or_non_cuda_placement(
    replacement: str,
    message: str,
) -> None:
    if replacement.startswith("offloaded"):
        value = _valid_log().replace("offloaded 25/25 layers to GPU", replacement)
    elif replacement.startswith("layer"):
        value = _valid_log().replace(
            "layer  24 assigned to device CUDA0,",
            replacement,
        )
    elif replacement.startswith("CUDA_Host model"):
        value = _valid_log().replace("CUDA0 model buffer size", replacement)
    else:
        value = _valid_log().replace("CUDA0 compute buffer size", replacement)
    with pytest.raises(LlamaOffloadAuditError, match=message):
        parse_llama_cpp_cuda_offload_log(value)


def test_parser_rejects_any_preferred_cuda_buffer_fallback() -> None:
    value = _valid_log() + (
        "done_getting_tensors: tensor 'blk.0.attn_q.weight' (q8_0) "
        "(and 0 others) cannot be used with preferred buffer type CUDA0, "
        "using CPU instead\n"
    )
    with pytest.raises(LlamaOffloadAuditError, match="preferred CUDA buffer"):
        parse_llama_cpp_cuda_offload_log(value)


def test_parser_records_non_device_cuda_host_fallback_without_weakening_cuda0_gate() -> None:
    value = _valid_log() + (
        "done_getting_tensors: tensor 'token_embd.weight' (q8_0) "
        "(and 0 others) cannot be used with preferred buffer type CUDA_Host, "
        "using CPU instead\n"
    )

    evidence = parse_llama_cpp_cuda_offload_log(value)

    assert evidence["preferred_cuda_buffer_fallbacks"] == 0
    assert evidence["non_device_buffer_fallback_count"] == 1
    assert evidence["non_device_buffer_fallbacks"] == [
        {
            "representative_tensor": "token_embd.weight",
            "tensor_type": "q8_0",
            "additional_tensors": 0,
            "preferred_buffer": "CUDA_Host",
            "used_buffer": "CPU",
        }
    ]


def test_parser_rejects_duplicate_or_missing_layer_assignments() -> None:
    value = _valid_log().replace(
        "load_tensors: layer  24 assigned to device CUDA0, is_swa = 0\n",
        "",
    )
    with pytest.raises(LlamaOffloadAuditError, match="each repeating/output layer"):
        parse_llama_cpp_cuda_offload_log(value)
