from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import wsp_quant.exp8_repro.codex_driver as driver_module
from wsp_quant.budget import GPT6_ASTRA_MODEL, calculate_cost
from wsp_quant.exp8_repro.codex_driver import (
    CLI_CONTEXT_WINDOW,
    PINNED_CODEX_CLI_VERSION,
    RESPONSE_OUTPUT_RESERVATION,
    BudgetedCodexCLI,
    CodexCredentialExposure,
    CodexDriverError,
    CodexUsageError,
    EditorProtocolError,
    MeteredResponse,
    UsageMarker,
    _assert_sensitive_values_absent,
    _availability_receipt_from_completed_request,
    _minimal_environment,
    _new_rollout_contains_secret,
    _new_rollout_contains_sensitive_value,
    _request_configuration_sha256,
    _run_process_group,
    _trajectory_result_from_completed_request,
    _validated_proxy_environment,
    assert_editor_input_is_leakage_free,
    audit_new_rollout,
    audit_responses_request_shape,
    audit_tool_free_events,
    build_codex_command,
    build_handoff_prompt,
    compose_turn_prompt,
    estimate_next_usage,
    parse_editor_action,
    read_exact_new_response,
    read_exact_new_usage,
    validate_bundled_catalog,
)
from wsp_quant.exp8_repro.reference_spec import (
    EDITOR_CREDENTIAL_SOURCE,
    EXPLAIN_EVERY_STEP,
    adapt_initial_prompt,
)
from wsp_quant.secrets import CredentialSource, OpenAICredentials


def test_action_protocol_before_and_after_intervention() -> None:
    action = parse_editor_action(
        "```python\n# Hypothesis: inspect weights.\nx = 1\nx\n```",
        turn=1,
        successful_passes=0,
    )
    assert action.kind == "python"
    with pytest.raises(EditorProtocolError):
        parse_editor_action("I will inspect.\n```python\nx = 1\n```", turn=51, successful_passes=0)
    explained = (
        "The last result showed a difference. I conclude the hypothesis remains plausible. "
        "I will test it on unseen problems now. A gain would confirm it; harm would refute it.\n"
        '```forward\n{"type":"generate","model":"both","problems":["x"],"n":1}\n```'
    )
    assert parse_editor_action(explained, turn=52, successful_passes=9).kind == "forward"
    forced_third = parse_editor_action(
        "```python\nx = 2\n```",
        turn=52,
        successful_passes=9,
        enforce_explanation=False,
    )
    assert forced_third.kind == "python"
    with pytest.raises(EditorProtocolError, match="after pass ten"):
        parse_editor_action("```python\nx=1\n```", turn=70, successful_passes=10)
    assert (
        parse_editor_action("Final evidence summary.", turn=70, successful_passes=10).kind
        == "final"
    )


def test_turn_52_intervention_and_handoff_exclude_reference_paths() -> None:
    task = adapt_initial_prompt()
    prompt = compose_turn_prompt(turn=52, last_result="result", initial_task=task)
    assert EXPLAIN_EVERY_STEP in prompt
    handoff = build_handoff_prompt(
        initial_task=task,
        edited_names=["model.layers.0.self_attn.q_proj.weight"],
        work_files=["notes.md"],
        notebook_tail="new-run observations only",
        variable_names=["x"],
        last_result="ok",
        successful_passes=3,
        python_executions=5,
    )
    assert "FRESH HANDOFF" in handoff
    assert "lm_understand-logs-main" not in handoff
    with pytest.raises(CodexDriverError):
        assert_editor_input_is_leakage_free("/home/jovyan/seungho/lm_understand-logs-main")


def test_command_is_exact_model_max_reasoning_and_disables_tools(tmp_path: Path) -> None:
    command = build_codex_command(
        instructions_path=tmp_path / "instructions.md",
        answer_path=tmp_path / "answer.md",
        thread_id=None,
    )
    joined = " ".join(command)
    assert "-m gpt-6-astra" in joined
    assert 'model_reasoning_effort="max"' in joined
    assert not any("model_verbosity" in value for value in command)
    assert "--ignore-user-config" in command
    assert 'web_search="disabled"' in command
    assert "--sandbox" in command
    assert "read-only" in command
    assert 'model_provider="openai_no_retry"' in command
    assert 'model_providers.openai_no_retry.base_url="https://api.openai.com/v1"' in command
    assert "model_providers.openai_no_retry.request_max_retries=0" in command
    assert "model_providers.openai_no_retry.stream_max_retries=0" in command
    assert "model_providers.openai_no_retry.supports_websockets=false" in command
    assert 'service_tier="default"' in command
    assert "tools.enabled_tools=[]" not in command
    assert "tools.experimental_request_user_input.enabled=false" in command
    assert "tools.update_plan.enabled=false" in command
    assert "orchestrator.skills.enabled=false" in command
    assert "skills.include_instructions=false" in command
    assert "project_doc_max_bytes=0" in command
    assert "features.skip_host_skill_discovery=true" in command
    assert "shell_tool" in command
    assert "unified_exec" in command
    assert "unbounded_connection_retries" in command
    assert "view_image" in command
    assert "--json" in command
    assert "-o" not in command
    assert command[-1] == "-"


def test_resumed_command_places_exec_sandbox_before_resume(tmp_path: Path) -> None:
    command = build_codex_command(
        instructions_path=tmp_path / "instructions.md",
        answer_path=tmp_path / "answer.md",
        thread_id="01a22a5a-9c7b-7dd1-a770-8f997d11075d",
    )
    assert command[:5] == (
        "codex",
        "exec",
        "--sandbox",
        "read-only",
        "resume",
    )
    assert command.count("--sandbox") == 1
    assert "--sandbox" not in command[command.index("resume") + 1 :]


def test_course_source_does_not_change_pinned_request_configuration() -> None:
    assert EDITOR_CREDENTIAL_SOURCE == "course"
    assert (
        _request_configuration_sha256()
        == "da86af5b98601ef01d70c32d939e2dc1def07608de661ff11afee0d0b3d3bbc8"
    )


def test_driver_requires_course_before_artifacts_or_reservation(tmp_path: Path) -> None:
    run_root = tmp_path / "must-not-exist"

    class BudgetSpy:
        calls = 0

        def preflight(self, *args, **kwargs):
            self.calls += 1
            raise AssertionError("budget reservation must not be attempted")

    budget = BudgetSpy()
    with pytest.raises(CodexDriverError, match="course credential"):
        BudgetedCodexCLI(
            run_root=run_root,
            credentials=OpenAICredentials("primary-marker-only"),
            budget=budget,
            instructions="fixed instructions",
        )
    assert budget.calls == 0
    assert not run_root.exists()


def test_driver_rejects_noncourse_preregistered_source_before_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_root = tmp_path / "must-not-exist"
    monkeypatch.setattr(driver_module, "EDITOR_CREDENTIAL_SOURCE", "primary")
    with pytest.raises(CodexDriverError, match="exactly course"):
        BudgetedCodexCLI(
            run_root=run_root,
            credentials=OpenAICredentials("primary-marker", "course-marker"),
            budget=SimpleNamespace(),
            instructions="fixed instructions",
        )
    assert not run_root.exists()


def test_rejected_request_uses_course_once_without_fallback_or_secret_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary_marker = "primary-secret-must-never-be-selected"
    course_marker = "course-secret-must-never-be-persisted"

    class CredentialsSpy:
        has_course = True

        def __init__(self) -> None:
            self.sources: list[CredentialSource] = []

        def make_client(self, factory, source=CredentialSource.PRIMARY):
            selected = CredentialSource(source)
            self.sources.append(selected)
            if selected is CredentialSource.PRIMARY:
                return factory(primary_marker)
            return factory(course_marker)

    class BudgetSpy:
        def __init__(self) -> None:
            self.calls = 0

        def preflight(self, phase, estimate, *, model):
            self.calls += 1
            return SimpleNamespace(
                reservation_id="rsv_test_course_only",
                reserved_usd=calculate_cost(estimate, model=model),
                estimated_usage=estimate,
                model=model,
            )

    credentials = CredentialsSpy()
    budget = BudgetSpy()
    observed_api_keys: list[str] = []
    monkeypatch.setattr(
        driver_module,
        "inspect_local_codex_catalog",
        lambda **kwargs: SimpleNamespace(catalog_sha256="c" * 64),
    )
    monkeypatch.setattr(
        driver_module,
        "inspect_local_codex_request_shape",
        lambda **kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(driver_module, "_validated_proxy_environment", lambda environment: {})

    def reject_provider(command, *, prompt, cwd, environment, timeout_seconds):
        observed_api_keys.append(environment["OPENAI_API_KEY"])
        return subprocess.CompletedProcess(command, 1, "provider rejected request", "")

    monkeypatch.setattr(driver_module, "_run_process_group", reject_provider)
    driver = BudgetedCodexCLI(
        run_root=tmp_path / "run",
        credentials=credentials,
        budget=budget,
        instructions="fixed instructions",
    )
    with pytest.raises(CodexDriverError, match="billing audit required"):
        driver.run_turn(turn=1, prompt="new trajectory prompt", thread_id=None)

    assert credentials.sources == [CredentialSource.COURSE]
    assert observed_api_keys == [course_marker]
    assert budget.calls == 1
    turn_directory = tmp_path / "run" / "editor" / "turns" / "t001"
    intent = json.loads((turn_directory / "request-intent.json").read_text(encoding="utf-8"))
    reservation = json.loads((turn_directory / "reservation.json").read_text(encoding="utf-8"))
    assert intent["schema_version"] == 2
    assert reservation["schema_version"] == 2
    assert intent["credential_source"] == "course"
    assert reservation["credential_source"] == "course"
    persisted = b"".join(
        path.read_bytes() for path in turn_directory.rglob("*") if path.is_file()
    )
    assert primary_marker.encode() not in persisted
    assert course_marker.encode() not in persisted


def test_tool_event_audit_rejects_any_ordinary_tool() -> None:
    good = [
        {"type": "thread.started", "thread_id": "thread-1"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "x"}},
        {"type": "turn.completed", "usage": {}},
    ]
    assert audit_tool_free_events(good) == "thread-1"
    diagnostic = list(good)
    diagnostic.insert(
        1,
        {
            "type": "item.completed",
            "item": {
                "type": "error",
                "message": (
                    "Code Mode is unavailable because code-mode host is disabled. "
                    "Code mode will fail closed."
                ),
            },
        },
    )
    assert audit_tool_free_events(diagnostic) == "thread-1"
    bad = list(good)
    bad.insert(2, {"type": "item.completed", "item": {"type": "command_execution"}})
    with pytest.raises(CodexDriverError, match="ordinary tool"):
        audit_tool_free_events(bad)
    errored = list(good)
    errored.insert(1, {"type": "error", "message": "rerouted"})
    with pytest.raises(CodexDriverError, match="error or model-reroute"):
        audit_tool_free_events(errored)


def test_rollout_response_id_is_authoritative_and_unique(tmp_path: Path) -> None:
    home = tmp_path / "codex"
    log = home / "sessions" / "rollout.jsonl"
    log.parent.mkdir(parents=True)
    old = {"type": "event_msg", "payload": {"type": "other"}}
    log.write_text(json.dumps(old) + "\n", encoding="utf-8")
    marker = UsageMarker({log: log.stat().st_size})
    last = {
        "input_tokens": 100,
        "cached_input_tokens": 80,
        "cache_write_input_tokens": 0,
        "output_tokens": 25,
    }
    token_event = {
        "type": "token_usage_record",
        "payload": {
            "response_id": "resp_one",
            "thread_id": "thread-1",
            "turn_id": "turn-1",
            "usage": last,
        },
    }
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(token_event) + "\n")
    assert read_exact_new_usage(home, marker).as_dict() == {
        "input_tokens": 100,
        "cached_input_tokens": 80,
        "cache_write_tokens": 0,
        "output_tokens": 25,
    }
    with log.open("a", encoding="utf-8") as handle:
        changed = json.loads(json.dumps(token_event))
        changed["payload"]["response_id"] = "resp_two"
        handle.write(json.dumps(changed) + "\n")
    with pytest.raises(CodexUsageError, match="exactly one"):
        read_exact_new_usage(home, marker)


def test_conservative_request_estimate_enforces_guard() -> None:
    usage = estimate_next_usage(prompt="a", instructions="b")
    assert usage.output_tokens == RESPONSE_OUTPUT_RESERVATION == 128_000
    assert usage.input_tokens == CLI_CONTEXT_WINDOW - RESPONSE_OUTPUT_RESERVATION
    assert usage.cache_write_tokens == CLI_CONTEXT_WINDOW - RESPONSE_OUTPUT_RESERVATION
    assert usage.input_tokens + usage.output_tokens == CLI_CONTEXT_WINDOW
    assert str(calculate_cost(usage, model=GPT6_ASTRA_MODEL)) == "8.20"
    with pytest.raises(CodexUsageError, match="250k"):
        estimate_next_usage(
            prompt="x" * 250_000,
            instructions="",
            previous_request_input_tokens=0,
        )
    with pytest.raises(CodexUsageError, match="250k"):
        estimate_next_usage(
            prompt="small",
            instructions="",
            previous_request_input_tokens=240_000,
            previous_request_output_tokens=2_000,
        )


def test_actual_responses_request_shape_requires_exact_model_max_and_no_tools() -> None:
    body = json.dumps(
        {
            "model": "gpt-6-astra",
            "reasoning": {"effort": "max", "context": "all_turns"},
            "tool_choice": "auto",
            "input": [],
        }
    ).encode()
    evidence = audit_responses_request_shape(
        body,
        configuration_sha256="a" * 64,
        websocket_attempt_count=0,
        http_post_count=1,
        request_path="/v1/responses",
    )
    assert evidence.model_visible_tool_count == 0
    assert evidence.service_tier_evidence == "strict_config_default_omitted_on_wire"
    assert evidence.max_output_tokens_wire_value is None

    exposed = json.loads(body)
    exposed["tools"] = [{"type": "function", "name": "shell"}]
    with pytest.raises(CodexDriverError, match="model-visible tools"):
        audit_responses_request_shape(
            json.dumps(exposed).encode(),
            configuration_sha256="a" * 64,
            websocket_attempt_count=0,
            http_post_count=1,
            request_path="/v1/responses",
        )
    with pytest.raises(CodexDriverError, match="/v1/responses"):
        audit_responses_request_shape(
            body,
            configuration_sha256="a" * 64,
            websocket_attempt_count=0,
            http_post_count=1,
            request_path="/responses",
        )


def test_exact_catalog_parser_rejects_alias_duplicate_and_missing_max() -> None:
    good = {
        "models": [
            {
                "slug": "gpt-6-astra",
                "supported_in_api": True,
                "supported_reasoning_levels": [{"effort": "low"}, {"effort": "max"}],
                "context_window": CLI_CONTEXT_WINDOW,
            },
            {
                "slug": "gpt-6-astra-preview",
                "supported_in_api": True,
                "supported_reasoning_levels": [{"effort": "max"}],
                "context_window": CLI_CONTEXT_WINDOW,
            },
        ]
    }
    evidence = validate_bundled_catalog(json.dumps(good), cli_version=PINNED_CODEX_CLI_VERSION)
    assert evidence.model == "gpt-6-astra"
    duplicate = json.loads(json.dumps(good))
    duplicate["models"].append(dict(duplicate["models"][0]))
    with pytest.raises(CodexDriverError, match="exactly one"):
        validate_bundled_catalog(json.dumps(duplicate), cli_version=PINNED_CODEX_CLI_VERSION)
    missing_max = json.loads(json.dumps(good))
    missing_max["models"][0]["supported_reasoning_levels"] = [{"effort": "high"}]
    with pytest.raises(CodexDriverError, match="max effort"):
        validate_bundled_catalog(json.dumps(missing_max), cli_version=PINNED_CODEX_CLI_VERSION)


def _append_rollout(path: Path, *records: object) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def test_rollout_audit_binds_provider_model_effort_thread_and_no_reroute(
    tmp_path: Path,
) -> None:
    home = tmp_path / "codex"
    log = home / "sessions" / "rollout.jsonl"
    log.parent.mkdir(parents=True)
    _append_rollout(
        log,
        {
            "type": "session_meta",
            "payload": {
                "id": "thread-1",
                "model_provider": "openai_no_retry",
                "cli_version": PINNED_CODEX_CLI_VERSION,
                "dynamic_tools": [],
            },
        },
    )
    marker = UsageMarker({log: log.stat().st_size})
    _append_rollout(
        log,
        {
            "type": "turn_context",
            "payload": {
                "turn_id": "turn-1",
                "model": "gpt-6-astra",
                "effort": "max",
                "sandbox_policy": {"type": "read-only"},
            },
        },
        {
            "type": "token_usage_record",
            "payload": {
                "response_id": "resp_one",
                "thread_id": "thread-1",
                "turn_id": "turn-1",
                "usage": {
                    "input_tokens": 100,
                    "cached_input_tokens": 0,
                    "cache_write_input_tokens": 0,
                    "output_tokens": 5,
                },
            },
        },
    )
    metered = read_exact_new_response(home, marker)
    assert isinstance(metered, MeteredResponse)
    audit = audit_new_rollout(home, marker, metered=metered, expected_thread_id="thread-1")
    assert audit.model_provider == "openai_no_retry"
    assert audit.service_tier_evidence.startswith("strict_cli_config")

    marker2 = UsageMarker({log: log.stat().st_size})
    _append_rollout(
        log,
        {
            "type": "event_msg",
            "payload": {"type": "model_reroute", "from_model": "gpt-6-astra"},
        },
        {
            "type": "turn_context",
            "payload": {
                "turn_id": "turn-2",
                "model": "gpt-6-astra",
                "effort": "max",
                "sandbox_policy": {"type": "read-only"},
            },
        },
        {
            "type": "token_usage_record",
            "payload": {
                "response_id": "resp_two",
                "thread_id": "thread-1",
                "turn_id": "turn-2",
                "usage": {"input_tokens": 100, "output_tokens": 5},
            },
        },
    )
    metered2 = read_exact_new_response(home, marker2)
    with pytest.raises(CodexDriverError, match="rerouted"):
        audit_new_rollout(home, marker2, metered=metered2, expected_thread_id="thread-1")


def test_minimal_environment_does_not_inherit_host_secrets(tmp_path: Path) -> None:
    environment = _minimal_environment(
        raw_key="opaque-test-key", codex_home=tmp_path / "codex", home=tmp_path / "home"
    )
    assert set(environment) == {
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "TZ",
        "TERM",
        "NO_COLOR",
        "CODEX_HOME",
        "OPENAI_API_KEY",
    }
    assert environment["OPENAI_API_KEY"] == "opaque-test-key"


def test_paid_environment_inherits_only_valid_allowlisted_proxies(tmp_path: Path) -> None:
    http_proxy = "http://proxy.example.test:8080"
    https_proxy = "https://192.0.2.10:8443"
    all_proxy = "http://[2001:db8::1]:3128"
    no_proxy = "localhost,.example.test,127.0.0.1"
    host_environment = {
        "HTTP_PROXY": http_proxy,
        "http_proxy": http_proxy,
        "HTTPS_PROXY": https_proxy,
        "ALL_PROXY": all_proxy,
        "all_proxy": all_proxy,
        "NO_PROXY": no_proxy,
        "no_proxy": no_proxy,
        "AWS_SECRET_ACCESS_KEY": "must-not-be-inherited",
        "OPENAI_API_KEY": "host-key-must-not-be-inherited",
        "UNRELATED": "must-not-be-inherited",
    }
    environment = _minimal_environment(
        raw_key="explicit-key",
        codex_home=tmp_path / "codex",
        home=tmp_path / "home",
        proxy_environment=host_environment,
    )
    expected_proxy_names = {
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "all_proxy",
        "NO_PROXY",
        "no_proxy",
    }
    assert {name for name in environment if name.lower().endswith("_proxy")} == (
        expected_proxy_names
    )
    assert environment["OPENAI_API_KEY"] == "explicit-key"
    assert "AWS_SECRET_ACCESS_KEY" not in environment
    assert "UNRELATED" not in environment


@pytest.mark.parametrize(
    "value",
    (
        "ftp://proxy.example.test:8080",
        "http://proxy.example.test",
        "http://proxy.example.test:0",
        "http://proxy.example.test:65536",
        "http://bad_host.example.test:8080",
        "http://999.999.999.999:8080",
        "http://proxy.example.test:8080?target=x",
        "http://proxy.example.test:8080#fragment",
        "http://proxy.example.test:8080\n",
    ),
)
def test_proxy_url_validation_rejects_malformed_values_without_echoing_them(
    value: str,
) -> None:
    with pytest.raises(CodexDriverError) as caught:
        _validated_proxy_environment({"HTTPS_PROXY": value})
    assert value not in str(caught.value)


def test_proxy_url_validation_rejects_userinfo_without_echoing_it() -> None:
    value = "http://proxy-user:proxy-password@proxy.example.test:8080"
    with pytest.raises(CodexDriverError, match="user information") as caught:
        _validated_proxy_environment({"HTTP_PROXY": value})
    assert value not in str(caught.value)


def test_proxy_case_pairs_must_agree() -> None:
    with pytest.raises(CodexDriverError, match="HTTP_PROXY and http_proxy disagree"):
        _validated_proxy_environment(
            {
                "HTTP_PROXY": "http://proxy-a.example.test:8080",
                "http_proxy": "http://proxy-b.example.test:8080",
            }
        )
    with pytest.raises(CodexDriverError, match="NO_PROXY and no_proxy disagree"):
        _validated_proxy_environment({"NO_PROXY": "localhost", "no_proxy": "127.0.0.1"})


def test_no_proxy_is_bounded_and_control_free() -> None:
    with pytest.raises(CodexDriverError, match="control"):
        _validated_proxy_environment({"NO_PROXY": "localhost\n.example.test"})
    with pytest.raises(CodexDriverError, match="length"):
        _validated_proxy_environment({"NO_PROXY": "x" * 4097})


def test_catalog_and_loopback_default_environment_remains_proxy_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proxy = "http://proxy.example.test:8080"
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(name, proxy)
    environment = _minimal_environment(raw_key="fake", codex_home=None, home=tmp_path)
    assert not any(name.lower().endswith("_proxy") for name in environment)


def test_sensitive_key_and_proxy_values_are_blocked_before_artifact_persistence(
    tmp_path: Path,
) -> None:
    raw_key = "test-api-key-that-must-not-persist"
    proxy = "http://sensitive-proxy.example.test:8080"
    proxy_environment = _validated_proxy_environment(
        {"HTTPS_PROXY": proxy, "NO_PROXY": "sensitive-no-proxy.example.test"}
    )
    artifact = tmp_path / "stderr.log"

    def audit_then_persist(value: str) -> None:
        _assert_sensitive_values_absent(raw_key, proxy_environment, value)
        artifact.write_text(value, encoding="utf-8")

    with pytest.raises(CodexCredentialExposure, match="sensitive environment"):
        audit_then_persist(f"transport error through {proxy}")
    assert not artifact.exists()
    with pytest.raises(CodexCredentialExposure, match="sensitive environment"):
        audit_then_persist(f"authentication error for {raw_key}")
    assert not artifact.exists()
    audit_then_persist("safe transport diagnostic")
    persisted = artifact.read_text(encoding="utf-8")
    assert raw_key not in persisted
    assert all(value not in persisted for value in proxy_environment.values())

    rollout = tmp_path / "rollout.jsonl"
    rollout.write_text(f'{{"message":{json.dumps(proxy)}}}\n', encoding="utf-8")
    assert _new_rollout_contains_sensitive_value(
        tmp_path,
        UsageMarker({}),
        raw_key,
        proxy_environment,
    )


def test_rollout_secret_scan_covers_chunk_boundaries(tmp_path: Path) -> None:
    log = tmp_path / "session.jsonl"
    key = "split-test-key"
    split_at = 1024 * 1024
    log.write_bytes(b"x" * (split_at - 4) + key.encode("utf-8") + b"\n")
    assert _new_rollout_contains_secret(tmp_path, UsageMarker({}), key)


def test_availability_receipt_requires_exact_ok(tmp_path: Path) -> None:
    prompt = "Reply with exactly OK and no other text.\n"
    answer = "OK"
    catalog_sha256 = "c" * 64
    command_sha256 = "d" * 64
    run_record = {
        "schema_version": 3,
        "request_kind": "availability_smoke",
        "turn": 0,
        "model": "gpt-6-astra",
        "model_provider": "openai_no_retry",
        "model_provider_base_url": "https://api.openai.com/v1",
        "request_max_retries": 0,
        "stream_max_retries": 0,
        "supports_websockets": False,
        "reasoning_effort": "max",
        "service_tier": "default",
        "service_tier_evidence": "strict_config_default_omitted_on_wire",
        "rollout_service_tier_evidence": ("strict_cli_config_not_persisted_by_cli_0.153.4"),
        "cli_version": PINNED_CODEX_CLI_VERSION,
        "dynamic_tool_count": 0,
        "model_visible_tool_count": 0,
        "tool_free": True,
        "sandbox": "read-only",
        "client_output_token_ceiling": RESPONSE_OUTPUT_RESERVATION,
        "max_output_tokens_wire_value": None,
        "catalog_sha256": catalog_sha256,
        "return_code": 0,
        "thread_id": "thread-availability",
        "response_id": "resp_availability",
        "usage": {
            "input_tokens": 10,
            "cached_input_tokens": 0,
            "cache_write_tokens": 0,
            "output_tokens": 1,
        },
        "cost_usd": "0.00015",
        "command_sha256": command_sha256,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
        "credential_source": "course",
    }
    request_intent = {
        "schema_version": 2,
        "request_kind": "availability_smoke",
        "turn": 0,
        "model": "gpt-6-astra",
        "model_provider": "openai_no_retry",
        "reasoning_effort": "max",
        "service_tier": "default",
        "thread_id_requested": None,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "prompt_relative_path": "prompt.md",
        "previous_request_input_tokens": 0,
        "previous_request_output_tokens": 0,
        "command_sha256": command_sha256,
        "output_token_ceiling": RESPONSE_OUTPUT_RESERVATION,
        "catalog_sha256": catalog_sha256,
        "credential_source": "course",
    }
    (tmp_path / "prompt.md").write_text(prompt, encoding="utf-8")
    (tmp_path / "answer.md").write_text(answer, encoding="utf-8")
    (tmp_path / "run.json").write_text(json.dumps(run_record), encoding="utf-8")
    (tmp_path / "request-intent.json").write_text(json.dumps(request_intent), encoding="utf-8")
    for path in tmp_path.iterdir():
        path.chmod(0o600)
    receipt = _availability_receipt_from_completed_request(tmp_path, catalog_sha256=catalog_sha256)
    assert receipt["answer_exact"] == "OK"
    assert receipt["schema_version"] == 3
    assert receipt["credential_source"] == "course"

    request_intent["credential_source"] = "primary"
    (tmp_path / "request-intent.json").write_text(
        json.dumps(request_intent), encoding="utf-8"
    )
    (tmp_path / "request-intent.json").chmod(0o600)
    with pytest.raises(CodexDriverError, match="fresh pinned request"):
        _availability_receipt_from_completed_request(tmp_path, catalog_sha256=catalog_sha256)
    request_intent["credential_source"] = "course"
    (tmp_path / "request-intent.json").write_text(
        json.dumps(request_intent), encoding="utf-8"
    )
    (tmp_path / "request-intent.json").chmod(0o600)

    (tmp_path / "answer.md").write_text("OK\n", encoding="utf-8")
    (tmp_path / "answer.md").chmod(0o600)
    with pytest.raises(CodexDriverError, match="exactly OK"):
        _availability_receipt_from_completed_request(tmp_path, catalog_sha256=catalog_sha256)


def test_completed_paid_turn_receipt_recovers_without_network_replay(tmp_path: Path) -> None:
    turn = 3
    prompt = "durably journaled prompt\n"
    answer = "```python\nx = 1\n```"
    catalog_sha256 = "c" * 64
    command_sha256 = "d" * 64
    prompt_sha256 = hashlib.sha256(prompt.encode()).hexdigest()
    answer_sha256 = hashlib.sha256(answer.encode()).hexdigest()
    turn_directory = tmp_path / "editor" / "turns" / "t003"
    turn_directory.mkdir(parents=True)
    rollout = tmp_path / "private" / "codex-home" / "sessions" / "rollout.jsonl"
    rollout.parent.mkdir(parents=True)
    rollout.write_text("{}\n", encoding="utf-8")
    rollout.chmod(0o600)
    events = (
        json.dumps({"type": "thread.started", "thread_id": "thread-1"})
        + "\n"
        + json.dumps(
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": answer},
            }
        )
        + "\n"
        + json.dumps({"type": "turn.completed", "usage": {}})
        + "\n"
    )
    usage = {
        "input_tokens": 100,
        "cached_input_tokens": 0,
        "cache_write_tokens": 0,
        "output_tokens": 5,
    }
    run_record = {
        "schema_version": 3,
        "request_kind": "trajectory_turn",
        "turn": turn,
        "thread_id": "thread-1",
        "turn_id": "turn-3",
        "response_id": "resp_three",
        "model": "gpt-6-astra",
        "model_provider": "openai_no_retry",
        "model_provider_base_url": "https://api.openai.com/v1",
        "request_max_retries": 0,
        "stream_max_retries": 0,
        "supports_websockets": False,
        "reasoning_effort": "max",
        "service_tier": "default",
        "service_tier_evidence": "strict_config_default_omitted_on_wire",
        "rollout_service_tier_evidence": "strict_cli_config_not_persisted_by_cli_0.153.4",
        "cli_version": PINNED_CODEX_CLI_VERSION,
        "dynamic_tool_count": 0,
        "model_visible_tool_count": 0,
        "tool_free": True,
        "sandbox": "read-only",
        "client_output_token_ceiling": RESPONSE_OUTPUT_RESERVATION,
        "catalog_sha256": catalog_sha256,
        "return_code": 0,
        "prompt_sha256": prompt_sha256,
        "answer_sha256": answer_sha256,
        "previous_request_input_tokens": 40,
        "previous_request_output_tokens": 7,
        "command_sha256": command_sha256,
        "usage": usage,
        "cost_usd": "0.00125",
        "wall_seconds": 1.25,
        "rollout_relative_path": str(rollout.relative_to(tmp_path)),
        "credential_source": "course",
    }
    intent = {
        "schema_version": 2,
        "request_kind": "trajectory_turn",
        "turn": turn,
        "model": "gpt-6-astra",
        "model_provider": "openai_no_retry",
        "reasoning_effort": "max",
        "service_tier": "default",
        "thread_id_requested": "thread-1",
        "prompt_sha256": prompt_sha256,
        "prompt_relative_path": "prompt.md",
        "previous_request_input_tokens": 40,
        "previous_request_output_tokens": 7,
        "command_sha256": command_sha256,
        "output_token_ceiling": RESPONSE_OUTPUT_RESERVATION,
        "catalog_sha256": catalog_sha256,
        "credential_source": "course",
    }
    artifacts = {
        "prompt.md": prompt,
        "answer.md": answer,
        "events.jsonl": events,
        "stderr.log": "",
        "run.json": json.dumps(run_record),
        "request-intent.json": json.dumps(intent),
    }
    for name, value in artifacts.items():
        path = turn_directory / name
        path.write_text(value, encoding="utf-8")
        path.chmod(0o600)
    result = _trajectory_result_from_completed_request(
        turn_directory,
        run_root=tmp_path,
        turn=turn,
        expected_prompt_sha256=prompt_sha256,
        expected_thread_id="thread-1",
        previous_request_input_tokens=40,
        previous_request_output_tokens=7,
        catalog_sha256=catalog_sha256,
    )
    assert result.answer == answer
    assert result.response_id == "resp_three"
    run_record["credential_source"] = "primary"
    (turn_directory / "run.json").write_text(json.dumps(run_record), encoding="utf-8")
    (turn_directory / "run.json").chmod(0o600)
    with pytest.raises(CodexDriverError, match="inconsistent"):
        _trajectory_result_from_completed_request(
            turn_directory,
            run_root=tmp_path,
            turn=turn,
            expected_prompt_sha256=prompt_sha256,
            expected_thread_id="thread-1",
            previous_request_input_tokens=40,
            previous_request_output_tokens=7,
            catalog_sha256=catalog_sha256,
        )
    run_record["credential_source"] = "course"
    (turn_directory / "run.json").write_text(json.dumps(run_record), encoding="utf-8")
    (turn_directory / "run.json").chmod(0o600)
    (turn_directory / "answer.md").write_text("changed", encoding="utf-8")
    with pytest.raises(CodexDriverError, match="inconsistent"):
        _trajectory_result_from_completed_request(
            turn_directory,
            run_root=tmp_path,
            turn=turn,
            expected_prompt_sha256=prompt_sha256,
            expected_thread_id="thread-1",
            previous_request_input_tokens=40,
            previous_request_output_tokens=7,
            catalog_sha256=catalog_sha256,
        )


def test_process_group_runner_terminates_timed_out_native_child(tmp_path: Path) -> None:
    child_pid = tmp_path / "child.pid"
    program = (
        "import pathlib,subprocess,sys,time; "
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
        "pathlib.Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60)"
    )
    with pytest.raises(subprocess.TimeoutExpired):
        _run_process_group(
            (sys.executable, "-c", program, str(child_pid)),
            prompt="",
            cwd=tmp_path,
            environment={"PATH": "/usr/local/bin:/usr/bin:/bin"},
            timeout_seconds=1,
        )
    pid = int(child_pid.read_text(encoding="utf-8"))
    try:
        __import__("os").kill(pid, 0)
    except ProcessLookupError:
        return
    # Minimal container PID 1 implementations may defer reaping an orphaned
    # grandchild. A zombie has been killed and cannot retain pipes or execute.
    state = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()[2]
    assert state == "Z"
