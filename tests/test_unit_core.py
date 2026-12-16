# SPDX-License-Identifier: Apache-2.0
"""CPU tests. Load production definitions without initializing CUDA or vLLM."""

import ast
import importlib.util
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
def _find_vllm_pkg() -> Path:
    env = os.environ.get("DEEPINFER_VLLM_DIR", "").strip()
    if env:
        cand = Path(env).resolve()
        return cand / "vllm" if (cand / "vllm" / "__init__.py").is_file() else cand
    for cand in (ROOT / "vllm", ROOT / "vllm_sm80_deepinfer/vllm"):
        if (cand / "dsv41_opt_profile.py").is_file():
            return cand
    import vllm
    return Path(vllm.__file__).resolve().parent

V = _find_vllm_pkg()

def _find_base_vllm_pkg() -> Path:
    for cand in (
        os.environ.get("UPSTREAM_VLLM_DIR", "").strip(),
        str(ROOT.parent / "upstream-vllm/vllm"),
        "/tmp/vllm/vllm",
    ):
        if cand:
            p = Path(cand)
            pkg = p / "vllm" if (p / "vllm" / "__init__.py").is_file() else p
            if (pkg / "v1/structured_output/utils.py").is_file():
                return pkg
    try:
        import vllm
        pkg = Path(vllm.__file__).resolve().parent
        if (pkg / "v1/structured_output/utils.py").is_file():
            return pkg
    except ImportError:
        pass
    return V

BASE = _find_base_vllm_pkg()
SCHED = V / "v1/core/sched/scheduler.py"


def definition(path, name, **bindings):
    tree = ast.parse(path.read_text())
    node, = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))
             and n.name == name]
    source = "from __future__ import annotations\n" + ast.unparse(node)
    exec(compile(source, str(path), "exec"), bindings)
    return bindings[name]


def load(name, path, patch):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    patch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def profile(monkeypatch, tmp_path):
    module = load("profile_tp4", V / "dsv41_opt_profile.py", monkeypatch)
    monkeypatch.setattr(module, "os", NS(environ={}))
    module.__file__ = str(tmp_path / "dsv41_opt_profile.py")
    return module


@pytest.mark.parametrize("args", [[], ["-pp", "2"], ["-dp=2"], ["--enable-expert-parallel"]])
def test_auto(profile, args, tmp_path, caplog):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    profile.os.environ["VLLM_DSV41_OFFLOAD_VISION_EMBED"] = "0"
    with caplog.at_level(logging.INFO):
        result = profile.apply(["serve", str(tmp_path), "-tp", "4", *args])
    if args:
        assert result is None and len(profile.os.environ) == 1
    else:
        assert result == "tp4"
        assert profile.os.environ["VLLM_DSV41_OFFLOAD_VISION_EMBED"] == "0"
        assert profile.os.environ["VLLM_DSV41_EXPANDABLE_AFTER_KV"] == "1"
        assert len(caplog.records) == 1 and "*" not in caplog.text
        assert all(key.removeprefix("VLLM_") in caplog.text for key in profile.TP4)


def test_profile_modes(profile, tmp_path):
    args = ["--model", str(tmp_path), "--tensor-parallel-size=4"]
    for config in ("bad json", '{}', '{"model_type":"llama"}'):
        (tmp_path / "config.json").write_text(config)
        assert profile.apply(args) is None and not profile.os.environ
    (tmp_path / "config.json").write_text('{"architectures":["DeepseekV41ForCausalLM"]}')
    profile.os.environ[profile.PROFILE] = "off"
    assert profile.apply(args) is None and len(profile.os.environ) == 1
    profile.os.environ[profile.PROFILE] = "tp4"
    assert profile.apply([]) == "tp4"
    assert "VLLM_DSV41_ENGRAM_CPU_PREFETCH" not in profile.os.environ
    assert "VLLM_DSV41_ENGRAM_CPU_COMPACT_H2D" not in profile.os.environ
    assert "VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD" not in profile.os.environ
    assert "VLLM_DSV41_DENSE_MXFP8" not in profile.os.environ
    assert "VLLM_DSV41_TP4_TOPO" not in profile.os.environ
    assert "VLLM_DSV41_AMPERE_PCIE_COLLECTIVES" not in profile.os.environ
    engram = tmp_path / "models/deepseek_v41/common/_dsv41_engram_cpu.so"
    engram.parent.mkdir(parents=True)
    engram.touch()
    (tmp_path / "_dsv41_dense_mxfp8.so").touch()
    profile.apply([])
    assert set(profile.os.environ) == set(profile.TP4) | {profile.PROFILE}


def test_abort_race():
    status = NS(RUNNING="running", WAITING_FOR_STREAMING_REQ="stream", WAITING_FOR_REMOTE_KVS="waiting", is_finished=lambda s: s == "aborted")
    update = definition(SCHED, "_update_from_kv_xfer_finished", RequestStatus=status,
                        logger=Mock(), KV_FETCH_COMPLETED_WAITING=1)
    abort = definition(SCHED, "finish_requests", RequestStatus=status)
    freed = []
    state = NS(connector=None, requests={}, _aborted_kv_loads=set(),
               _freed_aborted_kv_loads={}, finished_recving_kv_req_ids=set(),
               _set_kv_fetch_stage=Mock())

    def free(req):
        freed.append(state.requests.pop(req.id).id)

    state._free_blocks = free
    state.deferred_loads = {}
    state.failed_recving_kv_req_ids = set()
    state.waiting = state.kv_holding_waiting = state.async_kv_waiting = Mock()
    state.deferred_waiting = Mock()
    state._free_request = Mock()

    def step(recv=(), send=()):
        update(state, NS(finished_recving=recv, finished_sending=send))

    for i in range(1027):
        req = state.requests[i] = NS(id=i, request_id=i, status="waiting", is_finished=lambda: False)
        abort(state, [i], "aborted")
        state._free_request.assert_called_with(req, delay_free_blocks=True)
        step(send=[i])
        assert i in state.requests
        step([i], [i] if i == 0 else [])
    assert len(state._freed_aborted_kv_loads) == 1024
    assert min(state._freed_aborted_kv_loads) == 3
    step(send=[1, 1026, 1026])
    assert freed == list(range(1027)) and not state.requests


@pytest.mark.parametrize("kind,expected", [("enabled", True), ("disabled", False)])
def test_thinking(kind, expected, monkeypatch):
    module = load("thinking", V / "entrypoints/openai/chat_completion/deepseek_thinking.py", monkeypatch)
    req = NS(model_extra={"thinking": {"type": kind}}, chat_template_kwargs={})
    arch = ["DeepseekV41ForCausalLM"]
    assert module.apply_deepseek_thinking(req, arch) is None
    assert req.chat_template_kwargs == {"thinking": expected, "enable_thinking": expected}
    req.chat_template_kwargs = {"thinking": not expected}
    module.apply_deepseek_thinking(req, arch)
    assert req.chat_template_kwargs == {"thinking": not expected}


@pytest.fixture
def parser(monkeypatch):
    for name in ("vllm", "vllm.parser", "vllm.parser.engine", "vllm.tool_parsers"):
        pkg = ModuleType(name)
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, name, pkg)
    for name in ("events", "incremental_lexer", "token_id_scanner",
                 "parser_engine_config", "streaming_parser_engine"):
        path = Path("parser/engine") / (name + ".py")
        src_p = (V / path) if (V / path).exists() else (BASE / path)
        if not src_p.exists():
            pytest.skip(f"upstream parser/engine not available: {src_p}")
        engine = load("vllm.parser.engine." + name, src_p, monkeypatch)
    monkeypatch.setitem(sys.modules, "vllm.parser.engine.parser_engine", NS(ParserEngine=object))
    monkeypatch.setitem(sys.modules, "vllm.tool_parsers.utils",
                        NS(find_tool_name=Mock(), find_tool_properties=Mock()))
    for version in ("deepseek_v4", "deepseek_v41"):
        model = load("vllm.parser." + version, V / "parser" / (version + ".py"), monkeypatch)
    return lambda: engine.StreamingParserEngine(model.deepseek_v41_config(), None)


def parse_both(parser, text):
    def summarize(events):
        return {
            kind: "".join(e.value for e in events if e.type.name == kind)
            for kind in ("TEXT_CHUNK", "TOOL_NAME", "ARG_VALUE_CHUNK")
        }
    whole = summarize(parser().parse_complete(text))
    stream = parser()
    events = [e for c in text for e in stream.feed(c, [])]
    assert summarize(events + stream.finish()) == whole
    return whole


@pytest.mark.parametrize("wrapper", [" calls", "calls", "_calls"])
def test_dsml(parser, wrapper):
    text = (f'<｜DSML｜{wrapper}><｜DSML｜ invoke name="weather">'
            '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>'
            f'</｜DSML｜ invoke></｜DSML｜{wrapper}>')
    result = parse_both(parser, text)
    assert result["TOOL_NAME"] == "weather"
    assert "Paris" in result["ARG_VALUE_CHUNK"]
    assert not result["TEXT_CHUNK"]


@pytest.mark.parametrize("payload", ["oops", '<invoke name="broken', '<invoke name="foo">bad</invoke>'])
def test_malformed_wrapper(parser, payload):
    # A bare XML opener is provisional. Inside an explicit wrapper it is
    # already committed as a tool call by the live parser.
    prefix = "before " if payload.startswith("<") else "before <｜DSML｜calls>"
    result = parse_both(parser, prefix + payload)
    assert result["TEXT_CHUNK"] == "before " + payload
    assert not result["TOOL_NAME"]


GPU = V / "v1/worker/gpu"


def test_grammar_shard():
    grammar = definition(SCHED.with_name("output.py"), "GrammarOutput", dataclass=dataclass)
    utils_p = BASE / "v1/structured_output/utils.py"
    if not utils_p.exists():
        pytest.skip("upstream v1/structured_output/utils.py not available")
    strip = definition(utils_p, "strip_speculative_padding")
    get = definition(SCHED, "get_grammar_bitmask", GrammarOutput=grammar,
                     strip_speculative_padding=strip)
    shard = definition(GPU / "sample/batch_shard.py", "_shard_grammar_output", GrammarOutput=grammar)
    req = NS(use_structured_output=True, is_prefill_chunk=False)
    mask = np.arange(24, dtype=np.int32).reshape(12, 2)
    state = NS(requests=dict.fromkeys("abc", req),
               structured_output_manager=NS(grammar_bitmask=lambda *args: mask))
    output = NS(has_structured_output_requests=True, num_scheduled_tokens=dict.fromkeys("abc", 4),
                scheduled_spec_decode_tokens={"a": [1, -1, 7], "b": [-1], "c": [2, 3]})
    result = get(state, output)
    assert result.num_acceptable_drafts == [1, 0, 2]
    local = shard(result, ["c", "a"])
    assert local.num_acceptable_drafts == [1, 2]
    np.testing.assert_array_equal(local.grammar_bitmask, np.vstack([mask[:4], mask[8:]]))
    assert shard(result, ["absent"]) is None


def test_pageable_source():
    torch = Mock()
    cls = definition(GPU / "buffer_utils.py", "UvaBackedTensor", torch=torch, UvaBufferPool=Mock())
    cls(32, "int32")
    torch.zeros.assert_called_once_with(32, dtype="int32", device="cpu", pin_memory=False)


def test_engram_stride(monkeypatch):
    path = Path("models/deepseek_v41/common/engram.py")
    src = ROOT.parent / "out-stream2/vllm" / path
    if not src.exists():
        src = V / path
    stride = definition(src, "_engram_packed_stride", os=os)
    monkeypatch.delenv("VLLM_DSV41_ENGRAM_PACKED_STRIDE", raising=False)
    assert stride(264) == 264
    monkeypatch.setenv("VLLM_DSV41_ENGRAM_PACKED_STRIDE", "264")
    assert stride(264) == 264
    with pytest.raises(ValueError):
        stride(265)


@pytest.mark.parametrize("structured,prior,drafts,expected", [
    (True, 0, [-1, -1], True), (True, 0, [1, 2], False),
    (False, 0, [-1], False), (True, 2, [1], True), (True, 0, [], False),
])
def test_pending(structured, prior, drafts, expected):
    base = type("Scheduler", (), {"_update_after_schedule": lambda *_: None})
    cls = definition(SCHED.with_name("async_scheduler.py"), "AsyncScheduler", Scheduler=base)
    state = object.__new__(cls)
    state.current_step, state.decode_stagger = 0, 1
    state.num_sampled_tokens_per_step = 1
    req = NS(is_prefill_chunk=False, use_structured_output=structured,
             num_output_placeholders=prior, num_output_placeholder_steps=0)
    state.requests = {"r": req}
    output = NS(num_scheduled_tokens={"r": len(drafts) + 1},
                scheduled_spec_decode_tokens={"r": drafts}, num_spec_tokens_to_schedule=2,
                pending_structured_output_tokens=False, has_structured_output_spec_decode=False,
                has_structured_output_requests=structured)
    state._update_after_schedule(output)
    assert output.pending_structured_output_tokens is expected
    assert req.num_output_placeholders == prior + len(drafts) + 1


def test_backfill():
    from collections import deque
    from contextlib import nullcontext
    step = definition(V / "v1/engine/core.py", "step_with_batch_queue")
    sample = definition(V / "v1/engine/core.py", "_sample_deferred_step")
    core = type("Core", (), dict(step_with_batch_queue=step, _sample_deferred_step=sample))
    test = definition(ROOT / "tests/v1/core/test_async_structured_draft_handoff.py",
                      "test_async_structured_backfill_with_empty_batch_queue", EngineCore=core,
                      Mock=Mock, SimpleNamespace=NS, deque=deque, nullcontext=nullcontext)
    test()


def test_persistent_slots():
    from collections import namedtuple
    take = definition(GPU / "model_runner.py", "take_draft_token_ids",
                      DraftTokenIds=namedtuple("DraftTokenIds", "req_ids draft_token_ids"))
    runner = type("Runner", (), {"take_draft_token_ids": take})
    test = definition(ROOT / "tests/v1/core/test_async_structured_draft_handoff.py",
                      "test_request_keyed_drafts_survive_interleaved_batches",
                      GPUModelRunner=runner, torch=NS(tensor=np.array), Mock=Mock, SimpleNamespace=NS)
    test()


def test_truncated_committed_invocation(parser):
    text = '<｜DSML｜ calls><｜DSML｜ invoke name="weather">partial'
    events = parser().parse_complete(text)
    assert any(e.truncated and e.type.name == "TOOL_CALL_END" for e in events)
    assert parse_both(parser, text)["TEXT_CHUNK"] == ""


def test_provisional_recovery(parser):
    engine = parser()
    engine.recovery_tool_name_validator = lambda name: name == "weather"
    text = '<invoke name="weather">ok</invoke></calls>done'
    events = engine.parse_complete(text)
    assert "".join(e.value for e in events if e.type.name == "TOOL_NAME") == "weather"
    assert "".join(e.value for e in events if e.type.name == "TEXT_CHUNK") == "done"


PORT = ROOT / "tests/v1/worker/test_grammar_invalid_drafts.py"


def torch_grammar():
    torch = pytest.importorskip("torch")
    copy = definition(GPU / "buffer_utils.py", "async_copy_to_gpu", torch=torch, np=np)
    return definition(GPU / "model_runner.py", "grammar_invalid_drafts",
                      torch=torch, np=np, async_copy_to_gpu=copy)


@pytest.mark.parametrize("name", [n.name for n in ast.parse(PORT.read_text()).body
                                  if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")])
def test_grammar_cases(name):
    invalid = torch_grammar()
    batch = definition(PORT, "_input_batch", torch=sys.modules["torch"], np=np,
                       SimpleNamespace=NS)
    rows = definition(PORT, "_invalid_rows", grammar_invalid_drafts=invalid)
    definition(PORT, name, _input_batch=batch, _invalid_rows=rows)()


def test_verification_masks_only_drafts_after_empty_request():
    invalid = torch_grammar()
    import torch

    batch = NS(req_ids=["empty", "g"], num_reqs=2, num_draft_tokens=3,
               num_draft_tokens_per_req=np.array([0, 3]),
               cu_num_logits=torch.tensor([0, 0, 4], dtype=torch.int32),
               expanded_local_pos=torch.arange(4, dtype=torch.int32),
               input_ids=None, positions=None, logits_indices=None,
               expanded_idx_mapping=None, idx_mapping_np=None)
    mask = invalid(batch, ["g"], [1])
    assert mask.tolist() == [False, False, True, True]
    ids = torch.tensor([10, 11, 12, 13])
    call = definition(GPU / "spec_decode/rejection_sampler.py", "__call__",
                      gather_draft_sampled=lambda *_: (ids, batch.expanded_local_pos),
                      get_max_chunk_logits=lambda _: 32)
    class Verified(Exception):
        pass

    def verify(*args):
        assert args[3] is ids and ids.tolist() == [10, 11, 12, 13]
        assert args[-1].tolist() == [10, 11, -1, -1]
        raise Verified

    state = NS(sampler=Mock(compute_nans=False), _verify_in_chunks=verify)
    with pytest.raises(Verified):
        call(state, torch.zeros(4, 16), batch, invalid_drafts=mask)


def test_capture_stream_is_scoped():
    from contextlib import contextmanager
    from contextvars import ContextVar
    current = ContextVar("stream", default=None)
    share = definition(GPU / "cudagraph_utils.py", "draft_capture_stream",
                       contextmanager=contextmanager, _draft_capture_stream=current)
    with share("target"):
        with pytest.raises(RuntimeError), share("inner"):
            assert current.get() == "inner"
            raise RuntimeError
        assert current.get() == "target"
    assert current.get() is None


def test_allocator_after_kv():
    cuda = Mock()
    cuda.memory_reserved.return_value = 0
    setter = Mock()
    torch = NS(cuda=cuda, _C=NS(_accelerator_setAllocatorSettings=setter))
    enable = Mock(return_value=False)
    switch = definition(V / "dsv41_memory.py", "maybe_enable_expandable_after_kv",
                        torch=torch, expandable_after_kv_enabled=enable,
                        _env_requests_expandable=lambda: False, logger=Mock(), _GiB=2**30)
    assert not switch()
    setter.assert_not_called()
    enable.return_value = True
    assert switch()
    setter.assert_called_once_with("expandable_segments:True")
    cuda.empty_cache.assert_called_once()


def test_grammar_pageable_copy():
    copy = definition(GPU / "buffer_utils.py", "async_copy_to_gpu", np=np,
                      is_pin_memory_available=lambda: True)
    src, dest = Mock(is_cpu=True), Mock(is_cpu=False)
    copy(src, out=dest, pin_memory=False)
    src.pin_memory.assert_not_called()
    dest.copy_.assert_called_once_with(src, non_blocking=True)


def test_vl_streams_backbone_before_next_tensor():
    mapper = NS(apply=lambda weights: weights)
    loader = Mock(REMOVE_UNUSED_ROTARY_EMBEDS_MAPPER=mapper)
    loader.return_value.load_weights.return_value = {"vision.a", "vision.z"}
    seen = []

    def weights():
        yield "vision.z", 0
        yield "language_model.model.layers.0", 1
        assert seen == [("layers.0", 1)]
        yield "vision.a", 2
        yield "language_model.model.layers.1", 3

    def consume(items):
        seen.extend(items)
        return {name for name, _ in seen}

    model = NS(hf_to_vllm_mapper=mapper, _maybe_offload_vision_tower=Mock(),
               language_model=NS(model=NS(load_weights=consume)))
    load_weights = definition(V / "models/deepseek_v41/nvidia/vl_model.py",
                              "load_weights", AutoWeightsLoader=loader)
    loaded = load_weights(model, weights())
    assert loaded == {"vision.a", "vision.z", "language_model.model.layers.0",
                      "language_model.model.layers.1"}
    loader.return_value.load_weights.assert_called_once_with([("vision.a", 2), ("vision.z", 0)])
    model._maybe_offload_vision_tower.assert_called_once()


def test_mamba_cache_binding():
    bind = definition(GPU / "model_states/mamba_hybrid.py", "set_kv_cache_config",
                      get_mamba_groups=lambda config: config)
    state = NS(prefix_caching=True)
    spec = NS(block_size=64, num_speculative_blocks=2)
    bind(state, [spec])
    assert state._mamba_spec is spec
    with pytest.raises(AssertionError):
        bind(state, [spec, NS(block_size=128, num_speculative_blocks=2)])


def test_grammar_bitmask_is_pageable():
    torch = Mock()
    utils_p = BASE / "v1/structured_output/utils.py"
    if not utils_p.exists():
        pytest.skip("upstream v1/structured_output/utils.py not available")
    allocate = definition(utils_p, "allocate_token_bitmask",
                          torch=torch)
    allocate(6, 65)
    args, kwargs = torch.full.call_args
    assert args == ((6, 3), -1)
    assert kwargs["device"] == "cpu" and kwargs.get("pin_memory", False) is False


def test_profile_topology_defaults(profile, tmp_path):
    (tmp_path / "config.json").write_text('{"text_config":{"model_type":"deepseek_v4"}}')
    launch = ["serve", str(tmp_path)]
    assert profile.resolve_auto_profile(launch + ["-tp=4"]) == "tp4"
    for other in ([], ["-tp", "8"], ["-tp", "4", "-dp", "2"], ["-tp", "4", "-ep"]):
        assert profile.resolve_auto_profile(launch + other) is None
    profile.os.environ[profile.PROFILE] = "unknown"
    assert profile.apply(launch) is None
    assert profile.resolve_auto_profile(launch + ["-tp=4", "--config=x.yaml"]) is None


NVIDIA = V / "models/deepseek_v41/nvidia"


def test_topology_precedes_mailboxes():
    source = (NVIDIA / "model.py").read_text()
    gate = source.index("ag_ok = supports_ampere_all_gather(topo)")
    assert source.index("ag_ok = False") < source.index("topo = ampere_peer_topology()") < gate
    assert gate < source.index("if ag_ok:\n                    init_ampere_all_gather(")
    columns = source.index("self.column_gathers = ag_ok and supports_column_gathers(")
    assert gate < columns < source.index("if self.column_gathers:\n            self._init_engram_column_gathers(")
    assert source.index("if self.model.column_gathers and") < source.index(
        "init_column_gathers(", source.index("class DeepseekV41LLMForCausalLM"))
    ar = Path("specialized_decode/ampere/all_reduce.py")
    path = ROOT.parent / "out-stream4/vllm/models/deepseek_v41/nvidia" / ar
    supports = definition(path if path.exists() else NVIDIA / ar, "supports_ampere_all_gather")
    assert supports("nvlink") and supports("pcie")
    assert not supports("pcie_node") and not supports(None)


@pytest.mark.parametrize("vl,piecewise,policy,expected", [
    (True, True, "fcfs", None), (True, False, "fcfs", 64),
    (False, True, "fcfs", 192), (False, False, "priority", None),
])
def test_skip_tail_min_remaining(vl, piecewise, policy, expected):
    skip = definition(NVIDIA / "model_state.py", "_skip_tail_min_remaining")
    config = NS(model_config=NS(supports_multimodal_inputs=vl),
                compilation_config=NS(max_cudagraph_capture_size=128,
                    cudagraph_mode=NS(has_piecewise_cudagraphs=lambda: piecewise)),
                scheduler_config=NS(policy=policy, max_num_seqs=4,
                    max_num_scheduled_tokens=None, max_num_batched_tokens=256,
                    long_prefill_token_threshold=0), speculative_config=None)
    assert skip(config, 32) == expected
    config.scheduler_config.long_prefill_token_threshold = 32
    assert skip(config, 32) is None


@pytest.mark.parametrize("value", [None, "enabled", [], {}, {"type": []},
                                   {"type": {}}, {"type": "yes"}])
def test_thinking_malformed(monkeypatch, value):
    module = load("thinking", V / "entrypoints/openai/chat_completion/deepseek_thinking.py",
                  monkeypatch)
    req = NS(model_extra={"thinking": value}, chat_template_kwargs={})
    assert "thinking" in module.apply_deepseek_thinking(req, ["DeepseekV41ForCausalLM"])
    assert req.chat_template_kwargs == {}
    assert module.apply_deepseek_thinking(req, ["Other"]) is None


@pytest.mark.parametrize("tool", [
    {}, {"name": "a::b::c"}, {"name": "a::b", "namespace": "other"},
    {"name": "b", "namespace": {}}, {"name": "b", "namespace": "a::c"},
    {"name": "::b"}, {"name": "a::"}, {"name": "b", "namespace": []},
])
def test_bad_tool_names(monkeypatch, tool):
    enc = load("encoding", V / "tokenizers/deepseek_v41_encoding.py", monkeypatch)
    with pytest.raises(ValueError):
        enc._tool_name_for_encoding(tool)
    assert enc._tool_name_for_encoding({"name": "b", "namespace": {"name": "a"}}) == "a::b"


def test_checkpoint_prompt(monkeypatch):
    enc = load("encoding", V / "tokenizers/deepseek_v41_encoding.py", monkeypatch)
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    assert enc.encode_messages(messages, "chat") == enc.encode_messages(
        messages, "chat", add_generation_prompt=False)
    assert enc.REASONING_EFFORT_MAPPINGS["max"] == 100
    source = (V / "tokenizers/deepseek_v41.py").read_text()
    assert 'if effort == "xhigh":\n                effort = "max"' in source


def test_json_without_orjson():
    from http import HTTPStatus

    path = V / "entrypoints/serve/utils/api_utils.py"
    respond = definition(path, "create_json_response", HTTPStatus=HTTPStatus,
                         ErrorResponse=Exception, BaseModel=NS, Response=NS,
                         json=json, orjson=None, _json_default=definition(path, "_json_default"))
    result = respond({"ids": np.array([1, 2])}, status_code=201)
    assert result.status_code == 201 and json.loads(result.content) == {"ids": [1, 2]}
    for value in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            respond({"scores": np.array([value])})


def test_vision_offload_contract(monkeypatch):
    monkeypatch.setenv("VLLM_DSV41_OFFLOAD_VISION_EMBED", "1")
    logger, torch = Mock(), Mock()
    offload = definition(NVIDIA / "vl_model.py", "_maybe_offload_vision_tower",
                         StageMissingLayer=type("Missing", (), {}), logger=logger, torch=torch)
    model = NS(vision=NS(), aligner=Mock())
    offload(model)
    logger.warning_once.assert_called_once()
    model.aligner.offload_to_cpu.assert_not_called()
    model.vision = Mock()
    offload(model)
    model.vision.offload_to_cpu.assert_called_once()
    model.aligner.offload_to_cpu.assert_called_once()
    torch.cuda.empty_cache.assert_called_once()
    # Even if vision offload fails, aligner still rolls back to CPU and propagates error.
    failing = NS(vision=Mock(), aligner=Mock())
    failing.vision.offload_to_cpu.side_effect = RuntimeError("oom")
    with pytest.raises(RuntimeError, match="oom"):
        offload(failing)
    failing.aligner.offload_to_cpu.assert_called_once()
    path = Path("models/deepseek_v4/common/vision.py")
    src = ROOT.parent / "out-stream3/vllm" / path
    tree = ast.parse((src if src.exists() else V / path).read_text())
    assert {"DeepseekV4ViT", "DeepseekV4Aligner"} <= {
        cls.name for cls in tree.body if isinstance(cls, ast.ClassDef)
        and any(getattr(fn, "name", "") == "offload_to_cpu" for fn in cls.body)
    }


def test_conflicting_outer_namespace(monkeypatch):
    enc = load("encoding", V / "tokenizers/deepseek_v41_encoding.py", monkeypatch)
    tool = {"namespace": "a", "function": {"name": "f", "namespace": {"name": "b"}}}
    for convert in (enc.tools_from_openai_format, enc.tool_calls_from_openai_format):
        with pytest.raises(ValueError, match="Conflicting"):
            convert([tool])


def test_profile_preserves_explicit_settings(profile):
    env = profile.os.environ
    env.update({profile.PROFILE: "tp4", "VLLM_DSV41_TP4_TOPO": "pcie_node",
                "VLLM_DSV41_ENGRAM_CPU_PREFETCH": "0"})
    profile.apply([])
    inherited = env.copy()
    profile.apply([])
    assert env == inherited
    assert env["VLLM_DSV41_TP4_TOPO"] == "pcie_node"
    assert env["VLLM_DSV41_ENGRAM_CPU_PREFETCH"] == "0"


def test_embedding_keeps_pinned_owner():
    source = (NVIDIA / "model.py").read_text()
    hook = source[source.rindex("def process_weights_after_loading"):]
    assert hook.index("pinned.copy_(w, non_blocking=False)") < hook.index(
        "uva_view = get_accelerator_view_from_cpu_tensor(pinned)")
    assert hook.index("self.model._pinned_embed_host = pinned") < hook.index(
        "self.model.embed_tokens.weight = nn.Parameter(uva_view, requires_grad=False)")
