# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 reasoning and spaced DSML tool calls."""

import functools
import json
from dataclasses import replace

import regex as re

from vllm.parser.deepseek_v4 import (
    DeepSeekV4Parser,
    _dsml_arg_converter,
    _dsml_arg_value_extender,
    _param_patterns,
    _unwrap_wrapper_args,
    deepseek_v4_config,
)
from vllm.parser.engine.parser_engine_config import ParserEngineConfig
from vllm.tool_parsers.utils import find_tool_properties

DSML_TOOL_START = "<｜DSML｜ calls>"
# V4's ``tool_calls`` wrapper name with V4.1's spacing (#62051), plus near-miss
# spellings observed near the context limit.
DSML_TOOL_START_VARIANTS: tuple[str, ...] = (
    "<｜DSML｜ tool_calls>",
    "<｜DSML｜calls>",
    "<｜DSML｜_calls>",
)
DSML_TOOL_END = "</｜DSML｜ calls>"
DSML_TOOL_END_VARIANTS: tuple[str, ...] = (
    "</｜DSML｜calls>",
    "</｜DSML｜_calls>",
    "</calls>",
    "</function_calls>",
)
DSML_INVOKE_PREFIX = '<｜DSML｜ invoke name="'
# Hybrid Anthropic-XML and fused-parameter openers; gated by provisional
# recovery + declared tool-name validation / parameter-based headless inference.
DSML_INVOKE_PREFIX_VARIANTS: tuple[str, ...] = (
    '<invoke name="',
    '<parameter name="',
)
DSML_INVOKE_END = "</｜DSML｜ invoke>"
DSML_INVOKE_END_VARIANTS: tuple[str, ...] = ("</invoke>",)
DSML_PARAM_START = "<｜DSML｜ parameter"
DSML_PARAM_CLOSE = "</｜DSML｜ parameter>"
# Turn markers, so a prompt-closed reasoning block is only honored in the
# current turn (continue_final_message, or a template that skips thinking).
DEEPSEEK_TURN_BOUNDARY_TOKENS = frozenset({"<｜User｜>", "<｜Assistant｜>"})

_PARAM_RE, _PARTIAL_PARAM_RE = _param_patterns(DSML_PARAM_START, DSML_PARAM_CLOSE)

# Tolerant parameter matchers used only on a call that already tripped the
# hybrid-idiom detector. They accept a DSML, plain, or mixed open/close and an
# optional ``string="…"`` type hint (plain tags omit it).
_HEAL_OPEN = re.compile(
    r'<(?:｜DSML｜ )?parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?\s*>',
    re.DOTALL,
)
_HEAL_CLOSE = re.compile(r"</(?:｜DSML｜ )?parameter>")
_HEAL_INVOKE_CLOSE = re.compile(r"</(?:｜DSML｜ )?(?:invoke|calls|function_calls)>")
# A plain (non-DSML) ``<parameter …>``/``<invoke …>`` open or plain
# ``</parameter>`` close is the signature of the hybrid idiom. The negative
# lookahead keeps a well-formed DSML open (``<｜DSML｜ parameter …>``) from
# matching.
_HEAL_PLAIN_OPEN = re.compile(r'<(?!｜DSML｜ )(?:parameter|invoke)\s+name="')
_HEAL_PLAIN_CLOSE = re.compile(r"</parameter>")


def _needs_heal(raw_args: str) -> bool:
    """Does this argument blob carry the plain/hybrid tool-call idiom?

    Well-formed DSML arguments never match, so a correct call keeps the exact
    existing conversion path.
    """
    if _HEAL_PLAIN_OPEN.search(raw_args) or _HEAL_PLAIN_CLOSE.search(raw_args):
        return True
    # A leading value with no open before its close is the fused-invoke case
    # (``<parameter name="bash">COMMAND</…parameter>``): the opener was
    # consumed as the tool name, leaving the command as a bare leading value.
    first_open = _HEAL_OPEN.search(raw_args)
    first_close = _HEAL_CLOSE.search(raw_args)
    if (
        first_close is not None
        and (first_open is None or first_close.start() < first_open.start())
        and raw_args[: first_close.start()].strip()
    ):
        return True
    return False


def _iter_tool_meta(tools):
    """Yield ``(name, properties, required)`` for each tool, across shapes."""
    for tool in tools or []:
        if isinstance(tool, dict):
            fn = tool.get("function") or tool
            tname = fn.get("name")
            params = fn.get("parameters")
        else:
            fn = getattr(tool, "function", None)
            if fn is not None:
                tname = getattr(fn, "name", None)
                params = getattr(fn, "parameters", None)
            else:
                tname = getattr(tool, "name", None)
                params = getattr(tool, "parameters", None)
        if not tname or not isinstance(params, dict):
            continue
        yield tname, (params.get("properties") or {}), list(params.get("required") or [])


def _infer_tool_from_params(raw_args: str, tools) -> str | None:
    """Infer the tool of a headless call from its parameter names.

    The model sometimes drops the invoke opener and the tool name entirely and
    emits only ``<parameter …>`` tags. Return the single declared tool whose
    properties cover every parsed parameter name, or None when nothing matches
    uniquely.
    """
    names = {m.group(1) for m in _HEAL_OPEN.finditer(raw_args)}
    if not names:
        return None
    candidates = [
        tname
        for tname, props, _required in _iter_tool_meta(tools)
        if props and names <= set(props)
    ]
    if len(candidates) == 1:
        return candidates[0]
    return None


def _tool_parameters(tools, name: str | None):
    """Return ``(properties, required)`` for ``name`` across tool shapes."""
    props = (find_tool_properties(tools, name) or {}) if name else {}
    required: list = []
    if name:
        for tname, _props, req in _iter_tool_meta(tools):
            if tname == name:
                required = req
                break
    return props, required


def _primary_param(props: dict, required: list) -> str | None:
    """The parameter a bare leading value belongs to (the fused-invoke case)."""
    for n in required:
        p = props.get(n)
        if isinstance(p, dict) and p.get("type") in (None, "string"):
            return n
    for n in required:
        if n in props:
            return n
    for n, p in props.items():
        if isinstance(p, dict) and p.get("type") == "string":
            return n
    if props:
        return next(iter(props))
    return required[0] if required else None


def _healed_value(name: str, is_str: str | None, value: str, props: dict):
    if is_str == "true":
        return value
    if is_str == "false":
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return value
    # Plain tag with no type hint: trust the schema, else parse heuristically.
    prop = props.get(name) if isinstance(props, dict) else None
    if isinstance(prop, dict) and prop.get("type") == "string":
        return value
    try:
        return json.loads(value)
    except (json.JSONDecodeError, ValueError):
        return value


def _heal_v41_params(raw_args: str, tools, func_name: str | None) -> str:
    """Parse a DSML/plain/hybrid argument blob into a JSON object string."""
    props, required = _tool_parameters(tools, func_name)
    params: dict[str, object] = {}

    opens = list(_HEAL_OPEN.finditer(raw_args))
    closes = list(_HEAL_CLOSE.finditer(raw_args))
    open_starts = [m.start() for m in opens]
    close_starts = [m.start() for m in closes]

    first_open = open_starts[0] if open_starts else len(raw_args)
    lead_close = next((s for s in close_starts if s < first_open), None)
    if lead_close is not None:
        lead = raw_args[:lead_close].strip()
        if lead:
            primary = _primary_param(props, required)
            if primary:
                params[primary] = _healed_value(primary, None, lead, props)

    for m in opens:
        name, is_str = m.group(1), m.group(2)
        vstart = m.end()
        ends = [s for s in close_starts if s >= vstart]
        ends += [s for s in open_starts if s > m.start()]
        ic = _HEAL_INVOKE_CLOSE.search(raw_args, vstart)
        if ic:
            ends.append(ic.start())
        vend = min(ends) if ends else len(raw_args)
        params[name] = _healed_value(name, is_str, raw_args[vstart:vend], props)

    return json.dumps(params, ensure_ascii=False)


@functools.cache
def deepseek_v41_config(thinking: bool = False) -> ParserEngineConfig:
    config = deepseek_v4_config(thinking=thinking)
    terminal_overrides = {
        "TOOL_START": DSML_TOOL_START,
        "TOOL_END": DSML_TOOL_END,
        "INVOKE_PREFIX": DSML_INVOKE_PREFIX,
        "INVOKE_END": DSML_INVOKE_END,
        "PARAM_START": DSML_PARAM_START,
        "PARAM_CLOSE": DSML_PARAM_CLOSE,
    }
    return replace(
        config,
        name="deepseek_v41",
        turn_boundary_tokens=DEEPSEEK_TURN_BOUNDARY_TOKENS,
        terminals={
            **config.terminals,
            **terminal_overrides,
            # terminal_overrides keeps canonical single-token spellings for
            # token_id_terminals; add lenient/hybrid text variants only here.
            "TOOL_START": (DSML_TOOL_START, *DSML_TOOL_START_VARIANTS),
            "TOOL_END": (DSML_TOOL_END, *DSML_TOOL_END_VARIANTS),
            "INVOKE_PREFIX": (DSML_INVOKE_PREFIX, *DSML_INVOKE_PREFIX_VARIANTS),
            "INVOKE_END": (DSML_INVOKE_END, *DSML_INVOKE_END_VARIANTS),
        },
        token_id_terminals={
            key: terminal_overrides.get(key, value)
            for key, value in config.token_id_terminals.items()
        },
        arg_converter=functools.partial(
            _dsml_arg_converter,
            param_re=_PARAM_RE,
            partial_param_re=_PARTIAL_PARAM_RE,
            param_start=DSML_PARAM_START,
        ),
        arg_value_extender=functools.partial(
            _dsml_arg_value_extender,
            param_re=_PARAM_RE,
            partial_param_re=_PARTIAL_PARAM_RE,
            param_start=DSML_PARAM_START,
            param_close=DSML_PARAM_CLOSE,
            extra_stop_tags=("</parameter>",),
        ),
    )


class DeepSeekV41Parser(DeepSeekV4Parser):
    parser_config = staticmethod(deepseek_v41_config)

    def __init__(self, tokenizer, tools=None, **kwargs) -> None:
        super().__init__(tokenizer, tools, **kwargs)
        # Recover headless tool calls: blocks the model emits with no invoke
        # opener and no tool name, only parameters. The tool is inferred from
        # the parameters, checked at commit so an unidentifiable block is
        # restored as text, and set as the call's name by _try_extract_name.
        self._engine.recovery_headless_enabled = True
        self._engine.recovery_headless_tool_inferrer = self._infer_headless_tool

    def _infer_headless_tool(self, raw_args: str) -> str | None:
        if self._recovery_suppressed or not self._recovery_request_tools:
            return None
        return _infer_tool_from_params(raw_args, self._recovery_request_tools)

    def _try_extract_name(self, idx: int) -> str | None:
        name = super()._try_extract_name(idx)
        if name:
            return name
        return self._infer_headless_tool(self._tool_slots[idx].args)

    def _convert_args(self, raw_args: str, partial: bool) -> str:
        # A well-formed DSML call keeps the exact base conversion path; only a
        # blob carrying the plain/hybrid idiom is healed, with the tool schema
        # supplying the parameter that a fused invoke's value belongs to and
        # the types that plain tags omit.
        if not _needs_heal(raw_args):
            return super()._convert_args(raw_args, partial)
        func_name = next(
            (s.name for s in self._tool_slots if s.args == raw_args and s.name), None
        )
        if not func_name:
            func_name = self._infer_headless_tool(raw_args)
        healed = _heal_v41_params(raw_args, self._tools, func_name)
        return _unwrap_wrapper_args(healed, self._tools, func_name)
