# SPDX-License-Identifier: Apache-2.0
"""Early, dependency-free defaults for a four-way tensor-parallel launch."""

import json
import logging
import os
import sys
from pathlib import Path

PROFILE = "VLLM_DSV41_OPT_PROFILE"
TP4 = {
    "VLLM_DSV41_EXPANDABLE_AFTER_KV": "1",
    "VLLM_DSV41_OFFLOAD_VISION_EMBED": "1",
    "VLLM_DSV41_SHARE_CAPTURE_STREAM": "1",
    "VLLM_DSV41_MARLIN_CLEAN_REPACK": "1",
    "VLLM_DSV41_DENSE_MXFP8": "1",
    "VLLM_DSV41_DENSE_MXFP8_DECODE": "1",
    "VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD": "0",
    "VLLM_DSV4_MXFP4_DECODE": "1",
    "VLLM_DSV41_MOE_PREFILL_SPLIT": "1",
    "VLLM_DSV41_FUSED_WQB_IDX": "1",
    "VLLM_DSV41_FAST_GATE_TOPK": "1",
    "VLLM_DSV41_THIN_WOA": "1",
    "VLLM_DSV41_ENGRAM_PACKED_HOST": "1",
    "VLLM_DSV41_ENGRAM_NUMA_BIND": "1",
    "VLLM_DSV41_ENGRAM_CPU_PREFETCH": "1",
    "VLLM_DSV41_ENGRAM_CPU_COMPACT_H2D": "1",
    "VLLM_DSV41_DECODE_LOGITS_CHUNK": "1",
    "VLLM_DSV41_PREFILL_AMPERE_MHC": "1",
}
_OPTIONS = {
    "-tp": "tp", "--tensor-parallel-size": "tp",
    "-pp": "pp", "--pipeline-parallel-size": "pp",
    "-dp": "dp", "--data-parallel-size": "dp",
    "--model": "model",
}


def _supported(config):
    if not isinstance(config, dict):
        return False
    if config.get("model_type") in ("deepseek_v4", "deepseek_v41", "deepseek_v4_1"):
        return True
    architectures = config.get("architectures")
    return isinstance(architectures, list) and any(
        arch in (
            "DeepseekV4ForCausalLM", "DeepseekV4ForConditionalGeneration",
            "DeepseekV41ForCausalLM", "DeepseekV41VLForConditionalGeneration",
        )
        for arch in architectures
    )


def resolve_auto_profile(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    options = {"tp": "1", "pp": "1", "dp": "1"}
    if "serve" in args:
        model = args[args.index("serve") + 1 :][:1]
        if model and not model[0].startswith("-"):
            options["model"] = model[0]
    elif args and not args[0].startswith("-"):
        options["model"] = args[0]
    tokens = iter(args)
    for token in tokens:
        key, sep, value = token.partition("=")
        key = key.replace("_", "-")
        if key in ("--config", "--enable-expert-parallel", "-ep"):
            return None
        if key in _OPTIONS:
            options[_OPTIONS[key]] = value if sep else next(tokens, "")
    if (options["tp"], options["pp"], options["dp"]) != ("4", "1", "1"):
        return None
    if not options.get("model"):
        return None
    try:
        path = Path(options["model"]) / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if _supported(config) or (
        isinstance(config, dict) and _supported(config.get("text_config"))
    ):
        return "tp4"
    return None


def apply(argv=None):
    mode = os.environ.get(PROFILE, "auto").strip().lower()
    if mode == "auto":
        mode = resolve_auto_profile(argv)
    if mode in (None, "off"):
        return None
    if mode != "tp4":
        logging.getLogger(__name__).warning("Ignoring invalid %s=%r", PROFILE, mode)
        return None

    root = Path(__file__).resolve().parent
    engram = root / "models/deepseek_v41/common/_dsv41_engram_cpu.so"
    dense = "_dsv41_dense_mxfp8.so"
    dense_override = os.environ.get("VLLM_DSV41_DENSE_MXFP8_LIB")
    dense_available = (
        Path(dense_override).exists() if dense_override else
        (root / dense).exists() or
        (root / "model_executor/kernels/linear/mxfp8" / dense).exists()
    )
    missing = {}
    if not engram.exists():
        missing["VLLM_DSV41_ENGRAM_CPU_PREFETCH"] = engram.name
        missing["VLLM_DSV41_ENGRAM_CPU_COMPACT_H2D"] = engram.name
    if not dense_available:
        missing["VLLM_DSV41_DENSE_MXFP8"] = dense
        missing["VLLM_DSV41_DENSE_MXFP8_DECODE"] = dense
        missing["VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD"] = dense

    summary = []
    for key, default in TP4.items():
        label = key.removeprefix("VLLM_")
        if key in missing and key not in os.environ:
            summary.append(f"{label} skipped (missing {missing[key]})")
            continue
        value = os.environ.setdefault(key, default)
        summary.append(f"{label}={value!r}")
    os.environ[PROFILE] = mode
    logger = logging.getLogger(__name__)
    if not logger.hasHandlers():
        # env_override runs before vLLM configures logging. Keep the fallback
        # local so importing this module never changes the root logger.
        logger = logging.Logger(__name__, level=logging.INFO)
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        logger.addHandler(handler)
    logger.info("DSV41 tp4 effective settings %s", " ".join(summary))
    return mode
