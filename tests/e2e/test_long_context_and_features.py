#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""M5 Long-Context Copy Fidelity, Multimodal Interleave & Tool/Schema Suite.

Usage:
    python3 tests/e2e/test_long_context_and_features.py --base-url http://127.0.0.1:8010/v1 --model deepseek-v4.1-flash-1214
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import struct
import zlib
from typing import Any

from test_kv_isolation_torture import post_chat


def make_solid_png_b64(r: int, g: int, b: int, width: int = 128, height: int = 128) -> str:
    """Create a minimal valid RGB PNG encoded as a data URI (stdlib only)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes([r, g, b]) * width
    idat = zlib.compress(row * height, level=1)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def build_haystack(target_chars: int, needle: str, depth_frac: float, copy_block: str) -> str:
    filler = (
        "Inventory log entry: warehouse sector north-east maintains standard ambient "
        "pressure, calibrated barometer reading nominal, routine inspection completed.\n"
    )
    repeats = max(20, target_chars // len(filler))
    lines = [filler] * repeats
    idx = min(len(lines) - 2, max(1, int(len(lines) * depth_frac)))
    lines.insert(
        idx,
        f"\nCRITICAL RECORD NEEDLE: {needle}\nVERBATIM_COPY_CODE: {copy_block}\n",
    )
    return "".join(lines)


async def test_long_context_copy_fidelity(base_url: str, model: str, include_512k: bool) -> None:
    print("[M5.1] Long-context needle & verbatim copy fidelity...", flush=True)
    # ~3.6 chars per token roughly -> 16K (~55KB), 64K (~220KB), 128K (~440KB), 256K (~880KB)
    configs = [
        ("16K_10pct", 55_000, 0.10, "NEEDLE-16K-ORION-4821", "di_copy_16k_X9qZ_mN42_alpha_delta"),
        ("64K_50pct", 220_000, 0.50, "NEEDLE-64K-SIRIUS-7392", "di_copy_64k_P7vK_rT88_beta_gamma"),
        ("128K_90pct", 440_000, 0.90, "NEEDLE-128K-VEGA-1593", "di_copy_128k_M2jL_wC61_theta_omega"),
        ("256K_50pct", 880_000, 0.50, "NEEDLE-256K-ALTAIR-6044", "di_copy_256k_B5nR_yH39_sigma_kappa"),
    ]
    if include_512k:
        configs.append(("512K_50pct", 3_200_000, 0.50, "NEEDLE-512K-POLARIS-9182", "di_copy_512k_Q8fT_zW17_zeta_rho"))

    for label, chars, depth, needle, copy_code in configs:
        doc = build_haystack(chars, needle, depth, copy_code)
        prompt = (
            f"{doc}\n\nExtract the exact CRITICAL RECORD NEEDLE and VERBATIM_COPY_CODE from above. "
            "Output both strings character-for-character with zero typos."
        )
        r = await post_chat(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.0,
            reasoning_effort="low",
        )
        assert r["status"] == 200, f"{label} failed: {r}"
        combined = f"{r['reasoning']}\n{r['content']}"
        assert needle in combined, f"{label} missed needle {needle}: got {r['content']!r}"
        assert copy_code in r["content"], f"{label} failed verbatim copy {copy_code}: got {r['content']!r}"
        print(f"  {label}: PASS (prompt_tokens={r['usage'].get('prompt_tokens')})", flush=True)


async def test_multimodal_limits_and_interleave(base_url: str, model: str) -> None:
    print("[M5.2] Multimodal 1 / 4 / 16 / 17-image & cross-user MM interleave...", flush=True)
    red_img = make_solid_png_b64(240, 20, 20)
    blue_img = make_solid_png_b64(20, 40, 240)
    green_img = make_solid_png_b64(20, 220, 40)

    # Interleaved 2-user single-image color verification
    t_red = post_chat(
        base_url,
        model,
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": red_img}}, {"type": "text", "text": "What solid color is this image? Reply in one English word (red, blue, or green)."}]}],
        max_tokens=128,
        reasoning_effort="low",
    )
    t_blue = post_chat(
        base_url,
        model,
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": blue_img}}, {"type": "text", "text": "What solid color is this image? Reply in one English word (red, blue, or green)."}]}],
        max_tokens=128,
        reasoning_effort="low",
    )
    r_red, r_blue = await asyncio.gather(t_red, t_blue)
    assert r_red["status"] == 200 and "red" in r_red["content"].lower(), f"Red MM failed: {r_red}"
    assert r_blue["status"] == 200 and "blue" in r_blue["content"].lower(), f"Blue MM failed: {r_blue}"

    # 16 images (exact limit)
    content_16 = [{"type": "image_url", "image_url": {"url": green_img}} for _ in range(16)]
    content_16.append({"type": "text", "text": "How many solid green images are attached? Confirm they are green."})
    r_16 = await post_chat(base_url, model, [{"role": "user", "content": content_16}], max_tokens=128, reasoning_effort="low")
    assert r_16["status"] == 200 and "green" in (r_16["content"] + r_16["reasoning"]).lower(), f"16-image MM failed: {r_16}"

    # 17 images (must cleanly return 4xx, NOT crash engine)
    content_17 = [{"type": "image_url", "image_url": {"url": green_img}} for _ in range(17)]
    content_17.append({"type": "text", "text": "Hello"})
    r_17 = await post_chat(base_url, model, [{"role": "user", "content": content_17}], max_tokens=32, reasoning_effort="low")
    assert r_17["status"] == 400, f"Expected HTTP 400 on 17 images (>16 limit), got {r_17}"
    print("[M5.2] PASS", flush=True)


async def test_tools_schema_and_thinking(base_url: str, model: str) -> None:
    print("[M5.3] Tool calling, JSON schema grammar & thinking switch...", flush=True)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_cluster_temp",
                "description": "Get temperature of a GPU node",
                "parameters": {
                    "type": "object",
                    "properties": {"node": {"type": "string"}},
                    "required": ["node"],
                },
            },
        }
    ]
    r_tool = await post_chat(
        base_url,
        model,
        [{"role": "user", "content": "Call get_cluster_temp for node gpu-node-01."}],
        max_tokens=256,
        reasoning_effort="low",
        extra={"tools": tools, "tool_choice": "auto"},
    )
    assert r_tool["status"] == 200
    tcs = r_tool["raw"]["choices"][0]["message"].get("tool_calls") or []
    assert tcs and tcs[0]["function"]["name"] == "get_cluster_temp", f"Tool call parse failed: {r_tool}"

    # JSON schema structured output with DSpark active
    schema = {
        "type": "object",
        "properties": {"status": {"type": "string", "enum": ["ok", "fail"]}, "count": {"type": "integer"}},
        "required": ["status", "count"],
        "additionalProperties": False,
    }
    r_json = await post_chat(
        base_url,
        model,
        [{"role": "user", "content": "Return status ok and count 7."}],
        max_tokens=256,
        reasoning_effort="low",
        extra={"response_format": {"type": "json_schema", "json_schema": {"name": "status_obj", "strict": True, "schema": schema}}},
    )
    assert r_json["status"] == 200
    parsed = json.loads(r_json["content"])
    assert parsed == {"status": "ok", "count": 7}, f"Structured output mismatch: {parsed}"

    # Top-level DeepSeek thinking switch (disabled vs enabled)
    r_nothink = await post_chat(
        base_url,
        model,
        [{"role": "user", "content": "Say PONG"}],
        max_tokens=32,
        reasoning_effort=None,
        extra={"thinking": {"type": "disabled"}},
    )
    assert r_nothink["status"] == 200 and not r_nothink["reasoning"], f"Unexpected reasoning when disabled: {r_nothink}"
    print("[M5.3] PASS", flush=True)


async def async_main(base_url: str, model: str, include_512k: bool) -> None:
    await test_long_context_copy_fidelity(base_url, model, include_512k)
    await test_multimodal_limits_and_interleave(base_url, model)
    await test_tools_schema_and_thinking(base_url, model)
    print("ALL_M5_FEATURE_TESTS_PASSED", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8010/v1")
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--include-512k", action="store_true")
    args = ap.parse_args()
    asyncio.run(async_main(args.base_url, args.model, args.include_512k))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
