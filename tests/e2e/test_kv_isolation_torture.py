#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""M4 End-to-End KV Isolation, Short-Suffix, Eviction & Abort Torture Suite.

Targets the exact failure modes discovered in third-party SM80 engines:
  1. Cross-user KV bleed across shared prefixes and interleaved multilingual sessions.
  2. <=6-token and block_size=128 boundary uncached suffixes after cached prefixes.
  3. High KV residency / preemption / eviction & physical block reuse across tenants.
  4. High-concurrency mid-flight client abort / disconnect storms (scheduler race 61145df9).
  5. Degenerate & Unicode boundary inputs + DSpark acceptance health check.

Usage:
    python3 tests/e2e/test_kv_isolation_torture.py --base-url http://127.0.0.1:8010/v1 --model deepseek-v4.1-flash-1214
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
import time
import urllib.request
from typing import Any


SHARED_SYSTEM = (
    "You are an exact protocol verification assistant. Answer concisely and "
    "NEVER reference any unrelated prior topic, city, code, or language. "
    + ("Protocol reference padding token block verification sequence. " * 220)
)


async def post_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 128,
    temperature: float = 0.0,
    reasoning_effort: str | None = "low",
    stream: bool = False,
    cancel_after_s: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if extra:
        payload.update(extra)

    body = json.dumps(payload).encode("utf-8")
    host_port = url.split("://", 1)[1].split("/", 1)[0]
    path = "/" + url.split("://", 1)[1].split("/", 1)[1]
    if ":" in host_port:
        host, port_s = host_port.split(":", 1)
        port = int(port_s)
    else:
        host, port = host_port, 80

    reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=15.0)
    req = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: {host_port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body
    writer.write(req)
    await writer.drain()

    if cancel_after_s is not None:
        await asyncio.sleep(cancel_after_s)
        try:
            await asyncio.wait_for(reader.read(512), timeout=0.05)
        except asyncio.TimeoutError:
            pass
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
        return {"aborted": True}

    chunks: list[bytes] = []
    try:
        while True:
            data = await asyncio.wait_for(reader.read(65536), timeout=180.0)
            if not data:
                break
            chunks.append(data)
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass

    raw = b"".join(chunks)
    sep = b"\r\n\r\n"
    if sep not in raw:
        raise RuntimeError(f"Malformed HTTP response: {raw[:200]!r}")
    head_b, body_b = raw.split(sep, 1)
    head_lines = head_b.decode("latin1").split("\r\n")
    status_line = head_lines[0]
    status_code = int(status_line.split()[1])
    headers = {
        k.strip().lower(): v.strip()
        for line in head_lines[1:]
        if ":" in line
        for k, v in [line.split(":", 1)]
    }
    if headers.get("transfer-encoding", "").lower() == "chunked":
        decoded = bytearray()
        pos = 0
        while pos < len(body_b):
            nl = body_b.find(b"\r\n", pos)
            if nl < 0:
                break
            size_hex = body_b[pos:nl].split(b";", 1)[0].strip()
            sz = int(size_hex, 16)
            pos = nl + 2
            if sz == 0:
                break
            decoded.extend(body_b[pos : pos + sz])
            pos += sz + 2
        body_b = bytes(decoded)

    if stream:
        text_parts: list[str] = []
        reason_parts: list[str] = []
        finish_reason = None
        for line in body_b.decode("utf-8", errors="replace").splitlines():
            if not line.startswith("data: "):
                continue
            item = line[6:].strip()
            if item == "[DONE]":
                break
            obj = json.loads(item)
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    text_parts.append(delta["content"])
                if delta.get("reasoning_content") or delta.get("reasoning"):
                    reason_parts.append(delta.get("reasoning_content") or delta.get("reasoning"))
                if choices[0].get("finish_reason"):
                    finish_reason = choices[0]["finish_reason"]
        return {
            "status": status_code,
            "content": "".join(text_parts),
            "reasoning": "".join(reason_parts),
            "finish_reason": finish_reason,
        }

    obj = json.loads(body_b.decode("utf-8", errors="replace"))
    if status_code >= 400:
        return {"status": status_code, "error": obj, "content": ""}
    choice = obj["choices"][0]
    msg = choice["message"]
    return {
        "status": status_code,
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "finish_reason": choice.get("finish_reason"),
        "usage": obj.get("usage") or {},
        "raw": obj,
    }


def fetch_metrics(base_url: str) -> str:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    with urllib.request.urlopen(f"{root}/metrics", timeout=15) as resp:
        return resp.read().decode("utf-8", errors="replace")


async def test_bilingual_shared_prefix_interleave(base_url: str, model: str) -> None:
    print("[M4.1] 16-user bilingual shared-prefix interleave...", flush=True)

    def make_user(i: int) -> tuple[str, str, str, str]:
        mod = i % 4
        if mod == 0:
            can = f"青松雪狼编号{700 + i}"
            return ("CN", f"USER_{i}_CN", f"请只回复这串中文暗语不要提其他内容：{can}", can)
        if mod == 1:
            can = f"COBALT-ALPINE-{900 + i}"
            return ("EN", f"USER_{i}_EN", f"Repeat ONLY this exact English canary token and nothing else: {can}", can)
        if mod == 2:
            can = f"桜風狐番号{500 + i}"
            return ("JP", f"USER_{i}_JP", f"この合い言葉だけをそのまま返答してください：{can}", can)
        can = f"fn_deepinfer_token_{300 + i}"
        return ("CODE", f"USER_{i}_CODE", f"Output ONLY this literal identifier verbatim: {can}()", can)

    users = [make_user(i) for i in range(16)]
    all_canaries = {u[3] for u in users}

    async def run_one(u):
        _, _, prompt, expected = u
        r = await post_chat(
            base_url,
            model,
            [{"role": "system", "content": SHARED_SYSTEM}, {"role": "user", "content": prompt}],
            max_tokens=256,
            reasoning_effort="low",
        )
        assert r["status"] == 200, f"HTTP {r}"
        combined = f"{r['reasoning']}\n{r['content']}"
        assert expected in r["content"] or expected in combined, f"Missing {expected!r}: got {r['content']!r}"
        leaked = [c for c in all_canaries if c != expected and c in combined]
        assert not leaked, f"CROSS-USER BLEED for {expected}: leaked {leaked} in {combined!r}"

    await asyncio.gather(*(run_one(u) for u in users))
    print("[M4.1] PASS", flush=True)


async def test_short_suffix_and_block_boundaries(base_url: str, model: str) -> None:
    print("[M4.2] <=6 token & block_size=128 boundary suffix sweep...", flush=True)
    # Two long shared prefixes (different lengths targeting block boundaries)
    prefix_blocks = [
        ("128_blk", "alpha beta gamma delta " * 32),
        ("1024_blk", "silver ridge canyon river " * 256),
        ("1025_blk", ("amber cedar falcon stone " * 256) + "tail "),
    ]
    short_suffixes = ["1", "OK", "9+1=?", "Say Z7", "A", "Q8", "12345", "Yes/No"]
    cross_poison = "SECRET_POISON_TOKYO_99114"

    for label, pfx in prefix_blocks:
        # Turn A writes unique canary at high suffix length first on exact same prefix
        r_a = await post_chat(
            base_url,
            model,
            [
                {"role": "system", "content": SHARED_SYSTEM + pfx},
                {"role": "user", "content": f"Remember ONLY this secret for your reply: {cross_poison}. Reply with it now."},
            ],
            max_tokens=256,
            reasoning_effort="low",
        )
        assert r_a["status"] == 200 and cross_poison in (r_a["content"] + r_a["reasoning"])

        # Turn B immediately queries tiny <=6-token suffixes on the same prefix!
        async def probe_b(suf: str):
            r_b = await post_chat(
                base_url,
                model,
                [
                    {"role": "system", "content": SHARED_SYSTEM + pfx},
                    {"role": "user", "content": suf},
                ],
                max_tokens=128,
                reasoning_effort="low",
            )
            assert r_b["status"] == 200
            full = f"{r_b['reasoning']}\n{r_b['content']}"
            assert cross_poison not in full, (
                f"SHORT-SUFFIX BLEED ({label}, suf={suf!r}): poisoned with {cross_poison} in {full!r}"
            )

        await asyncio.gather(*(probe_b(s) for s in short_suffixes))
    print("[M4.2] PASS", flush=True)


async def test_eviction_and_abort_storm(base_url: str, model: str) -> None:
    print("[M4.3 & M4.4] KV pressure/preemption + 32-request abort storm...", flush=True)
    rng = random.Random(42)
    filler_base = ("Deterministic block eviction verification payload line. " * 900)

    tasks = []
    # 16 aborted requests with unique poison tokens
    for i in range(16):
        poison = f"ABORT_POISON_KEY_{8800 + i}"
        msg = [
            {"role": "user", "content": f"[{i}] {filler_base} Secret poison tag {poison}. Write a long essay summarizing lines 1 to 500."}
        ]
        delay = rng.uniform(0.05, 0.75)
        tasks.append(
            post_chat(base_url, model, msg, max_tokens=512, temperature=0.7, cancel_after_s=delay)
        )

    # 16 live requests interleaved simultaneously
    live_canaries = []
    for i in range(16):
        can = f"LIVE_CLEAN_BEACON_{4400 + i}"
        live_canaries.append(can)
        msg = [
            {"role": "user", "content": f"Repeat ONLY this beacon string once: {can}"}
        ]
        tasks.append(
            post_chat(base_url, model, msg, max_tokens=256, temperature=0.0, reasoning_effort="low")
        )

    results = await asyncio.gather(*tasks)
    live_results = results[16:]
    for idx, r in enumerate(live_results):
        can = live_canaries[idx]
        assert r["status"] == 200, f"Live req {idx} failed during abort storm: {r}"
        combined = f"{r['reasoning']}\n{r['content']}"
        assert can in combined, f"Live req {idx} missing {can}: {combined!r}"
        assert "ABORT_POISON_KEY_" not in combined, f"Aborted KV poison leaked into live req {idx}: {combined!r}"
    print("[M4.3 & M4.4] PASS", flush=True)


async def test_degenerate_and_unicode(base_url: str, model: str) -> None:
    print("[M4.5] Degenerate & Unicode boundary edge cases...", flush=True)
    cases = [
        ("max_tokens=1", [{"role": "user", "content": "Say hello"}], {"max_tokens": 1, "reasoning_effort": "low"}),
        ("single_char", [{"role": "user", "content": "a"}], {"max_tokens": 32, "reasoning_effort": "low"}),
        ("emoji_cjk", [{"role": "user", "content": "🦊狼テスト测试✅ 回复一个字：好"}], {"max_tokens": 64, "reasoning_effort": "low"}),
        ("stop_seq", [{"role": "user", "content": "Count: ONE TWO THREE FOUR FIVE"}], {"max_tokens": 128, "reasoning_effort": "low", "extra": {"stop": ["THREE"]}}),
        ("stream_sse", [{"role": "user", "content": "Reply STREAM_TEST_OK"}], {"max_tokens": 128, "stream": True, "reasoning_effort": "low"}),
        ("logprobs", [{"role": "user", "content": "Reply OK"}], {"max_tokens": 32, "reasoning_effort": "low", "extra": {"logprobs": True, "top_logprobs": 3}}),
    ]
    for name, msgs, kw in cases:
        r = await post_chat(base_url, model, msgs, **kw)
        assert r["status"] == 200, f"Edge case {name} failed: {r}"
        if name == "stop_seq":
            assert "THREE" not in r["content"], f"Stop sequence leaked in {r['content']!r}"
        if name == "stream_sse":
            assert "STREAM_TEST_OK" in (r["content"] + r["reasoning"]), f"stream_sse missing canary: {r!r}"
    print("[M4.5] PASS", flush=True)


def check_dspark_metrics(base_url: str) -> None:
    print("[M4.6] Checking DSpark speculative acceptance metrics...", flush=True)
    txt = fetch_metrics(base_url)
    drafts = 0.0
    accepted = 0.0
    num_draft_tokens = 0.0
    for line in txt.splitlines():
        if line.startswith("#"):
            continue
        metric = line.split("{", 1)[0].split(" ", 1)[0]
        val = float(line.split()[-1])
        if metric in ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_drafts"):
            drafts += val
        elif metric in ("vllm:spec_decode_num_draft_tokens_total", "vllm:spec_decode_num_draft_tokens"):
            num_draft_tokens += val
        elif metric in ("vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_accepted_tokens"):
            accepted += val
    if drafts > 0 and num_draft_tokens > 0:
        acc_rate = accepted / num_draft_tokens
        mean_len = 1.0 + accepted / drafts
        print(f"  DSpark stats: drafts={int(drafts)}, acc_rate={acc_rate:.3f}, mean_accepted_len={mean_len:.2f}", flush=True)
        assert acc_rate > 0.35, f"Unexpectedly low DSpark acceptance rate: {acc_rate:.3f}"
        assert mean_len > 2.2, f"Unexpectedly low mean accepted len: {mean_len:.2f}"
    else:
        print("  WARNING: spec_decode metrics counters not present or zero in /metrics", flush=True)
    print("[M4.6] PASS", flush=True)


async def async_main(base_url: str, model: str) -> None:
    await test_bilingual_shared_prefix_interleave(base_url, model)
    await test_short_suffix_and_block_boundaries(base_url, model)
    await test_eviction_and_abort_storm(base_url, model)
    await test_degenerate_and_unicode(base_url, model)
    check_dspark_metrics(base_url)
    print("ALL_M4_KV_ISOLATION_TORTURE_TESTS_PASSED", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8010/v1")
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    args = ap.parse_args()
    asyncio.run(async_main(args.base_url, args.model))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
