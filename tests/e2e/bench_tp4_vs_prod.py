#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""M6 Pure TP4 Decode & Cold Prefill Throughput Benchmark (v0.2 vs canoziia).

Uses unique cache salts on every request to ensure cold prefill measurements and
decoupled prose/code decode streams (avoiding fake MoE phase-locking at temp=0).

Usage:
    python3 tests/e2e/bench_tp4_vs_prod.py --base-url http://127.0.0.1:8010/v1 --model deepseek-v4.1-flash-1214
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid

from test_kv_isolation_torture import post_chat


async def bench_decode(base_url: str, model: str, mode: str, concurrency: int, max_tokens: int) -> dict[str, float]:
    prompts = []
    for i in range(concurrency):
        salt = f"[{uuid.uuid4().hex[:8]}-{i}]"
        if mode == "code":
            p = f"{salt} Implement a complete self-contained Python AVL balanced binary search tree with insert, delete, search, rebalance, and 10 unit assertions."
        else:
            p = f"{salt} Write a detailed historical essay analyzing maritime trade networks across the Mediterranean and Indian Ocean from 1100 to 1600 CE."
        prompts.append(p)

    # Warmup / kick
    t0 = time.perf_counter()
    results = await asyncio.gather(
        *(
            post_chat(
                base_url,
                model,
                [{"role": "user", "content": p}],
                max_tokens=max_tokens,
                temperature=0.0 if mode == "code" else 0.7,
                reasoning_effort="low",
            )
            for p in prompts
        )
    )
    dt = time.perf_counter() - t0
    comp_toks = sum(int(r["usage"].get("completion_tokens", 0)) for r in results)
    return {
        "mode": mode,
        "concurrency": concurrency,
        "wall_s": round(dt, 2),
        "completion_tokens": comp_toks,
        "agg_tok_s": round(comp_toks / max(dt, 1e-6), 1),
        "per_req_tok_s": round((comp_toks / concurrency) / max(dt, 1e-6), 1),
    }


async def bench_cold_prefill(base_url: str, model: str, approx_tokens: int) -> dict[str, float]:
    # Cold unique prompt using random words derived from UUID chunks to defeat prefix cache
    chunks = []
    target_chars = approx_tokens * 4
    while sum(len(c) for c in chunks) < target_chars:
        chunks.append(f"segment_{uuid.uuid4().hex[:8]} record telemetry block alpha beta gamma delta. ")
    prompt = "".join(chunks) + "\nReply with ONE word: DONE."

    t0 = time.perf_counter()
    r = await post_chat(
        base_url,
        model,
        [{"role": "user", "content": prompt}],
        max_tokens=8,
        temperature=0.0,
        reasoning_effort=None,
        extra={"thinking": {"type": "disabled"}},
    )
    dt = time.perf_counter() - t0
    assert r["status"] == 200
    pt = int(r["usage"].get("prompt_tokens", 0))
    cached = int((r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    return {
        "target_k": approx_tokens // 1024,
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "ttft_s": round(dt, 2),
        "prefill_tok_s": round(pt / max(dt, 1e-6), 1),
    }


async def async_main(base_url: str, model: str, max_tokens: int) -> None:
    report = {"decode": [], "prefill": []}
    for mode in ("prose", "code"):
        for c in (1, 2, 4, 8, 16):
            res = await bench_decode(base_url, model, mode, c, max_tokens)
            report["decode"].append(res)
            print(f"[DECODE {mode:5s} C={c:2d}] agg={res['agg_tok_s']:7.1f} tok/s  per_req={res['per_req_tok_s']:6.1f}  wall={res['wall_s']}s", flush=True)

    for tok_k in (16384, 65536):
        res = await bench_cold_prefill(base_url, model, tok_k)
        report["prefill"].append(res)
        print(f"[PREFILL {res['target_k']:2d}K] prompt={res['prompt_tokens']} cached={res['cached_tokens']} ttft={res['ttft_s']}s  rate={res['prefill_tok_s']} tok/s", flush=True)

    print("BENCHMARK_JSON=" + json.dumps(report), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8010/v1")
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()
    asyncio.run(async_main(args.base_url, args.model, args.max_tokens))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
