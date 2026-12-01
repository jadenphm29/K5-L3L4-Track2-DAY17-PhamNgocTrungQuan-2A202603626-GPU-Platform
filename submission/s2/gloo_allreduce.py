"""Stretch bonus: torch.distributed (gloo backend on CPU) all-reduce vs ring formula 2*(N-1)/N * S / B."""
from __future__ import annotations

import json
import os
import statistics
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank: int, world: int, init_file: str, num_floats: int, iters: int, out_q) -> None:
    os.environ["USE_LIBUV"] = "0"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file:///{init_file.replace(chr(92), '/')}",
        rank=rank,
        world_size=world,
    )
    tensor = torch.ones(num_floats, dtype=torch.float32)
    # Warmup
    for _ in range(5):
        dist.all_reduce(tensor)
    times = []
    for _ in range(iters):
        tensor.fill_(1.0)
        dist.barrier()
        t0 = time.perf_counter()
        dist.all_reduce(tensor)
        times.append(time.perf_counter() - t0)
    if rank == 0:
        out_q.put((world, float(tensor[0].item()), statistics.median(times), min(times), times))
    dist.destroy_process_group()


def main() -> None:
    mp.set_start_method("spawn", force=True)
    size_mb = 64
    num_floats = (size_mb * 1024 * 1024) // 4
    iters = 10
    results = []
    ctx = mp.get_context("spawn")
    for world in (2, 3, 4):
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            init_path = tmp.name
        os.unlink(init_path)
        q = ctx.Queue()
        mp.spawn(_worker, args=(world, init_path, num_floats, iters, q), nprocs=world, join=True)
        w, val, med_s, min_s, all_s = q.get()
        if os.path.exists(init_path):
            os.unlink(init_path)
        factor = 2 * (w - 1) / w
        # Effective per-rank algorithmic bandwidth implied by ring formula: B = factor * S / T
        bw_gbps = (factor * size_mb / 1024.0) / med_s * 8.0  # Gbps
        bw_mbs = (factor * size_mb) / med_s  # MB/s
        results.append({
            "world_size": w,
            "tensor_mb": size_mb,
            "sum_check": val,
            "ring_factor_2_N_minus_1_over_N": round(factor, 4),
            "median_ms": round(med_s * 1000, 2),
            "min_ms": round(min_s * 1000, 2),
            "implied_bw_MB_s": round(bw_mbs, 1),
            "implied_bw_Gbps": round(bw_gbps, 2),
        })
        print(
            f"N={w}  sum={val:.0f}  2(N-1)/N={factor:.3f}  "
            f"median={med_s*1000:7.2f} ms  implied B={bw_mbs:7.1f} MB/s ({bw_gbps:.2f} Gbps)"
        )
    out_path = Path("results/s2/gloo_allreduce.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
