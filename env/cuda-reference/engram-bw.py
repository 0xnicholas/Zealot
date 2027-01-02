"""pinned host <-> device 拷贝带宽（Engram cpu_offload 读路径的 memcpy 上限）。

在 vLLM 镜像内运行：python3 /kit/engram-bw.py --mode sequential --device 0
输出一行 JSON。只测连续拷贝；Engram 的随机行 gather 需要自定义内核，不在本脚本范围。
"""
import argparse
import json
import os
import platform
import subprocess

import torch


def allowed(key):
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(key):
                    return line.split()[1]
    except OSError:
        pass
    return "unavailable"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gib", type=float, default=4.0)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--mode", default="sequential")
    p.add_argument("--device", default="?")
    a = p.parse_args()

    n = int(a.gib * (1 << 30))
    host = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    dev = torch.empty(n, dtype=torch.uint8, device="cuda")

    def bench(fn):
        for _ in range(a.warmup):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(a.iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / a.iters
        return round(ms, 3), round(n / ms * 1e3 / 1e9, 2)

    r = {
        "mode": a.mode,
        "device_label": a.device,
        "gpu": torch.cuda.get_device_name(0),
        "cc": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "gib": a.gib,
        "iters": a.iters,
        "cpus_allowed": allowed("Cpus_allowed_list:"),
        "mems_allowed": allowed("Mems_allowed_list:"),
        "memlock_ulimit": subprocess.run("ulimit -l", shell=True, capture_output=True, text=True).stdout.strip(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "nccl": ".".join(map(str, torch.cuda.nccl.version())),
        "kernel": platform.release(),
    }
    ms, gbps = bench(lambda: dev.copy_(host, non_blocking=True))
    r["h2d_ms"], r["h2d_GBps"] = ms, gbps
    ms, gbps = bench(lambda: host.copy_(dev, non_blocking=True))
    r["d2h_ms"], r["d2h_GBps"] = ms, gbps
    r["os_cuda_env"] = os.environ.get("CUDA_VERSION") or os.environ.get("NVIDIA_CUDA_VERSION") or "unavailable"
    print(json.dumps(r))


if __name__ == "__main__":
    main()
