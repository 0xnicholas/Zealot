#!/usr/bin/env python3
"""facts.py: 参考环境事实的采集辅助与渲染。

  gpus                       nvidia-smi 查询 + sysfs PCIe 链路 + NUMA 亲和，输出 TSV（gpu.* 键）
  render FACTS.tsv OUT.json OUT.md
  verify OLD.json NEW.json   比较稳定字段（忽略 available/free/used 等易变项），漂移则退出码 1
"""
import csv
import json
import re
import subprocess
import sys

VOLATILE = ("available", "free_bytes", "used_mib", "collected_at", "mlocked")

GPU_FIELDS = [
    "index",
    "name",
    "memory.total",
    "uuid",
    "vbios",
    "compute_cap",
    "pci.bus_id",
    "pcie.link.gen.current",
    "pcie.link.gen.max",
    "pcie.link.width.current",
    "pcie.link.width.max",
]


def read_tsv(path):
    d = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            k, _, v = line.partition("\t")
            d[k.strip()] = v.strip()
    return d


def read_sysfs(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True)
    except OSError:
        return subprocess.CompletedProcess(cmd, 127, "", "")


def link(bdf):
    base = f"/sys/bus/pci/devices/{bdf}"
    return (
        bdf,
        read_sysfs(f"{base}/current_link_speed"),
        read_sysfs(f"{base}/current_link_width"),
        read_sysfs(f"{base}/max_link_speed"),
        read_sysfs(f"{base}/max_link_width"),
    )


def emit_pci(idx, raw_bus):
    m = re.match(r"^([0-9a-f]{4,8}):([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])$", raw_bus.strip().lower())
    if not m:
        print(f"gpu.{idx}.pcie_chain\tunparseable:{raw_bus}")
        return
    bdf = f"{m.group(1)[-4:]}:{m.group(2)}:{m.group(3)}.{m.group(4)}"
    path = read_sysfs(f"/sys/bus/pci/devices/{bdf}/path")
    chain = []
    if path:
        for hop in path.split("/")[1:]:
            chain.append(link(f"{hop[:4]}:{hop[4:6]}:{hop[6:8]}.{hop[9]}"))
    dev = chain[0] if chain else link(bdf)
    numa = read_sysfs(f"/sys/bus/pci/devices/{bdf}/numa_node")
    print(f"gpu.{idx}.pcie_bus_id\t{bdf}")
    print(f"gpu.{idx}.pcie_current\tspeed={dev[1]} width={dev[2]} (max {dev[3]} x{dev[4]})")
    print(
        f"gpu.{idx}.pcie_chain\t"
        + (" > ".join(f"{b}:{s} x{w}" for b, s, w, _, _ in chain) or "unavailable")
    )
    print(f"gpu.{idx}.pcie_numa_node\t{numa if numa is not None else 'unavailable'}")


def gpus():
    if not run(["nvidia-smi", "-L"]).stdout.strip():
        print("gpu.count\tnvidia-smi-unavailable")
        return
    out = run(["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"])
    rows = [r for r in csv.reader(out.stdout.splitlines()) if len(r) == len(GPU_FIELDS)]
    print(f"gpu.count\t{len(rows)}")
    for r in rows:
        idx, name, mem, uuid, vbios, cc, bus, gen_cur, gen_max, w_cur, w_max = (c.strip() for c in r)
        print(f"gpu.{idx}.name\t{name}")
        print(f"gpu.{idx}.memory_total_mib\t{mem}")
        print(f"gpu.{idx}.uuid\t{uuid}")
        print(f"gpu.{idx}.vbios\t{vbios}")
        print(f"gpu.{idx}.compute_cap\t{cc}")
        print(f"gpu.{idx}.pcie_gen\tcurrent={gen_cur} max={gen_max}")
        print(f"gpu.{idx}.pcie_width\tcurrent={w_cur} max={w_max}")
        emit_pci(idx, bus)
    drv = run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    versions = sorted({l.strip() for l in drv.stdout.splitlines() if l.strip()})
    print(f"gpu.driver_version\t{','.join(versions) if versions else 'unavailable'}")
    m = re.search(r"CUDA Version:\s*([0-9.]+)", run(["nvidia-smi"]).stdout)
    print(f"gpu.cuda_driver_version\t{m.group(1) if m else 'unavailable'}")
    for line in run(["nvidia-smi", "topo", "-m"]).stdout.splitlines():
        parts = line.split()
        if not parts or not parts[0].startswith("GPU") or not parts[0].endswith(":"):
            continue
        idx = parts[0][3:-1]
        numa = parts[-1] if re.fullmatch(r"\d+|N/A", parts[-1]) else "unavailable"
        cpu = parts[-2] if numa != "unavailable" else parts[-1]
        print(f"gpu.{idx}.topo_cpu_affinity\t{cpu}")
        print(f"gpu.{idx}.topo_numa_affinity\t{numa}")


def render(tsv, out_json, out_md):
    d = read_tsv(tsv)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2, ensure_ascii=False, sort_keys=True)
    lines = ["# 参考环境事实（collect-facts.sh 自动生成）", "", "| 项 | 值 |", "| --- | --- |"]
    for k in sorted(d):
        v = d[k].replace("|", "\\|")
        lines.append(f"| `{k}` | {v} |")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def verify(old_path, new_path):
    old = json.load(open(old_path, encoding="utf-8"))
    new = json.load(open(new_path, encoding="utf-8"))
    drift = [(k, old.get(k), new.get(k)) for k in sorted(set(old) | set(new)) if not any(v in k for v in VOLATILE) and old.get(k) != new.get(k)]
    for k, a, b in drift:
        print(f"DRIFT {k}: {a!r} -> {b!r}")
    print(f"{len(drift)} drift(s)")
    sys.exit(1 if drift else 0)


def main(argv):
    if argv[1:] == ["gpus"]:
        gpus()
    elif len(argv) >= 4 and argv[1] == "render":
        render(argv[2], argv[3], argv[4])
    elif len(argv) == 4 and argv[1] == "verify":
        verify(argv[2], argv[3])
    else:
        print(__doc__, file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv)
