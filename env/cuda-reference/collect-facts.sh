#!/usr/bin/env bash
# 采集参考环境事实 → manifest/facts.json + facts.md + raw/。
#   collect-facts.sh           采集
#   collect-facts.sh --verify  重新采集并与已归档 facts.json 比对，漂移则退出码 1
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env.lock

if [[ "${1:-}" == "--verify" ]]; then
  baseline="$MANIFEST_DIR/facts.json"
  [[ -f "$baseline" ]] || { echo "no baseline at $baseline" >&2; exit 2; }
  tmp="$(mktemp -d)"
  MANIFEST_DIR="$tmp" OUT_DIR="$tmp/out" "$0" > /dev/null
  echo "comparing against $baseline"
  python3 facts.py verify "$baseline" "$tmp/facts.json"
  exit $?
fi

mkdir -p "$MANIFEST_DIR/raw" "$OUT_DIR"
TSV="$(mktemp)"
trap 'rm -f "$TSV"' EXIT

kv() {
  local k="$1"; shift
  local v="" rc=0
  v="$("$@" 2>/dev/null | tr '\n' ' ' | sed -e 's/  */ /g' -e 's/^ //' -e 's/ $//' )" || rc=$?
  if [[ $rc -ne 0 || -z "$v" ]]; then v="unavailable"; fi
  printf '%s\t%s\n' "$k" "$v" >> "$TSV"
}

raw() {
  local name="$1"; shift
  "$@" > "$MANIFEST_DIR/raw/$name" 2>&1 || echo "(unavailable: $*)" > "$MANIFEST_DIR/raw/$name"
}

printf 'collected_at\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$TSV"
printf 'env_id\t%s\n' "$ZEALOT_ENV_ID" >> "$TSV"

# ---- 主机 ----
kv host.hostname hostname
kv host.kernel uname -r
kv host.arch uname -m
kv host.os sh -c '. /etc/os-release && echo "$PRETTY_NAME"'
kv host.cpu_model sh -c "lscpu | awk -F': *' '/^Model name/{print \$2}'"
kv host.cpu_sockets sh -c "lscpu | awk -F': *' '/^Socket\(s\):/{print \$2}'"
kv host.cpu_threads sh -c "lscpu | awk -F': *' '/^CPU\(s\):/{print \$2}'"
kv host.numa_nodes sh -c "lscpu | awk -F': *' '/^NUMA node\(s\):/{print \$2}'"
kv host.numa_cpus sh -c "lscpu | grep '^NUMA node[0-9]' | sed 's/^NUMA //' | paste -sd';'"
kv host.mem_total_bytes sh -c "free -b | awk '/^Mem:/{print \$2}'"
kv host.mem_available_bytes sh -c "free -b | awk '/^Mem:/{print \$7}'"
kv host.mlocked_kib sh -c "awk '/^Mlocked:/{print \$2}' /proc/meminfo"
kv host.thp cat /sys/kernel/mm/transparent_hugepage/enabled
kv host.cpu_governor cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
kv host.memlock_ulimit sh -c 'ulimit -l'
kv host.model_disk_device sh -c "df --output=source \"$MODEL_ROOT\" 2>/dev/null | tail -1 | tr -d ' '"
kv host.model_disk_free_bytes sh -c "df -B1 --output=avail \"$MODEL_ROOT\" 2>/dev/null | tail -1 | tr -d ' '"
kv host.iommu sh -c "grep -o -E 'intel_iommu=on|amd_iommu=on|iommu=pt' /proc/cmdline | paste -sd, "
raw uname.txt uname -a
raw lscpu.txt lscpu
raw numactl-H.txt numactl -H
raw free-h.txt free -h
raw meminfo.txt cat /proc/meminfo
raw cmdline.txt cat /proc/cmdline

# ---- GPU / NVLink / PCIe / NUMA ----
python3 facts.py gpus >> "$TSV"
raw nvidia-smi-q.xml nvidia-smi -q -x
raw topo-m.txt nvidia-smi topo -m
raw nvlink-status.txt nvidia-smi nvlink -s
raw nvlink-capability.txt nvidia-smi nvlink -c
raw lspci-vv.txt sh -c "lspci -vv 2>/dev/null || sudo -n lspci -vv 2>/dev/null"
raw nvidia-smi-L.txt nvidia-smi -L

# ---- 宿主工具链 ----
kv toolchain.rustc rustc --version
kv toolchain.cargo cargo --version
kv toolchain.rustup_toolchain sh -c "rustup show active-toolchain 2>/dev/null | head -1"
kv toolchain.gcc sh -c "gcc -dumpfullversion"
kv toolchain.gxx sh -c "g++ -dumpfullversion"
kv toolchain.cmake sh -c "cmake --version | head -1"
kv toolchain.nvcc sh -c "nvcc --version | tail -1"
kv toolchain.python3 python3 --version
kv toolchain.git git --version
kv toolchain.docker docker --version
kv toolchain.docker_info sh -c "docker info >/dev/null 2>&1 && docker info --format 'driver={{.Driver}} root={{.DockerRootDir}} cpus={{.NCPU}} mem={{.MemTotal}} runtimes={{range \$k,\$v := .Runtimes}}{{\$k}},{{end}}'"
kv toolchain.nvidia_container_cli sh -c "command -v nvidia-container-cli >/dev/null && nvidia-container-cli --version 2>&1 | head -1"
kv toolchain.nvidia_ctk sh -c "command -v nvidia-ctk >/dev/null && nvidia-ctk --version 2>&1 | head -1"
kv toolchain.apptainer apptainer --version
raw docker-info.txt docker info

# ---- 容器内版本（镜像未拉取时记为 not-pulled） ----
if [[ -f "$MANIFEST_DIR/image.digests" ]]; then source "$MANIFEST_DIR/image.digests"; fi
VLLM_REF="${VLLM_IMAGE_REF:-$VLLM_IMAGE}"
if docker image inspect "$VLLM_REF" >/dev/null 2>&1; then
  kv container.vllm_image_ref echo "$VLLM_REF"
  kv container.vllm_repo_digests docker inspect --format '{{join .RepoDigests ";"}}' "$VLLM_REF"
  if ! docker run --rm -i --entrypoint python3 "$VLLM_REF" - 2>/dev/null >> "$TSV" <<'PY'
import importlib.metadata as md
import os
import subprocess
import sys

import torch


def ver(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return "unavailable"


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


print(f"container.vllm_version\t{ver('vllm')}")
print(f"container.torch\t{torch.__version__}")
print(f"container.cuda\t{torch.version.cuda}")
print(f"container.cudnn\t{torch.backends.cudnn.version()}")
print(f"container.nccl\t{'.'.join(map(str, torch.cuda.nccl.version()))}")
print(f"container.transformers\t{ver('transformers')}")
print(f"container.flashinfer\t{ver('flashinfer-python') if ver('flashinfer-python') != 'unavailable' else ver('flashinfer')}")
print(f"container.triton\t{ver('triton')}")
print(f"container.tilelang\t{ver('tilelang')}")
print(f"container.deep_gemm\t{ver('deep_gemm')}")
print(f"container.python\t{sys.version.split()[0]}")
print(f"container.nvcc\t{sh('nvcc --version | tail -1')}")
print(f"container.cuda_env\t{os.environ.get('CUDA_VERSION') or os.environ.get('NVIDIA_CUDA_VERSION') or 'unavailable'}")
print(f"container.memlock_ulimit\t{sh('ulimit -l')}")
try:
    import json
    from importlib.metadata import distribution
    du = json.loads(distribution("vllm").read_text("direct_url.json") or "{}")
    print(f"container.vllm_commit\t{du.get('vcs_info', {}).get('commit_id') or 'unavailable'}")
except Exception:
    print("container.vllm_commit\tunavailable")
try:
    from vllm._version import __version_tuple__
    print(f"container.vllm_version_tuple\t{__version_tuple__}")
except Exception:
    print("container.vllm_version_tuple\tunavailable")
PY
  then echo "warn: in-container probe failed" >&2; fi
else
  kv container.vllm_image_ref echo "not-pulled:$VLLM_REF"
fi
MREF="${MISTRALRS_IMAGE_REF:-}"
if [[ -n "$MREF" ]] && docker image inspect "$MREF" >/dev/null 2>&1; then
  kv mistralrs.image_ref echo "$MREF"
  kv mistralrs.repo_digests docker inspect --format '{{join .RepoDigests ";"}}' "$MREF"
fi

python3 facts.py render "$TSV" "$MANIFEST_DIR/facts.json" "$MANIFEST_DIR/facts.md"
n="$(grep -c -E $'\t(unavailable|not-pulled)' "$TSV" || true)"
echo "wrote $MANIFEST_DIR/facts.json and facts.md ($n unavailable/not-pulled field(s))"
