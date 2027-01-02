#!/usr/bin/env bash
# 门禁 2（拓扑）：收集 4×H200 单机 TP=4 + Engram 主机内存 offload 的可行性事实。
#   - KV 余量与每卡常驻显存：取自 gate-1 的启动日志与快照
#   - pinned host<->device 带宽：每卡单独 + 4 卡并发，按 nvidia-smi topo -m 的 NUMA 亲和绑定
# 前置：gate-1 已通过且服务已停止（显存与 pinned 内存已释放）。
# 本脚本只记录事实；可行性由地图裁决，不预设通过阈值。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env.lock
if [[ -f "$MANIFEST_DIR/image.digests" ]]; then source "$MANIFEST_DIR/image.digests"; fi
VLLM_REF="${VLLM_IMAGE_REF:-$VLLM_IMAGE}"

[[ -s "$MANIFEST_DIR/gate-1.summary.txt" ]] || { echo "gate-1 summary missing; run gate-1-loading.sh first" >&2; exit 2; }
if "$DOCKER" ps --format '{{.Names}}' | grep -q '^zealot-gate1$'; then
  echo "zealot-gate1 still running; stop it first (docker rm -f zealot-gate1) so memory is free" >&2; exit 2
fi

NGPU="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"

{
  echo "# 门禁 2：拓扑事实"
  echo
  echo "## 配方参照（vllm-project/recipes H200 段注释，8 卡节点上 TP4 + cpu_offload）"
  echo
  echo "每 rank 约 23.6 GiB Engram 进 pinned host DRAM；常驻权重约 81.2 GiB/卡；KV 池约 38.5 GiB/卡。"
  echo "4×H200 单机无官方验证；配方 vram_minimum_gb=614 > 本拓扑 564 GB 总 HBM。"
  echo
  echo "## gate-1 加载结果"
  echo
  echo '```'
  cat "$MANIFEST_DIR/gate-1.summary.txt"
  echo '```'
  echo
  echo "## vLLM 报告的 KV 池（启动日志行）"
  echo
  echo '```'
  cat "$MANIFEST_DIR/gate-1.kv-cache-lines.txt" || true
  echo '```'
  echo
  echo "## 加载后每卡显存（gate-1 快照；total-used 即 KV/激活余量）"
  echo
  echo '```'
  cat "$MANIFEST_DIR/gate-1.gpu-memory.csv"
  echo '```'
  echo
  echo "## 加载后主机内存（MemAvailable 下降量 ≈ Engram offload 常驻；Mlocked ≈ pinned）"
  echo
  echo '```'
  cat "$MANIFEST_DIR/gate-1.hostmem.txt"
  echo '```'
} > "$MANIFEST_DIR/gate-2.kv-headroom.md"

numa_of() { nvidia-smi topo -m | awk -v g="GPU$1:" '$1==g{print $NF}'; }
cpu_of() { nvidia-smi topo -m | awk -v g="GPU$1:" '$1==g{print $(NF-1)}'; }
bind_flags() {
  local n
  n="$(numa_of "$1")"
  if [[ "$n" =~ ^[0-9]+$ ]]; then printf -- '--cpuset-mems=%s --cpuset-cpus=%s ' "$n" "$(cpu_of "$1")"; fi
}
run_bw() {  # mode idx
  local i="$2" flags
  flags="$(bind_flags "$i")"
  # shellcheck disable=SC2086
  "$DOCKER" run --rm --gpus "\"device=$i\"" $flags--ulimit memlock=-1 \
    -v "$KIT_DIR:/kit:ro" --entrypoint python3 "$VLLM_REF" /kit/engram-bw.py --mode "$1" --device "$i"
}

BW="$MANIFEST_DIR/gate-2.engram-bw.jsonl"
: > "$BW"
echo "==> pinned host<->device bandwidth, sequential (one GPU at a time)"
for i in $(seq 0 $((NGPU - 1))); do run_bw sequential "$i" | tee -a "$BW"; done

echo "==> concurrent (all $NGPU GPUs, as TP=4 ranks would)"
tmpd="$(mktemp -d)"
pids=()
for i in $(seq 0 $((NGPU - 1))); do run_bw concurrent "$i" > "$tmpd/$i.json" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
cat "$tmpd"/*.json | tee -a "$BW"
rm -rf "$tmpd"

echo "wrote $MANIFEST_DIR/gate-2.kv-headroom.md and $BW"
