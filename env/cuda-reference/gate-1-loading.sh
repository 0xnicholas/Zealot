#!/usr/bin/env bash
# 门禁 1（加载）：vLLM v0.35.0 在 4×H200 TP=4 + Engram cpu_offload 下按本地路径加载 -1214 @ 1589ebaa。
# 通过条件：/health 在 3600 s 内就绪，且 /v1/completions 冒烟请求返回文本。
# 产物：manifest/gate-1.*（命令、后端选择行、KV 池行、显存/主机内存快照、冒烟响应），out/gate-1.server.log（全量日志）。
# KEEP_SERVER=1 保留容器供手工检查（之后手动 docker rm -f zealot-gate1）。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env.lock
if [[ -f "$MANIFEST_DIR/image.digests" ]]; then source "$MANIFEST_DIR/image.digests"; fi
VLLM_REF="${VLLM_IMAGE_REF:-$VLLM_IMAGE}"
mkdir -p "$MANIFEST_DIR" "$OUT_DIR"
NAME="zealot-gate1"
LOG="$OUT_DIR/gate-1.server.log"

[[ -d "$DSV41_DIR" ]] || { echo "model dir missing: $DSV41_DIR (run fetch-model.sh)" >&2; exit 2; }
[[ -f "$MANIFEST_DIR/model-dsv41.sha256sums" ]] || echo "warn: no SHA-256 manifest yet; fetch-model.sh may be incomplete" >&2

# 参数 = benchmark-methodology §2.4 非投机基线命令，去掉 benchmark 专用直方图桶；
# 容器内监听 0.0.0.0，仅把端口发布到宿主 127.0.0.1。
ARGS=(
  serve "$DSV41_DIR"
  --served-model-name "$DSV41_SERVED_NAME"
  --tokenizer-mode deepseek_v41
  --dtype auto
  --tensor-parallel-size 4
  --pipeline-parallel-size 1
  --data-parallel-size 1
  --engram-config '{"cpu_offload":true}'
  --language-model-only
  --kv-cache-dtype fp8
  --gpu-memory-utilization 0.90
  --max-model-len 65536
  --max-num-seqs 64
  --max-num-batched-tokens 8192
  --enable-chunked-prefill
  --enable-prefix-caching
  --performance-mode balanced
  --host 0.0.0.0
  --port 8000
  --disable-log-requests
)
{
  echo "#!/usr/bin/env bash"
  printf '%q ' "$DOCKER" run -d --name "$NAME" --gpus all --ipc=host --shm-size 32g --ulimit memlock=-1 \
    -e VLLM_ENGINE_READY_TIMEOUT_S="$VLLM_READY_TIMEOUT_S" \
    -v "$DSV41_DIR:$DSV41_DIR:ro" -p "127.0.0.1:$VLLM_PORT:8000" --entrypoint vllm "$VLLM_REF"; printf '%q ' "${ARGS[@]}"; echo
} > "$MANIFEST_DIR/gate-1.command.sh"
chmod +x "$MANIFEST_DIR/gate-1.command.sh"

"$DOCKER" rm -f "$NAME" >/dev/null 2>&1 || true
start=$(date +%s)
"$DOCKER" run -d --name "$NAME" --gpus all --ipc=host --shm-size 32g --ulimit memlock=-1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S="$VLLM_READY_TIMEOUT_S" \
  -v "$DSV41_DIR:$DSV41_DIR:ro" -p "127.0.0.1:$VLLM_PORT:8000" \
  --entrypoint vllm "$VLLM_REF" "${ARGS[@]}" > /dev/null
echo "started $NAME; waiting up to ${VLLM_READY_TIMEOUT_S}s for http://127.0.0.1:$VLLM_PORT/health"

deadline=$((start + VLLM_READY_TIMEOUT_S))
while :; do
  if curl -sf --max-time 5 "http://127.0.0.1:$VLLM_PORT/health" >/dev/null 2>&1; then break; fi
  if [[ "$("$DOCKER" inspect -f '{{.State.Running}}' "$NAME")" != "true" ]]; then
    echo "GATE-1 FAILED: container exited during load; last log lines:" >&2
    "$DOCKER" logs --tail 120 "$NAME" >&2 || true
    exit 1
  fi
  if (( $(date +%s) > deadline )); then
    echo "GATE-1 FAILED: not ready after ${VLLM_READY_TIMEOUT_S}s; last log lines:" >&2
    "$DOCKER" logs --tail 120 "$NAME" >&2 || true
    exit 1
  fi
  sleep 15
done
ready_s=$(( $(date +%s) - start ))
echo "ready after ${ready_s}s; settling 30s"
sleep 30

nvidia-smi --query-gpu=index,uuid,memory.used,memory.total --format=csv > "$MANIFEST_DIR/gate-1.gpu-memory.csv"
{ free -b; grep -E 'MemAvailable|Mlocked' /proc/meminfo; } > "$MANIFEST_DIR/gate-1.hostmem.txt"
"$DOCKER" stats --no-stream --format '{{.Name}}\t{{.MemUsage}}\t{{.CPUPerc}}' "$NAME" > "$MANIFEST_DIR/gate-1.docker-stats.txt" 2>/dev/null || true
"$DOCKER" exec "$NAME" env 2>/dev/null | grep -E '^(VLLM|CUDA|NVIDIA|NCCL|PYTORCH)' | sort > "$MANIFEST_DIR/gate-1.container-env.txt" || true
curl -sf "http://127.0.0.1:$VLLM_PORT/v1/models" > "$MANIFEST_DIR/gate-1.models.json"

status="$(curl -s -o "$MANIFEST_DIR/gate-1.smoke-completion.json" -w '%{http_code} %{time_starttransfer} %{time_total}' \
  -H 'content-type: application/json' "http://127.0.0.1:$VLLM_PORT/v1/completions" \
  -d "{\"model\":\"$DSV41_SERVED_NAME\",\"prompt\":\"The quick brown fox\",\"max_tokens\":16,\"temperature\":0}")"
set -- $status
echo "smoke: http=$1 first_byte_s=$2 total_s=$3"
if ! python3 - "$MANIFEST_DIR/gate-1.smoke-completion.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
text = r["choices"][0]["text"]
print("smoke text:", repr(text))
sys.exit(0 if text.strip() else 1)
PY
then
  echo "GATE-1 FAILED: smoke completion returned no text" >&2
  exit 1
fi

"$DOCKER" logs "$NAME" > "$LOG" 2>&1 || true
grep -iE 'backend|selected|kv cache|concurrency|cudagraph|cuda graph|compil|dtype|engram|offload|quantiz|marlin|humming|flashinfer|flashmla|deep_gemm|cutlass|triton|using |speculative' \
  "$LOG" > "$MANIFEST_DIR/gate-1.backends.txt" || true
grep -m1 -E 'non-default args|Namespace\(|server_args|ServerArgs' "$LOG" > "$MANIFEST_DIR/gate-1.server-args.txt" || true
grep -iE 'GPU KV cache size|Available KV cache|Maximum concurrency|kv cache' "$LOG" > "$MANIFEST_DIR/gate-1.kv-cache-lines.txt" || true

{
  echo "ready_after_s=$ready_s"
  echo "smoke_http=$1 smoke_first_byte_s=$2 smoke_total_s=$3"
  echo "log=$LOG"
} > "$MANIFEST_DIR/gate-1.summary.txt"

if [[ -z "${KEEP_SERVER:-}" ]]; then
  "$DOCKER" rm -f "$NAME" >/dev/null
  echo "GATE-1 PASSED; container removed"
else
  echo "GATE-1 PASSED; container $NAME kept (manual stop: $DOCKER rm -f $NAME)"
fi
