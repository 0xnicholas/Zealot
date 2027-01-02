#!/usr/bin/env bash
# 核验 mistral.rs v0.9.5 的获取与运行方式（辅助夹具，仅 Qwen3-8B BF16）：
#   镜像内 CLI 与 help、OpenAPI 是否含 ignore_eos / stream_options.include_usage、
#   源码注册表是否含 DeepseekV41ForCausalLM、夹具模型最小启动与冒烟。
# 产物：manifest/mistralrs.*；KEEP_SERVER=1 保留容器。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env.lock
[[ -f "$MANIFEST_DIR/image.digests" ]] || { echo "run pull-images.sh first (no $MANIFEST_DIR/image.digests)" >&2; exit 2; }
source "$MANIFEST_DIR/image.digests"
MREF="$MISTRALRS_IMAGE_REF"
FACTS="$MANIFEST_DIR/mistralrs.facts"
NAME="zealot-mistralrs"
mkdir -p "$MANIFEST_DIR" "$OUT_DIR"
: > "$FACTS"

sh_in_img() { "$DOCKER" run --rm --entrypoint bash "$MREF" -c "$1"; }

BIN="$(sh_in_img 'command -v mistralrs || command -v mistralrs-run' | tail -1)"
[[ -n "$BIN" ]] || { echo "no mistralrs / mistralrs-run binary in $MREF" >&2; exit 1; }
echo "binary=$BIN" >> "$FACTS"
sh_in_img 'grep -E "^(NAME|VERSION)=" /etc/os-release; ls -d /usr/local/cuda* 2>/dev/null | head -3; ldd '"$BIN"' 2>/dev/null | grep -ciE "libcudart|libnccl|libcudnn" | sed "s/^/cuda_linked_libs=/"' >> "$FACTS" 2>/dev/null || true

HELP="$MANIFEST_DIR/mistralrs-serve-help.txt"
if sh_in_img "$BIN serve --help" > "$HELP" 2>&1; then
  SUBCMD="serve"
else
  sh_in_img "$BIN --help" > "$HELP" 2>&1 || true
  SUBCMD=""
fi
echo "serve_subcommand=${SUBCMD:-none}" >> "$FACTS"
HAS_LEN=no
if grep -q -- '--max-model-len' "$HELP"; then HAS_LEN=yes; fi
echo "has_max_model_len=$HAS_LEN" >> "$FACTS"
echo "openapi_note=见 manifest/mistralrs-openapi.json（运行后拉取）" >> "$FACTS"

if [[ -d "$SOURCES_DIR/mistral.rs/.git" ]]; then
  if git -C "$SOURCES_DIR/mistral.rs" grep -n "DeepseekV41ForCausalLM" "$MISTRALRS_COMMIT" -- '*.rs' > "$MANIFEST_DIR/mistralrs-dsv41-registry.txt" 2>/dev/null; then
    echo "registry_has_DeepseekV41ForCausalLM=yes" >> "$FACTS"
  else
    echo "registry_has_DeepseekV41ForCausalLM=no" >> "$FACTS"
  fi
else
  echo "registry_has_DeepseekV41ForCausalLM=unknown(sources not cloned)" >> "$FACTS"
fi

[[ -d "$QWEN3_8B_DIR" ]] || { echo "fixture missing: $QWEN3_8B_DIR (run fetch-model.sh --fixture)" >&2; exit 2; }
rev="$(cat "$MANIFEST_DIR/qwen3-8b.revision" 2>/dev/null || echo unknown)"
ARGS=(--port 1234 -m "$QWEN3_8B_DIR" --dtype bf16 --paged-attn on --pa-cache-type auto --gpu-memory-utilization 0.90)
if [[ "$HAS_LEN" == "yes" ]]; then ARGS+=(--max-model-len 65536); fi
ARGS+=(--pa-block-size 32)
printf '%q ' "$DOCKER" run -d --name "$NAME" --gpus '"device=0"' --ipc=host --ulimit memlock=-1 \
  -v "$QWEN3_8B_DIR:$QWEN3_8B_DIR:ro" -p "127.0.0.1:$MISTRALRS_PORT:1234" --entrypoint bash "$MREF" -c \
  "exec $BIN ${SUBCMD:+$SUBCMD }$(printf '%q ' "${ARGS[@]}")" > "$MANIFEST_DIR/mistralrs.command.sh"
echo >> "$MANIFEST_DIR/mistralrs.command.sh"

"$DOCKER" rm -f "$NAME" >/dev/null 2>&1 || true
"$DOCKER" run -d --name "$NAME" --gpus '"device=0"' --ipc=host --ulimit memlock=-1 \
  -v "$QWEN3_8B_DIR:$QWEN3_8B_DIR:ro" -p "127.0.0.1:$MISTRALRS_PORT:1234" \
  --entrypoint bash "$MREF" -c "exec $BIN ${SUBCMD:+$SUBCMD }$(printf '%q ' "${ARGS[@]}")" > /dev/null
echo "started $NAME on GPU0; waiting up to ${MISTRALRS_READY_TIMEOUT_S}s"

start=$(date +%s)
deadline=$((start + MISTRALRS_READY_TIMEOUT_S))
while ! curl -sf --max-time 5 "http://127.0.0.1:$MISTRALRS_PORT/v1/models" >/dev/null 2>&1; do
  if [[ "$("$DOCKER" inspect -f '{{.State.Running}}' "$NAME")" != "true" ]]; then
    echo "mistral.rs exited during load:" >&2; "$DOCKER" logs --tail 80 "$NAME" >&2 || true; exit 1
  fi
  if (( $(date +%s) > deadline )); then echo "mistral.rs not ready after ${MISTRALRS_READY_TIMEOUT_S}s" >&2; exit 1; fi
  sleep 10
done
echo "fixture_ready_after_s=$(( $(date +%s) - start )) fixture_revision=$rev" >> "$FACTS"

curl -sf "http://127.0.0.1:$MISTRALRS_PORT/api-doc/openapi.json" > "$MANIFEST_DIR/mistralrs-openapi.json"
python3 - "$MANIFEST_DIR/mistralrs-openapi.json" >> "$FACTS" <<'PY'
import json, sys
spec = json.load(open(sys.argv[1]))
text = json.dumps(spec)
print(f"openapi_has_ignore_eos={'ignore_eos' in text}")
print(f"openapi_has_stream_options_include_usage={'include_usage' in text and 'stream_options' in text}")
print(f"openapi_title={spec.get('info', {}).get('title')} version={spec.get('info', {}).get('version')}")
PY
curl -s "http://127.0.0.1:$MISTRALRS_PORT/v1/models" > "$MANIFEST_DIR/mistralrs-models.json"
curl -s -o "$MANIFEST_DIR/mistralrs-smoke-completion.json" -w 'smoke_http=%{http_code} smoke_total_s=%{time_total}\n' \
  -H 'content-type: application/json' "http://127.0.0.1:$MISTRALRS_PORT/v1/completions" \
  -d "{\"model\":\"$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["data"][0]["id"])' "$MANIFEST_DIR/mistralrs-models.json")\",\"prompt\":\"The quick brown fox\",\"max_tokens\":16,\"temperature\":0,\"ignore_eos\":true}" >> "$FACTS"
"$DOCKER" logs "$NAME" > "$OUT_DIR/mistralrs.server.log" 2>&1 || true

if [[ -z "${KEEP_SERVER:-}" ]]; then "$DOCKER" rm -f "$NAME" >/dev/null; fi
cat "$FACTS"
