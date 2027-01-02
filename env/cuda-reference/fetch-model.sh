#!/usr/bin/env bash
# 下载锁定 revision 的模型快照到本地路径，校验 revision，生成 SHA-256 清单。
#   fetch-model.sh            目标模型 + Qwen3-8B 夹具
#   fetch-model.sh --target   仅目标模型（约 510 GB）
#   fetch-model.sh --fixture  仅夹具（约 16 GB）
#   SKIP_HASH=1               跳过 SHA-256（后续需补跑 hash）
# 用 vLLM 镜像内置的 huggingface_hub 下载，避免宿主 pip 版本漂移；HF_ENDPOINT 可用环境变量覆盖。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env.lock
if [[ -f "$MANIFEST_DIR/image.digests" ]]; then source "$MANIFEST_DIR/image.digests"; fi
VLLM_REF="${VLLM_IMAGE_REF:-$VLLM_IMAGE}"
what="${1:-all}"
mkdir -p "$MANIFEST_DIR" "$MODEL_ROOT"

snapshot() {  # repo revision dest
  echo "==> $1 @ $2 -> $3"
  "$DOCKER" run --rm -i -v "$MODEL_ROOT:$MODEL_ROOT" -e HF_ENDPOINT -e HF_HUB_ENABLE_HF_TRANSFER \
    --entrypoint python3 "$VLLM_REF" - "$1" "$2" "$3" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, rev, dest = sys.argv[1:4]
print(snapshot_download(repo_id=repo, revision=rev, local_dir=dest))
PY
}

hub_sha() {  # repo → 解析 main 当前 commit
  "$DOCKER" run --rm -i -e HF_ENDPOINT --entrypoint python3 "$VLLM_REF" - "$1" <<'PY'
import sys
from huggingface_hub import HfApi
print(HfApi().model_info(sys.argv[1]).sha)
PY
}

verify_revision() {  # dir revision
  local bad
  bad="$(find "$1/.cache/huggingface/download" -name '*.metadata' -exec awk -v r="$2" 'NR==1 && $1!=r {print FILENAME": "$1}' {} + 2>/dev/null | head -3 || true)"
  [[ -z "$bad" ]] || { echo "revision mismatch under $1:" >&2; echo "$bad" >&2; exit 1; }
  echo "revision ok: $1 @ $2"
}

hash_dir() {  # dir sums_out
  (cd "$1" && find . -type f ! -path './.cache/*' -print0 | sort -z | xargs -0 sha256sum) > "$2"
  sha256sum "$2" | awk '{print $1}' > "$2.sha256"
}

need_space() {  # bytes dir
  local free
  free="$(df -B1 --output=avail "$2" | tail -1 | tr -d ' ')"
  if (( free < $1 )); then echo "warn: only $((free / 1000000000)) GB free under $2, need ~$(($1 / 1000000000)) GB" >&2; fi
}

if [[ "$what" == "all" || "$what" == "--target" ]]; then
  need_space 600000000000 "$MODEL_ROOT"
  snapshot "$DSV41_REPO" "$DSV41_COMMIT" "$DSV41_DIR"
  verify_revision "$DSV41_DIR" "$DSV41_COMMIT"
  if [[ -z "${SKIP_HASH:-}" ]]; then
    echo "==> SHA-256 (510 GB，约 10–30 分钟)"
    hash_dir "$DSV41_DIR" "$MANIFEST_DIR/model-dsv41.sha256sums"
    grep -E ' \./(config\.json|tokenizer\.json|tokenizer_config\.json|inference/config\.json|inference/model\.py|encoding/encoding\.py)$' \
      "$MANIFEST_DIR/model-dsv41.sha256sums" > "$MANIFEST_DIR/model-dsv41.key-hashes.txt" || true
  fi
fi

if [[ "$what" == "all" || "$what" == "--fixture" ]]; then
  rev_file="$MANIFEST_DIR/qwen3-8b.revision"
  if [[ -s "$rev_file" ]]; then qrev="$(cat "$rev_file")"; else qrev="$(hub_sha "$QWEN3_8B_REPO")"; echo "$qrev" > "$rev_file"; fi
  snapshot "$QWEN3_8B_REPO" "$qrev" "$QWEN3_8B_DIR"
  verify_revision "$QWEN3_8B_DIR" "$qrev"
  if [[ -z "${SKIP_HASH:-}" ]]; then
    hash_dir "$QWEN3_8B_DIR" "$MANIFEST_DIR/model-qwen3-8b.sha256sums"
  fi
fi
echo "done"
