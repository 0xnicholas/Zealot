#!/usr/bin/env bash
# 拉取 vLLM 与 mistral.rs 固定镜像，解析 RepoDigest → manifest/image.digests（其余脚本一律以 digest 引用）。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env.lock
mkdir -p "$MANIFEST_DIR"

digest_of() { "$DOCKER" inspect --format '{{index .RepoDigests 0}}' "$1"; }
ref_exists() {
  if "$DOCKER" buildx imagetools inspect "$1" >/dev/null 2>&1; then return 0; fi
  "$DOCKER" manifest inspect "$1" >/dev/null 2>&1
}

echo "==> $VLLM_IMAGE"
"$DOCKER" pull "$VLLM_IMAGE"
VLLM_DIGEST="$(digest_of "$VLLM_IMAGE")"
reported="$("$DOCKER" run --rm --entrypoint python3 "$VLLM_DIGEST" -c 'import vllm; print(vllm.__version__)' 2>/dev/null | tail -1)"
[[ "$reported" == "$VLLM_VERSION" ]] || { echo "image reports vllm $reported, expected $VLLM_VERSION" >&2; exit 1; }

MISTRALRS_PICKED=""
for c in "${MISTRALRS_IMAGE_CANDIDATES[@]}"; do
  if ref_exists "$c"; then MISTRALRS_PICKED="$c"; break; fi
done
if [[ -z "$MISTRALRS_PICKED" ]]; then
  echo "no mistral.rs candidate tag resolved; check the tags published for v$MISTRALRS_VERSION at" >&2
  echo "  https://ghcr.io/ericlbuehler/mistral.rs (or: crane ls ghcr.io/ericlbuehler/mistral.rs)," >&2
  echo "add the cuda13x-sm90 tag to MISTRALRS_IMAGE_CANDIDATES in env.lock, then rerun." >&2
  printf '  tried: %s\n' "${MISTRALRS_IMAGE_CANDIDATES[@]}" >&2
  exit 1
fi
echo "==> $MISTRALRS_PICKED"
"$DOCKER" pull "$MISTRALRS_PICKED"
MISTRALRS_DIGEST="$(digest_of "$MISTRALRS_PICKED")"

cat > "$MANIFEST_DIR/image.digests" <<EOF
# 由 pull-images.sh 生成；以 digest 引用镜像，tag 仅作可读记录
VLLM_IMAGE_TAG='$VLLM_IMAGE'
VLLM_IMAGE_REF='$VLLM_DIGEST'
MISTRALRS_IMAGE_TAG='$MISTRALRS_PICKED'
MISTRALRS_IMAGE_REF='$MISTRALRS_DIGEST'
EOF
cat "$MANIFEST_DIR/image.digests"
