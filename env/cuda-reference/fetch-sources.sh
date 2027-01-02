#!/usr/bin/env bash
# 按 commit/tag 拉取对照引擎与第三方内核源码，记录解析到的 commit → manifest/sources.lock。
# FlashMLA 不单独克隆：它是 vLLM 树内 vllm/third_party/flashmla，记录其在锁定 commit 下的 git 对象。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env.lock
mkdir -p "$MANIFEST_DIR/raw" "$SOURCES_DIR"
LOCK="$MANIFEST_DIR/sources.lock"

retry() {  # retry <n> cmd...：网络抖动时重试
  local n="$1"; shift
  for ((i = 1; ; i++)); do
    if "$@"; then return 0; fi
    if (( i >= n )); then return 1; fi
    echo "retry $i/$((n - 1)) after failure: $*" >&2
    sleep 10
  done
}

clone_at() {  # name url ref
  local dir="$SOURCES_DIR/$1"
  if [[ -d "$dir/.git" ]]; then
    retry 3 git -C "$dir" fetch -q --depth 1 origin "$3"
  else
    rm -rf "$dir"
    git init -q "$dir"
    git -C "$dir" remote add origin "$2"
    retry 3 git -C "$dir" fetch -q --depth 1 origin "$3"
  fi
  git -C "$dir" checkout -q FETCH_HEAD
  local lic
  lic="$(cd "$dir" && ls LICENSE* COPYING* 2>/dev/null | head -1 || true)"
  printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$(git -C "$dir" rev-parse HEAD)" "${lic:-?}" >> "$LOCK"
  echo "$1 @ $3 -> $(git -C "$dir" rev-parse HEAD)"
}

printf 'name\turl\trequested_ref\tresolved_commit\tlicense_file\n' > "$LOCK"
clone_at vllm        "https://github.com/$VLLM_PROJECT_REPO" "$VLLM_COMMIT"
clone_at mistral.rs  "https://github.com/$MISTRALRS_REPO"    "$MISTRALRS_COMMIT"
clone_at flashinfer  "https://github.com/$FLASHINFER_REPO"   "$FLASHINFER_TAG"
clone_at cutlass     "https://github.com/$CUTLASS_REPO"      "$CUTLASS_TAG"
clone_at deepgemm    "https://github.com/$DEEPGEMM_REPO"     "$DEEPGEMM_REF"
clone_at tilelang    "https://github.com/$TILELANG_REPO"     "$TILELANG_TAG"
clone_at recipes     "https://github.com/$RECIPES_REPO"      "$RECIPES_COMMIT"

flashmla="$(git -C "$SOURCES_DIR/vllm" ls-tree HEAD vllm/third_party/flashmla 2>/dev/null || echo 'missing')"
printf 'vllm/third_party/flashmla\t%s\t%s\t%s\tMIT\n' "inside vllm @ $VLLM_COMMIT" "ls-tree" "$flashmla" >> "$LOCK"
cp "$SOURCES_DIR/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml" "$MANIFEST_DIR/raw/recipes-DeepSeek-V4.1-Flash.yaml" 2>/dev/null \
  || echo "warn: recipe YAML not at expected path" >&2

if git -C "$SOURCES_DIR/mistral.rs" grep -q "DeepseekV41ForCausalLM" "$MISTRALRS_COMMIT" -- '*.rs' 2>/dev/null; then
  echo "mistral.rs registry: contains DeepseekV41ForCausalLM"
else
  echo "mistral.rs registry: no DeepseekV41ForCausalLM (expected per #17)"
fi
echo "wrote $LOCK"
