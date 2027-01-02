#!/usr/bin/env bash
# 把 manifest/ 汇总为票据 resolution 草稿：manifest/RESOLUTION.md（结论与凭证位置留空，人工填写）。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env.lock
M="$MANIFEST_DIR"

sec() { printf '\n## %s\n\n' "$1"; }
fenced() { echo '```'; file "$1"; echo '```'; echo; }
file() { if [[ -s "$M/$1" ]]; then cat "$M/$1"; else echo "_(missing: $1)_"; fi; }

{
  echo "# Resolution 草稿 — [准备 CUDA 参考环境、模型 artifact 与对照引擎](https://github.com/0xnicholas/Zealot/issues/25)"
  echo
  echo "生成：$(date -u +%Y-%m-%dT%H:%M:%SZ)；环境 ID \`$ZEALOT_ENV_ID\`；采集脚本 \`env/cuda-reference\` @ \`$(git rev-parse --short HEAD 2>/dev/null || echo uncommitted)\`"
  sec "结论（人工填写）"
  echo "- 加载门禁（vLLM v0.35.0 加载 \`-1214\` @ \`1589ebaa…\`）：通过 / 失败，原因："
  echo "- 拓扑门禁（4×H200 TP=4 + Engram \`cpu_offload\`：KV 余量、offload 带宽）：可行 / 不可行，依据："
  echo "- vLLM 实际选中后端（attention / MoE / linear / KV dtype）：从 gate-1.backends.txt 摘录："
  echo "- 访问凭证安全存放位置（只写位置）："
  echo "- 与锁定值的偏差（镜像 tag、驱动、工具链等）："
  sec "环境事实"
  file facts.md
  sec "镜像 digest"
  fenced image.digests
  sec "源码 commit 与许可证文件"
  fenced sources.lock
  sec "模型快照"
  echo "目标模型 \`$DSV41_REPO\` @ \`$DSV41_COMMIT\` → \`$DSV41_DIR\`；关键文件 SHA-256："
  echo
  fenced model-dsv41.key-hashes.txt
  echo "全量清单 \`model-dsv41.sha256sums\` 的 SHA-256：\`$(cat "$M/model-dsv41.sha256sums.sha256" 2>/dev/null || echo missing)\`"
  echo
  echo "夹具 \`$QWEN3_8B_REPO\` @ \`$(cat "$M/qwen3-8b.revision" 2>/dev/null || echo missing)\` → \`$QWEN3_8B_DIR\`；清单 SHA-256：\`$(cat "$M/model-qwen3-8b.sha256sums.sha256" 2>/dev/null || echo missing)\`"
  sec "门禁 1：加载"
  file gate-1.summary.txt
  echo
  echo "启动命令（宿主侧）："
  echo
  fenced gate-1.command.sh
  echo "服务端最终生效参数："
  echo
  fenced gate-1.server-args.txt
  echo "后端选择相关日志行（人工摘录到结论）："
  echo
  fenced gate-1.backends.txt
  sec "门禁 2：拓扑"
  file gate-2.kv-headroom.md
  echo "pinned host<->device 带宽（JSONL，sequential = 单卡逐个，concurrent = 4 卡同时）："
  echo
  fenced gate-2.engram-bw.jsonl
  sec "mistral.rs 获取与运行方式"
  file mistralrs.facts
  echo
  fenced mistralrs.command.sh
  echo "原始日志：\`out/\`（不入库）。"
} > "$M/RESOLUTION.md"
echo "wrote $M/RESOLUTION.md"
