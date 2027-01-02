# Zealot CUDA 参考环境执行包

对应票据 [准备 CUDA 参考环境、模型 artifact 与对照引擎](https://github.com/0xnicholas/Zealot/issues/25)。票据是 HITL 任务：机器与访问由人提供，本包把票据要求的记录项与两道门禁做成可重复执行的脚本。产物分两层：

- `manifest/`：环境清单与门禁摘要，**入库**，供 #26/#29/#37/#38 直接引用。
- `out/`：vLLM / mistral.rs 全量日志，**不入库**（`.gitignore`），需要时附到票据。

所有锁定值（模型 commit、镜像、第三方内核 commit）只在 `env.lock` 一处；首跑解析出的 digest、revision 写入 `manifest/`，之后脚本一律读 `manifest/`，不重新解析。

## 0. 开机前核对

| 项目 | 要求 | 依据 |
| --- | --- | --- |
| GPU | 4×H200 141GB，同一 NVLink 域（SXM） | #28 |
| 主机内存 | ≥ 1 TB；BIOS/OS 允许锁定数百 GB（`ulimit -l` 不限） | #28；Engram 每 rank 约 23.6 GiB pinned |
| 磁盘 | ≥ 1 TB 空闲 NVMe 放 `/models`，另有 ≥ 50 GB 给 Docker | 权重 510.29 GB + Qwen3-8B 约 16 GB + 镜像 |
| 系统 | Linux x86_64（Ubuntu 22.04/24.04 为准），NVIDIA 驱动满足 vLLM v0.35.0 镜像的 CUDA 要求（镜像拉下来看 `nvidia-smi` 不报 driver 不够即可） | #17 §2.2 |
| 容器 | Docker ≥ 24 + NVIDIA Container Toolkit；非 root 用户在 `docker` 组 | #17 §2.2 |
| 网络 | 可达 Docker Hub、ghcr.io、Hugging Face、GitHub；否则配 `HTTPS_PROXY` / `HF_ENDPOINT` | #13 |
| 凭证 | 模型 MIT 且非 gated，**不需要 HF token**；需安全存放的只有云/SSH 密钥，放仓库外 0600 文件或云密钥服务，只把**位置**写进 resolution | #13 |

把本目录拷到机器上任一路径（下文记 `$KIT`），所有脚本在其目录内运行，不需要安装到系统。

## 1. 执行顺序

```bash
cd "$KIT"
cp env.lock env.local            # 可选：只改 MODEL_ROOT / SOURCES_DIR 等，脚本自动读取，不入库
```

| 步 | 命令 | 前置 | 产物 | 耗时 |
| --- | --- | --- | --- | --- |
| 1 | `./pull-images.sh` | Docker + 驱动可用 | `manifest/image.digests` | 10–30 min |
| 2 | `./collect-facts.sh` | 步 1 | `manifest/facts.json`、`facts.md`、`raw/` | 1 min |
| 3 | `./fetch-sources.sh` | git | `manifest/sources.lock`、`raw/recipes-*.yaml` | 5–15 min |
| 4 | `./fetch-model.sh` | 步 1；磁盘 ≥ 600 GB | `/models/...` 两份快照、`manifest/model-*.sha256sums`、`qwen3-8b.revision` | 数小时 |
| 5 | `./gate-1-loading.sh` | 步 1、4 | `manifest/gate-1.*`、`out/gate-1.server.log` | 加载 ≥ 10 min，上限 3600 s |
| 6 | `./gate-2-topology.sh` | 步 5 通过且容器已停 | `manifest/gate-2.*` | 10 min |
| 7 | `./check-mistralrs.sh` | 步 1、3、4 | `manifest/mistralrs.*` | 10 min |
| 8 | `./collect-facts.sh --verify` | 步 2 已归档 | 漂移报告 | 1 min |
| 9 | `./make-resolution.sh` | 全部 | `manifest/RESOLUTION.md` | 秒级 |

任一步失败即停：脚本非零退出并说明原因；回到本 README 的「失败处理」。

### 步 1 · `pull-images.sh`

拉取 `vllm/vllm-openai:v0.35.0`，校验镜像内 `vllm.__version__ == 0.35.0`；按候选顺序解析 mistral.rs 的 `cuda13x-sm90-0.9.5` tag（第一个存在的胜出）。两个镜像的 `RepoDigests` 写入 `manifest/image.digests`，之后所有脚本以 `repo@sha256:…` 引用镜像，tag 只作可读记录。

如果候选 tag 都不存在，脚本会打印去哪看实际 tag；把正确的加进 `env.lock` 的 `MISTRALRS_IMAGE_CANDIDATES` 再跑。

### 步 2 · `collect-facts.sh`

一条命令采齐票据要求的宿主与容器事实（无 GPU 字段时记 `unavailable`，不会中断）：

- 主机：OS、内核、CPU/Socket/NUMA、内存总量、THP、CPU governor、`ulimit -l`、模型盘剩余空间。
- GPU：每卡名称/显存/UUID/VBIOS/CC、驱动版本与驱动支持的 CUDA 版本、PCIe 代际与宽度（当前/最大）、**完整 PCIe 链路**（GPU 到根复合体每一跳，来自 sysfs）、每卡 NUMA 亲和（`nvidia-smi topo -m`）。
- NVLink：`nvidia-smi topo -m`、`nvlink -s`、`nvlink -c`、`-q -x` 全文进 `raw/`。
- 工具链：rustc/cargo/rustup、gcc/g++/cmake/nvcc（宿主）、python3、Docker 与 runtime、NVIDIA Container Toolkit 版本。
- 容器内：vllm/torch/CUDA/cuDNN/NCCL/transformers/FlashInfer/Triton/TileLang/DeepGEMM 版本、Python、nvcc、`CUDA_VERSION`、`ulimit -l`、vLLM 内置 `git_commit`。

`--verify` 重新采集并与已归档 `facts.json` 比对（忽略内存余量、磁盘剩余等易变项），任何稳定字段漂移即退出码 1——#26 每次跑基线前先跑一遍。

### 步 3 · `fetch-sources.sh`

按 `env.lock` 的 commit/tag 浅克隆到 `$SOURCES_DIR`（默认 `~/zealot-sources`）：vLLM、mistral.rs、FlashInfer、CUTLASS、DeepGEMM（记 `main` 当时 commit）、TileLang、`vllm-project/recipes`。`manifest/sources.lock` 记每个仓库的请求 ref、解析到的 commit 与许可证文件名；FlashMLA 记 vLLM 树内 `vllm/third_party/flashmla` 的 git 对象。同时把官方配方 YAML 复制进 `raw/`，并 `git grep` 核验 mistral.rs 注册表是否含 `DeepseekV41ForCausalLM`（预期：无）。

### 步 4 · `fetch-model.sh`

用 vLLM 镜像内置的 `huggingface_hub` 下载（避免宿主 pip 漂移）：

- `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaa…` → `/models/DeepSeek-V4.1-Flash-1214-1589ebaa`。
- `Qwen/Qwen3-8B` @ `main` 当时 commit → 首次解析写入 `manifest/qwen3-8b.revision`，之后固定。

下载后校验 `.cache/huggingface/download/*.metadata` 的 commit 全部等于锁定值；然后对全部文件做 SHA-256 → `manifest/model-dsv41.sha256sums`，并记清单文件自身的 SHA-256；`config.json`/`tokenizer.json`/`inference/config.json`/`encoding/encoding.py` 等关键哈希单独列在 `model-dsv41.key-hashes.txt`（#28 已确认三个 checkpoint 的 config/tokenizer 哈希相同，这里是实测值）。510 GB 哈希约 10–30 分钟；`SKIP_HASH=1` 可先跳过，但票据关闭前必须补齐。`--target` / `--fixture` 可分开跑。

### 步 5 · `gate-1-loading.sh`（加载门禁）

以 benchmark-methodology §2.4 的非投机基线参数启动 vLLM（去掉 benchmark 专用直方图桶），核心即 #28 要求的 `--tensor-parallel-size 4 --engram-config '{"cpu_offload":true}' --language-model-only --tokenizer-mode deepseek_v41 --kv-cache-dtype fp8`，`VLLM_ENGINE_READY_TIMEOUT_S=3600`，就绪轮询上限同为 3600 s。容器内监听 `0.0.0.0`，端口只发布到宿主 `127.0.0.1:8000`。

通过条件：`/health` 就绪 **且** `/v1/completions` 冒烟（`temperature=0`，16 token）返回非空文本。就绪后自动记录：

- 每卡显存（`gate-1.gpu-memory.csv`）、主机 `MemAvailable`/`Mlocked`（`gate-1.hostmem.txt`）——Engram offload 常驻的直接证据。
- `/v1/models`、冒烟响应与首字节时延。
- 启动日志里的后端选择行（attention / MoE / linear / KV dtype，供 #26/#38 解读基线）、服务端最终生效参数、KV 池行。

`KEEP_SERVER=1` 保留容器手工看日志，看完 `docker rm -f zealot-gate1`。

### 步 6 · `gate-2-topology.sh`（拓扑门禁）

汇总 gate-1 的 KV 池与显存快照为 `gate-2.kv-headroom.md`，并在显存已释放的前提下测 pinned host↔device 拷贝带宽（`engram-bw.py`，4 GiB pinned 缓冲，每卡一次 + 4 卡同时），按 `nvidia-smi topo -m` 的 NUMA 亲和用 `--cpuset-mems/--cpuset-cpus` 绑定；每条记录带 `Cpus_allowed_list`/`Mems_allowed_list` 以证明绑定生效。结果是 Engram offload 读路径的 **memcpy 上限**；随机行 gather 的真实带宽由 #29/#33 的查表路径实测。

脚本只记事实，不预设阈值；可行性由地图裁决。

### 步 7 · `check-mistralrs.sh`

以 digest 启动 mistral.rs 镜像：记录 CLI 路径与 `serve --help`（核对 `--max-model-len` 是否存在）、基础镜像与链接的 CUDA 库；用 Qwen3-8B BF16 夹具在 GPU0 最小启动（benchmark-methodology §2.4 的夹具参数），拉取 `/api-doc/openapi.json` 核验 `ignore_eos` 与 `stream_options.include_usage` 在该二进制中确实存在，打一条 `ignore_eos` 冒烟。

### 步 8 · 复检与汇总

`./collect-facts.sh --verify` 零漂移后，`./make-resolution.sh` 生成 `manifest/RESOLUTION.md`：事实表、digest、commit、模型哈希、两道门禁的命令与摘要。**结论与凭证位置留空，人工填写**后作为 #25 的 resolution comment；`manifest/` 提交回本分支。

## 2. 票据要求 → 产物

| 票据要求 | 产物 |
| --- | --- |
| GPU/显存、主机、驱动、CUDA | `facts.md` 的 `gpu.*`、`host.*`；`raw/nvidia-smi-q.xml` |
| 容器 | `image.digests`；`facts.md` 的 `container.*`（含 CUDA/cuDNN/NCCL 精确版本） |
| Rust/C++ 工具链 | `facts.md` 的 `toolchain.*` |
| PCIe 代际与拓扑、NUMA、主机内存（#33 输入） | `facts.md` 的 `gpu.N.pcie_*`、`gpu.N.topo_*`、`host.numa_*`；`raw/topo-m.txt`、`raw/numactl-H.txt` |
| NVLink 域 | `raw/topo-m.txt`、`raw/nvlink-status.txt` |
| 模型 artifact | `model-dsv41.key-hashes.txt`、`model-dsv41.sha256sums(.sha256)`、`qwen3-8b.revision` |
| vLLM / mistral.rs 获取与运行方式 | `gate-1.command.sh`、`mistralrs.command.sh`、`mistralrs-serve-help.txt`、`mistralrs-openapi.json` |
| vLLM 实际选中后端与 KV dtype | `gate-1.backends.txt`、`gate-1.server-args.txt`、`gate-1.kv-cache-lines.txt` |
| 第三方内核源码 commit | `sources.lock`（FlashInfer、FlashMLA、DeepGEMM、CUTLASS、TileLang） |
| 加载门禁 / 拓扑门禁 | `gate-1.summary.txt` / `gate-2.kv-headroom.md` + `gate-2.engram-bw.jsonl` |
| 访问凭证安全存放位置 | `RESOLUTION.md` 人工填写 |

## 3. 失败处理

- **加载门禁失败**（容器退出、3600 s 未就绪、冒烟无文本）：保留 `out/gate-1.server.log`，把末尾日志与 `facts.md` 附到 #25 评论；**不认领、不关闭票据**，回地图重议（#28：不预定回退拓扑）。
- **拓扑事实不利**（KV 池过小、带宽明显不足）：同样只记录、附数据，交地图裁决。
- **镜像/源码 tag 不存在**：说明上游已变动，把实际值写进 `env.lock` 并在 resolution 记偏差；模型 commit 不可解析则回地图调整目的地（地图 Notes），不自动换模型。
- **网络受限**：`export HF_ENDPOINT=https://hf-mirror.com` 或 ModelScope 同名仓库手工下载到 `DSV41_DIR`，再跑 `fetch-model.sh` 只做校验与哈希（需自行保证文件与 commit 一致，`verify_revision` 会检查 `.cache/huggingface/download` 元数据，缺元数据时跳过并在 resolution 注明）。

## 4. 假设与限制

- 以 Docker 为容器运行时；Apptainer 环境需把脚本里的 `docker run` 换成等价 `apptainer exec`，并把 `DOCKER` 指向包装脚本。
- vLLM 启动参数以 `vllm-project/recipes` 与 benchmark-methodology 为一手来源；容器 digest 锁定后如 `vllm serve --help` 显示某参数拼写不同，以容器内 help 为准，并把偏差记入 resolution。
- `engram-bw.py` 只测连续拷贝上限，不代表 Engram 随机行查表带宽。
- `collect-facts.sh` 的宿主 `nvcc`、Rust 等字段在未安装时记 `unavailable`，不影响门禁；Zealot 自身的工具链组合（CUDA 12.9 / 13.4 路线）由 #16/#23 决定后再装并复采。
