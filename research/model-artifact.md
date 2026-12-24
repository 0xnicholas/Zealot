# DeepSeek-V4.1-Flash 官方模型 artifact 与支持前提核验报告

研究日期：2026-12-24
研究分支：`research/model-artifact`
源票据：[Zealot #13 核验 DeepSeek-V4.1-Flash 官方模型 artifact 与支持前提](https://github.com/0xnicholas/Zealot/issues/13)
关联地图：[Zealot #12](https://github.com/0xnicholas/Zealot/issues/12)（本地图仅作规划参考，本研究不修改地图正文）
研究技能约定：所有关键结论回溯到一手来源（模型发布方 DeepSeek 的官方仓库/模型卡/配置/源码/API 文档/官方 GitHub 仓库），引擎与硬件厂商资料单独标注为对应引擎/厂商的官方一手配方，不混同为模型发布方承诺。

## 证据分级约定

- **[官方验证]**：DeepSeek 官方 Hugging Face / ModelScope 组织（`deepseek-ai`）下的模型仓库文件（`config.json`、`README.md`、`LICENSE`、safetensors 头部、`inference/*`、`encoding/*`）、DeepSeek 官方 API 文档与更新日志、DeepSeek 官方 GitHub 仓库（`DeepInfer`、`deepseek-recipe`）。
- **[引擎/厂商官方配方]**：vLLM 官方 `vllm-project/recipes` 仓库配方、NVIDIA Dynamo 官方文档。这些是相应引擎或硬件厂商的一手资料，代表该引擎/厂商的实现与测试条件，不等同于 DeepSeek 模型发布方的官方支持范围。
- **[推断]**：由上述官方事实推导的算术或工程结论（如最低卡数、显存账面估算），未经本研究在硬件上实测。

## 取证方法与可复核性说明

1. 本研究所有事实核验日期为 **2026-12-24**。本机直连 `huggingface.co` 超时，因此 HF 元数据与文件字节通过镜像 `https://hf-mirror.com` 按**精确的 HF commit SHA**（`resolve/<commit_sha>/<path>`）读取；同时对每个 checkpoint 的 15 个核心文件（`config.json`、`tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`、`LICENSE`、`README.md`、`inference/*` 等）逐一计算 SHA-256，与 ModelScope 官方 `deepseek-ai` 同名仓库文件列表给出的 SHA-256 交叉比对，**全部一致**（唯一例外是 `-1214` 的 `README.md`：ModelScope 版本仅在 YAML front-matter 多了 `base_model: [""]` 字段及末尾空行，正文完全相同）。
2. 权重参数量与精度分布**未下载 510 GB 权重本体**，而是对 ModelScope 上全部 **48 个 safetensors 分片**发起 HTTP `Range` 请求读取分片头部 JSON（含每个张量的 `dtype`、`shape`、`data_offsets`），累加得到精确张量数、逻辑元素数与字节数；并用 `model.safetensors.index.json` 的 `total_size` 核对总字节。
3. 报告中的 Hugging Face 链接均使用规范域名 `https://huggingface.co/...` 并固定到 commit SHA；ModelScope 官方镜像链接同时给出。
4. 本研究**未执行完整权重前向或 GPU 实测**；所有运行时吞吐/显存引用均标明其原始出处与测量条件。

---

## 结论摘要

**核验结论：DeepSeek-V4.1-Flash 存在可公开获取、可合法商用（MIT、非 gated）的官方模型 artifact，模型名称与发布方可核实。** 但地图 #12 当前目的地中的若干支持前提与该模型官方 artifact 的物理和架构事实存在**硬性冲突**，按地图既定规则（“模型 artifact 无法核实时，返回地图调整目的地，不自动替换模型”；此处 artifact 本身可核实，冲突出在**单设备与执行路径前提**上），应返回地图调整目的地，**本研究不自动选择或替换任何模型**。

### 核心结论一览

| 核验项 | 核验结果 | 证据等级 |
| --- | --- | --- |
| 官方模型名称 | `DeepSeek-V4.1-Flash`（初始版，2026-09-10 发布）；后续官方权重更新为 `DeepSeek-V4.1-Flash-1017`（2026-10-17）与 `DeepSeek-V4.1-Flash-1214`（2026-12-14） | [官方验证] |
| 发布方 | DeepSeek-AI（HF / ModelScope 组织均为 `deepseek-ai`，GitHub 组织 `deepseek-ai`） | [官方验证] |
| API 模型名 ≠ 权重仓库名 | 官方 API `model` 参数只接受 `deepseek-flash`（自 2026-12-14 起由 **DeepSeek-V4.1-Flash-1214** 服务）或 `deepseek-v4-pro`；不能把 HF 仓库名 `DeepSeek-V4.1-Flash` 直接当作官方 API model ID | [官方验证] |
| 权重位置 | HF：`deepseek-ai/DeepSeek-V4.1-Flash`、`...-1017`、`...-1214`；ModelScope 官方同名仓库亦可直接下载；safetensors 格式，48 个分片，96,085 个张量 | [官方验证] |
| Tokenizer / Prompt 编码 | `tokenizer.json`（BPE，`PreTrainedTokenizerFast`）+ `tokenizer_config.json`；**权威 prompt 编码是 `encoding/encoding.py` 与官方 Rust 库 `deepseek-recipe`**，仓库虽含 `chat_template.jinja` 但官方明确“仅供参考、以 `encoding` 为准”，vLLM 也不走 Jinja 而用 `--tokenizer-mode deepseek_v41` | [官方验证] |
| 许可证 | **MIT License**（模型权重与仓库均为 MIT），`gated: false`，公开免审批下载，允许商用/修改/分发 | [官方验证] |
| 架构（Dense/MoE） | **MoE**（非 Dense）：每 MoE 层 384 个 routed expert + 1 个 shared expert、每 token 激活 6 个 routed expert；40 层 CED（Causal Encoder-Decoder，20 层 encoder + 20 层 decoder）；552B backbone 参数（另有 196B 级 Engram 嵌入表参数），prefill 激活 8B/token、decode 激活 16B/token | [官方验证] |
| 模态 | **原生多模态**：图像 + 文本输入（`image-text-to-text`），自回归生成文本；含 32 层 DeepSeek-ViT 视觉编码器与 aligner（约 0.97 GB BF16 权重） | [官方验证] |
| 精度格式 | **混合量化精度，不是纯 FP8**：非专家 Linear 为 FP8 E4M3（32×32 块、UE8M0/E8M0 scale、动态 FP8 激活）；routed expert 权重为 **FP4 E2M1**（打包成 `I8` 存储，每 32 元素一个 `F8_E8M0` scale）；部分张量 BF16 / F32。`config.json` 同时有 `"dtype": "bfloat16"` 与 `quantization_config` | [官方验证] |
| 上下文长度 | `max_position_embeddings = 1,048,576`（1M，2^20），YaRN 从原始 65,536 扩展 16 倍；官方 API 上下文 1M、最大输出 384K（393,216 tokens） | [官方验证] |
| 采样参数 | 仓库**无 `generation_config.json`**；模型卡推荐 `temperature=1.0`、`top_p=0.95` 或 `1.0`、建议 `max_tokens ≥ 256K`；官方 API 默认 `temperature=1`、thinking 模式 `top_p` 默认 1.0 且低于 0.95 按 0.95 处理、非 thinking 模式 `top_p` 固定 1.0，`max_tokens` 默认 8K（非思考）/ 64K（思考）/ 128K（`reasoning_effort=max`） | [官方验证] |
| 运行时要求 | 官方参考实现：`torch>=2.10.0` + `tilelang==0.1.12`，`torchrun` 默认 `MP=8`；DeepInfer：仅支持 **NVIDIA SM100**（Blackwell）与**昇腾 950**（aarch64），CUDA ≥ 13.2 / CANN 9.3 / Python 3.12 / GCC ≥ 13；vLLM：最低 `0.31.0`（0.30.0 起引入架构），官方 `vram_minimum_gb: 614`，实测最小 NVIDIA 节点为 **8×H100 80GB**（需 Engram CPU offload + TP8 等限制）或 **8×H200 141GB / 8×B200** | [官方验证] + [引擎/厂商官方配方] |

### 对地图 #12 最关键的四个冲突（需地图决策，不自动换模型）

1. **“单 CUDA 设备端到端推理 / 先跑通单机单卡再评估 TP”物理上不成立 [推断，基于官方字节数]**：
   - checkpoint 索引记录张量总字节 `total_size = 510,286,023,000` B（**510.29 GB / 475.24 GiB**，48 分片文件总大小 510.297 GB）。
   - 其中两层 Engram 嵌入表（`engram.embed.weight` + `scale`）占 **202.76 GB**（权重本体 196.61 GB ≈ 183.12 GiB）；即使像 DeepInfer / vLLM 那样把 Engram 表放到主机内存（UVA/RDMA/CPU offload），**非 Engram 权重 + scale 仍有 307.53 GB（286.42 GiB）**，若跳过视觉编码器仍约 **306.56 GB**。这一数字已超过任何单张 NVIDIA 数据中心 GPU 的 HBM（H100 80 GB、H200 141 GB 均远小于它）。
   - 各官方/厂商实际配置起点均远高于单卡：DeepSeek 自带参考推理默认 `MP=8`；vLLM 官方配方 `vram_minimum_gb: 614`、最小已验证 NVIDIA 节点 **8×H100 80GB**（TP8 + Engram CPU offload + 限制 `max-num-batched-tokens=4096` 等），H200 官方 TP 默认 **4**（在 8×141 GB 节点上跑 TP4 副本 + Engram offload），NVIDIA Dynamo 官方 H200/B200/GB200 配方均为 **8 卡（两个 TP4 或 1P1D 各 TP4）**；DeepSeek DeepInfer 官方支持硬件甚至**只列 SM100（Blackwell）与昇腾 950**，生产推荐 prefill EP2–8、decode EP64–128（TP/CP 当前不用）。
   - 地图需把“单 CUDA 设备”阶段调整为**单节点多卡（例如 8×H200 或 8×B200/GB200，或至少 TP4 级多卡 + Engram 主机内存 offload）**，或者由地图明确重议首发模型/参考环境；地图已允许“Dense 模型可作内部测试夹具，不因此成为正式首发模型”，但本研究不替地图选定替代模型。
2. **执行路径不是常规 decoder-only MoE，算子与 KV 管理复杂度远超标准架构 [官方验证]**：
   - CED 非对称结构（prefill 8B 激活 vs decode 16B 激活；decoder 全局 KV 由 encoder 最终 hidden state 投影而来）+ CSA2（Full / Reindex / Reuse 三种层模式、跨层共享 KV 与索引、层次化稀疏索引器 `index_topk=512`、候选块 `2048×8`）+ SWA（`sliding_window=128`）与 **SWA Bounded Replay** + FP4 主 KV 设计（E2M1 + 每 16 通道 E4M3 scale，模型卡称全局 KV 约 **890 B/token**）+ Single-Pass mHC（`hc_mult=4`）+ **Engram** n-gram 哈希查表（第 1、14 层，约 196B 参数表）+ **DSpark** 投机解码（3 个 nextn 层、`dspark_block_size=5`、Markov rank 256）。
   - 注意：模型卡写“FP4 主 KV”，但 vLLM 官方 NVIDIA 配方实际设置 `kv_cache_dtype` 为 `fp8` 或 `fp8_ds_mla`（indexer KV 用 `mxfp4`）。KV cache 精度与布局必须以目标引擎实现核对，不能假定“按 FP4 890 B/token 直接分配即可”。
   - vLLM 官方配方明确注释 **`DeepseekV41ForCausalLM` 不支持 `torch.compile`**（在 ROCm 注释处说明），并需专用稀疏注意力后端（如 `FLASHMLA_MEGA_ATTN_DSV41` / `FLASHINFER_MLA_SPARSE_DSV41`）、专用 MoE 后端（`deep_gemm_mega_moe` 或 `flashinfer_cutlass`）与 `--tokenizer-mode deepseek_v41`。
3. **多模态 artifact 与地图“多模态 Out of scope、首版 OpenAI 兼容文本生成”需要对齐 [官方验证]**：
   - 模型原生 `image-text-to-text`。文本-only Serving 在工程上有官方/厂商先例：vLLM 配方提供 `text_only` 特性（`--language-model-only`），跳过视觉编码器加载以释放 VRAM（视觉 + aligner 权重仅 ~0.97 GB，省显存意义有限，主要是省去视觉前向与图片预处理链路）；NVIDIA Dynamo 官方配方也明确以 `deepseek_v41` reasoning/tool parser 提供文本服务。
   - 因此 Zealot 首发可以坚持“只做文本生成、拒绝图片输入”，但应明确：(a) 权重加载是否跳过视觉塔；(b) prompt 编码与 tokenizer 模式必须实现 V4.1 规范（含 thinking / non-thinking 特殊 token 后缀与 DSML 工具标签），不能拿通用 HF chat template 凑合；(c) 支持矩阵里写清“仅文本输入，不支持图片输入”属于引擎范围裁剪而非模型能力不足。
4. **采样语义与“无损解码”门禁存在特殊风险 [官方验证 + 推断]**：
   - 模型默认开启 thinking，且有连续数值 `reasoning_effort`（1–100；字符串别名 `low=50, high=75, max=100`，默认 `high`）作为 prompt 前缀参与渲染，采样参数与 thinking 模式强耦合（如官方 API thinking 模式下 `temperature` 无效、`top_p < 0.95` 被抬到 0.95、非 thinking 模式 `top_p` 固定 1.0）。Zealot 若追求与官方对照或 vLLM 基线“无损解码”一致，必须先固定 thinking 开关、`reasoning_effort`、`temperature`、`top_p` 和 prompt 编码实现。
   - DSpark 投机解码默认参数（如 vLLM 配方的 `draft_sample_method: "probabilistic"`、`rejection_sample_method: "block"`，块大小 5、3 个 nextn 层）在 `temperature > 0` 下是否严格满足 Zealot 的“无损解码”定义，需要独立数学与实测核验，不能默认投机解码“天然无损”。
   - 地图列出的候选硬目标（Prefill 8K 1940 TPS、TTFT 200→153 ms、单流无损代码解码 74.1 TPS、8 并发 215.7 TPS）来源与测量条件不在本票范围内，但参照 NVIDIA Dynamo 官方配方在 8×H200 / 8×B200 上 64K 输入 / 400 输出、高并发下测得的 **P50 单用户输出 50.63–82.12 tok/s**（vLLM），74.1 TPS 单流解码目标对该模型并非显然可达，必须由单独的性能基线票据溯源确认（是否在特定单用户低并发 + DSpark 下测得、对应哪代硬件）。

---

## 1. 官方名称、发布方、checkpoint 版本与 artifact 位置

### 1.1 官方命名与时间线 [官方验证]

- 发布方：DeepSeek-AI。官方模型托管在 Hugging Face 组织 `deepseek-ai`（`https://huggingface.co/deepseek-ai`）和 ModelScope 官方组织 `deepseek-ai`（DeepInfer 官方 README 明确给出 ModelScope 下载方式作为官方替代渠道，见 [DeepInfer README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md)）。
- 官方 API 更新日志 [Updates](https://api-docs.deepseek.com/updates) 明确记录：
  - **2026-09-10**：正式发布 `DeepSeek-V4.1-Flash`（新闻稿：[Introducing DeepSeek-V4.1-Flash](https://www.deepseek.com/en/news/deepseek-v4-1-flash/)）。API 调用名改为 **`deepseek-flash`**；旧名 `deepseek-v4-flash` 与 `deepseek-v4-flash-vision-exp` 对应模型已退役，仅保留请求路由到 V4.1 Flash。
  - **2026-10-17**：发布 `DeepSeek-V4.1-Flash-1017`，Web/App/API 同步更新，API 调用名仍为 `deepseek-flash`。
  - **2026-12-14**：发布 `DeepSeek-V4.1-Flash-1214`，Web/App/API 同步更新，官方 API `deepseek-flash` 自当日起服务 **DeepSeek-V4.1-Flash-1214**（另见 [Models & Pricing](https://api-docs.deepseek.com/quick_start/pricing) 中 `MODEL VERSION: DeepSeek-V4.1-Flash-1214`）。

### 1.2 三个官方权重仓库与固定 commit SHA [官方验证]

| HF 官方仓库名 | 角色 | HF commit SHA（本报告核验版本） | HF `lastModified` (UTC) | `gated` / `license` / `pipeline_tag` | ModelScope 官方镜像 |
| --- | --- | --- | --- | --- | --- |
| [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | 初始发布 checkpoint（常被标作 0909） | [`314113f8a7dadb388215396ba5fbee2c610a04d6`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6) | 2026-10-16T09:27:28Z | `False` / `mit` / `image-text-to-text` | [ModelScope 同名仓库](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash) |
| [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | 1017 权重更新；DeepInfer 默认下载与 vLLM 官方配方默认变体均指向它 | [`08c8657f02291e11b6f6b63e0e16014f8e748518`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) | 2026-11-10T02:22:56Z | `False` / `mit` / `image-text-to-text` | [ModelScope 同名仓库](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017) |
| [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 1214 权重更新；当前官方 API `deepseek-flash` 实际服务版本 | [`1589ebaad349c28fa53ee02584ff0b48c1728522`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) | 2026-12-14T15:00:11Z | `False` / `mit` / `image-text-to-text` | [ModelScope 同名仓库](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214) |

三个仓库的 `config.json`、`tokenizer.json`、`tokenizer_config.json`、`inference/config.json`、`inference/requirements.txt` **SHA-256 完全相同**，即模型结构、词表与推理配置一致，差异在训练权重本身及 `chat_template.jinja` / `README.md` 等文档编码文件（三个 `chat_template.jinja` 的 SHA-256 互不相同，见第 8 节）。

**对 Zealot 的命名纪律要求**：
- “DeepSeek-V4.1-Flash” 既可指整个模型系列，也是初始 checkpoint 的精确仓库名。Zealot 的支持矩阵、性能基线与性能验收矩阵必须写**精确仓库名 + commit SHA**（例如 `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589eba...`），不能写裸系列名，否则基线权重与线上对照会发生静默漂移。
- 若与 DeepSeek 官方 API 做线上对照，API 请求必须用 `model="deepseek-flash"`（且注意官方服务端版本未来仍可能再次无感升级，见 [Chat Completion API](https://api-docs.deepseek.com/api/create-chat-completion)：`model` 可选值仅 `deepseek-flash`、`deepseek-v4-pro`）。线上 API 版本漂移是本地自部署基线与线上 API 对比时的固有风险。
- 各工具默认 checkpoint 不一致（[官方验证]/[引擎/厂商官方配方]）：DeepInfer `main` 默认下载 `-1017`（[README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md)）；vLLM 官方配方 `default` 变体也是 `-1017`，初始版仅保留为 `fp8` 变体标签 `FP8 (0909)`（[DeepSeek-V4.1-Flash.yaml](https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml)）；NVIDIA Dynamo 部分性能测试锁定初始 checkpoint `314113f8...`（[NVIDIA Dynamo recipe](https://docs.nvidia.com/dynamo/dev/recipes/deepseek-v4-1-flash)）。

---

## 2. 权重文件、分片与参数量实测核验 [官方验证]

以 `DeepSeek-V4.1-Flash-1214`（HF SHA `1589eba...`）的 `model.safetensors.index.json`（7,470,294 B）与全部 48 个 safetensors 分片头部为准（初始版与 `-1017` 的 safetensors 文件字节总数同为 510,296,708,312 B，`-1214` 为 510,296,712,944 B，张量规模一致）：

- 架构标识：`architectures: ["DeepseekV41ForCausalLM"]`，`model_type: "deepseek_v41"`，`transformers_version: "5.6.0"`（[config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)）。ModelScope 仓库另有一个多出的 `configuration.json`（26 B，ModelScope 平台配置），核心权重索引与 HF 一致。
- 文件构成：48 个 `model-000XX-of-00048.safetensors`、`model.safetensors.index.json`（`metadata.total_size = 510,286,023,000` B，共 **96,085** 个张量），外加 `DeepSeek_V41_Tech_Report.pdf`（技术报告，1,809,802 B；对应 arXiv [2609.19969](https://arxiv.org/abs/2609.19969)）、`config.json`、`tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`、`encoding/`、`inference/`、`LICENSE`、`README.md`。初始仓库还含 `evaluation/`（`-1017`、`-1214` 无此目录）。**三个仓库均无 `generation_config.json`。**
- 从分片头部累加的字节与参数分布（`-1214`）：

| 组件类别 | 主要存储 dtype | 存储字节（含 scale，B） | 说明 |
| --- | --- | ---: | --- |
| Engram 嵌入表（第 1、14 层 `engram.embed`） | `F8_E4M3` + `F8_E8M0` scale | 202,758,032,400 | 权重 196,613,849,600 B；两表行数 384,006,168 与 384,016,682、每行 256 维，合计 **196.61B** 个 FP8 参数（对应模型卡“196B Engram 参数”） |
| 主干 routed experts | `I8`（打包 FP4 E2M1）+ `F8_E8M0` scale | 288,777,830,400 | 其中 `I8` 权重 271,790,899,200 B（每字节打包 2 个 FP4，约 543.58B 个 FP4 权重值）；每 32 元素 1 个 E8M0 scale（16.99 GB scale） |
| Shared experts | `F8_E4M3` + scale | 1,416,960,000 | FP8 量化 |
| MTP / DSpark 草稿层（`mtp.*`） | 混合 `I8`/`F8_E4M3`/`BF16`/`F32` | 7,932,874,632 | 含 `num_nextn_predict_layers: 3` 的草稿层与 `dspark_*` 模块 |
| 视觉编码器 + aligner（`vision.*`、`aligner.*`、`image_*`） | `BF16` | 970,536,960 | 约 0.97 GB（约 0.485B BF16 参数） |
| 其余主干（embedding、LM head、attention、norm、indexer 等） | `F8_E4M3`/`BF16`/`F32` + scale | 8,429,788,608 | 非专家线性层 FP8；`embed` 与 `head` 各 661,913,600 个 BF16 参数（1.324 GB each）；`tie_word_embeddings: false` |
| **合计（= `total_size`）** | | **510,286,023,000** | **非 Engram 部分合计 307,527,990,600 B（307.53 GB / 286.42 GiB）** |

  - 补充核验：抽查 expert 张量 `layers.0.ffn.experts.0.w1.weight` 的头部为 `dtype="I8", shape=[2304, 2560]`，对应 `scale` 为 `dtype="F8_E8M0", shape=[2304, 160]`。因 `2560 × 2 = 5120 = 160 × 32`，直接证实 `I8` 每字节打包两个 E2M1 FP4 值、每 32 个元素沿 K 维一个 E8M0 scale。
  - 逻辑权重参数总量（把打包 `I8` 还原成 2 个 FP4、不计 `F8_E8M0` scale 张量）约为 **763.2B**；官方宣传口径“552B backbone 参数”指的是**不含 Engram 表与 MTP/vision 附加部分的主干参数规模**（552B backbone + 196B Engram 表 + 其余附加参数）。`[推断]`（由官方参数计数与配置算术核对）因此评估显存/磁盘容量时必须按 **~510 GB 落盘字节**或**分组件字节**计算，不能只拿“552B × 1 byte”估算。

---

## 3. 许可证与法律可用性 [官方验证]

- 模型仓库与权重采用 **MIT License**：`config.json` 对应 HF 元数据 `cardData.license = "mit"`，模型卡正文明确写明 “This repository and the model weights are licensed under the MIT License”（初始版 [README.md](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md) License 小节）。
- `LICENSE` 文件为标准 MIT 文本（`Copyright (c) 2023 DeepSeek`，SHA-256 `f2c6c602815669d292889e5be8c802f2ed950653b77999b1584e8e6aed25d040`，三个仓库一致；固定链接：[LICENSE](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/LICENSE)）。MIT 允许使用、复制、修改、合并、发布、分发、再许可与销售（含商用），仅需保留版权与许可声明，无 DeepSeek 早期个别模型的额外自定义条款。
- 可获取性：三个仓库 HF `gated: false`、`private: false`；ModelScope 仓库为公开状态（`Visibility: 5`），无需申请审批或登录 token 即可下载文件。本研究在无鉴权条件下成功拉取了全部核验文件与分片头部。
- 配套组件许可证：官方 `deepseek-recipe`（Rust 库 + Python 绑定）为 **MIT**（[LICENSE](https://github.com/deepseek-ai/deepseek-recipe/blob/935817c66f5d6e64838f419692545f06787e485f/LICENSE)）；官方 `DeepInfer` 为 **Apache-2.0**（[README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md) License 小节）。许可证不构成障碍；若再分发需附带 MIT 许可文本。

---

## 4. 模型架构：MoE、CED、注意力与附加模块 [官方验证]

来源：[`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)、模型卡 [README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md)、参考实现 [`inference/model.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py) 与 [`inference/config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/config.json)。

### 4.1 Dense / MoE 与整体拓扑

- **MoE（非 Dense）**。`text_config` 中 `n_routed_experts: 384`、`n_shared_experts: 1`、`num_experts_per_tok: 6`、`moe_intermediate_size: 2304`；路由打分 `scoring_func: "sqrtsoftplus"`、`topk_method: "noaux_tc"`、`norm_topk_prob: true`、`routed_scaling_factor: 1.5`；激活 `hidden_act: "silu"`、`swiglu_limit: 10.0`。
- 参数量与激活量：backbone **552B** 参数；Causal Encoder–Decoder（CED）非对称设计——40 层 Transformer 分为 **20 层 causal encoder + 20 层 decoder**，decoder 的全局 KV cache 从 encoder 最终 hidden states 投影得到而非各 decoder 层独立产生。由此每 token 激活参数 **prefill 8B / decode 16B**（不同于常规对称模型 prefill/decode 激活相同）。
- 主干维度：`hidden_size: 5120`、`vocab_size: 129280`（`tie_word_embeddings: false`）、`num_attention_heads: 64`、`num_key_value_heads: 1`、`head_dim: 512`、`q_lora_rank: 1280`、`o_lora_rank: 1024`、`o_groups: 8`、`rms_norm_eps: 1e-20`。
- 残差混合：Single-Pass mHC（Hyper-Connections 变体，`hc_mult: 4`、`hc_sinkhorn_iters: 20`、`hc_eps: 1e-6`），带来额外 residual stream 宽度与混合计算，非标准单残差流。

### 4.2 注意力、KV Cache 与稀疏索引

- CSA2（Compressed Sparse Attention 2）+ 滑动窗口混合：`sliding_window: 128`（SWA），`compress_ratios` 数组（长度 40）在 `0`、`2`、`1` 三种压缩比之间按层静态分配（对应模型卡所述 Full / Reindex / Reuse 三类模式；前 2 层 `0`，第 2–19 层多为 `2`，第 20–37 层为 `1`，最后 3 层 `0`）。
- 跨层 KV 与索引共享：`kv_source_layer_ids: [2, 8, 14, 20]`，`index_source_layer_ids: [2, 8, 14, 20, 24, 28, 32, 36]`（即部分层的 KV / indexer 来源于指定源层，而非每层独立完整 KV）。索引器参数：`index_n_heads: 32`、`index_head_dim: 128`、`index_topk: 512`（稀疏 top-K 仅取 512 个位置）；`candidate_source_layer_id: 20`、`candidate_topk_blocks: 2048`、`candidate_block_size: 8`（decoder 层次化稀疏索引器的候选块池）。
- RoPE：`rope_theta: 10000`、`rope_type: "yarn"`、`factor: 16`、`original_max_position_embeddings: 65536`（训练稀疏注意力在 64K 序列长度，34T tokens 处扩到 1M）、`compress_rope_theta: 160000`。
- KV cache 口径：模型卡称采用 **FP4 主 KV（E2M1，每 16 通道 1 个 E4M3 scale）**，全局 KV cache 约 **890 bytes/token**（约为 V4-Flash 的 1/4）；SWA KV 不持久化到 SSD，靠 **SWA Bounded Replay**（只回放最近 `n_win` 窗口 token，DeepInfer README 给出的默认保留参数为 `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140`）重建。
- 工程注意 [引擎/厂商官方配方]：vLLM 官方配方在 NVIDIA 上并未使用 890 B/token 的 FP4 全局 KV 格式，而是 `kv_cache_dtype: "fp8"` 或 `"fp8_ds_mla"`（部分自动回退为 `nvfp4_ds_mla`），indexer KV 用 `mxfp4`，且稀疏索引器启动时按 `[max_num_batched_tokens, max_model_len]` 分配 logits 缓冲（vLLM 配方注释举例 `8192 × 1M × 2 B = 16 GiB`）。Zealot 的 KV Block 布局与容量规划必须依据自己实现的 KV 精度格式独立预算，不能直接照搬 890 B/token。

### 4.3 Engram 与 DSpark（对调度器/内存系统影响极大）

- **Engram 条件记忆**：`engram_layer_ids: [1, 14]`，`engram_num_embeddings: [384006168, 384016682]`，`engram_max_ngram_size: 4`，`engram_n_heads: 8`、`engram_head_dim: 256`、`engram_compressed_vocab_size: 99092`、`engram_pad_token_id: 2`。嵌入表本体约 **196.6B 参数（FP8 存储 196.6 GB）**。
  - DeepInfer 官方 Q&A（[inference_deployment_qa.md](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md)）说明其部署方式：Engram 使用独立的并行组 ENP（Prefill 用 ENP8，Decode 的 ENP 等于 DP/EP 数），按词表/行维度分片；在 GPU 上词表存放在**本地主机内存（host memory）**，各 rank 持有 `1/ENP` 分片并注册供 **RDMA 单边读**（通过 NIC 后台搬入 GPU），scale 因较小留在 GPU 显存走 NVLink；在 NPU 上尚不支持 CPU offload，全部 Engram 数据留在 NPU 显存。
  - 这意味着 Zealot 的设备后端（内存管理、Host Pinned Memory / UVA / RDMA、异步搬运、集合通信边界）和调度器都必须把 Engram 查表纳入一等公民，它不是普通 MoE expert。
- **DSpark 投机解码**：`num_nextn_predict_layers: 3`、`dspark_block_size: 5`、`dspark_markov_rank: 256`、`dspark_n_routed_experts: 128`、`dspark_num_experts_per_tok: 3`、`dspark_target_layer_ids: [37, 38, 39]`。草稿头本身也是小型 MoE（128 专家、每 token 3 个），并涉及半自回归草稿与置信度调度验证。模型卡明确 DSpark 属于核心架构组件；DeepInfer 默认开启 `DEEPINFER_ENABLE_MTP_VARLEN=1`（默认草稿长度上限 5），vLLM 官方配方也把 `spec_decoding`（DSpark）列为默认 opt-in 特性之一。

### 4.4 视觉子模块（多模态部分）

- `vision_config`：`model_type: "deepseek_v41_vision"`、`num_hidden_layers: 32`、`hidden_size: 1024`、`num_attention_heads: 16`、`intermediate_size: 2816`、`patch_size: 14`、`downsample_ratio: 3`（模型卡称 3×3 pixel-unshuffle + 两层 MLP projector）、`max_image_tokens: 1024`、`min_pixels: 295936`、`image_token_id: 129264`。
- 图像在 prompt 中以特殊 token `<｜deepseek_image｜>` 占位，像素加载与展开为模型图像 token 由 `inference/image_processor.py` 与 `image_token_id` 机制完成（见 [encoding/README.md](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/encoding/README.md)）。

---

## 5. 模态核验 [官方验证]

- 输入模态：**文本 + 图像**；输出模态：**文本**（自回归生成）。HF `pipeline_tag: image-text-to-text`，标签含 `image-text-to-text`；模型卡原文：“multimodal Mixture-of-Experts (MoE) model... The model natively processes images and text, and generates text autoregressively.” 官方新闻页强调 “native visual understanding”。
- 文本-only 运行是否官方/厂商支持：
  - DeepSeek 官方 `encoding.py` 支持 text-only 对话（`encoding/README.md` 的 text-only Quick start）；官方参考推理本身支持文本输入。
  - vLLM 官方配方提供 `text_only` 特性，对应参数 `--language-model-only`（说明：“Skip loading the vision encoder for text-only workloads — frees VRAM for KV cache”）；NVIDIA Dynamo 官方 vLLM 配方明确 “They serve text using the `deepseek_v41` reasoning and tool-call parsers.”
- 结论：模型 artifact 本身是**多模态模型**，但 Zealot 首发按地图 #12 的 Out of scope（多模态）裁剪为**纯文本输入 → 文本输出**是有官方组件与厂商引擎实践支持的，前提是：(1) 明确在支持矩阵中限定“仅文本输入”；(2) 权重加载器可跳过 `vision.*`/`aligner.*`（或正常加载但不执行）；(3) prompt 模板与 tokenizer 特殊 token 处理严格遵循 V4.1 文本编码。

---

## 6. 精度格式核验 [官方验证]

来源：`config.json` 的 `quantization_config` 与 `dtype`、[`inference/config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/config.json)、[`inference/model.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py) 第 26–30、182–238、297–310 行、[`inference/convert.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/convert.py)，以及第 2 节实测分片头部统计。

- HF 标签与 vLLM 变体标签写 `fp8` / “FP8”，但**真实 checkpoint 是混合精度**：
  - `quantization_config`：
    - `quant_method: "fp8"`
    - `activation_scheme: "dynamic"`（激活在线量化）
    - `weight_block_size: [32, 32]`（非专家权重按 32×32 块量化，注意区别于 DeepSeek-V3 常见的 128×128）
    - `scale_fmt: "ue8m0"`（scale 存为 `F8_E8M0` / E8M0，即纯指数缩放因子）
    - `expert_dtype: "fp4"`（routed expert 权重为 FP4 E2M1，打包存储，沿 K 每 32 元素一个 E8M0 scale）
  - `inference/model.py` 中 GEMM 逻辑（`fp4_gemm` 内核签名注释 `C[M,N] = A_fp8[M,K] @ B_fp4[N,K]^T`）表明：**FP4 专家与 FP8 dense 权重都配 FP8 激活做矩阵乘**（FP4 权重在 kernel 内与 FP8 激活混合计算）；Engram 表以 FP8 存储、查表后 dequant；`wo_a` 的 scale 转换在 `convert.py` 中特殊处理为 BF16；部分 KV 投影 / norm / sink / `weights_proj` 等为 `bfloat16` 或 `float32`（这解释了顶层 `"dtype": "bfloat16"` 与实测 BF16/F32 张量的存在）。
- 关于 Hopper（SM90，H100/H200）与 FP4：
  - 官方参考 `convert.py` 提供 `--expert-dtype {fp8, fp4}`：选 `fp8` 时通过 `cast_e2m1fn_to_e4m3fn` 把 FP4 expert 转成 FP8 E4M3 + 32×32 `F8_E8M0` scale（利用每 32 元素块内偏移缩放，注释证明可装入 E4M3 范围），选 `fp4` 时保持 `float4_e2m1fn_x2`。参考 `inference/README.md` 的自测描述为 “real dense-fp8 / MoE-fp4 kernels”。
  - `[推断]` 若走 `--expert-dtype fp8` 全 FP8 路径，routed expert 权重字节将从约 271.8 GB 增至约 543.6 GB（外加 scale 重排），非 Engram 权重总量也随之大幅上升，进一步加重显存压力。
  - 在厂商引擎路径上，vLLM 官方 H200（SM90）配方用 `flashinfer_cutlass` MoE 后端（NVIDIA Dynamo 文档），B200/GB200 上用 `deep_gemm_mega_moe`。Zealot 若自选 kernel 路线，需单独评估在目标 CUDA 芯片上实现或接入 FP4 权重 GEMM（以及 CSA2 indexer 的 FP4/MXFP4 计算）的成本。

---

## 7. 上下文长度与输出长度上限 [官方验证]

- 模型配置上限：`text_config.max_position_embeddings = 1,048,576`（1M = 2^20 tokens）；`tokenizer_config.json` 的 `model_max_length` 同为 `1048576`。由 YaRN 从原始训练上下文 `65,536`（64K）按 `factor: 16` 外推得到。
- 官方模型卡推荐：`context_window: 1M tokens`、`max_tokens: ≥ 256K`（模型卡“Recommended sampling parameters”表）。
- 官方 API 限制（[Models & Pricing](https://api-docs.deepseek.com/quick_start/pricing) 与 [Chat Completion API](https://api-docs.deepseek.com/api/create-chat-completion)）：
  - `CONTEXT LENGTH: 1M`，`MAX OUTPUT: MAXIMUM: 384K`（`max_tokens` 取值范围 1 到 **393,216**）。
  - 输入 token + 生成 token 总长受模型上下文长度限制。
- 对 Zealot 的启示：
  - 支持“模型架构 1M 上下文”不等于首发验收要跑满 1M；长上下文还受稀疏索引器缓冲与 KV 容量约束（见 4.2 节 vLLM 的 16 GiB indexer logits buffer 实例）。
  - 默认 thinking 开启且模型卡建议 `max_tokens ≥ 256K` 做本地评测，而 API 与 `deepseek-recipe` 的默认 `max_tokens` 较小（见第 9 节）。基准测试若只给很小的 `max_tokens` 并靠 `length` 截断，会显著影响质量与吞吐/时延指标口径，性能验收矩阵必须固定 `max_tokens` 与 thinking 配置。

---

## 8. Tokenizer 与 Prompt 编码 [官方验证]

### 8.1 Tokenizer 文件与特殊 token

- 文件（三个仓库 SHA-256 完全相同）：
  - `tokenizer.json`：6,367,257 B，SHA-256 `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b`（[链接](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json)）。格式为 Hugging Face `tokenizers` JSON，模型类型 `BPE`（`model.vocab` 128,000 项，`added_tokens` 1,283 项，最大 token id 为 `129279`；pre-tokenizer 为按数字 `{1,3}`、CJK 字符区间及符号分词的 `Sequence` 规则）。Rust 侧可用 `tokenizers` crate 直接加载，或用官方 `deepseek-recipe-encoding` 附带的 tokenizer 接口。
  - `tokenizer_config.json`：801 B，SHA-256 `6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547`。`tokenizer_class: "PreTrainedTokenizerFast"`、`legacy: true`、`add_bos_token: false`、`add_eos_token: false`、`model_max_length: 1048576`。
- 关键特殊 token ID（从 `tokenizer.json` 的 `added_tokens` 与 `config.json` 实测核对）：

| Token ID | 字符串内容 | 含义/备注 |
| ---: | --- | --- |
| 0 | `<｜begin▁of▁sentence｜>` | `bos_token_id = 0`；渲染器显式插入 BOS（故 `add_bos_token=false`） |
| 1 | `<｜end▁of▁sentence｜>` | `eos_token_id = 1`（`tokenizer_config.json` 里 `eos_token` 也是它） |
| 2 | `<｜▁pad▁｜>` | `config.json` 的 `pad_token_id = 2`、`engram_pad_token_id = 2` |
| 128799 | `<｜System｜>` | 会话中途 system 消息前缀；`config.json` 同时把它用于 `dspark_noise_token_id` |
| 129264 | `<｜deepseek_image｜>` | `image_token_id`，图像占位符 |
| 129262 | `<｜rl_image_pad｜>` | 图像相关 padding token |

  - **配置不一致提醒**：`tokenizer_config.json` 的 `pad_token` 写的是 `<｜end▁of▁sentence｜>`（对应 token id **1**），而 `config.json` 的 `pad_token_id` 是 **2**（`<｜▁pad▁｜>`）。推理编码不应依赖 tokenizer 自动 pad/bos 设置，停止判断以 `eos_token_id=1`（及 `stop` 序列）为准。

### 8.2 Prompt 编码规范：不能用普通模板想当然

- 官方 prompt 格式权威实现位于 `encoding/encoding.py`（自包含 Python 参考，附测试用例 `encoding/tests/` 与 [`encoding/README.md`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/encoding/README.md)），生产级官方维护版本为 **[`deepseek-recipe`](https://github.com/deepseek-ai/deepseek-recipe)**（Rust crates + Python 绑定，DeepSeek 官方称 “Its processing logic is fully aligned with the official DeepSeek API”，见 [DeepInfer 部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md)）。
- V4.1 相对 V4 的三个编码变化（`encoding/README.md` 明确列出）：
  1. **DSML 工具标签名前带空格**：工具调用包裹在 `<｜DSML｜ calls>` 中，内部用 `<｜DSML｜ invoke>`、`<｜DSML｜ parameter>`（注意 `calls`、`invoke`、`parameter` 前有空格），而 V4 是 `<｜DSML｜tool_calls>`。工具调用不是 JSON fence。
  2. **数值化 reasoning effort**：渲染前缀形如 `Reasoning Effort: {budget} (range 1-100, ...)`。字符串别名映射 `low → 50`、`high → 75`、`max → 100`（数值范围 1–100，默认 `high` 即 75）；仅在 `thinking_mode="thinking"` 且会话起始位置渲染。
  3. **会话中途 system 消息**：用 `<｜System｜>` token 表示，行为类似 user 消息以追加 assistant 生成头。
- 两种模式的 assistant 生成头后缀不同（从 `encoding/README.md` 示例逐字摘录）：
  - `thinking_mode="thinking"`：prompt 以 `<｜Assistant｜><think>` 结尾；
  - `thinking_mode="chat"`（非思考）：prompt 以 `<｜Assistant｜></think>` 结尾。
- **`chat_template.jinja` 现状与文档矛盾（如实记录）**：
  - 初始仓库 README（当前 commit `314113f8...`）仍写 “This release does not include a Jinja-format chat template”；`-1017` README 保留该句，而三个仓库**实际上都已包含 `chat_template.jinja`**（SHA-256：初始版 `d959d804...`、`-1017` `95b7033a...`、`-1214` `fdcec095...`；初始版模板头注释说明 `reasoning_effort` 默认 `"high"`，`-1017`/`-1214` 版增加了 OpenAI `none`/`minimal`/`medium`/`xhigh` 映射）。
  - `-1214` 的 README 已改为：“We also include a Jinja-format chat template (`chat_template.jinja`) **for reference only; in case of any discrepancy, the `encoding` implementation is authoritative**.”（[-1214 README 固定链接](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md)）
  - vLLM 也不使用该 Jinja 文件，官方配方在 `base_args` 强制传 `--tokenizer-mode deepseek_v41`（其 YAML 注释仍写 “ships no chat_template.jinja”，同样是注释未随仓库更新清理）。
  - **对 Zealot 的建议**：`deepseek-recipe` 本身是 Rust crate（README 示例使用 `deepseek-recipe@0.2`、`deepseek-recipe-encoding@0.2`，采用 `DeepseekV41Encoding` 渲染 `Conversation`），与 Zealot 的 Rust 技术栈天然契合，且不属于地图禁止的“第二上游引擎”（它明确不负责模型推理、工具执行与 HTTP transport，只做协议转换/prompt 编码/输出解析）。建议后续票据评估直接集成 `deepseek-recipe` 或以 `encoding/encoding.py` + 官方测试集做一致性门禁，而不是自写或照搬 Jinja 模板。`deepseek-recipe` 的模型名默认接受 `DeepSeek-V4-Pro`、`DeepSeek-V4.1-Flash`，其他名字（如 `deepseek-flash`）需用 `ConversionOptions::with_model_alias` 注册（其 README 明确说明）。

---

## 9. 采样参数核验 [官方验证]

- **`generation_config.json` 不存在**：三个官方仓库均没有该文件，因此 Hugging Face `generate()` 风格的默认采样参数文件缺失，必须显式设定采样参数。
- 模型卡推荐值（初始版 [README.md](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md) “Recommended sampling parameters” 表）：
  - `temperature`: **1.0**
  - `top_p`: **0.95 or 1.0**
  - `context_window`: **1M tokens**
  - `max_tokens`: **≥ 256K**
  - 同 README 的评测说明：所有 instruct 结果在最大努力设置（`reasoning_effort=100`）下评测，采样使用 **`temperature=1.0, top_p=0.95`**（所有 agentic 评测同样为 `temperature=1.0, top_p=0.95`）。
- 官方 API 行为（[Chat Completion API](https://api-docs.deepseek.com/api/create-chat-completion)，对 `deepseek-flash`）：

| 参数 | 官方 API 默认值 / 规则 | 备注 |
| --- | --- | --- |
| `thinking` / `reasoning_effort` | `thinking` 省略或为 `null` 时跟随 `reasoning_effort`；两者都省略则**默认开启 thinking**。`reasoning_effort` 可选 `none` / `low` / `high` / `max`，默认 **`high`**（`minimal`→`low`，`medium`/`xhigh`→`high`；`none` 关闭 thinking） | API 字符串档位与内部数值预算映射（`encoding/README.md`）：`low=50`、`high=75`、`max=100` |
| `temperature` | 默认 **1**，范围 `[0, 2]`；文档注明 **“Has no effect in thinking mode”**（思考模式下无效） | 本地自部署若希望与 API thinking 行为一致，需核实后端是否也对 thinking 固定温度或仅作参考 |
| `top_p` | `deepseek-flash`：**thinking 模式下默认 1.0，且传入值低于 0.95 会被当作 0.95**；**非 thinking 模式下固定为 1.0，传入值被忽略** | 模型卡本地推荐 0.95 或 1.0 与 API 的钳制规则需区分清楚 |
| `max_tokens` | 未设置时默认 **8K（非思考）/ 64K = 65,536（思考）/ 128K = 131,072（`reasoning_effort=max`）**；上限 **393,216（384K）** | `deepseek-recipe` README 的 `resolve_max_tokens` 默认值与之一致（8192 / 65536 / 131072） |
| `frequency_penalty` / `presence_penalty` | 已标记 **deprecated**，传入也**不生效** | 不要沿用 OpenAI 默认惩罚参数语义 |
| `stop` / `response_format` / `logprobs` | `stop` 最多 16 个非空序列（每个 ≤512 UTF-8 字节）；支持 JSON Output（`json_object`）、`logprobs` 与 `top_logprobs`（0–20） | 模型卡/配方另支持结构化输出约束（见下） |
| 工具调用限制 | `tool_choice="required"` 与指定具体工具在 **thinking 模式下不支持（返回 400）**，需先关闭 thinking；`tool_choice` 默认无工具时 `none`、有工具时 `auto` | DSML 输出格式需专用 parser |

- 官方参考推理 `inference/generate.py` 是教学级脚本，CLI 默认 `--temperature 1.0`、`--max-new-tokens 200`、`--thinking-mode chat`（默认 chat！与 API 默认 thinking 不同），只按 temperature 采样并在 `eos_token_id` 停止（`inference/README.md` 称其为 “plain autoregressive sampling”）。**不要把参考脚本的默认 `chat` / `max_new_tokens=200` 当成官方服务默认行为。**
- 结构化输出：DeepInfer 支持 regex / JSON Schema / EBNF 约束（`so_args`）；`deepseek-recipe` 支持把 `response_format`（`json_schema`/`regex` 等）和工具调用约束转换为 `InferenceOptions` 中的 `OutputConstraint`，并明确说明“是否由后端真正强制 constrained decoding 由调用方决定”（`deepseek-recipe` README）。这与地图 #12 首版范围中的 OpenAI 兼容文本生成边界直接相关。

---

## 10. 运行时要求与部署形态核验

### 10.1 DeepSeek 官方参考实现（模型仓库 `inference/`） [官方验证]

来源：[`inference/README.md`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/README.md)、[`inference/requirements.txt`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/requirements.txt)、[`inference/run.sh`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/run.sh)、[`inference/convert.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/convert.py)。

- 定位：README 明言是 “A readable reference implementation rather than a production serving engine”——覆盖 vision encoder/aligner、SWA+压缩稀疏注意力与两级索引、Engram n-gram 查表、MoE、Hyper-Connections 与 DSpark forward，但生成是普通自回归采样，不含生产级连续批处理/Serving。
- Python 依赖（`requirements.txt` 原文）：`torch>=2.10.0`、`transformers`、`tokenizers`、`safetensors>=0.7.0`、`numpy`、`sympy`、`Pillow`、`tilelang==0.1.12`（精确锁 0.1.12）、`tqdm`。`inference/transformers` 对应模型 `transformers_version: "5.6.0"`。仓库内 `kernel.py` 用 **TileLang** 即时编译 FP8/FP4 GEMM 与量化 kernel。
- 权重转换与运行：
  - 先把 HF safetensors 用 `convert.py` 转成**每个 TP rank 一个文件**（`model{i}-mp{MP}.safetensors`），示例 `MP=8`、`--expert-dtype fp4`；`run.sh` 通过 `torchrun --nproc-per-node "${MP}" generate.py` 启动，**`MP` 默认 8**，支持多节点 `torchrun --nnodes ...`。`convert.py` 要求 `n_experts % mp == 0`（384 个 routed experts，384 可被 8 整除），对 `engram.embed.` 按行分片，对 `wo_a.weight` 反量化到 BF16。
  - 因权重转换不增加 FP8 压缩率，转换后的 checkpoint 磁盘占用仍约 **510 GB**（若 `--expert-dtype fp8` 则更大）；加载与分片对主机内存、磁盘容量/带宽要求很高。

### 10.2 DeepSeek 官方 DeepInfer（生产级推理框架，地图列出的“参考实现”之一） [官方验证]

来源：[DeepInfer README @ `cdd32f0c`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md)、[部署 Q&A @ `cdd32f0c`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md)。

- **支持模型**：README “Supported models” 只列 `DeepSeek-V4.1-Flash`（离线示例默认拉取 `DeepSeek-V4.1-Flash-1017`，可用 `DEEPINFER_MODEL_DIR` 指定本地目录或设 `DEEPINFER_USE_MODELSCOPE=1` 走 ModelScope）。
- **支持硬件（严格限定）**：
  - **NVIDIA SM100 GPUs**（Blackwell 计算能力 10.0，如 B100/B200；不含 SM90 的 H100/H200，也不含 SM120 消费卡——README 原文仅写 `NVIDIA SM100 GPUs`）。
  - **Huawei Ascend 950 NPUs with aarch64 hosts**（官方 News 提到 2026-11-28 针对 Ascend 950DT 优化）。
  - 这意味着：若地图选定 Hopper H100/H200 作为 CUDA 参考环境，DeepInfer **不能**在该硬件上充当官方对照/直接复用底座；vLLM 才是 H100/H200 上可运行的对照（见 10.3）。GLOSSARY 中“当前包括 vLLM、mistral.rs 和 DeepInfer”的参考实现定位在此得到具体边界澄清。
- **构建与软件前提**：Linux、`GCC >= 13.0`、`Python 3.12`、NVIDIA 侧 **`CUDA >= 13.2`**（`DEEPINFER_ACCELERATOR=nvidia` 后 `./build.sh`）或 Ascend 侧 **`CANN 9.3`**。依赖的算子库包括 FlashMLA、DeepGEMM、DeepEP、TileKernels、DeepSelect 与 TileLang kernels。
- **服务形态缺口（官方明确声明）**：开源版 DeepInfer 提供 offline inference 与核心执行功能，**不包含完整推理服务所必需的**：KV cache 系统、VE/Prefill/Decode 解耦部署（大部分引擎功能已实现但需外部编排）、数据并行副本间的负载均衡。
- **并行与集群规模建议（官方部署 Q&A）**：
  - 生产三大目标之一即围绕普通 8 卡机做 prefill、64–128 卡超节点做 decode、KV cache 保留 72 小时以上（跨节点存储/3FS）。
  - 并行方式：Prefill `EP2–8 / DP2–8`（“use the smallest EP/DP that HBM allows”）；Decode `EP64–128 / DP64–128`（Wide-EP）；**“TP and CP are not used for now”**（官方解释 TP 通信开销高，且模型 fit 进显存时不优先用 TP；CP 实测端到端最多慢约 5%）。
  - 多模态部署为 EPD（Vision Encoder / Prefill / Decode）解耦，VE 单 GPU 即可；Engram 用独立 ENP 组（Prefill ENP8），GPU 上 Engram 表放 host memory 通过 RDMA 读取（NPU 上不支持 CPU offload）。
  - 最小部署单元：官方答 “1P + 1D is deployable”，但“最小高效生产单元”是 64 GPU prefill + 64 GPU decode（非 Zealot 首发硬件门槛，只是官方生产形态参照）。DeepInfer README 的性能图测量条件为：SM100 上用 **4 GPU prefill、64 GPU decode**；Ascend 950 上用 **8 NPU prefill、64 NPU decode**。因此地图不应直接引用 DeepInfer 公开大图吞吐当作“单节点/少卡”基线。

### 10.3 vLLM 官方配方（地图指定的 CUDA 功能与硬性能基线） [引擎/厂商官方配方]

来源：`vllm-project/recipes` 仓库 [`models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`](https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml)（访问于 2026-12-24，`date_updated: 2026-10-17`）及 vLLM 官方 PR [#56214](https://github.com/vllm-project/vllm/pull/56214)、[#56228](https://github.com/vllm-project/vllm/pull/56228)。

- **版本要求**：架构由 vLLM `0.30.0` 引入（PR #56228 / #56214 于 2026-09-10/11 合并）；YAML 指定 **`min_vllm_version: "0.31.0"`**（注释说明 0.31.0 才包含 KV offloading scratch-group skip #57145 和 ROCm Engram host-memory gate #57491，且 “Every flag the NVIDIA commands generate is in the 0.31.0 wheel”）。`default_frontend: rust`。
- **官方硬件验证状态（YAML `meta.hardware`）**：`h100: verified`、`h200: verified`、`b200: verified`、`gb200: verified`、`gb300: verified`、`b300: verified`，以及 AMD `mi300x` / `mi325x` / `mi350x` / `mi355x` / `dgx_station_gb300` 等（注意 ROCm 用 nightly 镜像而非 0.31.0 wheel）。
- **显存与最小并行规模（核心事实）**：
  - YAML 给主 checkpoint 标注 **`vram_minimum_gb: 614`**（约 614 GB 总显存下限口径）。
  - `strategy_overrides.single_node_tp.tp` 默认值与覆盖：默认 `4`，**`h100: 8`**、`b200: 2`、`gb200: 2`、`gb300: 2`、`b300: 2`（`dgx_station_gb300: 1` 属于特定单机大内存/统一内存 Grace-Blackwell 工作站 + 大量 offload 的特例，不是普通单卡）。
  - YAML 注释原话：**“8x80 GB is the smallest NVIDIA node that serves this checkpoint, and only with the memory levers the InferenceX H100 arm settled on... 4 cards hold 320 GB against a 614 GB minimum”**。即 H100 80GB 必须 **8 卡（TP8）** 且开 `engram-config '{"cpu_offload": true}'`（Engram 表移到 pinned host DRAM 走 UVA，每卡常驻权重降至约 36 GiB）、`--max-num-batched-tokens 4096`（避免 8192×1M×2B=16 GiB 的索引器 logits 缓冲放不下）、`--gpu-memory-utilization 0.92`，并配合 `VLLM_USE_V2_MODEL_RUNNER=1` 与 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
  - H200（141 GB/卡）：TP 默认 **4**（在 8×141 GB 机器上跑两个 TP4 副本或单 TP4 配合参数；YAML 注释给出 TP4 + `--engram-config '{"cpu_offload": true}'` 时把 Engram 表移到 pinned host DRAM，每 rank 约 23.6 GiB Engram，常驻权重降到 **81.2 GiB/卡**，剩余约 **38.5 GiB KV/卡**）。注意注释同时说明：不做 Engram offload 时，表留在 HBM 里会让 KV pool “collapses”。
  - B200：TP 默认 `2` 时仍需 `--engram-config '{"cpu_offload":true,"use_thp":true}'`（THP 支持的 pinned host memory）与 `--max-num-batched-tokens 4096`、`--max-num-seqs 8` 等限制；Blackwell 通用覆盖用 attention backend `FLASHINFER_MLA_SPARSE_DSV41`、`kv_cache_dtype: "fp8"`；`single_node_tp` 的 `b200`/`gb200` 在 DEP 模式下用 `deep_gemm_mega_moe` MoE 后端、`FLASHMLA_MEGA_ATTN_DSV41` 与 `--engram-config '{"embedding_across_dp":true}'`。
  - 并行策略支持：`single_node_tp`、`single_node_tep`、`single_node_dep`、`multi_node_tp`、`multi_node_tep`、`multi_node_dep`、`pd_cluster`。
- **关键运行参数与限制（YAML 原文）**：
  - `base_args`：`--tokenizer-mode deepseek_v41`；`base_env`：`VLLM_ENGINE_READY_TIMEOUT_S: "3600"`（权重加载与 kernel autotuning 超时 1 小时）。
  - 工具调用 parser 与 reasoning parser 均为 **`deepseek_v41`**（`--tool-call-parser deepseek_v41 --enable-auto-tool-choice`、`--reasoning-parser deepseek_v41`）。
  - DSpark 投机解码参数（YAML `spec_decoding`）：`--speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}'`（NVIDIA 上开自适应验证；vLLM 对 `num_speculative_tokens` 在 YAML 不同段落示例有 3 或 5 的写法——Dynamo 配方文字写 “DSpark with three draft tokens”，而 YAML `spec_decoding` 特性写 5（训练的 block size）并在注释提到 offloaded experts 下 k=5/k=1 调整，说明草稿数本身是引擎/配置可选项，Zealot 必须固定后测）。
  - 文本-only：`--language-model-only`（与 encoder parallel 互斥）。官方 YAML 注释还指出 `DeepseekV41ForCausalLM` 不支持 `torch.compile`（因此 CUDA graph 模式需按引擎支持方式配置，如部分 ROCm 路径用 `VLLM_USE_BREAKABLE_CUDAGRAPH` 或 `FULL_DECODE_ONLY`）。

### 10.4 NVIDIA Dynamo 官方部署配方（补充交叉验证多卡现实） [引擎/厂商官方配方]

来源：[NVIDIA Dynamo 文档 DeepSeek-V4.1-Flash Recipe](https://docs.nvidia.com/dynamo/dev/recipes/deepseek-v4-1-flash)（访问于 2026-12-24）。

- 官方 H200 / B200 / GB200 配方全部是 **8 张 GPU**（`Two TP4 workers` 聚合部署，或 `One TP4 prefill worker and one TP4 decode worker` 解耦部署；均使用专家并行 EPLB 与 DSpark），另有 GB300 上 30 GPU（7×DEP2 prefill + 1×DEP16 decode）配方。
- 实测基准条件与结果（YAML/Dynamo 原文口径）：
  - 负载为 Agentic（64K 输入 tokens、400 输出 tokens，输出吞吐含 reasoning tokens），`max_context_tokens` 在 B200/GB200 设为 1,048,576，`gpu_memory_utilization: 0.92`：
    - 8×H200 聚合（2×TP4）：System output 315.45 tok/s/GPU、并发 56、**User output P50 = 50.63 tok/s**、TTFT P50 = 153.68 ms（H200 disaggregated 为 User output P50 = 50.63 tok/s、TTFT P50 = 177.59 ms）。
    - 8×B200 聚合（2×TP4）：User output P50 = 54.69 tok/s、TTFT P50 = 178.66 ms；disaggregated 为 User output P50 = 82.12 tok/s、TTFT P50 = 135.12 ms（P90 TTFT 高达 90,076.83 ms）。
  - 运维事实：Dynamo 官方文档指出权重加载与 kernel autotuning 超过 vLLM 默认 10 分钟 engine timeout，需把 `VLLM_ENGINE_READY_TIMEOUT_S` 提到 **3600**、startup probe 给到 **2 小时**；Prefill rank 还在主机内存保留 **170 GiB** prefix cache（部分 GB300 配置）并依赖 RDMA / NIXL / UCX / 共享存储。Dynamo 文档也提醒 KV transfer 失败时 HTTP 200 也可能返回空内容，验收需检查非空回答。

---

## 11. 对地图 #12 目的地与后续票据的建议（本研究不编辑地图）

按用户指示，本地图 #12 由父会话统一维护。以下事项建议父会话/地图责任人决策；**本研究未自动选择替代模型**（地图也明确规定 Dense 模型仅可作内部测试夹具）：

1. **保留首发模型 `DeepSeek-V4.1-Flash`，但立即锁定精确 checkpoint**：建议在地图中把首发目标写为具体 HF/ModelScope 仓库 + commit SHA（例如当前线上官方 API 对应的 `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaad349c28fa53ee02584ff0b48c1728522`，或沿用 vLLM/DeepInfer 默认的 `-1017` @ `08c8657f...`——二者选一并在所有对照基线中固定同一 SHA）。
2. **修订“先完成单 CUDA 设备端到端推理 / 单机单卡路径稳定后再评估多卡 TP”阶段目标**：
   - 建议改为**先完成单节点多卡（单机 TP/TEP 或 DEP）端到端文本推理**。参考环境候选需结合 DeepInfer 不可用 Hopper 这一事实权衡：
     - 若 CUDA 对照锁定 **vLLM**：最小已验证 NVIDIA 节点是 **8×H100 80GB**（TP8 + Engram CPU offload + 严格限制 batched tokens，KV 余量小）或更宽松的 **8×H200 141GB**（TP4×2 副本或单 TP4 + Engram offload）/ **8×B200**（TP2 或 TP4 + Engram offload）；Zealot 自研 Rust/CUDA 路径若只做 TP4（如 4×H200 能否放下需重新按非 Engram 307.5 GB + KV + indexer 缓冲核算——4×141 = 564 GB 总 HBM 账面可容纳非 Engram 权重，但官方 vLLM 默认在 8 卡机上用 TP4 而非给出 4×H200 单机 recipe，需实测验证），也必须先解决 FP4 专家 GEMM、CSA2、Engram 查表与 CED KV 投影。
     - 若希望直接对齐 DeepInfer 官方开源运行时，则硬件必须升级到 **SM100（Blackwell B100/B200）**，CUDA ≥ 13.2，并接受 DeepInfer 不含完整 KV cache 服务系统的事实。
   - 内部引擎核心调度/状态机逻辑可用 Dense 小模型（或缩小层数的 config 自构造模型，参考 `model.py` 自带 small model self-test）做**内部测试夹具**，但正式性能与正确性验收必须回到完整 `deepseek_v41` checkpoint。
3. **明确首发范围边界（文本-only + 特定 checkpoint）**：
   - 首发明确只做 OpenAI Chat Completions 文本输入（多模态图片输入返回明确不支持错误或不接受）；推理加载跳过或忽略视觉塔（对应 vLLM `--language-model-only` 思路）。
   - 把 **prompt 编码与输出解析（thinking 开关、`reasoning_effort`、DSML `<｜DSML｜ calls>` 工具调用、流式 reasoning_content 切分）** 单独立项或纳入执行路径前置票据；优先评估官方 Rust 库 `deepseek-recipe`（MIT）与 `encoding/encoding.py` 测试集对齐。
   - 首发是否启用 **DSpark** 需单独决策：不开 DSpark 路径较简单（先保证 baseline autoregressive 正确），但官方性能指标与 vLLM 高 TPS 配置大量依赖 DSpark；开 DSpark 则必须验证采样无损语义（尤其 `temperature=1.0` 下的 block rejection sampling）。
4. **首轮 CUDA 参考环境与支持矩阵需显式包含**：
   - GPU 型号与数量（如 8×H200 或 8×B200）、HBM 容量、主机内存容量与 NUMA（Engram offload 需要数百 GB 级 pinned host RAM：仅 Engram 表 + scale 就约 202.8 GB，外加权重加载/转换缓冲与 prefix cache 主机层，建议主机内存按 ≥1 TB 级规划，`[推断]`）、NVLink 拓扑、RDMA/IB（若做 PD 解耦）、CUDA 版本（≥13.2 若用 DeepInfer；vLLM 0.31.0 wheel 对应 CUDA 版本）、TileLang/FlashMLA/DeepGEMM 等 kernel 依赖版本。
5. **性能候选硬目标须重新溯源**：地图列出的 Prefill 8K 1940 TPS、TTFT 200→153 ms、单流无损代码解码 74.1 TPS、8 并发 215.7 TPS 看起来更像单卡/小模型口径的数字，与本模型在多卡上的公开测量条件（高并发 Agentic 64K/400、TP4×2 等）差异很大。建议在地图的性能基线票据中核实原始来源（具体模型、硬件卡数、输入/输出长度分布、是否开 DSpark/投机采样、单流还是系统吞吐），再决定保留还是调整目标。

---

## 12. 未决 / 未在本票实测核验的事项（如实列出）

1. **未做权重数值前向与精度对齐实测**：本研究通过 safetensors 头部与源码验证了格式与结构，未下载 510 GB 权重做前向推理。实际推理中 `expert_dtype: fp4` 在 H200（SM90）上的 kernel 支持细节（vLLM `flashinfer_cutlass` 是否内部反量化/混合精度执行）来自厂商配方参数，未在本地 GPU 运行验证。
2. **未核验完整技术报告 PDF 逐页公式**：报告内嵌的 `DeepSeek_V41_Tech_Report.pdf`（arXiv `2609.19969`）存在且可下载，本研究架构描述以模型卡、`config.json` 和 `inference/model.py` 为主，未逐页核对论文中的全部超参与训练细节（如 `attention` 中 indexer FP4 的精确缩放常数等，后续写 kernel 时需细读）。
3. **DSpark 在温度采样下的无损性未数学/实验验证**：模型卡与 vLLM 配置给了 block verification / probabilistic draft 参数，但 Zealot `GLOSSARY.md` 对“无损解码”有严格的“不改变采样语义”定义；`block` rejection sampling 与非独立草稿接受规则是否保持目标模型分布不变、以及固定 `seq_seed` 下的可复现性（DeepInfer 的 deterministic sampling 需要 `DEEPINFER_BATCH_INVARIANT=1 DEEPINFER_ENABLE_MTP_VARLEN=0`，即**关掉投机 MTP**才宣称确定性采样！——见 DeepInfer README Feature details：“Deterministic sampling: Set `DEEPINFER_BATCH_INVARIANT=1 DEEPINFER_ENABLE_MTP_VARLEN=0` and pass a fixed `seq_seed`”），这是后续正确性/无损门禁的重要约束证据，值得单独票务验证。
4. **官方 API thinking 模式忽略 `temperature` 与本地引擎行为差异**：API 文档明确 `temperature` 在 thinking 模式无效、`top_p` 有钳制，但 vLLM / DeepInfer 本地推理是否自动施加同样规则未在本票源码中逐行核实（vLLM 有 `generation_config` 默认值覆盖机制，但 checkpoint 无 `generation_config.json`）。与官方线上 API 做“无损/同分布对照”前必须实测对齐。
5. **ModelScope 与 HF 权重分片逐字节一致性未全量下载哈希**：本研究对 15 个核心文本/配置/tokenizer 文件做了 HF（按 commit SHA）与 ModelScope 的 SHA-256 一致性比对（全部一致），权重分片只读取了 ModelScope 分片头部与字节总大小（初始/1017/1214 头部 `total_size` 与文件总大小一致，且三个 checkpoint `config.json` 与 index 结构一致）。若需绝对确认两平台分片字节级一致，可在正式下载权重到参考环境时用 ModelScope 文件列表提供的 SHA-256 清单做全量校验（ModelScope `repo/files` API 直接给出每个 safetensors 分片的 SHA-256，HF LFS 文件亦可通过 `x-linked-etag` SHA-256 对照）。
6. **候选性能目标原始出处未核验**：地图 #12 中的四个候选 TPS/TTFT 数字不在本票据范围内，未做溯源，仅基于官方/厂商公开数据指出其口径不匹配风险。

---

## 附：主要一手来源索引

DeepSeek 官方模型与文档：
- HF 初始仓库（固定 commit）：https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6
- HF `-1017` 仓库（固定 commit）：https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518
- HF `-1214` 仓库（固定 commit）：https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522
- ModelScope 官方同名仓库（三个）：https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash 、 `.../DeepSeek-V4.1-Flash-1017` 、 `.../DeepSeek-V4.1-Flash-1214`
- DeepSeek 官方更新日志：https://api-docs.deepseek.com/updates
- DeepSeek 官方模型与价格：https://api-docs.deepseek.com/quick_start/pricing
- DeepSeek 官方 Chat Completion API 参数：https://api-docs.deepseek.com/api/create-chat-completion
- DeepSeek 官方新闻页：https://www.deepseek.com/en/news/deepseek-v4-1-flash/
- 技术报告 arXiv：https://arxiv.org/abs/2609.19969

DeepSeek 官方 GitHub：
- DeepInfer（commit `cdd32f0ce5827ccdb817745d961d27c5353ec61e`）：https://github.com/deepseek-ai/DeepInfer/tree/cdd32f0ce5827ccdb817745d961d27c5353ec61e （`README.md`、`doc/inference_deployment_qa.md`）
- deepseek-recipe（commit `935817c66f5d6e64838f419692545f06787e485f`）：https://github.com/deepseek-ai/deepseek-recipe/tree/935817c66f5d6e64838f419692545f06787e485f

厂商 / 第三方引擎官方一手资料：
- vLLM 官方配方：https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml
- vLLM 支持 PR：https://github.com/vllm-project/vllm/pull/56228 、 https://github.com/vllm-project/vllm/pull/56214
- NVIDIA Dynamo 官方配方：https://docs.nvidia.com/dynamo/dev/recipes/deepseek-v4-1-flash
