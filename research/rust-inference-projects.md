# 评估 mistral.rs、Candle 与 Burn 的 Rust 工程复用边界

- 票据：[`0xnicholas/Zealot#15`](https://github.com/0xnicholas/Zealot/issues/15)（`wayfinder:research`，父地图 #12）
- 研究日期：2026-12-24
- 研究对象与固定 commit（均为 2026-12-24 抓取时官方默认分支 HEAD）：
  - [`EricLBuehler/mistral.rs`](https://github.com/EricLBuehler/mistral.rs)：`3de766de0d2742f8362eef532d76f2be354bf9aa`（`master`，提交日期 2026-12-04，workspace 版本 `0.10.0`）
  - [`huggingface/candle`](https://github.com/huggingface/candle)：`e3e84bdddd7166561f862054a54a82fa49bde1b8`（`main`，提交日期 2026-12-12，workspace 版本 `0.11.1`）
  - [`tracel-ai/burn`](https://github.com/tracel-ai/burn)：`18e5e53238e79ead966751fa9895a34fe0b9f3b3`（`main`，提交日期 2026-12-23，workspace 版本 `0.23.0-pre.4`）
- 定位：遵守地图 #12 与 `GLOSSARY.md`——mistral.rs 是**参考实现**而非上游基线；Zealot 自研硬件无关的**引擎核心**与**设备后端**边界，CUDA C++、Ascend C、CANN 与原生库通过明确边界接入，不要求用 Rust 重写算子，也不把任何第三方模型框架直接内嵌为引擎核心。

## TL;DR

1. **mistral.rs 是“基于 Candle 0.11.1 的完整 LLM 推理应用栈”，不是可拆用的引擎库。** Server（`mistralrs-server-core`，axum）→ `MistralRs` 句柄（bounded `mpsc::Sender<Request>`）→ 独立 OS 线程上的 `Engine` 事件循环 → `dyn Pipeline`（模型前向/采样/缓存 trait）四层真实存在且可分别阅读，但层间通过内部类型（`Sequence`、`Request`、`EitherCache`、Candle `Tensor`/`Device`）直接耦合。其推理底座是 crates.io 的 `candle-core`/`candle-nn` 0.11.1（[workspace Cargo.toml](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/Cargo.toml)），CUDA 能力真实且深入（vLLM 派生 PagedAttention、FlashInfer、FA3 Hopper decode、FA2、cublasLt、NCCL TP、ISQ/FP8/NVFP4 量化、cuTile kernel、decode CUDA Graph），但**设备抽象最终落到封闭的 Candle `Device::{Cpu, Cuda, Metal}`**，没有硬件后端 trait。
2. **mistral.rs 的 Serving / Continuous Batching / Paged Attention / Prefix Cache / CUDA Graph 全部有生产形态实现，但结论是“仅参考 + 局部机制借鉴”，不依赖 `mistralrs*`、不 Fork 作基线。** 它满足地图给 mistral.rs 的定位（Rust 工程辅助对照、参考实现）。Paged 路径有 chunked prefill token 预算、块哈希前缀缓存（refcount + 惰性 LRU 复用）、重计算抢占（释放块、保留完整块进前缀缓存、不回换到 CPU swap）；CUDA Graph 是 **decode / spec-verify 专用**（prefill 明确不走图、batch bucket 上限 128、要求 device-side context lengths），这些边界条件对 Zealot 自研极有参考价值。
3. **Candle 是“张量与算子库”，Serving、Continuous Batching、块级 KV 管理、跨请求 Prefix Cache、统一 Pipeline、CUDA Graph 管理层全部不存在。** 它有的是：`BackendStorage`/`BackendDevice` 内部 trait 加上**封闭的 `Device` 枚举（仅 CPU/CUDA/Metal）**、丰富的 CUDA 内核与量化、`candle-flash-attn` 的 `flash_attn_varlen_paged_windowed`（接收外部 `block_table` 的 FA2 分页注意力算子）、NCCL（`cudarc/nccl`）以及仅针对图捕获期 H2D 拷贝防护的 `enable_cuda_graph_htod_cache`。**对 Zealot 的建议是：不在引擎核心暴露 Candle 类型；CUDA 设备后端内部可选依赖 `candle-core`/`candle-nn`（或仅参考其 kernel 实现，直接基于 `cudarc` 自研薄运行时），昇腾后端不经过 Candle。** 不 Fork Candle 主线来加 NPU `Device` 变体。
4. **Burn 是维护极活跃、后端抽象与图捕获接口设计最完整的通用 DL 框架，但不是在线 LLM Serving 引擎，也不支持 Ascend。** `burn-backend` 有真正的 `Backend` trait、`BackendTypes::GraphPrimitive` 与 `graph_prepare`/`graph_start_capture`/`graph_stop_capture`/`graph_replay` 方法（`burn-cubecl` 委托给 CubeCL runtime 的 graph capture/replay），`burn-dispatch` 还有 `External` 进程内后端插槽与 `#[backend_extension]` 宏。但：没有 OpenAI Serving、Continuous Batching、Paged Block 管理、Prefix Cache；KV cache 只是 `TensorCache` 张量级缓存；CUDA 走 **CubeCL JIT + fusion + autotune** 而非 FlashInfer/FA3/vLLM kernel；CubeCL 运行时列表只有 CUDA/ROCm/Metal/Vulkan/WebGPU/wgpu/CPU（无 Ascend），且当前 `Cargo.toml` 把 CubeCL 锁在 **git rev `7f27ca4364…`**（`0.12.0-pre.4`）。**建议：不依赖、不 Fork，仅参考 `Backend`/`graph_*`/`External` 接口设计。**

## 研究方法与来源

- 通过 `codeload.github.com` 下载上述三个固定 commit 的完整源码 tarball 并解压到临时目录（未改动 Zealot 主工作区文件，报告只在独立 worktree 提交），逐目录阅读 Cargo.toml、lib.rs 与核心模块源码。
- 通过 GitHub API（`gh api`）核验仓库元数据（许可证、stars、open issues、pushed_at）、最新 release/tag、crates.io API 核验 crates.io 发布版本与更新时间、默认分支近期提交日期分布。
- 许可证核验：mistral.rs 仓库主体 **MIT**（`LICENSE`；`mistralrs-paged-attn` 内 `src/cuda/pagedattention.cuh` 等保留 vLLM Apache-2.0 / FasterTransformer NVIDIA 版权头，Metal 部分有 `LICENSE-APACHE` 与 `NOTICE`）；Candle **MIT OR Apache-2.0**（部分文件另有版权头）；Burn **MIT OR Apache-2.0**（含 `NOTICES.md`）。若抽取 vLLM/FasterTransformer 派生的 `.cu` 文件，必须保留 Apache-2.0 版权与许可声明（Zealot 自身为 Apache-2.0，兼容）。
- 未做 GPU/NPU 实机编译与性能实测；文末单列「未实测与待核实清单」。

## 横向对比总表

| 维度 | mistral.rs @ `3de766d` | Candle @ `e3e84bd` | Burn @ `18e5e53` |
| --- | --- | --- | --- |
| 本质定位 | 基于 Candle 的全栈 LLM 推理引擎 + 服务 + SDK + Python 绑定 | 极简张量/算子库 + NN 层 + 模型参考实现（`candle-transformers`） | 通用深度学习框架（训练 + 推理 + 多后端 + 分布式算子执行） |
| Serving | 有：`mistralrs-server-core`（axum），OpenAI Chat/Completions/Responses/Models/Embeddings、Anthropic Messages、音频/图像、LoRA 管理、metrics、Swagger、SSE 流式 | 无 OpenAI/HTTP 推理服务（examples 为离线模型 demo） | 无 LLM Serving；`burn-remote` 是远程张量算子执行服务（WebSocket/iroh） |
| Continuous Batching | 有：迭代级调度 + 准入队列（`AdmissionPolicy`）+ 默认分桶调度 / Paged 调度两条路径 + chunked prefill token 预算 | 无 | 无 |
| Paged Attention | 有完整链路：`mistralrs-paged-attn`（CUDA/Metal kernel）+ `KVCacheManager`/`BlockPool` + `PagedAttentionScheduler` | 只有算子：`flash_attn_varlen_paged_windowed`（FA2，外部传入 `block_table`）；无块管理器；`candle-nn` 默认 KV cache 为连续预分配张量 | 无分页 KV 管理；`burn-nn` cache 为 `TensorCache`；CubeCL 有 tiled attention kernel 但非 vLLM 式块表分页体系 |
| Prefix Cache | 有，两套：非 paged `PrefixCacheManagerV2`（token 前缀树/共享前缀 + 容量淘汰）；paged 块哈希前缀缓存（链式 hash，含多模态特征与 LoRA generation 键，refcount + 惰性 LRU 复用） | 无 | 无 |
| 模型 Pipeline | `#[async_trait] pub trait Pipeline`（`Send + Sync` + 6 个 supertrait，对象安全，`&mut self`，`Box<dyn Any>` 输入），`normal`/`multimodal`/`gguf` 等实现 | 无统一 Pipeline trait；`candle-transformers` 各模型自定义 struct/forward，模型示例各自为政 | 无 LLM 推理 Pipeline trait；`burn-router`/`burn-capture` 的“图”是算子 IR 记录与转发，不是调度 pipeline |
| 多卡/并行 | NCCL TP（`nccl` feature，`ShardedVarBuilder`/`Comm`）+ `DeviceMapper` 按层跨设备摆放（含 CPU offload） | `nccl` feature（`cudarc/nccl`）与 `ShardedVarBuilder`；`llama_multiprocess` 为多进程 TP 示例；无跨阶段微批流水调度器 | `burn-shard` 提供按算子分片规则的 TP（`ShardBackend`）；`burn-router`/`burn-remote` 做算子路由；无 LLM 流水并行调度 |
| Tensor / Kernel | Candle `Tensor` + 自研 `mistralrs-quant`（ISQ/GGUF/FP8/MXFP4/NVFP4/HQQ/GPTQ/AFQ/UQFF/cuTile/routed MoE）+ `mistralrs-flash-attn` + FA3（`candle-flash-attn-v3` 与 paged-attn 内 FA3 decode）+ vendored FlashInfer | 自研 `candle-core`/`candle-kernels`（cuBLAS/cuBLASLt/NVRTC PTX、量化、GGUF）+ `candle-flash-attn`/`v3` + Metal kernels + 可选 `cutile` | `burn-tensor` + `burn-cubecl`（CubeCL JIT kernel，默认开 fusion 与 autotune）+ `burn-flex` CPU + `burn-cuda`（薄封装） |
| CUDA Graph | 有，decode / spec-verify 专用：bucket（小批量精确、粒度 8、上限 128）、启动预捕获、显存预算与捕获池、LoRA/投机解码适配、失败回退 eager；prefill 不捕获 | 无完整公开图捕获/重放管理 API；仅有 `enable_cuda_graph_htod_cache` 和 capture 状态检查；底层可用 `cudarc` | 有后端级 trait API（`graph_prepare`/`graph_start_capture`/`graph_stop_capture`/`graph_replay`），`CubeBackend` 委托 CubeCL client；`burn-capture` 是 IR 导出图，勿混淆 |
| 后端抽象 | 无自有硬件后端 trait；后端 = `candle_core::Device`（CPU/CUDA/Metal 封闭枚举）+ `DeviceMapper` | `BackendStorage`/`BackendDevice` trait 存在，但 `Device`/`Storage` 为封闭枚举（CPU/CUDA/Metal），外部新硬件须改 `candle-core`；自定义算子可走 `CustomOp` | 最完整：`Backend` trait（编译期泛型）+ `burn-dispatch` 运行时枚举分发 + `External` 外部进程内后端 + `#[backend_extension]` 自定义算子扩展 |
| 许可证 | MIT（含 vLLM/FasterTransformer Apache-2.0 派生文件、Apple Apache-2.0 Metal 派生） | MIT OR Apache-2.0 | MIT OR Apache-2.0 |

---

## 1. mistral.rs 深查（固定 commit `3de766de`）

源码根：`https://github.com/EricLBuehler/mistral.rs/tree/3de766de0d2742f8362eef532d76f2be354bf9aa`。下文链接均固定到该 commit。

### 1.1 Server / Engine / Pipeline 分层核验

**结论：三层命名和边界在代码里真实存在，且 Server 与 Engine 进程内解耦（channel 通信）、Engine 与 Pipeline 通过 trait 对象交互；但三者都属于同一推理语义体系，且都依赖 Candle 张量与 mistralrs `Sequence` 状态机，不能当成三个可独立拔插的通用 crate。**

1. **Server 层 = `mistralrs-server-core`（独立 workspace crate）+ `mistralrs-cli`**
   - 基于 **axum** + `tower-http`（CORS）+ `utoipa`（OpenAPI/Swagger，可选 feature）+ `tokio`（[`mistralrs-server-core/Cargo.toml`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-server-core/Cargo.toml)）。
   - 路由集中在 [`mistralrs_server_router_builder.rs`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-server-core/src/mistralrs_server_router_builder.rs) 的 `MistralRsServerRouterBuilder`：OpenAI `chat/completions`、`completions`、`responses`（含 get/cancel/delete）、`models`、`embeddings`、Anthropic `/v1/messages`（含 count_tokens）、音频转写/语音生成、图像生成、文件接口、LoRA 加载/卸载、模型 reload/unload/re-ISQ/校准/健康检查/metrics 等。crate 根文档明确其设计目标是“嵌入其他 axum 项目、挂接 mistral.rs server 生命周期”（[`lib.rs`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-server-core/src/lib.rs)）。
   - Server 状态是 `SharedMistralRsState`（即 `Arc<MistralRs>`），handler 不直接调用模型 forward，而是通过 [`handler_core.rs`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-server-core/src/handler_core.rs) 的 `create_response_channel`/`send_request` 走 `MistralRs::get_sender(model_id) -> tokio::sync::mpsc::Sender<Request>`（[`lib.rs#L1832`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/lib.rs#L1832)），每个请求带独立响应通道/streamer（`chat_completion.rs::create_streamer` 处理 SSE 与非流式、取消时断开接收端）。**这套“HTTP handler 只收参数/校验/转 SSE，Engine 独占请求队列”的边界与 Zealot 引擎核心诉求一致，值得参考；但请求类型是 mistralrs 自家的 `Request`/OpenAI 类型，且 crate 直接 `use mistralrs_core::*`，无法脱离 mistralrs 引擎单独当通用 OpenAI server 用。**
2. **Engine 层 = `mistralrs-core::engine::Engine` 与 `MistralRs` 门面**
   - `MistralRs`（[`lib.rs#L465`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/lib.rs#L465)）是面向用户/SDK/Server 的门面，持有 `get_sender` 返回的 mpsc 发送端、模型状态、LoRA 路由等；支持多模型/热重载（`reload_model`、`unload_model`）。
   - Engine 不在调用方 async task 里直接跑，而是 `thread::spawn` 起一个专属 OS 线程，在自建 tokio runtime 上 `rt.block_on` 执行 `Engine::run`（[`lib.rs#L1270-L1330`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/lib.rs#L1270)）。`Engine` 结构体约 2,300 行的 [`engine/mod.rs`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/engine/mod.rs#L205) 持有 `pipeline: Arc<Mutex<Box<dyn Pipeline>>>`、`scheduler`（`Arc<Mutex<Scheduler>>`）、`prefix_cacher`、channel receiver 等。
   - `Engine::run`（[`engine/mod.rs#L1846`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/engine/mod.rs#L1846)）是 async loop：`tokio::select!` 处理新请求/控制消息与步进触发，内部拆成 `run_default_scheduler_step`（L1180）和 `run_paged_attention_step`（L1367），并有 `admission.rs` 的 `AdmissionPolicy`/`AdmissionQueue` 按 `max_active_sequences` 与 pending 队列容量做准入。即它同时实现了 **request admission（准入）与 iteration-level scheduling（连续批处理步进）**。
3. **Pipeline 层 = `pipeline::Pipeline` trait 与各模型实现**
   - 定义在 [`pipeline/mod.rs#L1862`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/pipeline/mod.rs#L1862)：
     `#[async_trait::async_trait] pub trait Pipeline: Send + Sync + PreProcessingMixin + IsqPipelineMixin + CacheManagerMixin + MetadataMixin + AnyMoePipelineMixin`
     核心方法 `forward_inputs(&mut self, inputs: Box<dyn Any>, return_raw_logits: bool)`（L1912）与默认桥接的 `forward_step`（L1926），另有 `sample_causal_gen`、`sample_block_gen`（L2023/L2185）、`replay_cuda_decode_one_token`（CUDA decode graph 重放钩子）、投机解码挂接、LoRA runtime 钩子等。
   - 实现侧按模型/权重形态分文件：`normal.rs`（HF safetensors 文本模型）、`multimodal.rs`、`gguf.rs`/`ggml.rs`（量化 GGUF）、`embedding.rs`、`speech.rs`、`diffusion.rs`、`amoe.rs`（任意 MoE）等；Engine 侧以 `dyn Pipeline` 持有，说明该 trait 是对象安全的。
   - **工程含义**：`Pipeline` 把“tokenize/预处理 → KV cache 初始化与指令（`CacheInstruction`）→ 前向（普通 KV / PagedAttentionMeta / 混合 recurrent state）→ 采样/约束解码（llguidance）→ 响应拼装”全包在模型侧，Engine 主要负责调度与 sequence 状态推进。这与 Zealot“引擎核心不依赖具体模型架构、设备后端保留硬件专属优化”的分界不同：mistral.rs 的 `Pipeline` 直接返回/消费 Candle `Tensor` 和自家 `Sequence`，并耦合 ISQ/AnyMoE/多模态等超集接口（6 个 supertrait、输入用 `Box<dyn Any>` 类型擦除）。**作为分层蓝本可参考，不宜照搬 trait 形状，更不能直接依赖。**

### 1.2 Continuous Batching 与调度

- **双调度器**：[`scheduler/mod.rs`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/scheduler/mod.rs) 定义 `SchedulerConfig` / `SchedulerOutput`：
  - `Default`（[`default_scheduler.rs`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/scheduler/default_scheduler.rs#L227)）：非 PagedAttention 路径，`FCFS` backer + 按序列长度/媒体桶分桶（`BucketedSeqs`、`BucketingManager`），并存在固定批大小模式（`DefaultSchedulerMethod::Fixed(NonZeroUsize)`）；源码注释明确 `DefaultScheduler doesn't use PagedAttention prefix caching`（L398）。
  - `PagedAttentionMeta`（`PagedAttentionScheduler`，[`paged_attention/scheduler.rs#L109`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/paged_attention/scheduler.rs#L109)）：真正块表调度的主路径。支持 **chunked prefill**：`max_prefill_chunk_tokens`（L105）、`prefill_token_budget`（L196）按 token 预算与 batch size 计算 chunk size，`build_prompt_chunk_plan` 支持块对齐切分（L280 附近），并在 prompt admission epoch / frontier 控制下组成 chunk group（L232-L276）。
  - **抢占**：当 KV 块不足且 `waiting_prompt_preemption_enabled` 时，从 `running` 尾部弹出低优先级序列 `_preempt`（L1097-L1110、L1419-L1460）；`_preempt` 将序列置回 `Waiting`、释放块（若开 prefix caching 则 `cache_blocks` 保留完整块进缓存）、`num_computed_tokens` 重置为 0（实际重算，靠前缀缓存命中恢复），**不是 vLLM V0 式 swap-out 到 CPU 内存**。这是重要的真实能力边界。
- 推理步进与异步重叠：Paged 步通过 `pipeline.submit_step(...)` 提交，返回 `StepSubmission`（`Ready` 或 `Cuda`）；CUDA decode 可走 `CudaDecodeCompletionWorker` 异步完成步（[`engine/mod.rs#L1550-L1600`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/engine/mod.rs#L1550) 与 `engine/cuda_decode.rs`），减少 CPU 等待 GPU 的阻塞，但前向调度本身仍在单一 Engine 循环内串行推进。

### 1.3 Paged Attention 与 Prefix Cache

- **KV Block 与块池**：`mistralrs-core/src/paged_attention/` 下有 `kv_cache_manager.rs`（`KVCacheManager`）、`block_pool.rs`、`block_hash.rs`、`cache_allocation.rs`、`windowed_pool.rs`（滑窗模型池）、`cache_engine.rs`、`plan.rs`。`block_pool.rs` 文档注释（[L1-L12](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/paged_attention/block_pool.rs#L1)）写明设计：**O(1) 空闲链表头分配、LRU 淘汰顺序；释放的块保留 hash 以便未来复用，仅在重新分配时才真正清掉 hash**。`KVCacheBlock` 有 `ref_count` 与 `block_hashes`（L278 起），前缀保留用 refcount lease（`PrefixBlockRetention`/`PrefixBlockRetentionLease`，含引用计数防下溢检查）管理。
- **分页 kernel crate `mistralrs-paged-attn`**（workspace 独立 crate，feature `cuda` 默认随 `mistralrs-core/cuda` 拉入）：
  - CUDA 源码包含 `pagedattention_v2_f16.cu` / `f32` 等，头文件 `pagedattention.cuh` 明确标注 **Adapted from FasterTransformer v5.3 / Copyright (c) 2023 The vLLM team / Apache-2.0**（[`pagedattention.cuh`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-paged-attn/src/cuda/pagedattention.cuh)）——即 vLLM v1 时代的 v2 paged attention kernel 血统，支持 FP8 KV（`dtype_fp8.cuh`）、MLA（`concat_and_cache_mla_kernel.cu`）、`gather_kv_cache_kernel.cu`。
  - 还 vendored 了 **FlashInfer** 头文件与 `flashinfer_decode.cu`、`flashinfer_mla_decode.cu`（FlashInfer decode / MLA decode 集成，[`build.rs#L109-L125`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-paged-attn/build.rs#L109)），以及 **FA3 Hopper decode**（`src/cuda/fa3/fa3_decode_api.cu` + `third_party/flash-attention/hopper/...`，`FA3_CUTLASS_COMMIT = "62750a2b…"`，build.rs 用 nvcc 编译静态归档）。
  - `third_party/flash-attention` 已**随仓库 vendored**（目录内直接含 `hopper/`、`LICENSE`、`CUTLASS_LICENSE.txt`、`SOURCE_MANIFEST.sha256`），根目录无 `.gitmodules`，不是未初始化 submodule 陷阱。不过 CUDA 构建依赖 nvcc/CUDA toolkit 与 `cudaforge = "=0.1.6"`（workspace Cargo.toml L199），并支持 `MISTRALRS_CUDA_BUILD_ROOT`、`CUDA_NVCC_FLAGS` 环境变量。
- **Prefix Cache 双实现**：
  1. 非 Paged 路径：[`prefix_cacher.rs`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/prefix_cacher.rs) 的 `PrefixCacheManagerV2`：以 `Tokens(Vec<u32>)` 求公共前缀长度（`shared_prefix_len`），`CacheKey` 包含 token 序列与 `adapter_generation`（LoRA 代际隔离），基于 `IndexMap` 做缓存与容量淘汰；另有 `PagedPrefixCheckpoint` 管理 recurrent/混合模型的前缀状态快照。
  2. Paged 路径：块级链式哈希（`compute_block_hashes`、`BlockHash`、`BlockHashWithGroupId`）+ `PagedPrefixCacheValidator`（校验前缀块有效性）+ `block_pool` 的 hash 保留与惰性淘汰。多模态特征（`MultimodalFeature`）和 adapter generation 都进入缓存键，这一点设计得比一般 toy 实现严谨。
- 默认是否开启：CLI/SDK 提供 `with_no_prefix_cache`、`with_prefix_cache_n`（[`lib.rs#L631-L637`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/lib.rs#L631)）与 scheduler 的 `prefix_caching_enabled`；Paged 与非 Paged 路径能力不对等（非 Paged `DefaultScheduler` 不走 paged prefix caching），**选型或对照时必须确认跑的是 `PagedAttention` 模式**。

### 1.4 CUDA 能力与 CUDA Graph

- **CUDA 支持真实且覆盖完整栈**，但分散在 feature gate 与多个 crate 中：
  - `mistralrs-core` features：`cuda = ["candle-core/cuda", "candle-nn/cuda", "dep:cudaforge", "mistralrs-quant/cuda", "dep:mistralrs-paged-attn", "mistralrs-paged-attn/cuda"]`；可选 `flash-attn`（自研包装 crate `mistralrs-flash-attn`，FA2 CUDA）、`flash-attn-v3`（`candle-flash-attn-v3`）、`cudnn`、`nccl`（`mistralrs-quant/nccl`）、`cutile`（NVIDIA cuTile Rust DSL `cutile = "=0.3.1"`，含 paged in-place prefill kernel 与量化 kernel）（[`mistralrs-core/Cargo.toml#L124-L152`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/Cargo.toml#L124)）。
  - 注意：**workspace 中 `cuda`/`flash-attn` 不在 `default` features 里**（`mistralrs` 的 `[features]` 只有可选转发，CLI `default = ["code-execution"]`），源码默认编译是纯 CPU；跑 CUDA 必须显式 `--features cuda,flash-attn,nccl…`（具体组合以官方安装文档/Makefile 为准，未在本次逐个构建验证）。仓库提供 `Dockerfile`、`Dockerfile.cuda-13.0-ubi9`、`Dockerfile.cuda-all`。
  - 量化与 GEMM 自研层 `mistralrs-quant` 非常厚：cublasLt、bitsandbytes、blockwise_fp8、pertensor_fp8、mxfp4、mxfp8、nvfp4、hqq、gptq、gguf、afq、gemv、routed_gemv、routed_moe、lora、cutile 等。
- **CUDA Graph 能力边界（已逐行核实）**：
  - 代码位于 [`pipeline/cuda_graph/`](https://github.com/EricLBuehler/mistral.rs/tree/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/pipeline/cuda_graph)（`mod.rs` 约 1,700 行，另有 `buckets.rs`、`memory.rs`、`staging.rs`、`metadata.rs`、`events.rs`、`lora_tests.rs`、`tests.rs`）。底层用 cudarc stream capture（`cuStreamBeginCapture` 等），并处理了 `cuCtxSynchronize` 会使同 context 其他线程捕获失效的问题（最新 HEAD commit message 与代码中 capture guard 均体现这一点）。
  - **只捕获 decode / speculative decode，不捕获 prefill**：`cuda_decode_graph_batch_kind_supported` 只匹配 `RecurrentBatchKind::Decode | RecurrentBatchKind::SpeculativeDecode`（[`mod.rs#L1678`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/pipeline/cuda_graph/mod.rs#L1678)）；`CudaGraphDispatchReason` 枚举里的 `Prefill` 是“**不使用图分发的原因**”标签之一（[`events.rs#L112-L118`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/pipeline/cuda_graph/events.rs#L112)），即 prefill 步回退 eager。
  - **Batch bucket 规则**：小批量走精确桶（`q_len == 1` 的 target 模型有专用精确桶数 `TARGET_SINGLE_TOKEN_EXACT_BATCH_BUCKETS`，其余精确桶数 `CUDA_GRAPH_COARSE_EXACT_BATCH_BUCKETS = 8`），超过后按粒度 **8** 向上取整，**上限 `CUDA_GRAPH_MAX_BATCH_BUCKET = 128`**（[`mod.rs#L60-L66`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/pipeline/cuda_graph/mod.rs#L60)、[`buckets.rs#L15-L30`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/pipeline/cuda_graph/buckets.rs#L15)），超过 128 返回 `None`（回退 eager）。支持启动预捕获（`cuda_graph_precapture_batches`）与运行时按形状扩展缓存（带显存预算与驱逐）。
  - **适用条件**：模型所有层不得要求 host 端 context lengths（`cuda_graph_supported_for_model` 检查 `DecodePlan::requires_host_context_lengths`，[`mod.rs#L1685`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/pipeline/cuda_graph/mod.rs#L1685)），否则模型不支持图；还要求分页注意力可用、padding 可用、无冲突的投机模式等（见 `CudaGraphDispatchReason`）。此外支持 LoRA 常驻图与投机 verify 图，失败会 retire/禁用对应模型的 decode graphs 并回退 eager。开关由 `perf_flags::cuda_graphs_enabled()` 控制。

### 1.5 后端抽象与维护状态

- **后端抽象**：mistral.rs **没有自己的硬件后端抽象 trait**。模型、层、`DeviceMapper`（[`device_map/mappers.rs#L9`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/device_map/mappers.rs#L9)）和量化层全部以 `candle_core::Device` 为设备句柄，而 Candle 的 `Device` 是封闭枚举（见 §2.4）。多设备能力有两类：
  - 层映射（`DeviceMapper::map(input, layer)` / `device_for(layer)`）：把不同 layer 放到不同 CUDA 卡或 CPU 内存（naive layer-wise placement / offload），前向在层边界搬运激活；另有 `Topology`/`RingConfig` 配置。
  - NCCL Tensor Parallel：`distributed.rs` 注释 “TP uses parallel pipelines”（[`distributed.rs#L626`](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/distributed.rs#L626)），通过多 rank 并行 pipeline + NCCL 通信实现 TP。不是 vLLM 式跨节点独立流水阶段调度。
- **维护状态（2026-12-24 核验）**：
  - GitHub：未归档，约 7,974 stars、473 open issues，默认分支 `master`，最后 push/HEAD 为 **2026-12-04**（距研究日约 20 天）。License **MIT**。
  - 提交形态：主分支采用 PR squash 后**批量推入**方式，3 个月（2026-09-24 起）master 上共 **49 个提交**，例如 11-01～11-02 集中推入一批 PR（#2458～#2538），随后 11-07、11-09、11-20（#2561）、12-04（#2582）等。PR 编号已到 `#2582`，社区有外部贡献者修复 bug（最近 15 个提交中可见 UPENDRA SINGH、Sheng、m00dy、Jae Birdsall 等），但**绝大多数大特性与合并由唯一核心作者 Eric Buehler 完成**，bus factor 高。近 30 天 master 提交间隔较大（11-20 到 12-04 之间主分支无新 merge），属于“间歇性集中合入大特性”的节奏，不宜把单日 20 天的无提交直接解读为停更，但需认识到单人主导风险。
  - 发布与打包滞后（关键工程事实）：
    - GitHub Releases 最新为 **`v0.9.5`（2026-10-19）**，之前 `v0.9.4`（09-24）、`v0.9.3`（09-07）；而当前源码 workspace 版本已是 **`0.10.0`**（未发布状态）。
    - **crates.io 上的 `mistralrs` / `mistralrs-core` 最新版本仍停留在 `0.8.1`（2026-04-02 发布）**（经 crates.io API 实测）。即 0.9.x / 0.10.0 没有发布到 crates.io，想以 crate 形式依赖只能走 `git = "...", rev = "..."` 锁定。此外其 MSRV 要求 **`rust-version = "1.95"`**（workspace Cargo.toml）。
  - 对 Candle 的依赖是 **crates.io 正式版 `0.11.1`**（不是 fork 的 Candle！），说明 mistral.rs 与 Candle 上游保持兼容，其大量定制 kernel 放在自己 workspace crate（`mistralrs-quant`、`mistralrs-paged-attn`、`mistralrs-flash-attn`）里，而非 fork Candle。这一点对 Zealot 有启发：**定制 CUDA kernel 放在自有 crate、通过 Candle 自定义算子或独立封装接入，是绕过“必须 fork Candle”的可行模式。**

---

## 2. Candle 深查（固定 commit `e3e84bde`）

源码根：`https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8`。workspace 版本 `0.11.1`，许可证 `MIT OR Apache-2.0`。

### 2.1 Serving、Continuous Batching、Paged KV 与 Prefix Cache

- **Serving：无。** workspace members 为 `candle-core`、`candle-nn`、`candle-datasets`、`candle-examples`、`candle-pyo3`、`candle-transformers`、`candle-wasm-*`、`tensor-tools`（[`Cargo.toml`](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/Cargo.toml)）。`candle-flash-attn`、`candle-flash-attn-v3`、`candle-kernels`、`candle-metal-kernels` 等在 `exclude` 中单独构建发布，但版本同步为 `0.11.1`。全仓没有 OpenAI HTTP server 或请求调度引擎；`candle-examples` 是各模型的单文件/多进程 demo。
- **Continuous Batching：无。** 没有 iteration-level scheduler、running/waiting 队列、抢占或 token budget。`candle-datasets/src/batcher.rs` 只是训练数据集组 batch 工具。
- **KV Cache 与 Paged Attention**：
  - `candle-nn/src/kv_cache.rs` 提供 [`KvCache`](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-nn/src/kv_cache.rs#L83)（`Cache` 预分配 `(batch, kv_heads, max_seq_len, head_dim)` 连续张量，`append` 写入指定位置/拼接）与 `RotatingKvCache`（滑窗环形缓存）。它是**单模型实例级的连续张量缓存**，不跨请求共享、无块表、无 block pool。各模型在 `candle-transformers` 中持有自己的 cache 实例。
  - 但 `candle-flash-attn`（v0.11.1）确实提供了**分页块表注意力 CUDA 算子**：[`flash_attn_varlen_paged_windowed`](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-flash-attn/src/lib.rs#L991)，签名接收 `q, k, v, seqlens_q, seqlens_k, block_table, mm_prefix_ranges, max_seqlen_q, max_seqlen_k, softmax_scale, window_size_left/right, page_block_size, softcap`，支持 varlen Q、分页 KV block table、滑窗、softcap（输出 `(total_q, num_heads_q, head_size)`）。另有非分页 `flash_attn_varlen`、alibi、windowed 等变体。
  - `candle-flash-attn-v3`（FA3）公开函数列表（`src/lib.rs`）有 `flash_attn`、`flash_attn_windowed`、`flash_attn_varlen` 等，未见与 FA2 对应的公开 `flash_attn_varlen_paged_windowed` 函数（仓内虽有 `copy_paged_sm90_tma*.hpp` 头文件，但公开 Rust 入口未确认分页封装）。
  - `candle-flash-attn` 的 `build.rs` 使用 `cudaforge = "0.1.2"` 并在构建时 **从 GitHub 自动拉取 CUTLASS**（`CUTLASS_COMMIT = "7d49e6c7…"`，`with_cutlass(Some(CUTLASS_COMMIT))`，[build.rs#L132](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-flash-attn/build.rs#L132)）——离线/受限网络构建环境需要预置缓存或自行处理。
- **Prefix Cache：无。** 没有任何跨请求前缀复用机制。若用 Candle 做底座，前缀缓存、块哈希、引用计数与淘汰全部要 Zealot 自研（本来也属于 Zealot 引擎核心职责）。

### 2.2 模型 Pipeline 与多卡

- `candle-transformers` 提供大量 HF 模型实现（Llama、Qwen2/Qwen3/MoE、Mistral 等），形式是常规 struct + `forward(&self, xs: &Tensor, ...)`，**没有跨模型统一的推理 `Pipeline` trait、没有连续批处理输入元数据结构（如统一 block table/slot mapping 接口）**。每个模型对 KV cache、mask、position ids 的处理各自实现，接入连续批处理需要逐模型改造（mistral.rs 正是做了这层改造并维护在自家 `pipeline/` 与 `models/` 中）。
- 多卡：有 `nccl` feature（`candle-core/Cargo.toml#L52`：`nccl = ["cuda", "cudarc/nccl"]`）和 `ShardedSafeTensors`/`ShardedVarBuilder`；示例 [`candle-examples/examples/llama_multiprocess/main.rs#L169-L184`](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-examples/examples/llama_multiprocess/main.rs#L169) 演示了每进程一个 `CudaDevice::new(rank)`、`Comm::from_rank(device, rank, num_shards, id)` 的多进程张量并行。没有流水线并行微批调度框架。

### 2.3 Tensor / Kernel 与 CUDA Graph

- **Tensor/Kernel 是 Candle 的主业，也是三者中作为 CUDA 张量底座最直接可用的部分**：
  - 张量核心：`Tensor`（内部 `Arc` 引用计数存储 + `Layout`/stride，支持 broadcast/strided 视图、autograd `backprop.rs`、`safetensors`/npy/pickle 加载、GGUF 量化张量 `quantized/`）。
  - CUDA 后端：基于 `cudarc = "0.19.10"`（workspace Cargo.toml 指定 features `cublas`、`cublaslt`、`curand`、`driver`、`nvrtc`、`f16`、`f8`、`dynamic-linking` 等）；`candle-kernels` 放自研 `.cu` kernel（elementwise、reduce、sort、quantized matmul、gguf 等）；支持可选 `cutile` feature（`cutile = "=0.5.0"`，`candle-core/src/cuda_backend/cutile.rs`）与 `CustomOp1/2/3`（`custom_op.rs`）或 `apply_op*` 自定义算子接入外部 CUDA kernel，不必修改 Candle 源码即可加自定义算子（在 CUDA `Tensor` 上运行）。
  - 量化与 BLAS：CPU 用 `gemm` crate、可选 MKL / Accelerate，支持 GGML 风格量化点积与量化 matmul。
- **CUDA Graph：Candle 本体不提供完整的 capture/replay 封装 API。** 在 `candle-core`/`candle-nn`/`candle-transformers` 中检索不到公开的高层 `CudaGraph` 捕获/重放管理类型；实际存在的是 `cuda_backend/device.rs` 中的 capture 期间安全保护：[`enable_cuda_graph_htod_cache`](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/cuda_backend/device.rs#L92)（RAII guard，在捕获前预热/缓存 H2D 上传缓冲，捕获中拦截未缓存的主机数据上传并报错 `"CUDA graph capture cannot upload uncached host data"`，L92-L240）。这反而证明：**Candle 的预期用法是由上层引擎（如 mistral.rs）自行通过 cudarc stream/graph API 做图捕获与重放**，Candle 只保证张量算子在捕获时不做违规 H2D 分配。对 Zealot 而言，CUDA Graph 管理层必须自研（或基于 `cudarc` 封装）。

### 2.4 后端抽象与维护状态

- **后端抽象（关键限制）**：虽然 `backend.rs` 定义了 [`BackendStorage`](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/backend.rs#L6) 和 [`BackendDevice`](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/backend.rs#L141) 两个 trait，但：
  - [`Device`](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/device.rs#L16) 是封闭枚举：
    `pub enum Device { Cpu, Cuda(crate::CudaDevice), Metal(crate::MetalDevice) }`；`DeviceLocation` 同样封闭。`Storage` 也是封闭枚举（CPU/CUDA/Metal），大量算子 match `Device`/`Storage` 分发。
  - 因此**第三方无法在不修改 `candle-core` 源码的前提下实现一个 `AscendDevice` 塞进 `Device` 枚举**。要给 Candle 加昇腾后端，只能 Fork `candle-core` 并改动全 crate 的 match 分支与 storage 类型（工作量与长期跟随成本都很高）。
  - 可行的非侵入方式有两种（若选 Candle）：(a) 仅在 **CUDA 设备后端内部** 使用 Candle `Tensor`，对外暴露 Zealot 自己的张量句柄；自定义 kernel 通过 Candle 的 custom op 机制接入；(b) 完全不用 Candle 张量，只用 `cudarc` + 自研 kernel 封装（或抽取 Candle 的 `.cu` kernel 源码，Apache-2.0/MIT 许可友好），这样 Zealot 的 `设备后端` trait 完全自主，昇腾后端走同一接口的另一实现。
- **维护状态（2026-12-24 核验）**：
  - GitHub：未归档，HuggingFace 官方组织维护，约 **21,598 stars、1,167 open issues**（issue 积压较多），HEAD 为 **2026-12-12**（`pushed_at` 2026-12-17）。
  - 提交节奏：默认分支 `main` 在 2026-09-24～2026-12-24 共 **21 个合并提交**。最近 10 个提交时间跨度从 10-31 到 12-12，作者包括 `ivarflakstad`（版本 bump 0.11.1）、`Jesse Glass`、`WatNeru`、`Éric Jacopin`、`Li Jinquan`、`Matt` 等，说明仍有多名贡献者在提 PR 并被合入，但主分支合并频率偏慢（每月约 7 个 merge commit），PR 合并周期可能较长（如 #4067、#4097、#4165 于 12 月合入）。
  - 发布：`candle-core`/`candle-nn`/`candle-kernels`/`candle-flash-attn` 在 crates.io 最新均为 **`0.11.1`（2026-10-31）**，累计下载量千万级（`candle-core` 约 14.4M），生态采用度远高于 mistral.rs crate 本体；tag 列表最新为 `0.11.0`（`0.11.1` 为版本 bump commit 后直接发 crates.io，未在最新 10 个 tag 中见同名 tag）。

---

## 3. Burn 深查（固定 commit `18e5e532`）

源码根：`https://github.com/tracel-ai/burn/tree/18e5e53238e79ead966751fa9895a34fe0b9f3b3`（原 `burn-rs/burn`，现归属 `Tracel-AI/burn`）。workspace 版本 **`0.23.0-pre.4`**（pre-release），edition **2024**，resolver **3**，许可证 `MIT OR Apache-2.0`。

### 3.1 Serving、Continuous Batching、Paged Attention、Prefix Cache 与 Pipeline

- **均无 LLM Serving 层能力。** 需要避免被名字误导：
  - `burn-remote`（[lib.rs 文档](https://github.com/tracel-ai/burn/blob/18e5e53238e79ead966751fa9895a34fe0b9f3b3/crates/burn-remote/src/lib.rs)）是“远程张量执行”：客户端把算子操作通过网络（默认 iroh 加密传输，可选 WebSocket）发给 server，server 的 `TensorInterpreter` 在真实后端上逐个 replay 算子。它不是 LLM token 生成服务，没有 OpenAI API、连续批处理、KV 块管理或请求级调度。
  - `burn-router` 是 `BackendRouter`（把每次张量调用编码为 `burn_ir::OperationIr` 经 `RouterChannel` 发给 client），`burn-capture`（[lib.rs](https://github.com/tracel-ai/burn/blob/18e5e53238e79ead966751fa9895a34fe0b9f3b3/crates/burn-capture/src/lib.rs)）捕获 `burn_ir::GraphIr` + 权重，供导出器等工具使用（**注意：这不是 CUDA Graph 捕获**，名字极易混淆）。
  - 没有任何 continuous batching scheduler、admission 或 token budget。
- **Paged Attention / KV Cache / Prefix Cache：无分页 KV 体系。**
  - `burn-nn/src/modules/cache/`（`base.rs` 的 [`TensorCache`](https://github.com/tracel-ai/burn/blob/18e5e53238e79ead966751fa9895a34fe0b9f3b3/crates/burn-nn/src/modules/cache/base.rs#L11)、`autoregressive.rs`）是张量级缓存容器（保存 Tensor 并随步拼接/更新），供自回归层（如 `burn-nn/src/modules/attention/mha.rs`）使用，不感知块表或物理块池。
  - `burn-cubecl/src/kernel/attention/`（`tile.rs`、`tune/forward.rs` 等）有 CubeCL 写的 tiled attention 及 autotune 实现，但没有 vLLM 式 block_table + paged KV pool + prefix cache 组合。
- **模型 Pipeline**：`burn-nn` 的模型由 `Module`（`Config::new(...).init(&device)`）组合，典型 HuggingFace Burn 移植模型（如社区/官方模型示例）各自定义 forward；没有对应 mistral.rs `Pipeline` 那样的推理服务 Pipeline trait，也没有多阶段流水调度。多设备侧有 `burn-shard`（[lib.rs](https://github.com/tracel-ai/burn/blob/18e5e53238e79ead966751fa9895a34fe0b9f3b3/crates/burn-shard/src/lib.rs)：为每个算子定义 `Sharding` 规则，在多个成员设备上分片并行执行，`ShardBackend` 包装任意后端，面向**张量并行 TP**；不匹配分片规则的算子会 gather 后全量执行）和 `burn-communication`（面向 `burn-remote` 的传输抽象，非 NCCL/CANN 集合通信原语层）。

### 3.2 Tensor / Kernel、CUDA 后端与 CUDA Graph

- **Tensor/Kernel 架构与 Candle 根本不同：泛型 trait + CubeCL JIT**：
  - [`burn-cubecl`](https://github.com/tracel-ai/burn/blob/18e5e53238e79ead966751fa9895a34fe0b9f3b3/crates/burn-cubecl/src/lib.rs) 文档明确：所有 CubeCL runtime 共享同一个后端类型 `CubeBackend`（开启 `fusion` 时包一层 `burn_fusion::Fusion`），“CUDA, ROCm, Metal, Vulkan, WebGPU, wgpu and the CubeCL CPU runtime all share this one backend type: a tensor's `CubeDevice` says which runtime it uses”。
  - [`burn-cuda`](https://github.com/tracel-ai/burn/blob/18e5e53238e79ead966751fa9895a34fe0b9f3b3/crates/burn-cuda/src/lib.rs) 已是薄封装（类型别名 `Cuda`，`Device::cuda(index)`），默认 features 为 `std`、`fusion`（kernel 融合）、`autotune`（运行时 benchmark 选最快 kernel 变体）；文档写明“**CUDA driver is loaded at runtime, so building does not require the CUDA toolkit**”（运行时加载驱动，构建不需要 CUDA toolkit，因为 kernel 是运行时经 CubeCL 编译的）。这避免了 nvcc 构建慢的问题，但代价是算子性能依赖 CubeCL 的 kernel 生成与 autotune，而不是直接使用 vLLM/FlashInfer/FA3 的高度特化 CUDA kernel。
- **CUDA Graph / 图捕获 API 在 `Backend` trait 中是一等公民**（与 Candle 形成鲜明对比）：
  - `BackendTypes` 定义 `type GraphPrimitive: Clone + Send + Sync + Debug + 'static`（不支持的后端用空类型 `GraphUnsupported`）（[`burn-backend/src/backend/base.rs#L29-L65`](https://github.com/tracel-ai/burn/blob/18e5e53238e79ead966751fa9895a34fe0b9f3b3/crates/burn-backend/src/backend/base.rs#L29)）。
  - `Backend` trait 提供 `graph_prepare` / `graph_end_run` / `graph_start_run`（准备阶段先把 kernel 编译、autotune 测完、显存扩到位，避免捕获期编译）、`graph_start_capture`、`graph_stop_capture -> Result<BackendGraph<Self>, ExecutionError>` 与 `unsafe graph_replay(device, &graph)`（[base.rs#L556 起](https://github.com/tracel-ai/burn/blob/18e5e53238e79ead966751fa9895a34fe0b9f3b3/crates/burn-backend/src/backend/base.rs#L556)）。
  - `burn-cubecl` 实现了这些接口：`type GraphPrimitive = CubeGraph`（包装 `cubecl` client 返回的 `Graph` 与设备句柄），`graph_stop_capture` 调 `client.stop_capture()`，`graph_replay` 检查设备一致性后调 `graph.graph.replay()`（[`burn-cubecl/src/backend.rs#L93-L365`](https://github.com/tracel-ai/burn/blob/18e5e53238e79ead966751fa9895a34fe0b9f3b3/crates/burn-cubecl/src/backend.rs#L313)）。`burn-fusion`、`burn-dispatch`（`DispatchGraph`）也会转发/包装这套接口；`AutodiffBackend` 与 CPU `Flex` 则返回 `GraphUnsupported`。底层 `client.start_capture/stop_capture/Graph::replay` 属于外部 git 依赖 CubeCL 的实现（本次未展开 CubeCL 仓库逐行核验其 CUDA 驱动 API 映射与显存池行为，见文末未决项）。

### 3.3 后端抽象与维护状态

- **后端抽象设计是三者中最值得 Zealot 参考的**：
  - 编译期：`pub trait Backend: BackendTypes + FloatTensorOps<Self> + BoolTensorOps<Self> + IntTensorOps<Self> + ModuleOps<Self> + ActivationOps<Self> + QTensorOps<Self> + ...`（[base.rs#L124](https://github.com/tracel-ai/burn/blob/18e5e53238e79ead966751fa9895a34fe0b9f3b3/crates/burn-backend/src/backend/base.rs#L124)），张量原语类型由关联类型约束，设备由 `DeviceOps` 描述；并包含量化张量 `QTensorOps` 与 `GraphPrimitive`。
  - 运行时分发：`burn-dispatch` 按 feature 生成后端枚举分发（`Cube` 覆盖所有 CubeCL runtime、`Flex` CPU，以及 **`External` = `burn_router::BackendRouter<burn_router::external::ExternalChannel>`，“In-process backend supplied by the application”**，[`burn-dispatch/src/lib.rs#L30-L102`](https://github.com/tracel-ai/burn/blob/18e5e53238e79ead966751fa9895a34fe0b9f3b3/crates/burn-dispatch/src/lib.rs#L30)）——即第三方可以在**不 fork Burn** 的前提下插入进程内自有后端。
  - 自定义扩展算子：`burn-backend-extension` 提供 `#[backend_extension]` 宏，为自定义后端特有操作生成跨 dispatch、fusion 和 remote 的路由（[lib.rs 文档](https://github.com/tracel-ai/burn/blob/18e5e53238e79ead966751fa9895a34fe0b9f3b3/crates/burn-backend-extension/src/lib.rs)）。
  - **对 Zealot 的借鉴点**：Zealot 的 `设备后端` trait 也可借鉴“核心接口（设备、内存、stream/异步执行、集合通信、能力查询）+ 后端专属扩展 trait（CUDA Graph 捕获/重放作为可选能力接口，不支持时显式返回错误）+ 外部进程内后端注册点”的分层。但要注意 Burn 的 `Backend` 是**张量算子级接口**（数十个算子 trait），Zealot 要的是**设备/执行资源边界**（不让算子枚举锁死硬件特性，符合 `GLOSSARY.md` 的 `设备后端` 定义），所以只能参考机制、不能直接拿 `burn_backend::Backend` 当 Zealot 的设备后端接口。
- **维护状态（2026-12-24 核验）**：
  - GitHub：未归档，约 **16,509 stars、256 open issues**（issue 数明显少于另两者），HEAD **2026-12-23**（研究日前一天）。
  - 提交活跃度极高：默认分支 `main` 自 2026-09-24 起有 **753 个提交**（约每天 8 个），近 30 天活跃作者包括 `laggui`、`SamuelBelanger`、`louisfd`、`nathanielsimard` 等 Tracel 团队成员，属于多人团队全职推进。
  - 发布频繁但处于快速演进期：tag 有 `v0.22.1`、`v0.23.0-pre.1`～`pre.4`（`v0.23.0-pre.4` 发布于 2026-12-21），crates.io `burn` 最新也是 `0.23.0-pre.4`。**版本处于 pre-release，且架构刚经历过大重构**（`burn-cuda` 从独立后端变为 `burn-cubecl` 薄封装、`burn-dispatch` 引入等）。
  - **依赖锁定风险**：当前 `main` 的 workspace [`Cargo.toml#L218-L221`](https://github.com/tracel-ai/burn/blob/18e5e53238e79ead966751fa9895a34fe0b9f3b3/Cargo.toml#L218) 将 `cubecl`、`cubecl-common`、`cubecl-environment`、`cubecl-zspace` 全部锁定到 **git rev `7f27ca4364b46d287bf601c66c47aae96b193773`**（`Cargo.lock` 显示版本 `0.12.0-pre.4`），`cudarc` 锁定在 `0.19.10`。生产依赖 Burn 意味着必须连带接受其指定 git rev 的 CubeCL，且升级 Burn 会强制联动升级 CubeCL。
  - 生态/硬件覆盖：CubeCL 支持列表明确只有 CUDA、ROCm、Metal、Vulkan、WebGPU/wgpu、CPU，**没有 Ascend/CANN runtime**。若用 Burn 接昇腾，要么为 CubeCL 写一整套 Ascend JIT runtime（巨大工程，超出引擎边界），要么绕过 CubeCL 自己实现 `Backend` 全部算子 trait 或接入 `External` 后端（自己用 CANN/Ascend C 实现所有张量算子）——对首发聚焦 CUDA、后续适配昇腾的 Zealot 而言，**Burn 并没有省下昇腾适配的核心工作**。

---

## 4. 对 Zealot 的复用决策建议（自研 / 依赖 / Fork / 仅参考）

先对齐地图 #12 的硬约束与 `GLOSSARY.md`：
- Rust 承担 Serving、Engine Core、调度、KV Cache、运行时与资源管理；CUDA C++ / Ascend C / CANN 与原生库经明确边界接入。
- **引擎核心**不依赖具体模型架构、CUDA 或 CANN 接口；**设备后端**提供设备、内存、异步执行、集合通信、能力查询，并允许保留硬件专属优化（不能退化成统一最低公共同步接口）。
- mistral.rs 是参考实现，**均不成为上游基线**；vLLM 是 CUDA 功能与硬性能基线。

### 4.1 决策矩阵

| 模块 / 维度 | mistral.rs | Candle | Burn |
| --- | --- | --- | --- |
| OpenAI Serving / 流式 / 取消 | **仅参考**（axum 路由/SSE/取消用 channel 断连的设计可参考；不依赖 `mistralrs-server-core`） | 无此能力（不涉及） | 仅参考（`burn-remote` 与 LLM Serving 无关，不建议参考其协议层） |
| Continuous Batching / 准入 / 抢占 | **仅参考 + 自研**（自研 Zealot Scheduler；参考其 admission 队列、chunked prefill token budget、recompute 抢占与分桶策略） | 无此能力 | 无此能力 |
| KV Block 管理 / Prefix Cache | **仅参考 + 自研**（重点参考 `block_pool.rs` 的链式 hash + refcount + 惰性 LRU 保留复用；自研 Zealot 块池与前缀缓存） | 无此能力（自研） | 无此能力（自研） |
| Paged Attention Kernel（CUDA） | **仅参考源码；短期可临时依赖验证，长期优先对接上游 kernel**（`mistralrs-paged-attn` 内核本身来自 vLLM/FlashInfer/FA3；建议 Zealot 直接集成/封装上游 FlashInfer、FA 或按 Apache-2.0 保留版权抽取所需 `.cu`，避免引入整个 crate 的 Candle metadata 耦合与 nvcc 构建链） | **可选依赖（限 CUDA 后端内部）**：若首发用 Candle 张量底座，`candle-flash-attn` 的 `flash_attn_varlen_paged_windowed` 可直接作为过渡 kernel；否则参考其实现 | 仅参考（CubeCL tiled attention，非 vLLM 式分页体系） |
| 模型执行接口（Pipeline） | **仅参考、接口自研**（参考 Engine↔`dyn Pipeline` 职责划分；不照搬 6+ supertrait 与 `Box<dyn Any>`） | 仅参考各模型结构实现（`candle-transformers` 层定义写法可借鉴） | 无对应接口；仅参考 `Module` 组织 |
| Tensor / Kernel 底座 | **不依赖 `mistralrs*` 作底座**；量化实现可仅参考 | **可选依赖（严格限定在 CUDA 设备后端 crate 内部，不泄露到引擎核心）**；或者**仅参考 kernel + 直接基于 `cudarc` 自研薄运行时**（见 4.2 取舍） | 不依赖；仅参考（CubeCL JIT + fusion/autotune 路线） |
| CUDA Graph | **仅参考 + 自研管理层**（bucket 粒度/上限、启动预捕获、显存预算、host context length 限制、LoRA/投机扩展、失败 retire 回退 eager） | **自研管理层**（直接用 `cudarc` stream/graph API；可参考 Candle 的 capture 期 H2D 缓存防护思路） | **仅参考 trait 设计，自研 CUDA 管理层**（参考 `graph_prepare` 预编译预热与 `graph_replay` 显式设备校验设计） |
| 设备后端抽象（面向 CUDA + 未来昇腾） | **仅参考反面边界**：证明把设备类型锁在 Candle `Device` 上会导致 NPU 无法进入 | **不采用 `Device` 作为 Zealot 后端抽象；不 Fork Candle 加 NPU 变体** | **仅参考机制**（`Backend` 能力拆分、`GraphPrimitive` 可选能力、`External` 后端插槽、`#[backend_extension]` 扩展算子）；不依赖 crate |
| Fork 建议 | **不 Fork 作基线/长期维护分支**；必要时仅短期内部补丁或抽取 Apache-2.0 内核源码 | **不 Fork `candle-core` 主线来加 NPU**；若后端内部依赖 Candle，仅在极端 bug 时短期 pin fork | **不 Fork** |

### 4.2 三条明确结论（给后续决策票据直接用）

1. **mistral.rs：只当“参考实现与局部代码/设计素材库”，绝不作为依赖底座或 Fork 上游。**
   - 理由：① 它的 Server/Engine/Pipeline 虽然分层清晰，但全部类型与 Candle `Tensor`/`Device` 和自家 `Sequence` 绑定，依赖它等于放弃自研引擎核心与设备后端边界；② 不支持昇腾（封闭 Candle `Device` + 大量 CUDA/Metal 专用路径）；③ crates.io 版本停在 0.8.1（2026-04），0.9.x/0.10.0 只能 git pin，主分支间歇性大批合入且核心作者单点风险高。
   - 重点研读清单（直接对应 Zealot 后续模块设计）：`engine/admission.rs`（准入）、`paged_attention/scheduler.rs`（chunked prefill budget、抢占与块分配交互）、`paged_attention/block_pool.rs` + `block_hash.rs`（前缀缓存 refcount/惰性 LRU/多模态与 LoRA 键隔离）、`pipeline/cuda_graph/{mod,buckets,memory}.rs`（decode graph 生命周期与显存预算）、`mistralrs-server-core/{handler_core,streaming,chat_completion}.rs`（请求通道与 SSE 流式取消）。

2. **Candle：要么“限定在 CUDA 设备后端内部的可选依赖”，要么“只借 kernel 源码、自研基于 `cudarc` 的薄张量运行时”；绝不把它当跨硬件后端抽象，也绝不 Fork 加 NPU `Device`。** 两条路径的取舍建议如下（需由后续模型执行与 kernel 决策票据最终拍板）：
   - **路径 A（依赖 `candle-core`/`candle-nn` = `0.11.1` 于 CUDA 后端内部）**：上手快，权重加载（safetensors/GGUF）、量化 matmul、基础算子、cuBLASLt、`cudarc` 0.19 集成现成；还能用 `CustomOp`/`apply_op` 在 Candle `Tensor` 上挂自研分页/MLA/MoE CUDA kernel，并借 `candle-flash-attn` 的分页 varlen kernel 快速打通首版 CUDA 正确性。代价：所有跨设备张量必须在 Zealot 自己的后端句柄内包装（引擎核心只见 Zealot 类型），并且要处理 Candle 张量生命周期/显存池对 CUDA Graph 捕获与 KV 块地址稳定性的约束（用 `enable_cuda_graph_htod_cache` 与自研 capture workspace）。
   - **路径 B（不依赖 Candle 张量，直接 `cudarc` + 自研张量/显存池 + 抽取开源 CUDA kernel）**：设备后端完全自主（块显存分配、stream 生命周期、异步执行与图捕获都可控），与昇腾后端对称性最好；代价是要自己补权重加载/量化 GEMM 对接与 kernel 集成胶水。若地图后续优先看“vLLM 级性能对照 + CUDA Graph 显存池精确控制”，路径 B 的长期上限更干净；若想缩短首版端到端时间，可用路径 A 过渡但把接口隔离做硬。
   - 无论选哪条，Serving、Continuous Batching、Paged Block 管理、Prefix Cache、CUDA Graph 管理层都**自研**。

3. **Burn：不依赖、不 Fork；仅把它的后端与图捕获接口设计当参考资料。**
   - 它对 Zealot 的最大价值是证明了在 Rust 里用 trait 表达“可选图捕获能力 + 外部后端插槽 + 自定义扩展算子”的可行设计。但它的张量执行绑定 CubeCL JIT（git rev 依赖、0.23-pre 快速变动）、CUDA kernel 性能路线与 vLLM/FlashInfer 路线不同、CubeCL 不支持 Ascend、且完全没有 LLM 在线服务所需的任何调度与缓存管理。引入它会同时抬高依赖风险与昇腾适配复杂度，收益不对等。

## 5. 未实测与待核实清单（如实标注）

1. **未做实机编译与运行**：本次研究环境为 macOS（无 NVIDIA CUDA GPU 与昇腾 NPU），所有结论来自固定 commit 源码静态阅读与官方仓库/crates.io API 元数据，未实测任何吞吐、时延或无损解码一致性。
2. **CubeCL 图捕获底层细节未逐行核验**：Burn `graph_replay` 调用的 `client.start_capture()` / `stop_capture()` / `Graph::replay()` 位于外部 git 依赖 `tracel-ai/cubecl`（rev `7f27ca43…`）中，不在本次三个仓库内；其内部是否严格对应 `cudaStreamBeginCapture`/`cudaGraphLaunch`、显存池如何分配与复用未核验（不影响“不依赖 Burn”的结论）。
3. **`candle-flash-attn` 与 `mistralrs-paged-attn` 在 CUDA Graph 捕获期的显存稳定性**：Candle 提供了 H2D 缓存保护，但这两个 kernel crate 内部工作区张量分配（如 FA2 softmax lse / tmp buffer 每次 `apply_op` 新建）在捕获图重放时如何固定地址，未实机验证；若采用它们做图捕获，需先做一次捕获/重放原型验证（对应地图 CUDA Graph 后续票据）。
4. **默认 feature 与 CLI 参数组合**：mistral.rs 各 CUDA 组合 feature（`cuda`/`flash-attn`/`flash-attn-v3`/`cudnn`/`nccl`/`cutile`）的推荐组合以官方安装文档与 Dockerfile 为准，本次核对了 `Cargo.toml` feature 定义，未逐一跑通 `cargo build --features ...`。
5. **GitHub 活跃度统计口径**：3 个月提交数统计的是默认分支 commit（squash merge 后一批多个 PR 可能集中在少数 merge commit 中），不等同于 PR 评审活动总量；open issues 数包含 PR 与各类未关闭项，未进一步按 label 拆分。
