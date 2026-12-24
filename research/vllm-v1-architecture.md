# 研究 vLLM V1 调度、KV Cache、执行与 Serving 协同设计

- **对应票据**：[Zealot Issue #14](https://github.com/0xnicholas/Zealot/issues/14)
- **所属地图**：[Zealot Issue #12](https://github.com/0xnicholas/Zealot/issues/12)
- **调查日期**：2026-12-24
- **固定参考版本**：vLLM **`v0.35.0`**（2026-12-08 发布的最新正式版；tag 指向提交 [`4cc0dd4cb95e7cbe783e2532778520cfda95b914`](https://github.com/vllm-project/vllm/commit/4cc0dd4cb95e7cbe783e2532778520cfda95b914)）
- **源码链接约定**：下文所有形如 `vllm/v1/...:Lx-Ly` 的引用，均可在 `https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/<路径>#Lx-Ly` 永久链接下逐行复核；关键位置直接附链接。
- **证据分级**：**[源码]** 已读取上述固定提交对应文件并核对行号；**[文档]** vLLM `v0.35.0` 官方文档/同版本 `docs/` Markdown；**[推断/建议]** 由事实推导、供 Zealot 决策参考的设计判断；**[未核实]** 本次未展开或无法静态确认的事实（汇总见 §12）。
- **方法与限制**：本报告是**静态源码与官方文档研究**，未在 CUDA GPU 上编译或实测 vLLM v0.35.0。对齐 `GLOSSARY.md`：vLLM 在 Zealot 中是**参考实现**和 CUDA **性能基线**，不是上游基线；Zealot **引擎核心**语义应独立于模型架构、CUDA 与 CANN 接口。

---

## 0. 先澄清术语：「vLLM V1」在 v0.35.0 指什么

vLLM 的「V1」有两个不同层次，混用会直接误导 Zealot 的接口设计：

1. **V1 引擎架构（Engine V1）**：2025 年引入的整体重构，核心组件是 `EngineCore`（独立进程）、V1 `Scheduler`（`vllm/v1/core/sched/scheduler.py`）、`KVCacheManager` / `BlockPool`（`vllm/v1/core/`）、`Worker` / `GPUModelRunner`（`vllm/v1/worker/`）以及新的 `AsyncLLM` / `OutputProcessor` / `Detokenizer`（`vllm/v1/engine/`）。**本票据要求的 Engine Core、Scheduler、KV Block、Prefix Cache 等主题都属于这一层，在 v0.35.0 全部是现役主路径。**
2. **旧 Model Runner V1（MRV1）**：指旧的单体 `vllm/v1/worker/gpu_model_runner.py` 及其 `InputBatch`/`CachedRequestState` 持久批实现。官方已承认其早期设计存在根本性技术债，推出 Model Runner V2（MRV2）替代（[官方 `model_runner_v2.md`](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/docs/design/model_runner_v2.md)）。据 v0.34.0 Release Notes 与本分支已有研究（`research/vllm-ascend-baseline.md`），**MRV1 在 v0.34.0 被移除**。因此 v0.35.0 目录下仍然叫 `vllm/v1/worker/gpu/model_runner.py`（类名 `GPUModelRunner`），**但它的代码已经是 MRV2**：例如文件头引入 `InputBatch`（`vllm/v1/worker/gpu/model_runner.py:134`）、类定义在 `:209`、存在 `execute_model`（`:1865`）与 `sample_tokens`（`:2279`）两阶段入口、用 `dispatch_cg_and_sync_dp` 和显式 `cudagraph_manager` 管理图（`:1933-1948`）。

**对 Zealot 的直接含义**：调度、KV Cache、连续批处理等 V1 引擎语义应当继承；执行器侧不能照搬旧 MRV1 的持久批代码，反而应吸收 MRV2 官方总结出的修正原则（持久状态与单步输入解耦、无隐式 CPU-GPU 同步、显式图管理），同时剔除 Python/Triton/PyTorch 特有的实现手段。

---

## 1. 结论速览

1. **引擎与执行解耦靠「纯数据调度输出 + 两阶段执行接口」**。`EngineCore` 跑在独立进程里，通过 ZMQ + MessagePack 与 API 前端通信；引擎核心每个循环做 `schedule() -> executor.execute_model(...) -> 计算 grammar bitmask -> executor.sample_tokens(...) -> update_from_output()`（[core.py:710-740](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/engine/core.py#L710-L740)）。
2. **Continuous Batching 的本质是「无 prefill/decode 阶段区分，只追 `num_computed_tokens`」**。每个请求维护 `num_computed_tokens` 和目标 token 数，调度器每步给它分配预算内的增量 token，因此 chunked prefill、prefix caching、被抢占恢复和投机解码都统一进同一个循环（[scheduler.py:735-746](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L735-L746)）。**这是 Zealot 首版最应该继承的第一性语义。**
3. **Token Budget 在 v0.35.0 不是一个数，而是一组约束**：`max_num_scheduled_tokens`（计算预算，缺省回退 `max_num_batched_tokens`）与 `input_budget`（输入预算）双预算递减、`max_num_seqs`（模型执行槽位数）与 `max_num_active_reqs`（运行准入上限）、`long_prefill_token_threshold`（防长 prefill 独占预算）以及 KV `watermark`（只约束新准入请求）。
4. **调度顺序固定为 running 优先、waiting 后准入；Chunked Prefill 默认开启，decode 天然优先**。running 循环先吃掉 decode（和被截断的续 prefill），剩余预算给 waiting 队首的新 prefill 分块。waiting 准入若因 KV 不足失败是 `break`（队头阻塞），而 running 循环里 KV 不足会触发抢占（[scheduler.py:917-1015](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L917-L1015), [scheduler.py:1521-1547](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L1521-L1547)）。**首版若照抄细节，需要注意「本步发生过抢占就整段跳过 waiting 准入」（`:1072-1073`）这一防抖语义。**
5. **抢占语义 = RECOMPUTE，无 CPU SWAP**。FCFS 抢 `running` 末尾（最后准入者），Priority 抢 `(priority, arrival_time)` 最大者；释放 KV 块和 encoder cache，`num_computed_tokens` 归零，重新入 waiting 队首/优先级队列；恢复重算时本地 prefix cache 可抵消共享前缀的计算（[scheduler.py:1877-1923](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L1877-L1923)）。**Recompute 模式、按策略选牺牲者、计数和可观测性应继承；CPU swap 交换区不应进入首版。**
6. **KV Block = 定长块 ID 间接寻址 + 引用计数 + 追加式块表（append-only block table）**。块对象在启动时全部预分配，用块内前后指针构成 O(1) 删除的双向空闲链表；释放后未缓存块走队头 LIFO 复用、带哈希缓存块走队尾 FIFO 形成 LRU 淘汰（[block_pool.py:681-722,812-851](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/block_pool.py#L681-L851)）。**注意 v0.35.0 源码比旧版设计文档更精细：无哈希块 prepend 到队头而非队尾**，这一点直接影响复用局部性。
7. **Prefix Caching = 前缀链式哈希 + 仅缓存满块 + 最后 1 token 必重算**。键为 `hash(parent_hash, block_token_ids, extra_keys)`，`extra_keys` 承载 LoRA、多模态哈希和 `cache_salt` 隔离；默认 `sha256`（可选跨语言可复现的 `sha256_cbor`）；命中查找上限为 `num_tokens - 1` 以逼出 logits（[kv_cache_manager.py:315-356](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/kv_cache_manager.py#L315-L356)）。命中块只增引用计数、不改已有块 ID（append-only），同哈希重复块延后清理——这套设计避免了每步搬动/重写块表，**非常适合 Rust 数据所有权模型**。
8. **异步调度的核心语义是「乐观推进 `num_computed_tokens` + 占位 token + in-flight 计数与迟到输出保护」**，而不是单纯把 GPU 调用放进线程池。`AsyncScheduler` 为未来步插入 `-1` 占位 token（[async_scheduler.py:18-62](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/async_scheduler.py#L18-L62)）；被抢占请求的未落地在飞输出标记为 stale，正常到达的迟到输出仍投递但不改已重置计数（`:1903-1915`）， abort 的迟到输出直接丢弃（`:2484-2492`）。**首版状态机必须预留 `num_in_flight_tokens` / stale 计数概念，即便首版只开 depth=1 重叠。**
9. **Worker/Model Runner 边界**：引擎核心只下发 `SchedulerOutput`（新请求全量数据、旧请求增量块/token 数、完成/重置集合），Worker 侧维护持久 `RequestState`、块表与采样状态；MRV2 用固定槽位 + staged writes + GPU gather 构造每步 `InputBatch`（`model_runner.py:1865-1899`）。**「`execute_model` 与 `sample_tokens` 分开」的直接动因是让 CPU 侧在 forward 在飞时计算结构化输出 bitmask**，不是硬件无关的必需抽象——Zealot 若首版结构化输出后置，可把采样合并进一次后端 step 接口，但应保留 bitmask/自定义 logits 注入点。
10. **采样必须在设备侧批量完成，且参数语义属于无损门禁**。顺序为 logits 拷贝到 FP32 → `logit_bias` → penalties（frequency/presence/repetition）→ `bad_words`/自定义 processor → temperature → `min_p` → `top_k`/`top_p`（[sampler.py:69-76,223-273](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu/sample/sampler.py#L69-L273)）。随机采样底层用基于 `(seed, position)` 的无状态 Gumbel-max Triton kernel（`gumbel.py:272-275`），混合批里有 greedy/显式 seed 等条件时整体回退非融合路径（`sampler.py:298-357`）。`n > 1` 不在调度器里做分支采样，而是前端 `AsyncLLM` fan-out 成 `n` 条独立子请求并由 `ParentRequest` 聚合（`async_llm.py:566-592`）——**这条语义极大简化了引擎核心，Zealot 应继承**。
11. **Serving 与引擎的分界线是「token 流」，文本处理在引擎输出侧之外完成**。token 级停止（EOS、`stop_token_ids`、`max_tokens`、`max_model_len`）在 EngineCore 判定（`vllm/v1/core/sched/utils.py:98-119`）；**字符串 `stop` 在前端输出处理进程/侧增量 detokenize 后判定并裁剪文本/多余 token**（`vllm/v1/engine/output_processor.py:851-861`）。客户端断开沿 `CancelledError` → `AsyncLLM.abort` → ZMQ `abort_requests_async` → EngineCore 释放块传播（`vllm/v1/engine/async_llm.py:831-867`）。
12. **vLLM 官方自己在 v0.35.0 已经用 Rust 重写北向 Serving 层来验证这条边界**（实验性 `rust/` crate `vllm-frontend-rs`，通过 ZMQ+msgpack 与 Python 引擎对话，或走 gRPC TITO `--remote-generation-url`）。它的 crate 分层（HTTP `vllm-server` → chat/工具解析 `vllm-chat` → tokenizer/增量 detok `vllm-text` → TITO 薄门面 `vllm-llm` → 引擎客户端）为 Zealot「Rust Serving + Rust 引擎核心 + 内部 TITO/事件契约」提供了直接的一手旁证（[rust/README.md:1-44](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/rust/README.md#L1-L44)）。

---

## 2. 进程模型与 Engine Core

### 2.1 进程拓扑与通信契约

官方架构文档（[Architecture Overview — V1 Process Architecture](https://docs.vllm.ai/en/v0.35.0/design/arch_overview/)）与源码一致：

| 进程角色 | 数量（单实例 DP=1, TP=T） | 职责 | 对应源码（v0.35.0） |
|---|---|---|---|
| API Server 进程 | 默认 1（DP 时可扩展） | OpenAI HTTP/SSE、tokenize、chat 模板渲染、输入/输出后处理、取消转发 | `vllm/entrypoints/launchers/api_server/`、`vllm/entrypoints/openai/` |
| Engine Core 进程（`EngineCoreProc`） | 1（每 DP rank 1 个） | 独占 Scheduler 状态、KV CacheManager、StructuredOutputManager、调度循环、向 Executor 下发步 | `vllm/v1/engine/core.py:132`（`EngineCore`）、`:1372`（`EngineCoreProc`） |
| GPU Worker 进程 | TP×PP 个（每 GPU 1 个） | 加载权重、设备初始化、KV 显存分配、forward、采样、图捕获 | `vllm/v1/executor/multiproc_executor.py`、`vllm/v1/worker/gpu_worker.py` |
| DP Coordinator（仅 DP>1） | 0 或 1 | 跨 DP 负载与同步步协调 | `vllm/v1/engine/coordinator.py` |

**通信与序列化**（**[源码]**）：

- 前端 `EngineCoreClient` 通过 ZMQ 与 EngineCore 通信：输入用 `ROUTER`（多客户端路由）/其他侧对应 socket，输出用 `PULL`/推送（`vllm/v1/engine/core_client.py:663-775`）。
- 载荷用 `msgspec.msgpack` 编码（`vllm/v1/engine/core_client.py:20,774-775`：`MsgpackEncoder` / `MsgpackDecoder`）；大块张量（如多模态 tensor）走 `tensor_ipc` out-of-band 传输（`vllm/v1/engine/core_client.py:774`）。
- `AsyncLLM` 运行在 API 进程内，本地维护 `OutputProcessor` 与后台 output handler（`vllm/v1/engine/async_llm.py:883-885`），用 `EngineCoreClient.add_request_async` / `abort_requests_async` 发送增删（`core_client.py:314,361`）。

**对 Zealot 的判断 [推断/建议]**：

- **跨进程隔离的收益**：vLLM 把 EngineCore 放进独立进程是为了绕开 Python GIL——防止 HTTP/tokenize/detokenize 抢占 busy loop 的 CPU 时间片，以及隔离 CUDA context。Rust 没有 GIL，Serving 与调度任务可用 tokio task/thread 隔离；但把引擎核心保持为**独立状态机（单线程拥有所有可变状态，消息驱动）**仍然值得继承，因为它让调度与 KV 分配天然串行无锁、易做确定性回放测试（直接服务 #27 原型与 #22 决策）。
- **传输实现（ZMQ + msgpack）属于 Python 生态工程选择**。Zealot 首版单机单卡可用进程内 channel（例如 bounded MPSC + 每请求输出流）承载同样的消息类型；若需前后端分离或类似 TITO 远程执行，再暴露 gRPC/IPC 传输，协议 schema 不应泄漏 Python pickle（vLLM 的 `sha256` 前缀哈希就用了 `pickle` 序列化，跨语言不可复现，见 §5）。

### 2.2 EngineCore 单步与主循环

**同步步 `step()`**（[core.py:710-740](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/engine/core.py#L710-L740)）顺序：

1. `if not self.scheduler.has_requests(): return {}, False`（无活请求直接空转返回）；
2. `scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())`；
3. `future = self.model_executor.execute_model(scheduler_output, non_block=True)` —— 先非阻塞下发 forward；
4. **在等待 forward 完成的同时**计算 `grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)`（CPU 语法约束掩码）；
5. `model_output = self._wait_for_output(future)`；若为 `None`（非 pooling、非空批），调用 `self.model_executor.sample_tokens(grammar_output)`；
6. `_process_aborts_queue()` —— **在收输出前处理执行期间到达的 abort**，防止已取消请求继续产出；
7. `scheduler.update_from_output(scheduler_output, model_output)` 更新计数、检查停止、释放完成块，产出 `dict[client_index, EngineCoreOutputs]`。

**Busy loop**（`vllm/v1/engine/core.py:1860-1946`）：

- `_process_input_queue()` 在空闲时阻塞等待输入，一旦有待执行工作则排空当前 `input_queue` 内的待处理消息（`:1916-1919`）后返回，保证控制消息（add/abort/reset）在进入下一步前被消费。
- `_process_engine_step()` 调用 `step_fn()`，把 `EngineCoreOutputs` 非阻塞放入 `output_queue`；当本步没有执行模型但调度器仍有请求（例如等待异步 KV 加载）时 `time.sleep(0.001)` 让出 GIL（`:1940-1944`）。官方文档指出 busy loop 对 CPU 饥饿敏感（[optimization 文档 — CPU Resources](https://docs.vllm.ai/en/v0.35.0/configuration/optimization/)）。

**`SchedulerOutput` 与输出数据结构**（**[源码]** `vllm/v1/core/sched/output.py`）：

- `NewRequestData`（`output.py:42-84`）：携带完整 `prompt_token_ids`、`sampling_params`、全量 `block_ids: tuple[list[int], ...]`（按 KV cache group 分组）、`num_computed_tokens`（prefix cache 命中长度）、以及 `prefill_token_ids`（提示词加上恢复重算需要的输出 token）。**注释明确说明 worker 收到后只保留这一步所需内容**（`:86-89` 反 GC 追踪长列表也是为了降低 Python GC 开销）。
- `CachedRequestData`（`output.py:140-149`）：只携带 `req_ids`、**增量** `new_block_ids`、最新 `num_computed_tokens` 和 `num_output_tokens`（非 PP 时 `new_token_ids` 为空列表——非 PP 下 worker 自己有上一 token）。
- 另含 `num_scheduled_tokens: dict[str, int]`、`scheduled_spec_decode_tokens`、`finished_req_ids`（通知 worker 清理本地持久状态，每步清空，见 `scheduler.py:271-278,1958-1962`）、`reset_preempted_req_ids`（`:277-278`）。

**这条接口契约应当进入 Zealot 首版 [推断/建议]**：引擎核心不直接调用模型层，而是产出不可变的 `SchedulerOutput`（新增/恢复请求完整描述 + 继续运行请求增量 + 本步预算分配表 + 完成/抢占重置集合），设备后端据此更新持久请求槽与块表。Zealot 术语表中「引擎核心独立于具体模型、CUDA/CANN 接口」正落在这条数据边界上。

---

## 3. Scheduler、Continuous Batching 与 Token Budget

### 3.1 统一 token 推进模型（核心语义）

`schedule()` 开头的注释（[scheduler.py:735-746](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L735-L746)）把 V1 调度讲透了：

> 调度器里没有「decode 阶段」也没有「prefill 阶段」。每个请求只有 `num_computed_tokens` 和 `num_tokens_with_spec = len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids)`。每步尝试给请求分配 token，使 `num_computed_tokens` 追上目标。

- 一个请求在当前步要推进的 token 数为 `request.num_tokens_with_spec + request.num_output_placeholders - request.num_computed_tokens`（running 循环 `scheduler.py:845-849`；waiting 循环 `num_new_tokens = request.num_tokens - num_computed_tokens`，`:1377-1380`）。
- 对普通自回归生成，`num_sampled_tokens_per_step = 1`（pooling/扩散模型为 0，`scheduler.py:170-179`）：当 `num_computed_tokens` 追上全部已知 token（含最后 1 个 prompt token 或上一个已采样的 output token）时，本步分配 1 个位置去产生 logits 和采样新 token；当还在 prefill 中途时，差额可以远大于 1，被预算截断后即为 prefill chunk。
- **连续批处理的实现方式**：`self.running: list[Request]`（`scheduler.py:269`）按 FCFS/Priority 保留顺序；每步重新扫描并挑选参与本步的请求，完成或抢占的请求移出，新准入的请求在 waiting 循环末尾从队列弹出并加入 `self.running` 与 `scheduled_new_reqs`（`scheduler.py:1629-1646`；运行中请求加入 `scheduled_running_reqs` 见 `:1017-1025`）。不需要任何全局「rebatch」停顿或预定义 batch 槽位重排语义。

**请求状态机**（[request.py:427-468](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/request.py#L427-L468)）：

- 非终态：`WAITING`、`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`（语法编译完成才放行）、`WAITING_FOR_REMOTE_KVS`、`WAITING_FOR_STREAMING_REQ`、`RUNNING`、`PREEMPTED`。
- 终态（`status > PREEMPTED` 判定，`request.py:436-450`）：`FINISHED_STOPPED`、`FINISHED_LENGTH_CAPPED`、`FINISHED_ABORTED`、`FINISHED_IGNORED`、`FINISHED_ERROR`、`FINISHED_REPETITION`；映射到对外 `FinishReason`（`STOP` / `LENGTH` / `ABORT` / `ERROR` / `REPETITION`）。
- 请求内部核心计数（`request.py:142-205`）：`num_prompt_tokens`、`_all_token_ids`（prompt + output 拼接）、`_output_token_ids`（只读视图暴露给外部）、`num_computed_tokens`、`spec_token_ids`、`num_in_flight_tokens`、`num_output_placeholders`、`num_stale_output_tokens`。

**首版继承建议**：保留 `WAITING / RUNNING / PREEMPTED` 与终态集合、`num_prompt_tokens / num_computed_tokens / output_token_ids` 三元组；把远程 KV、流式输入 session、语法编译等待作为正交等待原因（或首版仅实现语法编译等待/普通等待枚举，避免一次性照搬 7 个状态枚举但语义未闭环）。

### 3.2 Token Budget 的精确组成（v0.35.0）

源码 `__init__`（[scheduler.py:148-164](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L148-L164)）和 `schedule()`（[scheduler.py:761-769,801-811](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L761-L811)）揭示了比「一个 `max_num_batched_tokens`」更细的预算结构：

| 预算/上限 | 含义与来源 | 作用范围 |
|---|---|---|
| `token_budget` | 初值 `max_num_scheduled_tokens`（若未配置则回退 `max_num_batched_tokens`，`:157-161,761`）；每调度一个请求减去 `num_new_tokens`（`:1023,1369`） | running 和 waiting 共享的每步总 token 预算 |
| `input_budget` | 初值 `max_num_batched_tokens`（`:764`）；减去 `num_new_tokens + draft_slots`（`:1024`）；用于限制输入处理/模型 forward 的 token 上限（含投机草稿槽位） | running/waiting 循环均检查（如 `:817-818,1125-1128`） |
| `max_num_seqs` / `max_num_running_reqs` | 模型 runner 持久槽位数（`:149-151`） | running 准入与 worker 持久批容量 |
| `max_num_active_reqs` | `max_num_active_seqs` 或回退 `max_num_seqs`（`:152-156`） | waiting 循环准入闸门：`num_running >= max_num_active_reqs` 时停止普通准入（`:1105-1108`） |
| `long_prefill_token_threshold` | 单个长 prefill chunk 的软上限；仅在 `enable_chunked_prefill` 且 `running+waiting` 请求数 > 1 时生效（`:796-805`）；自适应模式下保底 `input_budget // num_eligible_reqs`（`:806-811`） | 防止长 prefill 把其余请求的 decode 挤出预算 |
| `max_model_len` 上限 | `num_new_tokens` 不能超过 `max_model_len - num_computed_tokens - num_sampled_tokens_per_step`（`:856-863`） | 防上下文越界 |
| KV `watermark` | 传给 `KVCacheManager(watermark=...)`（`:397`），只在已有至少一个请求被调度且当前请求状态是 `WAITING`/`PREEMPTED` 时预留额外空闲块（[kv_cache_manager.py:566-573](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/kv_cache_manager.py#L566-L573)） | 给新准入请求保留安全边际，降低立刻把别人挤抢占的概率 |
| Encoder compute budget / `max_loras` | 多模态 encoder 计算与缓存配额、单批 LoRA 种类上限（`scheduler.py:315-328,1063-1070,1146-1156`） | 多模态/LoRA 特有，Zealot 首版纯文本无需实现 |

参数默认值解析：`EngineArgs` 中 `block_size`、`max_num_batched_tokens`、`max_num_seqs`、`enable_chunked_prefill` 初值是 `None`（[arg_utils.py:577,596-604,704](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/engine/arg_utils.py#L577-L604)），在 `_set_default_max_num_seqs_and_batched_tokens_args`（`arg_utils.py:3217-3306`）按 usage context、模型长度和平台默认补齐；若关闭 chunked prefill，强制把 `max_num_batched_tokens` 抬到至少 `max_model_len`（`:3260-3265`），保证任何 prompt 一步能放下（否则调度器直接 break）。**注意 v0.35.0 的具体数值常量在 `SchedulerConfig` 中，本次未展开该文件（见 §12 未核实项）；设计接口时不要硬编码某个默认数字，要在配置冻结票据（#22）显式给定。**

### 3.3 running 循环与 waiting 循环的非对称细节

这两段代码藏着很多决定公平性/尾延迟的真实行为，不能只看论文式总结：

**Running 循环**（[scheduler.py:813-1060](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L813-L1060)）：

- 遍历 `self.running`（顺序即 FCFS 准入顺序）。`num_new_tokens` 依次被 `token_budget`、`input_budget - draft_slots`、`long_prefill_token_threshold`、`max_model_len` 剩余长度裁剪，再经过 Mamba 对齐/MTP lookahead 对齐（后两者首版无对应特性可略）。
- 若 `num_new_tokens == 0`：**执行 `continue` 而不是 `break`**（`:897-915`）。注释明确解释：某个请求因 PP 或预算对齐暂时调度不上时，继续看后面的请求；作者自知「这不再严格遵循 FCFS」，是刻意的吞吐/不死锁取舍。
- `allocate_slots` 返回 `None` 时进入**抢占内层循环**：挑牺牲者、抢占、把已给当前步分配过的牺牲者预算退回 `token_budget`（Priority 分支显式退还 `:969-989`），然后重试当前请求分配；若连当前请求自己也成为最末位被抢占且依然分不到块，才 `break`（`:999-1015`）。

**Waiting 循环**（[scheduler.py:1072-1620](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L1072-L1620)）：

1. **前置条件**：`if not preempted_reqs and self._pause_state != PauseState.PAUSED_ALL:`（`:1072-1073`）——**只要本步抢占过任何请求，本步就不再准入任何 waiting 请求**。这避免刚把块腾出来又被新请求占满、下一步再抢别人的抖动。
2. **多队列优先级**：`kv_holding_waiting`（已持有 KV 块、例如异步 KV 加载完成的请求）永远排在普通 `waiting` 之前排空（`:1103-1114`）；纯文本首版只有一个 `waiting` 队列即可，但接口需保留优先级/分桶可能。
3. **循环退出/跳过策略混合**：队头请求不满足 `LoRA` 配额、`num_new_tokens == 0`、被阻塞等场景调 `skip_request`（暂存 `step_skipped_waiting`，步末放回），继续尝试后面的请求（`:1083-1094,1156,1480-1484`）；但 `allocate_slots` 返回 `None`（KV 块不够）时直接 `break`（`:1540-1547`），新请求之间形成 KV 维度的队头阻塞，避免跳过队头导致尾部小块请求「插队饿死」或把剩余预算碎片化。关闭 chunked prefill 且单请求装不下预算时也直接 `break`（`:1409-1418`）。
4. **前缀缓存查找时机**：只在 `request.num_computed_tokens == 0`（首次准入）时做 `get_computed_blocks`（`:1163-1181`）；被抢占恢复的请求因 `_preempt_request` 把 `num_computed_tokens` 重置为 0，也会重新走一次前缀缓存命中查找——**重算与缓存复用在这里无缝衔接**。
5. **准入后的乐观更新**：调度成功后并不等 GPU 跑完，`EngineCore` 在调度结束后立即调用 `_update_after_schedule`（`scheduler.py:1925-1962`）：`request.num_computed_tokens += num_scheduled_token`、`num_in_flight_tokens += num_scheduled_token`，并刷新 `is_prefill_chunk = num_computed_tokens < (num_tokens + num_output_placeholders)`。**同步调度（`batch_queue is None`）时，`num_computed_tokens` 也会先加上本步已下发 token，输出回来经 `update_from_output` 写入真实 output token 并做 stop 检查；若因 async/PP 提前调度，差额由 placeholder 机制补齐（见 §7）。**

**FCFS 与 Priority**：`SchedulingPolicy` 枚举只有 `FCFS` 和 `PRIORITY`（`vllm/v1/core/sched/request_queue.py:14-19`）；`FCFSRequestQueue` 是双向 `deque`（`append`/`popleft`/`appendleft`，`request_queue.py:76-118`）。

---

## 4. Chunked Prefill 与 Prefill/Decode 混批

### 4.1 机制与收益权衡

- **语义**：prefill 不需要独占一步。一个 32K prompt 在预算 `max_num_batched_tokens = 4096` 下会被切成 8 步（若期间无其他 decode 抢占预算）；它未完成的部分留在 `running` 列表中（`is_prefill_chunk=True`），与已有请求的 decode 共享下一步的 token budget 和同一个模型 forward。
- **为什么 decode 优先**：因为调度器先跑完整个 `running` 列表（里面绝大多数是只差 1 个 token 的 decode），再处理 `waiting` 新请求的 prefill；官方文档明确把「chunked prefill 开启时 decode 优先」列为降低 ITL/TPOT 的首要原因（[官方 optimization 文档 — Chunked Prefill](https://docs.vllm.ai/en/v0.35.0/configuration/optimization/)）。
- **一个容易误读的实现点**：未完成 prefill chunk 的步**不产生采样 token**。Model Runner 只取每个已完成 prefill（`seq_len == prefill_len`）的最后一个位置 logits 进入采样，chunk 未跑完的请求 logits 位置被跳过（`vllm/v1/worker/gpu/sample/sampler.py:187-196` `get_num_sampled_and_rejected` 与 `input_batch.logits_indices` 机制；MRV2 在模型前向只取必要位置的 logits，避免对整批 prefill 中间位置算 LM head——这也是显存与算力节省点）。
- **对 TTFT / ITL / 吞吐的权衡**（官方 optimization 文档）：
  - 调小 `max_num_batched_tokens`（例如 2048）→ ITL/TPOT 更好（每步 prefill 干扰 decode 的计算时长更短），TTFT 相对变差；
  - 调大（官方建议大模型/高吞吐场景 `> 8192`）→ TTFT 与吞吐更好，ITL 抖动更大；
  - `max_num_batched_tokens == max_model_len` 且开启 chunked prefill 时，接近 V0「prompt 整体一块跑」的行为，但仍保留 decode 优先；
  - Zealot 地图中硬目标有 **Prefill 8K TPS、TTFT 153ms 以及 8 并发批处理 TPS**。Chunked prefill 对纯 8K 短并发 prefill 的影响与长共享前缀/混合到达负载完全不同：预算过小会把 8K prompt 切成多步、增加 kernel launch 与调度步数，反而可能伤害 TTFT/Prefill TPS。**因此首版必须实现 chunked prefill 机制，但默认 `max_num_batched_tokens` 必须在 #26 基线复现时用与 vLLM 相同模型/硬件实测标定，不能照搬通用默认。**

### 4.2 跨模型类的切分边界（区分通用语义与特化逻辑）

`scheduler.py` 里还夹带了对 Zealot 首版属于「过度特化」的切 chunk 限制，阅读源码时应识别出来不要误当通用必需：

- **Mamba/混合 SSM 块对齐切分**（`_mamba_block_aligned_split`，`scheduler.py:586-698`）：因为 SSM 状态只在块边界落盘可缓存，chunk 必须截在块边界或特定 checkpoint 位置，否则会多算或无法缓存前缀。这属于**状态非纯按 token 独立可寻址的架构约束**，不适用于标准全注意力 MLA/GQA 的 token KV。
- **多模块 MTP prefill lookahead**（`_reserve_prefill_lookahead`，`scheduler.py:714-733`）：保证 prefill chunk 尾部至少留下 `num_prefill_lookahead` 个已知 token 给多步草稿头消费，否则草稿 KV 被污染。属于投机解码特性的钩子（预留 `lookahead` 参数位即可，见 `allocate_slots(..., num_lookahead_tokens=...)` `kv_cache_manager.py:428-435`）。

---

## 5. Prefix Caching 与 KV Block 管理

### 5.1 KV Block 数据结构与 BlockPool

**KVCacheBlock**（设计文档与 `vllm/v1/core/kv_cache_utils.py` 一致）：

- 字段：`block_id`（不可变整数）、`block_hash`（仅在满块且被纳入缓存时非空，淘汰/重置时清空）、`ref_cnt`（当前引用它的请求数；`ref_cnt == 0` 当且仅当它在空闲队列中）、`prev_free_block` / `next_free_block`（双向链表指针），另有 `block_hash_num_tokens` 等用于子块/外部块大小对齐的辅助字段（`block_pool.py:263-275`）。
- `FreeKVCacheBlockQueue`（[kv_cache_utils.py:248-285](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/kv_cache_utils.py#L248-L285)）：直接用块对象上的指针维护双向链表，用假头假尾节点消除空指针分支，支持 **O(1) 任意位置摘除**（`touch` 或 `deprioritize` 需要）与批量头部弹出/头插/尾插。
- 初始化（`block_pool.py:147-165`）：启动时一次性创建 `num_gpu_blocks` 个 `KVCacheBlock` 对象；把 `block_id = 0` 的块取出作为 `null_block`（`is_null = True`，`ref_cnt` 不维护），用于填充滑动窗口等不需要的槽位占位。
- 哈希索引 `BlockHashToBlockMap`（`block_pool.py:38-105`）：`hash -> 代表 block_id`，另外用 `_dup_ids` 记录同哈希的重复块 ID。官方注释说明：**为了维持 block table 只追加不改写（append-only），块满入缓存时不做去重合并**（例如请求 A 已经把块 `[0,1]` 加入缓存，请求 B 命中块 0 后自己新建块 3 并在块 3 满时再次以同哈希入缓存；请求 B 仍指向块 3 直到结束释放，见[官方 prefix_caching 设计文档](https://docs.vllm.ai/en/v0.35.0/design/prefix_caching/)）。

**Rust 映射 [推断/建议]**：这套结构在 Rust 里可以直接用 `Vec<KVCacheBlock>`（或 arena/index slab）+ `HashMap<BlockHash, SmallVec/BlockId>` + 侵入式链表索引（或把 free queue 做成 `VecDeque<BlockId>` + 每块 `in_free_queue` 状态位、`O(n)` 找到目标移除改成维护位置索引）实现。单卡几千到几万块时，预分配 `Vec` + 整数 `block_id`（u32）完全消除了 Python 为规避对象分配和循环 GC 做的各种 hack（例如 `gc_untrack`、`untrack_long_lists`）——**那些 GC 规避技巧属于 Python 特定实现，Rust 不需要**。

### 5.2 块分配、命中 touch、释放与淘汰（按 v0.35.0 源码核对）

**1）新请求命中前缀（touch）**：`BlockPool.touch`（[block_pool.py:788-806](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/block_pool.py#L788-L806)）：跳过 `null_block`；若 `ref_cnt == 0`（在 free queue 中），从双向链表 O(1) 摘除；`ref_cnt += 1`。这样即便后面块不够被再次分配，命中块也不会在请求运行期间被淘汰。

**2）新分配块（从空闲队列头弹出）**：`BlockPool.get_new_blocks`（[block_pool.py:681-722](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/block_pool.py#L681-L722)）：`popleft_n(num_blocks)` 取出队头块；若某块仍带有 `block_hash`（即它还是前缀缓存表里的候选缓存块），调用 `_maybe_evict_cached_block` **立即把它从哈希缓存表移除并清空 hash**（`:765-786`），再把 `ref_cnt` 置 1。即：**空闲队列头部就是下一个要牺牲的缓存块，物理复用与缓存淘汰原子发生**。

**3）满块入缓存与只缓存已验证 token**：`allocate_slots`（`kv_cache_manager.py:428-577` 及官方 prefix caching 文档）执行三阶段：

- 先检查所需新块数是否超过 `free_blocks - reserved_blocks - watermark_blocks`，不足直接返回 `None`（不做部分分配）；
- 处理命中块引用计数（`touch`）、滑动窗口不需要的旧块释放（若为 SWA）；
- 分配新块并追加到请求的块表；当某个块被填满到 `block_size` 时立即写入 `cached_block_hash_to_block`（但**投机解码未验证的 draft token 不写入哈希**，注释见 `kv_cache_manager.py:511-513`）。同一步内后续请求即可命中刚填满的块。

**4）释放顺序（v0.35.0 精确版，修正通用旧印象）**：

- 入口 `kv_cache_manager.free`（[kv_cache_manager.py:693-702](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/kv_cache_manager.py#L693-L702)）注释：按**逆序**释放请求的块，使尾部块先被驱逐（因为尾部块哈希前缀更长、被其他请求复用的概率最低）。
- `BlockPool.free_blocks`（[block_pool.py:812-851](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/block_pool.py#L812-L851)）：`ref_cnt -= 1`，只对减到 0 的块处理入队，分两组：
  - **无哈希块（或缓存关闭/`evict_first`）**：`blocks_to_evict_first` → `prepend_n` **插到空闲队列头部**（`:840-849`），实现未缓存块 **LIFO 复用，保留缓存局部性**；
  - **有哈希缓存块**：`blocks_to_evict_last` → `append_n` **追加到空闲队列尾部**（`:844-851`），形成 **FIFO 即 LRU** 淘汰顺序（与 `kv_cache_utils.py:257-264` 类注释一致）。
- 由此空闲队列整体呈现分段优先级：`[无哈希 LIFO 区] ... [deprioritized 降级区（FIFO）] ... [正常 LRU 缓存区]`；`deprioritize_blocks`（`block_pool.py:751-763`）和 `FreeKVCacheBlockQueue.insert_before_cached`（`kv_cache_utils.py:503-513`）支持把过时 Mamba checkpoint 等放进「比无哈希块晚淘汰、比普通缓存块早淘汰」的中间段。**首版纯全注意力只需 LIFO（未缓存）+ FIFO/LRU（已缓存）两段即可，无需第三段。**

### 5.3 块哈希内容、算法与安全隔离

根据官方 [Prefix Caching 设计文档](https://docs.vllm.ai/en/v0.35.0/design/prefix_caching/) 和 [Automatic Prefix Caching 用户文档](https://docs.vllm.ai/en/v0.35.0/features/automatic_prefix_caching/)：

- 每个满块的哈希包含：`parent_hash`（首块为固定 `NONE_HASH`）+ `curr_block_token_ids` + `extra_keys`。链式 parent hash 使任何一个 token 不同都会让后续所有块哈希失效，天然保证「前缀一致才复用」。
- `extra_keys` 包含：`cache_salt`（只在首块注入，把缓存隔离到同一信任域，防多租户通过 TTFT 时间侧信道推测他人缓存内容）、LoRA ID（若开启 LoRA）、多模态特征哈希及占位区间（纯文本无）。
- **算法选项**（`--prefix-caching-hash-algo`）：
  - `sha256`（默认，自 v0.11 起）：密码学抗碰撞，但默认实现用 Python `pickle` 序列化键，`docs` 明确警告「跨 Python/vLLM 版本哈希可能不可复现」；
  - `sha256_cbor`：用 CBOR 序列化，官方注明「可复现、跨语言兼容」，适合跨环境确定性缓存；
  - `xxhash` / `xxhash_cbor`：非密码学 128-bit 哈希，更快但官方警告存在碰撞风险；`kv_cache_utils.py:109-156` 显示非抗碰撞哈希还会使用随机或 `PYTHONHASHSEED` 种子初始化 `NONE_HASH`，导致跨进程不可复现。
- **最后 1 个 token 必须重算**：`get_computed_blocks`（`kv_cache_manager.py:315-356`）把查找上限设为 `request.num_tokens - 1`（除非用户显式限制更小命中长度）。代码注释（`:345-350`）说明原因：「当所有 token 都命中缓存时，必须重算最后一个 token 来得到 logits」；同时指出这可能导致因对齐要求回退一个整块（注释提到 `allocate_slots` 要求块对齐的历史限制；v0.35.0 已引入独立 `hash_block_size` 和 `--prefix-match-unit` 用于混合模型子块粒度，见 APC 文档 Mamba 段和 `kv_cache_utils.py:1228-1232`）。另外，请求 `prompt_logprobs` 时跳过前缀缓存读取（`:338-343`），因为被跳过的前缀位置不会产生 prompt logprobs——**这是无损/正确性语义优先于缓存命中的典型细节，值得 Zealot 继承**。
- **容量与命中率**：APC 默认开启（`enable_prefix_caching` 为真时 `KVCacheManager.enable_caching=True`）；APC 只节省 prefill 计算、不减少 decode 成本，也不会因缓存淘汰改变模型输出（缓存命中只是少算 KV）。命中率指标：`vllm:prefix_cache_hits` 增量 / `vllm:prefix_cache_queries` 增量（按 token 计），OpenAI 接口可通过 `--enable-prompt-tokens-details` 暴露 `usage.prompt_tokens_details.cached_tokens`。

### 5.4 KV Block 物理布局与容量规划（与后端接口的关系）

- **逻辑块大小 `block_size` vs 物理张量布局**：调度器和 `BlockPool` 只认识逻辑 `block_id` 和 `block_size`（token 数）；物理 KV 张量形状（如 vLLM 常见 `[num_blocks, 2(K/V), block_size, num_kv_heads, head_size]` 或 MLA 的 latent 布局、FlashAttention 后端偏好布局）属于 Worker/后端注意力实现。`vllm/v1/executor/abstract.py:205-213` 甚至把 `get_supported_kv_cache_layouts` / `set_kv_cache_layout` 放在 Executor RPC 上，说明**布局选择由后端能力查询决定**——这正契合 Zealot「设备后端」边界。
- **KV 总块数 `num_gpu_blocks` 如何定**：`Worker.determine_available_memory`（[gpu_worker.py:744-765](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu_worker.py#L744-L765)）负责 profiling 峰值显存并算出可用字节数，Executor 通过 `collective_rpc("determine_available_memory")` 汇总（`executor/abstract.py:195-196`），再由引擎核心/配置层算出 `num_gpu_blocks` 下发初始化（`initialize_from_config`，`executor/abstract.py:132-134`）。
  - 官方 optimization 文档给出 v0.35.0 的重要变化：在 CUDA 和 ROCm 上默认启用 **extensible KV cache**，在 warmup 和 CUDA graph 捕获之后按实际剩余空闲显存加安全余量分配 KV，因此这两平台 `gpu_memory_utilization` 默认 `1.0`；显式设小于 1 的值反而是硬上限、会抢走 KV 显存。其他平台（或关闭 extensible KV cache 时）沿用 `gpu_memory_utilization` 默认 `0.92` 的估算口径。也可以用 `--kv-cache-memory` 显式给定字节数跳过部分估算（但估算阶段仍要跑 `profile_run` 触发编译，`gpu_worker.py:759-765`）。
- **混合 KV 组（KVCacheConfig / KVCacheGroup）**：v0.35.0 的 `block_ids` 类型是 `tuple[list[int], ...]`（`sched/output.py:49`），即每个 KV cache group（全注意力组、MLA/SWA 组、Mamba 组等）各有一份块列表，由 `KVCacheCoordinator`（`vllm/v1/core/kv_cache_coordinator.py`）协调多个 `SingleTypeKVCacheManager` 的公共命中长度。Zealot 首版目标模型虽是特定模型（待 #13 核验 artifact 与结构），**引擎核心接口建议从第一天就保留「按 KV group 分组的块表」这一维度（哪怕首版 group 数恒为 1）**，避免把 `block_ids` 写死成单层扁平 `Vec<u32>` 后在 MLA 稀疏索引/MTP 草稿 KV 上返工。这点供 #20/#21/#22 联合确认。

---

## 6. 抢占（Preemption）

### 6.1 触发、选择、动作与恢复

全部基于已核对的源码与官方文档：

- **唯一主动触发点**：running 循环里某个请求的 `allocate_slots` 返回 `None`（KV 块不够）（`scheduler.py:918-1001`）。waiting 新请求准入时 KV 不够只退出 waiting 循环（`:1540-1547`），不会为了新到请求抢占已经在跑的请求（Priority 策略下也仅在 running 循环内抢 running 同伴）。`watermark` 和可选的 `scheduler_reserve_full_isl`（要求整条序列剩余长度都放得下才准入，`:1535`）用于降低抢占频率。
- **选谁**（`scheduler.py:938-944`）：
  - `FCFS`：`self.running[-1]`（当前 running 列表末尾，通常是最晚被准入的请求，保护早期老请求）；
  - `PRIORITY`：`max(self.running, key=lambda r: (r.priority, r.arrival_time))`（`priority` 数值越大优先级越低；数值相同则到达时间越晚越先被牺牲）。`priority` 默认 0，OpenAI 可通过 header `X-Vllm-Priority` 或 body 指定，但非 0 优先级要求服务端 `--scheduling-policy priority`（见官方 TITO 文档说明）。
- **抢占动作 `_preempt_request`**（[scheduler.py:1877-1923](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L1877-L1923)）：
  1. 断言状态为 `RUNNING`；
  2. `_free_request_blocks(request)` 释放 KV 块（若存在未完成的异步 KV 写入风险，通过 `defer_block_free` 和 `last_sched_seq <= processed_step_seq` 检查做**延迟释放围栏**，`:3362-3378`；纯同步步立即释放）；
  3. 释放 encoder cache；移出 `_inflight_prefills`；
  4. `status = PREEMPTED`、`num_computed_tokens = 0`、清空 `spec_token_ids`、清占位计数；处理 stale output（见 §7）；`num_preemptions += 1` 并记录事件与计数器；
  5. 放回 `waiting` 队列：`self.waiting.prepend_request(request)`（FCFS 下即 `appendleft` 回队首，`:1921-1922` 与 `request_queue.py:93-95`；Priority 队列按 `(priority, arrival_time)` 重新插入有序位置，见[官方 arch_overview](https://docs.vllm.ai/en/v0.35.0/design/arch_overview/)，Priority 队列内部堆实现未逐行核对，见 §12）；同时把 `request_id` 记入 `reset_preempted_req_ids`，通过下一步 `SchedulerOutput` 通知 worker 清理其持久状态（`output.py` / `scheduler.py:277-278`）。
- **恢复语义**：被抢占请求保留 `prompt_token_ids` 和已生成的 `_output_token_ids`（不清空 `output_token_ids`！），重算时把 prompt + 已生成输出 token 一起作为 `prefill_token_ids` 喂回模型（`sched/output.py:52-53` 注释 `All the tokens to prefill: the prompt, plus any generated tokens on resume`），重新执行前缀缓存查找（`:1164-1181`），因此已缓存的共享前缀块无需重算 KV。这也是官方默认选 `RECOMPUTE` 而非 V0 `SWAP`（CPU-GPU 换入换出）的原因：V1 的前缀缓存和统一 prefill 追赶模型让重算更便宜、没有额外 CPU 交换内存和拷贝路径维护成本（[官方 optimization — Preemption](https://docs.vllm.ai/en/v0.35.0/configuration/optimization/)）。
- **边界死循环防护**：若当前被调度的请求本身已是优先级最低者，把它自己抢占后块仍不够，`preempted_req == request` 时 `break`（`scheduler.py:999-1001`），等待下次 `schedule()` 再试；同时 `Scheduler` 提供 `pause_state`（`PAUSED_ALL` / `PAUSED_NEW` / `UNPAUSED`）支持外部流量暂停（`:765-767,1073`）。

### 6.2 抢占的代价与 Zealot 首版建议

- 代价：重算 token 会挤占后续步的 token budget（恢复请求也是 running 中的一员，但它有 `is_prefill_chunk=True` 需要重算大量 token），且已发出的部分输出 token 不能重算丢弃，重算时必须连同输出前缀重放 KV，因此抢占风暴会同时恶化 TTFT、TPOT 和总吞吐。官方建议降低抢占的手段：留足 KV 显存、调低 `max_num_seqs` 或 `max_num_batched_tokens`、或增大 TP。
- 指标与告警：源码有 `self._num_preempted_reqs` 与 `EngineCoreEventType.PREEMPTED`（`:1916-1919`），官方文档建议监控 Prometheus 抢占计数器。
- **Zealot 首版继承清单**：RECOMPUTE-only 抢占（无 swap 内存池）、FCFS 尾端牺牲（Priority 可作为可选字段保留但首版默认 FCFS）、抢占计数与原因事件、被抢占请求保留全部已生成 token 并重算 KV、本步有抢占则不启用新 waiting 准入（防抖）、抢占后重算仍先查 Prefix Cache。
- **首版不应继承**：V0 遗留的 CPU swap、异步 KV 远程加载与 `defer_block_free` 多队列复杂度（首版无 KV connector 时 `_free_request_blocks` 就是直接 `kv_cache_manager.free(request)`；但保留 `in_flight` 安全栅栏接口以便后续 async 化）。

---

## 7. 异步调度（Async Scheduling）与执行状态一致性

异步调度（CPU 提前调度第 N+1 步，与 GPU 执行第 N 步重叠）在 vLLM V1 是从初版后补进去的（官方 MRV2 文档直言「V1 was not originally designed with async scheduling in mind, and support required retrofitted behavior and hacks」）。但其语义规则已收敛得很清楚：

1. **引擎侧批量队列与深度**：`EngineCore` 有 `batch_queue` 和 `batch_queue_size = vllm_config.max_concurrent_batches`（`vllm/v1/engine/core.py:230-235`）；只要队列没满就优先继续调度下发新批，而不是急着阻塞收取旧批结果（`step_with_batch_queue`，`core.py:772-841`）。v0.35.0 Release Notes 还引入了可配置的 `--async-scheduling-depth`（`arg_utils.py:843-844` 有 `async_scheduling` 与 `async_scheduling_depth` 字段）。
2. **Worker 两阶段下发配合**：`execute_model(scheduler_output)` 非阻塞下发 forward 并缓存 `ExecuteModelState`（`model_runner.py:1865-1875,2279-2296`）；EngineCore 拿到上一步输出之前就能算本步 grammar bitmask 并调用 `sample_tokens(grammar_output)`；采样结果异步拷贝回 CPU（`model_runner.py:2376-2377` 的 `AsyncOutput`，注释「Start async output copy here so that it can overlap with speculator proposal」）。
3. **输出占位（placeholders）**：`AsyncScheduler._update_after_schedule`（[async_scheduler.py:18-62](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/async_scheduler.py#L18-L62)）对每个非 prefill chunk 的请求累加 `num_output_placeholders += num_sampled_tokens_per_step + num_spec_tokens`，并把 `spec_token_ids` 设为 `-1` 占位。这样 `schedule()` 的通用公式 `num_tokens_with_spec + num_output_placeholders - num_computed_tokens` 依然给出正确的「下一个 decode token 位置」，不需要知道上一步具体采出了哪个 token ID——因为非 PP 时新 token 由 worker 本地状态持有（`CachedRequestData.new_token_ids` 只在 PP 非空，`output.py:143-145`）。**占位 token 的真实 ID 只用于 worker 本地维护 KV/位置，不需要回传给调度器**。
4. **迟到输出与抢占交错**（这是最容易写错的地方）：
   - `_update_after_schedule` 给 `num_computed_tokens` 乐观加了数，输出回来后 `num_in_flight_tokens -= num_tokens_scheduled`（`scheduler.py:2475`）；
   - 若请求在输出还在飞时被抢占：`_preempt_request` 把 `num_computed_tokens` 清 0、清占位，并设 `num_stale_output_tokens = num_in_flight_tokens`（`scheduler.py:1903-1915`）；
   - 之后旧输出到达 `update_from_output`：识别为 `output_is_stale`（`:2476-2480`），普通情况下（`drop_stale_output=False`）**照常把真实采样 token 追加给客户端，但用计数标志保护已重置的进度计数不被回滚**（官方 arch_overview 同样描述：「preempted while it still has output in flight ... normally still delivered when it arrives. It is dropped instead when delivering it would be invalid」）。只有当同一步内「先抢占又立即恢复」、或者连接器要求 `requires_kv_delivery` 等会产生位置冲突时，才设 `drop_stale_output=True` 把迟到输出直接丢弃（`:1908-1913,2494-2496`）；
   - 请求已被 abort 结束：直接 `continue` 丢弃在飞输出，绝不发给客户端（`:2484-2492`）；
   - 因 in-flight 步仍在写块，块释放/远端 KV 装载需等相应 step seq 完成后才执行（`defer_block_free` 与 `_drain_deferred_frees` `:2423-2427`）。

**Zealot 首版取舍建议 [推断/建议]**：

- **状态字段现在就设计进去**：`num_in_flight_tokens`（或在飞步批次 ID 集合）、输出序号/步序号（`step_seq`）、请求代际号（generation/epoch，每次被抢占或重置时递增）。用 `(request_id, generation)` 标记每个下发步，回到引擎核心的输出携带 `generation`：旧代际输出要么按「可投递但不改计数」处理，要么直接丢弃，逻辑比 vLLM 的多个布尔计数器组合更不易出错。这是典型的 Rust 所有权/类型状态机能做得比 Python 干净的地方。
- **首版执行深度**：建议 #22/#20 支持「depth=1 重叠」（即下发步 N 后不立即同步阻塞 CPU，先处理输入队列/abort/准备步 N+1，收步 N 输出再提交步 N+1），或者最小首版先同步步跑通正确性门禁，但接口 `execute` 返回异步句柄（`Future`/stream token，而非同步阻塞返回值）。GLOSSARY 中「设备后端 Avoid 仅支持同步执行的最低公共接口」正是要求这一条：**接口签名必须异步非阻塞，哪怕第一个实现内部先等待事件完成**。

---

## 8. Executor、Worker、Model Runner 与执行优化

### 8.1 三层职责划分（vLLM 源码）

| 层 | v0.35.0 位置 | 核心职责 | 关键源码证据 |
|---|---|---|---|
| `Executor` | `vllm/v1/executor/abstract.py:56` | 把 `SchedulerOutput` 翻译为对 1 个或多个 Worker 的 `collective_rpc`；`execute_model` / `sample_tokens` 支持 `non_block=True` 返回 `Future`；`initialize_from_config`、`compile_or_warm_up_model`、`determine_available_memory` 等生命周期 RPC | `abstract.py:132-140,195-196,280-317` |
| `Worker`（`GPUWorker`） | `vllm/v1/worker/gpu_worker.py` | 绑定 GPU 设备、初始化分布式通信组、加载模型权重、显存 profiling、按块数分配物理 KV tensor、PP 中间张量收发（非首 rank 收 `intermediate_tensors`）、调用 Model Runner | `gpu_worker.py:657-682,744-765,1518-1551` |
| `ModelRunner`（MRV2 `GPUModelRunner`） | `vllm/v1/worker/gpu/model_runner.py:209` | 持有持久 `RequestState`、块表 `BlockTables`（staged writes）、`InputBatch`、采样器 `Sampler`、图管理器 `cudagraph_manager`；处理 `finish_requests`/`free_states`/`add_requests`/`update_requests` 四步状态同步（`:1880-1883`）；前向与采样 | `model_runner.py:1876-1948,2279-2380` |

**Worker 侧状态同步的四步顺序**值得 Zealot 学习（`model_runner.py:1878-1888`）：

1. `finish_requests(scheduler_output)`（处理完成的请求）；
2. `free_states(scheduler_output)`（释放块表/采样状态槽，含被抢占重置的请求槽）；
3. `add_requests(scheduler_output)`（为 `NewRequestData` 分配新的持久槽位）；
4. `update_requests(scheduler_output)`（应用 `CachedRequestData` 的块追加与 `num_computed_tokens` 更新），随后 `block_tables.apply_staged_writes()` 把暂存差异写入 GPU 块表。

这就是 MRV2 官方设计文档 §1「Persistent Batch」给出的解决方案：

- **持久槽位与每步紧凑输入分离**：为每个活跃请求分配固定行号（`max_num_reqs` 行，生命周期内不变，抢占视为完成、恢复视为新状态），采样/模型需要的紧凑张量按本步 `idx_mapping` gather 出来（`vllm/v1/worker/gpu/sample/states.py` 和 `input_batch.py` 的 `idx_mapping` 设计；`sampler.py:136-141` 使用 `input_batch.idx_mapping`）。旧 V1 runner 把持久状态张量直接当模型输入，导致请求进出必须重排整块张量、还要维护冗余的 `CachedRequestState` 备份（官方 `model_runner_v2.md` §1）。
- **不用全局 Async Barrier 防数据竞争，而是双缓冲隔离**：CPU 状态写普通非 pinned 缓冲，每次提交前复制一份到新的临时 pinned 缓冲再做 `non_blocking=True` H2D 拷贝，让 GPU 读旧临时副本、CPU 写新状态，消除 CPU-GPU 读写竞争且无需主机同步（官方 `model_runner_v2.md` §3）。
- **GPU 侧准备输入 + UVA（CUDA 专属）**：MRV2 用 Triton kernel 在 GPU 上生成 `input_ids`、`positions`、`query_start_loc`、`seq_lens`，部分场景用 UVA 让 GPU 直接读 CPU 常驻 token 数组，减少 Python 循环与 H2D 同步（官方 `model_runner_v2.md` §4-5）。

### 8.2 `execute_model` 与 `sample_tokens` 拆分：继承还是合并？

- 在 vLLM 里拆成两个 Executor RPC（`executor/abstract.py:280-317`）的原因是：forward 在 GPU 上跑时，EngineCore 的 CPU 可以并行调用 `structured_output_manager.grammar_bitmask(...)` 计算语法掩码（`core.py:723-728`、`scheduler.py:2373-2395`），随后把 `GrammarOutput` 传给 `sample_tokens`，在 worker 上原地施加到 logits（`model_runner.py:1739-1781` `apply_grammar_bitmask`）。PP 非末 rank 不做 sampling，直接从最后 rank 接收广播的 sampled token IDs 更新本地状态（`model_runner.py:2298-2341`）。
- **Zealot 判断 [推断/建议]**：
  - 单机单卡、首版纯文本（或首版仅预留结构化输出）时，**设备后端只需暴露「执行一个调度步并异步返回采样结果（或 logits 后处理结果）」的单步接口**；结构化输出的 bitmask 可以在下发 forward 前同步算好一并传给后端，或者后端内部在 forward kernel 后串接 bitmask 应用 kernel，同样能达到重叠或接近重叠的效果，还省一次 RPC/IPC 往返和跨请求状态配对（`execute_model_state` 只能暂存一批状态的耦合）。
  - 若后续要支持 PP 或深度异步流水，再拆 `forward` / `sample` 阶段，或在 `StepRequest` 中携带可选 `grammar_bitmask` 实现单步闭环。`Executor.collective_rpc` 这种通用字符串 RPC 是 Python 分布式泛化实现，Rust 应使用**类型化的 trait 方法**，不要照搬字符串 RPC。

### 8.3 CUDA Graph、编译与后端能力

- vLLM 默认 `-O2` 优化级别，使用 `FULL_AND_PIECEWISE` CUDA graphs（`-O1` 为 `PIECEWISE`），通过 `torch.compile` 编译 + 缓存编译产物减少启动时间（[官方 optimization 文档](https://docs.vllm.ai/en/v0.35.0/configuration/optimization/)；MRV2 用显式 `CUDAGraphManager` 管理完整图捕获与重放，`model_runner_v2.md` §9、`model_runner.py:1933-1948` `dispatch_cg_and_sync_dp` 按 batch 描述符决定是否命中图）。
- 混合 prefill+decode 的非均匀 batch 一般用 piecewise graph（attention 外捕获）或 eager，纯 uniform decode（每请求 query token 数相同，含投机解码固定 `1 + num_spec_tokens`）更容易命中 full graph；`scheduler.py:1382-1404` 甚至为了命中 uniform decode full cudagraph，会把刚完成 prefill 只剩 1 个 token 的请求补齐到 `1 + num_spec_tokens` 个草稿位（开启投机解码时）。
- **映射到 Zealot 设备后端 [推断/建议]**：图捕获/重放、piecewise vs full 图策略是 CUDA 后端内部优化，引擎核心只提供调度结果与 batch 特征（请求数、总 token 数、是否 uniform decode）。后端能力查询接口（对齐 GLOSSARY「设备后端允许保留硬件专属优化能力，统一接口不屏蔽硬件特性」）可以暴露 `max_num_seqs`、支持的块大小集合、是否需要特定对齐的 `token_batch` 粒度，但不要求把 CUDA Graph 概念泄进引擎核心。

---

## 9. 采样（Sampling）

### 9.1 采样在 GPU 侧执行与精确管线顺序

MRV2 的采样器在 `vllm/v1/worker/gpu/sample/sampler.py`（Triton kernel 为主，关键算子 Python 拼装）：

- **Logits 处理顺序**（`sampler.py:69-76` 与 `:223-273` `apply_sampling_params`）：
  1. 只有 `needs_logits_processing` 的请求才进入处理；处理时先把 logits 拷贝成 **FP32** 新张量（`:238-239`），保证数值精度与批内一致性；
  2. `logits_processors` 列表按顺序执行，注释明确 `logit_bias`（加法）与 penalties（缩放）**不可交换**，所以顺序是：`logit_bias` → `penalties`（frequency/presence/repetition）→ `bad_words` → 自定义 `LogitsProcessor`（`:71-76,252-253`）；
  3. 强制约束最后执行（`thinking_budget` 强制结束标记，`:255-257`）；
  4. `temperature`（原地除，`temperature == 0.0` 或 `1.0` 直接跳过缩放，`gumbel.py:34-36`）→ `min_p`（`:259-265`）；
  5. 在 `sample()` 中随后应用 `top_k` / `top_p`（`:270-273,267-273`：先 `skip_top_k_top_p=True` 算 processed logits 供 logprobs 用，再统一走融合或非融合路径应用 `top_k/top_p`）。
- **随机数与贪心/种子语义**（`sampler.py:298-357`）：
  - `gumbel_sample`（`gumbel.py`）使用 Triton 无状态 Gumbel-max 采样：从 `seeds_ptr[req_state_idx]` 和 `pos`（token 的位置索引）加载 `(seed, position)` 生成噪声（`gumbel.py:272-275`），避免维护跨步可变 RNG 状态，也让投机解码草稿与验证共享同一种无状态噪声逻辑（`:187-192`）。
  - 融合采样（FlashInfer / XPU）只在满足特定条件时使用：**没有任何 greedy（`temperature=0`）请求、没有任何显式 `seed` 请求、不是需要 processed logprobs 的批次，且请求有 top_k/top_p**（`sampler.py:298-312` 注释与条件）；否则回退到先 `apply_top_k_top_p` 再 `gumbel_sample` 的通用路径（`:343-356`）。
  - 这意味着 vLLM 的「`seed` + `temperature`」输出并不是由单一概率分布公式唯一决定的，还取决于所选 RNG 算法（Gumbel-max vs 多项式 CDF 采样）与 FP32 数值细节。
- **Logprobs 性能优化**：MRV2 先从 logits 找出 top-k 候选 token，只对选中的 token 计算 logprobs，而不是物化全词表 logprobs（`model_runner_v2.md` §6；`sampler.py:174-183` `compute_topk_scores`）。

### 9.2 `SamplingParams` 默认值与必须注意的坑

源码 `vllm/sampling_params.py`（v0.35.0 是 `msgspec.Struct` 子类，带序列化字段约束，`:407-409`）：

| 参数 | 默认值 | 行号（`vllm/sampling_params.py`） | 语义与备注 |
|---|---|---|---|
| `n` | 1 | `:461` | 并行采样数；引擎内拆成 `n` 个子请求 |
| `presence_penalty` / `frequency_penalty` | `0.0` / `0.0` | `:296,300` | 按出现与否/出现频次惩罚已生成 token |
| `repetition_penalty` | `1.0` | `:304` | 对 prompt 和已生成 token 生效（>1 抑制重复） |
| `temperature` | `1.0` | `:308` | `0` 为贪心（`:309-312` docstring） |
| `top_p` | `1.0` | `:315` | 取值 `(0, 1]` |
| `top_k` | `0` | `:318` | `0` 或 `-1` 表示不限制 |
| `min_p` | `0.0` | `:321` | `[0, 1]`，相对最高概率 token 的最小概率比例 |
| `seed` | `None` | `:325` | 每请求随机种子 |
| `stop` | `None` | `:327` | 字符串列表，**返回文本默认不含停止串** |
| `stop_token_ids` | `None` | `:330` | token ID 停止；默认返回文本含停止 token（除非是 special token） |
| `ignore_eos` | `False` | `:334` | `True` 时把 `_eos_token_id` 设为 `None`（`:815-817`），从而不再因 EOS 停 |
| `max_tokens` | **`16`** | `:337` | **库内部默认只有 16！** OpenAI Serving 会用模型/请求上下文覆盖（见 §10） |
| `min_tokens` | `0` | `:339` | 达到最小 token 数前不触发停止 |
| `skip_special_tokens` | `True` | `:384` | detokenize 默认跳过 special tokens |
| `spaces_between_special_tokens` | `True` | `:386` | special token 之间加空格 |
| `include_stop_str_in_output` | `False` | `:388` | 是否把命中的 stop 字符串保留在输出文本里 |
| `detokenize` | `True` | `:382` | 内部开关（OpenAI API 不暴露纯 token-only） |
| `output_kind` | `CUMULATIVE` | `:390` | `CUMULATIVE` / `DELTA` / `FINAL_ONLY`（前端流式聚合方式） |
| `structured_outputs` / `logit_bias` / `allowed_token_ids` | `None` | `:412-415,490` | 结构化输出与 token 掩码参数 |

**停止检查的 token 级实现**（`vllm/v1/core/sched/utils.py:98-140` `check_stop`）：

1. `last_token_id == sampling_params.eos_token_id`（若 `ignore_eos` 则为 None 不命中）→ `FINISHED_STOPPED`（`:104-107`）；
2. `last_token_id in stop_token_ids_set` → `FINISHED_STOPPED`，`stop_reason = last_token_id`（`:109-112`）；
3. `num_tokens >= max_model_len` 或 `num_output_tokens >= max_tokens` → `FINISHED_LENGTH_CAPPED`（`:114-119`）；
4. 若 `num_output_tokens < min_tokens` 则跳过下面的重复检测（`:126-127`）。`check_stop` 内对 EOS/stop_token_ids 的判断在 `min_tokens` 之前，说明 `min_tokens` 对 EOS/stop_token_ids 的主要抑制依赖采样侧的 logits 屏蔽（本报告未逐行打开该 logits processor，列为 §12 未核实项）；而文本 stop 字符串在 detokenizer 里有显式的 `min_tokens` 偏移保护（`detokenizer.py:180-186`）。

### 9.3 `n > 1` 并行采样的正确归属层

- `AsyncLLM.add_request` 在发现 `parent_params.n > 1` 时，创建 `ParentRequest` 并 fan-out 成 `n` 个独立的 `EngineCoreRequest` 发送给引擎（[async_llm.py:566-592](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/engine/async_llm.py#L566-L592)）。
- 子请求的 `request_id` 由父 ID 派生；若用户指定了 `seed`，`ParentRequest._get_child_sampling_params` 为每个子请求克隆 `sampling_params` 并赋予独立派生 seed（`vllm/v1/engine/parallel_sampling.py:60-80`）；若未指定 seed，各子请求共享前缀 KV（prefix cache 命中）但各自独立随机采样。
- `ParentRequest` 在前端 `OutputProcessor` 侧聚合并追踪所有子请求完成（`parent_request_id` / 子 ID 映射），`AsyncLLM.abort(parent_id)` 会一次性取消全部子请求（`async_llm.py:590,848-867` 注释提及 reclaim `n>1` siblings）。
- **对 Zealot 的启示 [推断/建议]**：引擎核心和调度器只处理「1 个请求 = 1 条 token 序列 = 1 组采样参数」，不需要 beam search 式的分叉块表或组内同步终止逻辑；`n` 路并发共享前缀 KV 由 Prefix Cache 自动完成（只要首个子请求写完前缀块）。这是极值得继承的架构减负。

---

## 10. Serving 边界与请求全生命周期

### 10.1 分层职责（谁做什么，谁绝对不做什么）

vLLM v0.35.0 在线服务的调用链与边界：

1. **协议与 HTTP 路由层**（`vllm/entrypoints/openai/completion/api_router.py`、`chat_completion/api_router.py` 和 `protocol.py`）：
   - 解析并校验 OpenAI 请求体（model、prompt/messages、temperature、top_p、max_tokens、stream、stop、response_format 等）；附加 vLLM 扩展参数（`top_k`、`min_p`、`repetition_penalty`、`structured_outputs`、`cache_salt`、`priority` 等）。
   - Chat 请求先把 messages + chat_template 渲染为 prompt 文本或直接 token IDs（chat 模板渲染属于前端 `renderer` / `chat_utils`，在 `AsyncLLM` 前端侧完成，见 `async_llm.py:47-48` import renderer）。
   - 鉴权（`--api-key` 中间件）、请求 ID 生成（`chatcmpl-...` / `cmpl-...`）、`X-Request-Id` 处理、错误映射为 HTTP 400/500。
2. **Serving 编排层**（`vllm/entrypoints/openai/completion/serving.py`，chat 对应 `chat_completion/serving.py`）：
   - **默认采样参数合并**：`self.default_sampling_params = self.model_config.get_diff_sampling_param()`（读取模型目录 `generation_config.json` 中非默认的采样参数，`completion/serving.py:164`）；`max_tokens` 由 `get_max_tokens(max_model_len, request.max_tokens, prompt_len, default_sampling_params, override_max_tokens, ...)` 计算（`:241-248`），再 `request.to_sampling_params(max_tokens, self.default_sampling_params)`（`:256-259`）。**所以用户不传 `temperature`/`max_tokens` 时，OpenAI 接口给的是模型生成配置或合理剩余上下文长度，而不是 `SamplingParams` 内部的 `temperature=1.0, max_tokens=16`（虽然 `to_sampling_params` 的 `from_optional` 签名默认是 16，`serving` 层必须先算好 `max_tokens` 传进去）。**
   - 多 prompt 请求（`prompt` 列表）拆成多次 `engine_client.generate(...)`（`:239-291`），为每个子流分配 index，在流式生成器里组装成 OpenAI `CompletionResponse` / `CompletionStreamResponse`（SSE `data: {...}\n\n`，结束 `data: [DONE]`，最后可选 `include_usage` chunk）。
   - 客户端断开：SSE 消费方取消 → `serving` 捕获 `asyncio.CancelledError` 返回错误对象（非流式分支 `:369-370` `Client disconnected`）或直接向上传播取消。
3. **异步引擎门面 `AsyncLLM`（前端进程内）**（`vllm/v1/engine/async_llm.py`）：
   - `generate()`（`:753` 起）为请求创建 `RequestOutputCollector`（基于 `asyncio.Queue` 的每请求输出队列），注册到 `OutputProcessor`，再经 `engine_core.add_request_async` 发给 EngineCore（`:594-611`）。
   - **取消传播**（[async_llm.py:831-867](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/engine/async_llm.py#L831-L867)）：当调用方取消（`asyncio.CancelledError`）、生成器被关闭（`GeneratorExit`）或发生异常时，执行 `await self.abort(q.request_id, internal=True)`。注释（`:831-833`）明确写出三种真实场景：「If the request is disconnected by the client, generate() is cancelled or the generator is garbage collected. So, we abort the request if we end up here.」
   - `OutputProcessor.abort_requests`（`vllm/v1/engine/output_processor.py:635` 起）先清理本地请求状态，再触发 EngineCore 远端 abort（`EngineCore` 在 `_handle_client_request` 收到 `ABORT_REQUESTS` 后调用 `scheduler.finish_requests(request_ids, RequestStatus.FINISHED_ABORTED)`，见 `vllm/v1/engine/core.py:612`；`finish_requests` 释放 KV 块、从 `running`/`waiting`/`requests` 字典移除，见 `scheduler.py:3242-3352`）。
4. **输出处理侧（`OutputProcessor` + `Detokenizer`，运行在前端进程的后台处理循环）**：
   - 从 ZMQ 收 `EngineCoreOutputs` → 按请求更新增量 token → 调 `detokenizer.update(new_token_ids, stop_terminated)`（`output_processor.py:851-855`）做增量解码和 **stop 字符串检测**；
   - 若命中 `stop_string`，把 `finish_reason` 设为 `STOP`、`stop_reason` 设为该字符串，并调用 `_trim_surplus_tokens` 裁掉多余 token（`:856-861`），随后还需通知 EngineCore 提前结束该请求（否则引擎侧只看 token 级停止会继续重算；具体通知走前端 abort/finish 请求路径）；
   - 根据 `output_kind` 生成 `RequestOutput`（DELTA 只发增量文本/token，CUMULATIVE 发累计，FINAL_ONLY 只在结束时发；`output_processor.py:388-423`）放入对应请求的队列。
   - 注意源码注释对「文本滞后于 token」的提醒：`completion/serving.py:541-544` 说「Advance by the tokens just reported, not by delta_text: text held back for stop strings lags the tokens」——因为多字节 UTF-8 字符跨 token 边界或 stop 串可能跨越多个 token，**detokenizer 有时必须扣住末尾几个字符暂不发出，等确认不构成 stop 串再发**。这决定了 Zealot 的增量 detokenizer 接口必须支持「输入新 token，返回可能为空的文本 delta，并在 finish 时 flush 剩余缓冲文本」（对应 `get_next_output_text(finished, delta)`，`detokenizer.py:92,207-210`）。
5. **EngineCore 侧（只处理 token，不碰文本）**：只判断 `eos_token_id` / `stop_token_ids` / `max_tokens` / `max_model_len`（`sched/utils.py:98-119`），更新 `num_computed_tokens` 与 `output_token_ids`（`scheduler.py:3024-3051`），完成后把 `FinishReason` 和 `stop_reason` 装进 `EngineCoreOutput` 发给前端（`:2690-2705`）。

### 10.2 这对 Zealot Serving 与引擎核心边界的直接启示

- **内部契约采用 Token-In/Token-Out（TITO）为主干**：vLLM 官方已经把 TITO 做成一等边界：HTTP `/inference/v1/generate` 接收 `token_ids` + `sampling_params`，直接返回 `token_ids` 和按整数 token ID 键控的 logprobs（官方 [Token In Token Out 文档](https://docs.vllm.ai/en/v0.35.0/serving/online_serving/token_in_token_out/)），支持 `--tokens-only` 模式（服务端完全不加载 tokenizer，`sampling_params.detokenize=False`，`stop` 字符串被拒绝返回 400，只能用 `stop_token_ids`）。这是「引擎核心不懂 tokenizer 和 OpenAI」的最强官方证据。
- **Zealot 首版的推荐分层 [推断/建议]**（供 #19 和 #20 决策）：
  - `zealot-server` / Serving crate（Rust，axum 或等价异步 HTTP）：OpenAI `/v1/chat/completions` 与 `/v1/completions` 协议、SSE 流式（含 `[DONE]`、usage 汇总、首 chunk role、reasoning/tool parser 若纳入首版）、鉴权与参数校验、客户端断连检测（drop 输出流即触发 `EngineHandle.abort(request_id)`）。
  - 前端文本层（可与 Serving 同 crate 或独立 tokenizer crate）：chat template 渲染、tokenize、`Detokenizer` 增量解码与 `stop` 字符串匹配裁剪、`min_tokens` 对 stop 的保护。当文本 `stop` 命中时，调用引擎异步 `abort/finish` 并把 `finish_reason` 映射为 `stop`，保证不多发尾部文本。
  - `EngineHandle`（引擎核心对外句柄）：输入 `EngineRequest { request_id, token_ids, sampling_params, priority, cache_salt }` + `abort(request_ids)`；输出 `Stream<Item = EngineStepOutput { request_id, token_ids, logprobs, finish_reason, stop_reason }>`。Rust 单进程内用 channel 即可，无需 ZMQ 和 msgpack。
  - **取消语义契约**（首版必须冻结）：客户端取消是异步生效的；调用 `abort` 后，对外流立即关闭/不再交付新 token，但引擎核心允许当前已经在 GPU 上执行的 step 完成并在内部安全丢弃其输出与回收 KV 块（对应 vLLM 的 `FINISHED_ABORTED` + `update_from_output` 丢弃迟到输出语义）。这避免 Rust 为了「瞬时停 kernel」引入不安全的 CUDA stream 强杀或显存竞争。
  - **参数校验边界**：所有 HTTP 默认值（含 `max_tokens` 按 `max_model_len - prompt_tokens` 和 generation_config 推导）在 Serving 层算完再下传；引擎核心要求 `max_tokens` 必填有效值（vLLM 在 `Request.__init__` 里 `assert sampling_params.max_tokens is not None`，`request.py:119-122`），不让库默认 `16` 泄漏。

### 10.3 旁证：vLLM 官方 Rust 前端 `vllm-frontend-rs` 的边界选择

v0.35.0 仓库内已内置实验性 Rust 北向前端（`rust/README.md`），其分层与接口决策几乎就是 Zealot 目标架构的「前端侧镜像」：

- crate 分层（`rust/README.md:11-34`）：`vllm-server`（axum OpenAI HTTP）→ `vllm-chat`（chat 模板渲染、结构化事件、reasoning/tool 解析）→ `vllm-text`（Tokenizer 与增量 detokenizer）→ `vllm-llm`（**面向引擎客户端的薄 Token-In/Token-Out 门面**）→ `vllm-engine-core-client`（ZMQ + MessagePack 与无头 Python 引擎通信）。
- 通信方式：Rust 前端与 Python 引擎核心之间**完全走 token 流**（以及可选 gRPC `vllm.Inference` / `vllm.Control` / `vllm.Render` 服务和 `/inference/v1/generate` TITO 接口）；模板渲染、reasoning 解析、工具调用流式增量参数解析全部在 Rust 前端侧完成（v0.35.0 Release Notes 也列出 Rust 前端大量 streaming tool-call 支持项）。
- README 自述该前端「experimental, and is not feature-complete」（`rust/README.md:5`），所以不直接复用其 crate 代码，**但它的分层证明了「OpenAI/Chat/SSE/tokenizer/detokenize 属于 Serving，引擎核心只吃/吐 token」在工程上完全自洽且高性能**。

### 10.4 结构化输出（Structured Outputs）的跨层协同（首版取舍参考）

虽然票据问题列表未单列结构化输出，但它横跨 Scheduler、Sampling 和 Serving，影响接口设计：

- 前端把 `response_format` / `structured_outputs`（json schema、regex、choice、grammar、structural_tag）转成 `SamplingParams.structured_outputs`（官方 [Structured Outputs 文档](https://docs.vllm.ai/en/v0.35.0/features/structured_outputs/)；v0.35.0 移除了 `lm-format-enforcer` 和旧 `guided_*` 字段，默认 backend `auto` 在 `xgrammar` 与 `guidance` 间选择）。
- 请求初始状态设为 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`（`request.py:123-124`），语法编译完成后转 `WAITING`；编译失败作为该请求的 per-request error 在 `update_from_output` 返回而非打挂引擎（`scheduler.py:293-295`）。
- 每个解码步，Scheduler 只为「已调度、处于 decode（非 prefill chunk）且用结构化输出」的请求计算 bitmask（`scheduler.py:2373-2395`），在 `sample_tokens` 中作用于 logits（`model_runner.py:1773-1781`）。
- **给 Zealot 的建议**：即便首版只承诺 OpenAI 兼容基础生成与 `response_format` JSON，也应在 `SamplingParams`/后端请求契约中预留「每步词表 mask / grammar bitmask」透传通道，且**错误隔离粒度必须是单请求失败而非 EngineCore 崩溃**。

---

## 11. Zealot 首版继承语义 vs vLLM/Python 特定实现（总表）

下表把前述各节浓缩为可直接转成设计决策（#19、#20、#22、#23、#27）的判定项。「继承」指继承**领域语义与契约**，不指照搬 Python 代码或字段名。

| 主题 | Zealot 首版应继承的设计语义 | vLLM/Python 特定实现（不继承或后置） | 关键权衡 |
|---|---|---|---|
| **进程与通信（Engine Core）** | 引擎核心作为独立状态机单点拥有调度与 KV 状态；消息驱动（提交/取消/步进/输出）；纯数据的 `SchedulerOutput` / `EngineCoreOutput` 边界 | 独立 Python 子进程绕 GIL、ZMQ `ROUTER`/`PULL` socket、msgpack+pickle 序列化、watchdog 喂狗循环、`time.sleep(0.001)` 让 GIL | Rust 单进程内 channel + 独立任务即可消除 GIL 争抢；跨进程只在部署需要时再加传输层 |
| **Continuous Batching** | 无 prefill/decode 阶段切换；按 `num_computed_tokens` 追赶目标；每步重算活跃集；先 running 后 waiting；普通生成每请求每步产 1 个采样 token；完成请求即时移出并下步通知 worker | 多模态 encoder cache/budget 耦合、`skip_idle_steps`/DP 空步填充、PP 微批 cadence 限制 | 统一公式让 chunked prefill、前缀命中、抢占恢复、投机解码共用同一内核 |
| **Token Budget** | 每步 token 预算硬上限 + 请求槽位上限（`max_num_seqs`）+ 最大上下文长度裁剪；长 prefill 单块阈值（可配置）；对 waiting 新准入保留小比例安全余量 | 双预算（`max_num_scheduled_tokens` 与 `input_budget` 分离）中关于 draft_slots 的特殊加减（首版无投机解码时可只留单一 token 预算）、encoder/lora 预算 | 预算小 → ITL 好但 TTFT/吞吐差；预算大 → 相反。接口支持配置，默认值靠 #26 基线标定 |
| **Chunked Prefill** | 默认开启；prefill 超出剩余预算时截断为 chunk；未完成 chunk 留在 running 优先续跑；非末 chunk 不做采样/不产出 token | Mamba 块对齐切分（`_mamba_block_aligned_split`）、多模块 MTP lookahead 预留窗口（仅留扩展参数位即可） | 首版只实现 full-attention 切 chunk，逻辑极简单，避免把混合 SSM 状态约束误植进通用引擎核心 |
| **KV Block 管理** | 启动预分配块池（整数 `block_id`）；块表 `Vec` 逻辑间接寻址、只追加；`ref_cnt` 引用计数；空闲块 O(1) 摘除链表；无哈希块 LIFO、有哈希块 FIFO 实现 LRU；`null_block`（或 slot 哨兵）占位 | `gc_untrack`、Python `__slots__`、假头假尾双向链表指针（Rust 可用索引数组或 arena）、为 KV connector 延迟块释放的 fence | 块表 append-only 换来分配/缓存复用不改已有表项；代价是同哈希重复块短暂共存（释放时回收） |
| **Prefix Caching** | 链式块哈希（parent + token_ids + extra_keys）+ 仅缓存满块；命中块 touch 加引用计数；查找上限 `num_tokens - 1` 保留最后 token 重算以取 logits；`cache_salt` 首块隔离；请求 `prompt_logprobs` 时跳过读缓存；请求释放逆序回收到 free queue | 用 Python `pickle` 做 `sha256` 序列化（跨版本不可复现）；`xxhash` 随机 `NONE_HASH`；同哈希不去重的 `_dup_ids` 双字典可做可不做（Rust 中 HashMap 存代表块 + 块内反向记录更简单） | **强烈建议用确定性 CBOR/自定义字节编码 + SHA-256**（对应 `sha256_cbor` 思路），跨进程重启哈希稳定，为基准复现提供确定性 |
| **抢占（Preemption）** | RECOMPUTE-only（无 CPU swap）；FCFS 抢 running 尾端；释放块但保留全部 output token，重算时重放 prompt+output 并先查 Prefix Cache；`num_preemptions` 指标与事件；本步发生抢占则不启用新 waiting 准入 | `defer_block_free`（仅因异步 KV connector/多步在飞写块才需要，若首版做异步 depth>0 保留简化的代际检查）、LoRA 配额回滚、priority 优先级队列 | 简单 RECOMPUTE 实现成本极低；配合 Prefix Cache 能自动恢复共享前缀 KV |
| **异步调度** | 设备后端接口必须非阻塞异步（返回句柄/流）；调度器显式跟踪在飞 token/步；用请求代际号（generation）处理抢占/取消后的迟到输出；abort 后不再交付客户端新 token | `-1` 占位 `spec_token_ids`、多套 `num_stale_output_tokens`/`drop_stale_output` 计数器组合（首版用 `generation` 判断更干净）、`--async-scheduling-depth` 深度调参 | 建议首版接口异步化 + 内部先支持 depth=1（重叠 CPU 调度与 GPU 执行），深度>1 留给后续性能优化 |
| **Worker / Model Runner** | 引擎下发纯数据 `SchedulerOutput`；Worker 维护持久请求槽（固定槽位、生命周期内行号稳定）+ staged 块表更新 + 按步 gather 紧凑输入；预热/profile 后再定 KV 块数；后端内部自主决定图捕获与 KV 物理布局 | PyTorch `torch.compile`、`torch.cuda` pinned buffer、Triton 输入准备 kernel、UVA、`collective_rpc` 字符串 RPC、显式 `execute_model`/`sample_tokens` 跨进程两跳（可在后端内部合并成单步接口） | MRV2 教训：持久状态与每步输入解耦是硬件无关的好设计；具体实现（GPU gather kernel 还是 CPU 拼 pinned 数组）由 CUDA 后端定 |
| **采样（Sampling）** | 采样在设备侧批量完成（不把整批词表 logits 拉回 CPU）；顺序：FP32 logits → bias → penalties → bad_words/custom mask → temperature → min_p → top_k/top_p；`temperature=0` 贪心；`ignore_eos` 抑制 EOS；`seed` 每请求确定性；`n>1` 前端 fan-out 成独立请求共享 Prefix Cache | 依赖 FlashInfer 融合采样做默认路径（vLLM 自己都因 greedy/seed 回退 Gumbel）；Triton 特定 kernel；watermark 文本水印扩展 | **无损解码门禁关键**：必须显式规定采样算法（如固定 seed 下用无状态 Gumbel-max 还是确定 CDF），并记录 `batch invariance` 验证方法；不要假设「同分布即同 seed 同输出」 |
| **Serving 边界与生命周期** | Serving 负责 OpenAI 协议/默认值合并（含 `max_tokens` 推导）、模板渲染、tokenize、增量 detokenize 与 `stop` 字符串匹配裁剪；引擎核心只判 token 级停止（EOS/stop_token_ids/max_tokens/max_model_len）；流式 DELTA/CUMULATIVE 聚合在外层；取消沿句柄传到引擎释放资源 | `msgspec` Struct、Pydantic 校验、asyncio `CancelledError`/`GeneratorExit` 具体机制（Rust 用 Drop/流取消传播 + 显式 abort 消息）、Python 前端渲染器线程池与多 API 进程负载均衡 | 字符串 stop 在前端判定的代价是可能多算少量尾 token；换取引擎核心完全零 tokenizer 依赖和天然 TITO 契约 |
| **KV 显存容量规划** | 启动 warmup + 峰值显存 profile 后确定 `num_gpu_blocks`；支持显式指定 KV 字节数/块数跳过 profile；支持按 `gpu_memory_utilization` 上限配置 | v0.35.0 CUDA 的 extensible KV cache（capture 后动态扩到剩余全部空闲显存，`gpu_memory_utilization=1.0`）首版可作为后置 CUDA 优化 | 显式固定 KV 预算在共享 GPU/多实例场景更安全可复现 |

---

## 12. 未核实与未决事实（明确清单）

1. **未做运行时实测**：本次未在任何 GPU 上安装或运行 vLLM v0.35.0，所有性能方向结论（如 `max_num_batched_tokens` 大小对 TTFT/ITL 的影响幅度）来自官方文档口径或代码逻辑推演，**具体数值目标必须经 #25/#26 在锁定硬件上实测**。
2. **部分调度配置数值常量未逐一核对源码**：`SchedulerConfig`（位于 `vllm/config/` 下，本次未单独拉取 `scheduler.py` 配置文件）中的 `DEFAULT_MAX_NUM_BATCHED_TOKENS`、`DEFAULT_MAX_NUM_SEQS`、`watermark` 默认值、`async_scheduling` 在 MRV2 上是否默认开启等精确常数值未在本次源码中直接读取确认。已知 `arg_utils.py:3217-3306` 的默认补齐逻辑和 `block_size` 初值为 `None` 后由平台解析（v0.34.0 release notes 记录 CUDA 默认 block size 16→64）。**建议 Zealot 配置显式指定，不依赖任何上游动态默认。**
3. **Priority 队列堆操作细节未逐行核对**：`request_queue.py` 第 131–264 行的 `PriorityRequestQueue`（堆/惰性删除实现及 `prepend_request` 如何复用 `(priority, arrival_time)` 排序）未展开阅读；报告中 Priority 重插行为引用官方 arch_overview 文档描述。
4. **`min_tokens` 对 `eos_token_id`/`stop_token_ids` 的 logits 屏蔽文件未逐行核对**：核实到 `check_stop`（`sched/utils.py:104-126`）先查 EOS/stop_token_ids 再查 `min_tokens`、detokenizer 对文本 stop 有 `min_tokens` 偏移保护（`detokenizer.py:180-186`）；据此推断 EOS/token 停止通过采样 logits 处理器屏蔽，但具体实现文件与边界（例如 `min_tokens` 对 `max_model_len` 截断的优先级）未在源码中逐一确认。
5. **top_k/top_p 底层筛选算法未展开**：`vllm/v1/sample/ops/topk_topp_sampler.py` 的 `apply_top_k_top_p` 具体 kernel（排序/选择策略）未单独拉取；本文关于管线顺序的引用止于 `sampler.py:223-357` 调用链。同理 `batch_invariance.md` 已拉取但未逐行整理其中各算子开启 batch 不变性的开关清单。
6. **旧 Model Runner V1（MRV1）源码未直接阅读**：MRV1 已在 v0.35.0 前移除，本文对旧 MRV1 的评价（持久批耦合、`CachedRequestState`、async barrier 竞态）引用自 v0.35.0 官方 `docs/design/model_runner_v2.md` 的回顾性说明，未对照历史 tag 的 `gpu_model_runner.py` 旧文件逐行验证。对 Zealot 而言更重要的是：现役执行参考对象是 v0.35.0 的 `vllm/v1/worker/gpu/`（MRV2）。
7. **目标模型特化路径不在本票范围**：DeepSeek-V4.1(-Flash) 相关的 MLA 块大小/`prefix_replay` SWA bounded replay（`scheduler.py:1207-1302`）、MTP/DSpark 草稿头的具体 KV 块分配，以及模型 artifact 支持前提属于 #13、#21 范围；本报告仅记录它们在通用调度接口上预留的参数（`num_lookahead_tokens`、`block_ids` 按 group 分 tuple、`prefix_replay_tokens`）。
8. **Rust 前端代码仅核对 README 与接口文档**：`rust/` 下 axum server 与 gRPC `vllm.Inference` 的源码实现未逐行审阅；引用的分层职责来自官方 `rust/README.md` 及官方 TITO 文档（其中 TITO 文档也明确列出 `vllm-rs serve --remote-generation-url` 对接远程生成 worker 的用法）。
