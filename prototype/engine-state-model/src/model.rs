//! 一次性原型（Zealot wayfinder #27 → #41）—— 不是生产代码，永不合并。
//!
//! #27 问题：#22 冻结的调度与 KV Cache 语义（连续批处理、Chunked Prefill、重算型抢占、
//!         取消、Prefix Cache、Block 回收、OutputBlocked）在交错请求下是否自洽？—— 单批在途，已确认。
//! #41 问题：#31 冻结的多批在途协议（D ∈ {1, 2}：占位 Token、投影状态调度、异步输出代际、
//!         `after_batch` 延迟释放）在交错事件下是否自洽？只验证协议与状态模型，不验证设备性能。
//!
//! 本模块是纯状态模型（无 I/O）：所有决策返回 `Command` / `WorkerEvent`，由 sim.rs 中的模拟 Worker /
//! 客户端消费。验证后可作为 `zealot-engine` 状态机与正确性门禁的种子。
//!
//! #31 协议落地点（相对 #27 单批原型的差异）：
//! - 在途深度 D = `max_inflight_batches`（启动静态配置，∈ {1, 2}，默认 1）；Engine 只要在途 < D 且
//!   有可运行工作就调度提交，仅在在途 == D 时等待输出。
//! - 投影状态 = 已确认输出 + 在途（同代际）项：槽位 / 窗口 / max_new / 块需求 / 位置一律按投影判定；
//!   `computed` / `generated` 只在 BatchOutput 到达时推进。Token Budget 仍按每批独立记账。
//! - Decode 输入在上一位置尚在途时为 `Pending`，由 Worker 在同一条 Stream 上按顺序用最近采样结果补齐；
//!   Prefill 项输入永远 `Known`；同一请求的相邻 Prefill Chunk 可在相邻批次重叠。
//! - 四种释放统一走 `ReleaseBlocks{after_batch}`：after_batch = 仍引用该请求块的最大在途批次（无则 None）；
//!   Engine 在消费该批 BatchOutput 时让逻辑释放生效（进入空闲或 LRU）；Worker 在该批完成后物理回收并
//!   恰好一次回 `BlocksReleased`。#27 的 `event_complete` / `event_delay` 不再存在：BatchOutput 到达即写完成。
//! - 请求每次离开 Running（完成 / 取消 / 失败 / 抢占）代际 +1；输出仅当代际匹配且 Running 时生效，其余丢弃。
//! - Engine 侧协议错误（BatchOutput 乱序或重复、BlocksReleased 重复或未知、释放 1:1 失配）与 Worker 侧
//!   协议错误（ExecuteBatch 乱序、Pending 无法补齐、Prefill 带 Pending、未知 after_batch）都进入 Poisoned
//!   等价路径：停止提交、关闭准入、终止全部在途请求。
//!
//! 对 #27 已确认的调度取舍（统一 FCFS 循环、尾端自抢占、抢占步不准入、水位约束、逆序 LRU）全部保留。

#![allow(dead_code)]

use std::collections::{HashMap, VecDeque};

pub type ReqId = u32;
pub type Gen = u32;
pub type TokenId = u32;
pub type BlockId = u32;
pub type BatchId = u64;

#[derive(Clone, Debug)]
pub struct Config {
    /// 逻辑 KV Block 大小（Token 数），启动后固定。
    pub block_size: usize,
    /// 模拟的逻辑 KV Block 总数（KV 容量）。
    pub num_blocks: usize,
    /// 每批进入模型前向的 Token 总预算（按批独立记账）。
    pub token_budget: usize,
    /// 为最老 Prefill 保留的子预算上限。
    pub prefill_sub_budget: usize,
    /// 活跃请求槽位（Prefilling/Decoding/OutputBlocked）。
    pub max_active: usize,
    /// 有界等待队列容量，超出返回 429 queue_full。
    pub max_waiting: usize,
    /// Waiting 准入所需的可用块比例（空闲 + 可淘汰缓存）。
    pub kv_watermark: f32,
    /// LRU 缓存可保留的无引用完整块数。
    pub cache_capacity: usize,
    /// OutputBlocked 超时步数（真实语义为 30 秒）。
    pub output_timeout_ticks: usize,
    /// 在途深度 D：同一时刻已下发、输出未被消费的执行批次上限。首版只允许 {1, 2}，默认 1。
    pub max_inflight_batches: usize,
    /// 命名空间种子：模型版本 / Tokenizer / 精度 / KV 布局。
    pub namespace: u64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            block_size: 16,
            num_blocks: 12,
            token_budget: 64,
            prefill_sub_budget: 32,
            max_active: 4,
            max_waiting: 8,
            kv_watermark: 0.1,
            cache_capacity: 4,
            output_timeout_ticks: 5,
            max_inflight_batches: 1,
            namespace: 0x5A_EA_10,
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<(), String> {
        if self.block_size == 0 {
            return Err("block_size 必须大于 0".into());
        }
        if self.num_blocks == 0 {
            return Err("num_blocks 必须大于 0".into());
        }
        if self.token_budget == 0 {
            return Err("token_budget 必须大于 0".into());
        }
        if self.prefill_sub_budget == 0 {
            return Err("prefill_sub_budget 必须大于 0，否则 Prefill 永远无法推进".into());
        }
        if self.prefill_sub_budget >= self.token_budget {
            return Err(
                "prefill_sub_budget 必须小于 token_budget，否则任何 Prefill 进行期间 Decode 完全饿死".into(),
            );
        }
        if self.max_active == 0 {
            return Err("max_active 必须大于 0".into());
        }
        if self.max_waiting == 0 {
            return Err("max_waiting 必须大于 0".into());
        }
        if !(0.0..=1.0).contains(&self.kv_watermark) {
            return Err("kv_watermark 必须在 [0,1] 内".into());
        }
        if self.cache_capacity > self.num_blocks {
            return Err("cache_capacity 不得超过 num_blocks".into());
        }
        if !matches!(self.max_inflight_batches, 1 | 2) {
            return Err(format!(
                "max_inflight_batches = {} 非法：首版只允许在途深度 D ∈ {{1, 2}}",
                self.max_inflight_batches
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    Queued,
    Prefilling,
    Decoding,
    OutputBlocked,
    Preempted,
    Completed,
    Cancelled,
    Failed,
}

impl State {
    pub fn is_terminal(self) -> bool {
        matches!(self, State::Completed | State::Cancelled | State::Failed)
    }
    /// 占用活跃槽位的状态。
    pub fn is_running(self) -> bool {
        matches!(self, State::Prefilling | State::Decoding | State::OutputBlocked)
    }
    pub fn label(self) -> &'static str {
        match self {
            State::Queued => "Queued",
            State::Prefilling => "Prefilling",
            State::Decoding => "Decoding",
            State::OutputBlocked => "OutputBlocked",
            State::Preempted => "Preempted",
            State::Completed => "Completed",
            State::Cancelled => "Cancelled",
            State::Failed => "Failed",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status {
    QueueFull,
    ResourceExhausted,
    StreamError,
    Cancelled,
    DeviceError,
}

impl Status {
    pub fn label(self) -> &'static str {
        match self {
            Status::QueueFull => "429 queue_full",
            Status::ResourceExhausted => "503 resource_exhausted（响应前）",
            Status::StreamError => "流内错误帧 resource_exhausted（响应后）",
            Status::Cancelled => "流关闭：取消/超时",
            Status::DeviceError => "流内错误帧 device_error / 503（Worker 中毒）",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Kind {
    Prefill(usize),
    Decode,
}

impl Kind {
    pub fn tokens(self) -> usize {
        match self {
            Kind::Prefill(n) => n,
            Kind::Decode => 1,
        }
    }
    pub fn label(self) -> String {
        match self {
            Kind::Prefill(n) => format!("Prefill[{n}]"),
            Kind::Decode => "Decode[1]".to_string(),
        }
    }
}

/// 批次项的输入 Token：已确认，或由 Worker 在设备上按 Stream 顺序补齐的占位。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Input {
    Known(TokenId),
    Pending,
}

impl Input {
    pub fn label(self) -> String {
        match self {
            Input::Known(t) => format!("Known({t})"),
            Input::Pending => "Pending".to_string(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct BatchItem {
    pub req: ReqId,
    pub gen: Gen,
    pub kind: Kind,
    pub input: Input,
    /// 本项第一个 Token 在序列（prompt ++ generated）中的位置，由投影状态推出。
    pub projected_prefix_len: usize,
    /// 本项完成时若产生采样，记录采样结果在 generated 中的下标；Worker 据此保存占位补齐所需的 Token。
    pub sample_at: Option<usize>,
}

impl BatchItem {
    pub fn label(&self) -> String {
        format!(
            "#{} {}@{} {}{}",
            self.req,
            self.kind.label(),
            self.projected_prefix_len,
            self.input.label(),
            if self.sample_at.is_some() { "→sample" } else { "" }
        )
    }
}

#[derive(Clone, Debug)]
pub struct Batch {
    pub id: BatchId,
    pub items: Vec<BatchItem>,
}

/// 已下发、输出未被 Engine 消费的批次。
#[derive(Clone, Debug)]
pub struct Inflight {
    pub id: BatchId,
    pub items: Vec<BatchItem>,
}

/// 已下发 ReleaseBlocks、逻辑释放尚未生效（等 after_batch 的 BatchOutput）的记录。
#[derive(Clone, Debug)]
pub struct PendingRelease {
    pub req: ReqId,
    pub gen: Gen,
    pub after_batch: BatchId,
    /// (块, 释放后是否进入 LRU 缓存)
    pub blocks: Vec<(BlockId, bool)>,
}

/// Engine → Serving / Worker 的纯数据命令。
#[derive(Clone, Debug)]
pub enum Command {
    Deliver {
        req: ReqId,
        gen: Gen,
        tokens: Vec<TokenId>,
    },
    ReleaseBlocks {
        req: ReqId,
        gen: Gen,
        blocks: Vec<BlockId>,
        /// 仍引用这些块的最大在途批次；None 表示无在途引用、Worker 立即回收。
        after_batch: Option<BatchId>,
    },
    BlocksReleased {
        req: ReqId,
        gen: Gen,
        blocks: usize,
    },
    Respond {
        req: ReqId,
        status: Status,
        detail: String,
    },
    Finish {
        req: ReqId,
        gen: Gen,
    },
}

/// Worker → Engine 的纯数据事件。
#[derive(Clone, Debug)]
pub enum WorkerEvent {
    Output(Batch),
    Released {
        req: ReqId,
        gen: Gen,
        blocks: usize,
    },
}

#[derive(Clone, Debug)]
pub struct Request {
    pub id: ReqId,
    pub gen: Gen,
    /// FCFS 年龄：到达序号，抢占后保留。
    pub arrival: u64,
    pub prompt: Vec<TokenId>,
    pub max_new: usize,
    pub generated: Vec<TokenId>,
    pub delivered: usize,
    /// 已有 KV 的序列位置数（已确认）。
    pub computed: usize,
    pub state: State,
    /// Block Table：第 i 块覆盖序列 [i*bs, (i+1)*bs)。
    pub blocks: Vec<BlockId>,
    /// 已计算内容哈希的完整块数。
    pub hashed_blocks: usize,
    /// 最近一个完整块的链式哈希（无则命名空间种子）。
    pub last_block_hash: u64,
    pub hit_blocks: usize,
    pub blocked_for: usize,
    /// 客户端输出缓冲可容纳的未读 Token 数。
    pub window: usize,
    pub preemptions: usize,
    pub recomputed: usize,
    pub recomputing: bool,
    /// 测试夹具：在该 generated 下标采样出停止 Token（EOS）并完成请求。
    pub eos_at: Option<usize>,
    pub fail: Option<Status>,
}

impl Request {
    pub fn seq(&self) -> Vec<TokenId> {
        let mut v = Vec::with_capacity(self.prompt.len() + self.generated.len());
        v.extend_from_slice(&self.prompt);
        v.extend_from_slice(&self.generated);
        v
    }
    pub fn target_len(&self) -> usize {
        self.prompt.len() + self.generated.len()
    }
    pub fn pending(&self) -> usize {
        self.generated.len() - self.delivered
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Block {
    pub refs: u32,
    pub hash: Option<u64>,
    /// 引用归零但逻辑释放尚未生效：等待该批 BatchOutput 被 Engine 消费（账目中的 retiring）。
    pub pending_batch: Option<BatchId>,
}

#[derive(Default, Clone, Debug)]
pub struct Metrics {
    pub steps: u64,
    pub batches: u64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub evictions: u64,
    pub hit_blocks: u64,
    pub lookup_blocks: u64,
    pub preemptions: u64,
    pub recomputed_tokens: u64,
    pub late_outputs: u64,
    /// 完成后到达的在途 Token（EOS / 停止 Token 情形），按 #31 §7 丢弃并计数。
    pub wasted_inflight_tokens: u64,
    pub placeholder_tokens: u64,
    pub releases: u64,
    pub deferred_releases: u64,
    pub blocks_released: u64,
    pub timeouts: u64,
    pub fails: u64,
    pub rejects_429: u64,
    pub rejects_503: u64,
    pub finished: u64,
    pub protocol_errors: u64,
}

#[derive(Default, Clone, Debug)]
pub struct StepTrace {
    pub prefill_tokens: usize,
    pub decode_tokens: usize,
    pub preempted: Vec<ReqId>,
    pub resumed: Vec<ReqId>,
    pub admitted: Vec<ReqId>,
    pub evicted: Vec<BlockId>,
    pub notes: Vec<String>,
}

pub struct Engine {
    pub cfg: Config,
    pub now: u64,
    pub reqs: Vec<Request>,
    pub blocks: Vec<Block>,
    pub table: HashMap<u64, BlockId>,
    pub lru: VecDeque<BlockId>,
    pub inflight: Vec<Inflight>,
    pub pending_releases: Vec<PendingRelease>,
    /// 已下发、尚未收到 BlocksReleased 的 ReleaseBlocks：(req, gen, 块数, 发出拍)。严格 1:1 校验。
    pub outstanding: Vec<(ReqId, Gen, usize, u64)>,
    pub next_req: ReqId,
    pub next_batch: BatchId,
    /// 下一个应收到的 BatchOutput id：严格升序，乱序或重复即协议错误。
    pub next_output: BatchId,
    pub arrival_counter: u64,
    /// 等待下一个调度步边界（BatchOutput 已消费之后）处理的取消。
    pub pending_cancels: Vec<(ReqId, String)>,
    pub last_step: StepTrace,
    pub tick_batches: Vec<Batch>,
    pub metrics: Metrics,
    pub cmds: Vec<Command>,
    pub log: Vec<String>,
    pub violations: Vec<String>,
    pub poisoned: Option<String>,
}

pub fn hash_mix(mut h: u64, x: u64) -> u64 {
    for i in 0..8 {
        h ^= (x >> (i * 8)) & 0xff;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

pub fn chain(prev: u64, tokens: &[TokenId]) -> u64 {
    tokens.iter().fold(prev, |h, t| hash_mix(h, *t as u64))
}

/// 确定性「模型」：同一请求同一位置永远采样出同一 Token。
pub fn sample_token(id: ReqId, pos: usize) -> TokenId {
    (hash_mix(0x9E37_79B9, ((id as u64) << 32) | pos as u64) & 0x7fff) as TokenId + 1
}

pub fn ceil_div(a: usize, b: usize) -> usize {
    (a + b - 1) / b
}

/// 投影状态：已确认 + 在途（同代际）项。
#[derive(Clone, Copy, Debug)]
pub struct Projection {
    pub computed: usize,
    pub generated: usize,
    /// 在途的会产生采样的项数（亦即在途的未读输出上界增量）。
    pub inflight_samples: usize,
}

impl Engine {
    pub fn new(cfg: Config) -> Result<Engine, String> {
        cfg.validate()?;
        let num_blocks = cfg.num_blocks;
        Ok(Engine {
            cfg,
            now: 0,
            reqs: Vec::new(),
            blocks: vec![Block::default(); num_blocks],
            table: HashMap::new(),
            lru: VecDeque::new(),
            inflight: Vec::new(),
            pending_releases: Vec::new(),
            outstanding: Vec::new(),
            next_req: 1,
            next_batch: 1,
            next_output: 1,
            arrival_counter: 0,
            pending_cancels: Vec::new(),
            last_step: StepTrace::default(),
            tick_batches: Vec::new(),
            metrics: Metrics::default(),
            cmds: Vec::new(),
            log: Vec::new(),
            violations: Vec::new(),
            poisoned: None,
        })
    }

    fn r(&self, id: ReqId) -> &Request {
        &self.reqs[id as usize - 1]
    }
    fn rm(&mut self, id: ReqId) -> &mut Request {
        &mut self.reqs[id as usize - 1]
    }
    pub fn r_pub(&self, id: ReqId) -> &Request {
        self.r(id)
    }
    fn violation(&mut self, msg: String) {
        self.violations.push(format!("tick {}: {msg}", self.now));
    }

    /// 协议错误 → Poisoned 等价路径：停止提交、关闭准入、终止全部非终态请求、回收全部块。
    fn poison(&mut self, reason: String) {
        if self.poisoned.is_some() {
            return;
        }
        self.poisoned = Some(reason.clone());
        self.metrics.protocol_errors += 1;
        self.violation(format!("协议错误（Poisoned）：{reason}"));
        self.log.push(format!("!! 协议错误，Engine 进入 Poisoned：{reason}"));
        let ids: Vec<ReqId> = self.reqs.iter().filter(|r| !r.state.is_terminal()).map(|r| r.id).collect();
        for id in ids {
            let delivered = self.r(id).delivered;
            let r = self.rm(id);
            r.gen += 1;
            r.state = State::Failed;
            r.fail = Some(Status::DeviceError);
            r.blocks.clear();
            self.metrics.fails += 1;
            let status = if delivered > 0 { Status::StreamError } else { Status::DeviceError };
            self.cmds.push(Command::Respond { req: id, status, detail: format!("设备级协议错误：{reason}") });
        }
        for blk in self.blocks.iter_mut() {
            *blk = Block::default();
        }
        self.table.clear();
        self.lru.clear();
        self.inflight.clear();
        self.pending_releases.clear();
        self.outstanding.clear();
        self.pending_cancels.clear();
    }

    // ---------- 对外 API（Serving / 客户端侧调用，步间） ----------

    /// 接入新请求：进入有界等待队列；永远放不下的 Prompt 直接 503。
    pub fn submit(&mut self, prompt: Vec<TokenId>, max_new: usize) -> Result<ReqId, Status> {
        self.submit_with(prompt, max_new, None)
    }

    pub fn submit_with(&mut self, prompt: Vec<TokenId>, max_new: usize, eos_at: Option<usize>) -> Result<ReqId, Status> {
        if self.poisoned.is_some() {
            self.metrics.rejects_503 += 1;
            self.cmds.push(Command::Respond {
                req: 0,
                status: Status::DeviceError,
                detail: "Engine 处于 Poisoned，准入已关闭".to_string(),
            });
            return Err(Status::DeviceError);
        }
        let waiting = self.reqs.iter().filter(|r| r.state == State::Queued).count();
        if waiting >= self.cfg.max_waiting {
            self.metrics.rejects_429 += 1;
            self.cmds.push(Command::Respond {
                req: 0,
                status: Status::QueueFull,
                detail: format!("waiting {waiting} ≥ max_waiting {}", self.cfg.max_waiting),
            });
            return Err(Status::QueueFull);
        }
        if ceil_div(prompt.len(), self.cfg.block_size) > self.cfg.num_blocks || max_new == 0 {
            self.metrics.rejects_503 += 1;
            self.cmds.push(Command::Respond {
                req: 0,
                status: Status::ResourceExhausted,
                detail: format!(
                    "prompt {} Token 需 {} 块 > 总量 {}",
                    prompt.len(),
                    ceil_div(prompt.len(), self.cfg.block_size),
                    self.cfg.num_blocks
                ),
            });
            return Err(Status::ResourceExhausted);
        }
        self.arrival_counter += 1;
        let id = self.next_req;
        self.next_req += 1;
        self.reqs.push(Request {
            id,
            gen: 0,
            arrival: self.arrival_counter,
            prompt,
            max_new,
            generated: Vec::new(),
            delivered: 0,
            computed: 0,
            state: State::Queued,
            blocks: Vec::new(),
            hashed_blocks: 0,
            last_block_hash: self.cfg.namespace,
            hit_blocks: 0,
            blocked_for: 0,
            window: 4,
            preemptions: 0,
            recomputed: 0,
            recomputing: false,
            eos_at,
            fail: None,
        });
        Ok(id)
    }

    /// 客户端取消（步间）：立即代际 +1；块按 after_batch 延迟释放（有在途引用则等其输出）。
    pub fn cancel(&mut self, id: ReqId, why: &str) {
        if self.r(id).state.is_terminal() {
            return;
        }
        self.cancel_inner(id, why);
    }

    /// 调度步边界上的取消：待当前在途批次的输出被消费后再处理。
    pub fn cancel_at_boundary(&mut self, id: ReqId, why: &str) {
        if self.r(id).state.is_terminal() {
            return;
        }
        self.pending_cancels.push((id, why.to_string()));
    }

    fn cancel_inner(&mut self, id: ReqId, why: &str) {
        let inflight_refs = self.inflight.iter().any(|b| b.items.iter().any(|i| i.req == id));
        let r = self.rm(id);
        r.gen += 1;
        r.state = State::Cancelled;
        let (gen, n) = (r.gen, r.blocks.len());
        self.release_blocks(id);
        self.cmds.push(Command::Respond { req: id, status: Status::Cancelled, detail: why.to_string() });
        self.log.push(format!(
            "cancel #{id}（{why}）gen→{gen}，{n} 块{}",
            if inflight_refs { "仍有在途批次引用 → 延迟释放" } else { "无在途引用 → 立即释放" }
        ));
    }

    /// 客户端读走 n 个未读 Token（Serving → Engine 的输出窗口信号）。
    /// 已完成/失败的请求仍可读走缓冲中的最后 Token；已取消的请求不再交付。
    pub fn read(&mut self, id: ReqId, n: usize) {
        let r = self.rm(id);
        if r.state == State::Cancelled {
            return;
        }
        let n = n.min(r.pending());
        if n == 0 {
            return;
        }
        let tokens = r.generated[r.delivered..r.delivered + n].to_vec();
        r.delivered += n;
        let gen = r.gen;
        let pending = r.pending();
        let window = r.window;
        if r.state == State::OutputBlocked && pending < window {
            r.state = State::Decoding;
            r.blocked_for = 0;
            self.log.push(format!("resume #{id}：客户端恢复读取（pending {pending} < window {window}）"));
        }
        self.cmds.push(Command::Deliver { req: id, gen, tokens });
    }

    pub fn set_window(&mut self, id: ReqId, window: usize) {
        self.rm(id).window = window.max(1);
    }

    // ---------- 投影状态 ----------

    fn projected(&self, id: ReqId) -> Projection {
        let r = self.r(id);
        let mut p = Projection { computed: r.computed, generated: r.generated.len(), inflight_samples: 0 };
        for b in &self.inflight {
            for it in &b.items {
                if it.req == id && it.gen == r.gen {
                    p.computed += it.kind.tokens();
                    if it.sample_at.is_some() {
                        p.generated += 1;
                        p.inflight_samples += 1;
                    }
                }
            }
        }
        p
    }

    /// 投影状态是否已进入 Decode：#27 约定 `target = prompt + generated`，`computed == target` 时采样
    /// （最后一个 Prefill Chunk 产出首 Token），之后每步 Decode 把 computed 推 1 到 target 再采样。
    /// 因此 Decoding 形态是 `computed == prompt + generated − 1`（generated ≥ 1）。
    /// 首 Token 之前 computed < prompt 走 Prefill；重算在采样落地前也走 Prefill（末位是 Prefill[1]→sample），
    /// 只有采样已在途（投影 generated 超过确认 generated）时，后续位置才以 Decode 下发。
    fn projected_decoding(&self, id: ReqId) -> bool {
        let r = self.r(id);
        let p = self.projected(id);
        let sampling_inflight = p.generated > r.generated.len();
        p.generated > 0 && (!r.recomputing || sampling_inflight) && p.computed >= r.prompt.len() + p.generated - 1
    }

    /// 仍持有该请求（任意代际）项的最大在途批次：其物理页仍被该批引用。
    fn max_inflight_referencing(&self, id: ReqId) -> Option<BatchId> {
        self.inflight
            .iter()
            .filter(|b| b.items.iter().any(|i| i.req == id))
            .map(|b| b.id)
            .max()
    }

    pub fn inflight_count(&self) -> usize {
        self.inflight.len()
    }

    // ---------- 调度步 ----------

    pub fn tick<W: WorkerPort>(&mut self, worker: &mut W) {
        self.now += 1;
        self.cmds.clear();
        self.log.clear();
        self.last_step = StepTrace::default();
        self.tick_batches.clear();
        if self.poisoned.is_none() {
            // 1. 消费全部可用输出（0 个、1 个或多个，严格 batch_id 升序）与 BlocksReleased 确认
            for ev in worker.take_events(self.now) {
                match ev {
                    WorkerEvent::Output(batch) => self.apply_batch(&batch),
                    WorkerEvent::Released { req, gen, blocks } => self.confirm_released(req, gen, blocks),
                }
                if self.poisoned.is_some() {
                    break;
                }
            }
        }
        if self.poisoned.is_none() {
            // 1b. 静默时释放必须 1:1：无在途、无待生效释放 ⇒ 上一拍之前发出的 ReleaseBlocks 必须已确认
            if self.inflight.is_empty() && self.pending_releases.is_empty() {
                let stale = self.outstanding.iter().filter(|(_, _, _, t)| *t < self.now).count();
                if stale > 0 {
                    self.violation(format!("静默状态仍有 {stale} 个上一拍发出的 ReleaseBlocks 未收到 BlocksReleased"));
                }
            }
            // 2. 步边界取消（在途输出已消费）
            let pending = std::mem::take(&mut self.pending_cancels);
            for (id, why) in pending {
                self.cancel_inner(id, &format!("步边界：{why}"));
            }
            // 3. OutputBlocked 超时
            self.handle_timeouts();
            // 4. 调度：只要在途 < D 且有可运行工作就提交；每个批次独立记账预算
            while self.inflight.len() < self.cfg.max_inflight_batches {
                let batch = self.schedule();
                if batch.items.is_empty() {
                    break;
                }
                self.next_batch += 1;
                self.metrics.batches += 1;
                self.metrics.placeholder_tokens += batch.items.iter().filter(|i| i.input == Input::Pending).count() as u64;
                self.tick_batches.push(batch.clone());
                self.inflight.push(Inflight { id: batch.id, items: batch.items.clone() });
                worker.submit(batch, self.now);
                if worker.is_poisoned() {
                    self.poison(worker.poison_reason().to_string());
                    break;
                }
            }
        }
        self.metrics.steps += 1;
        self.check_invariants();
    }

    fn apply_batch(&mut self, batch: &Batch) {
        if batch.id != self.next_output {
            self.poison(format!(
                "BatchOutput #{} 乱序或重复（期望 #{}）",
                batch.id, self.next_output
            ));
            return;
        }
        if let Some(pos) = self.inflight.iter().position(|b| b.id == batch.id) {
            self.inflight.remove(pos);
        } else {
            self.poison(format!("BatchOutput #{} 没有对应的在途批次", batch.id));
            return;
        }
        self.next_output += 1;
        let mut late = Vec::new();
        for item in &batch.items {
            let (state, gen) = {
                let r = self.r(item.req);
                (r.state, r.gen)
            };
            if !state.is_running() || gen != item.gen {
                self.metrics.late_outputs += 1;
                if state == State::Completed {
                    self.metrics.wasted_inflight_tokens += item.kind.tokens() as u64;
                }
                late.push(format!(
                    "#{} {}（gen {} ≠ 当前 {} / 状态 {}）",
                    item.req,
                    item.kind.label(),
                    item.gen,
                    gen,
                    state.label()
                ));
                continue;
            }
            let id = item.req;
            {
                let r = self.rm(id);
                match item.kind {
                    Kind::Prefill(n) => {
                        r.computed += n;
                        if r.recomputing {
                            r.recomputed += n;
                            self.metrics.recomputed_tokens += n as u64;
                        }
                    }
                    Kind::Decode => r.computed += 1,
                }
            }
            self.fill_hashes(id);
            let r = self.rm(id);
            if let Some(pos) = item.sample_at {
                let tok = sample_token(id, pos);
                r.generated.push(tok);
                if r.recomputing {
                    r.recomputing = false;
                }
                if r.state == State::Prefilling {
                    r.state = State::Decoding;
                }
                let is_eos = r.eos_at == Some(pos);
                if r.generated.len() >= r.max_new || is_eos {
                    let n = r.generated.len();
                    let (id, gen) = (r.id, r.gen + 1);
                    r.gen += 1;
                    r.state = State::Completed;
                    self.log.push(format!(
                        "finish #{id}：生成 {n} Token{}",
                        if is_eos { "（停止 Token）" } else { "" }
                    ));
                    self.cmds.push(Command::Finish { req: id, gen });
                    self.metrics.finished += 1;
                    self.release_blocks(id);
                    continue;
                }
                let pending = r.pending();
                let window = r.window;
                if r.state == State::Decoding && pending >= window {
                    r.state = State::OutputBlocked;
                    r.blocked_for = 0;
                    self.log.push(format!(
                        "#{id} → OutputBlocked：未读 {pending} ≥ 窗口 {window}，停止消耗预算但保留 KV"
                    ));
                }
            }
            match item.kind {
                Kind::Prefill(n) => self.metrics.prefill_tokens += n as u64,
                Kind::Decode => self.metrics.decode_tokens += 1,
            }
        }
        if !late.is_empty() {
            self.log.push(format!("late output 丢弃 {} 项：{}", late.len(), late.join("；")));
        }
        // 该批 KV 写已完成 ⇒ 以它为 after_batch 的逻辑释放生效
        self.apply_pending_releases(batch.id);
    }

    fn apply_pending_releases(&mut self, batch_id: BatchId) {
        let due: Vec<usize> = self
            .pending_releases
            .iter()
            .enumerate()
            .filter(|(_, p)| p.after_batch == batch_id)
            .map(|(i, _)| i)
            .collect();
        for i in due.into_iter().rev() {
            let p = self.pending_releases.remove(i);
            let mut cached = 0;
            for (b, cache) in &p.blocks {
                if self.blocks[*b as usize].pending_batch != Some(batch_id) {
                    self.violation(format!("块 {b} 的 pending_batch 不是 #{batch_id}"));
                }
                self.blocks[*b as usize].pending_batch = None;
                self.free_or_cache(*b, *cache);
                if *cache {
                    cached += 1;
                }
            }
            self.log.push(format!(
                "after_batch #{batch_id} 已消费 → #{} (gen {}) {} 块逻辑释放生效（{} 进缓存 / 其余空闲）",
                p.req,
                p.gen,
                p.blocks.len(),
                cached
            ));
        }
    }

    fn confirm_released(&mut self, req: ReqId, gen: Gen, blocks: usize) {
        match self.outstanding.iter().position(|&(r, g, n, _)| r == req && g == gen && n == blocks) {
            Some(i) => {
                self.outstanding.remove(i);
                self.metrics.blocks_released += 1;
                self.cmds.push(Command::BlocksReleased { req, gen, blocks });
                self.log.push(format!("BlocksReleased #{req} (gen {gen})：{blocks} 块物理回收确认（1:1）"));
            }
            None => {
                self.poison(format!(
                    "BlocksReleased #{req} (gen {gen}, {blocks} 块) 重复或与任何 ReleaseBlocks 不匹配"
                ));
            }
        }
    }

    fn handle_timeouts(&mut self) {
        let blocked = self.ids_in(|r| r.state == State::OutputBlocked);
        for id in blocked {
            let r = self.rm(id);
            r.blocked_for += 1;
            let (bf, limit) = (r.blocked_for, self.cfg.output_timeout_ticks);
            if bf >= limit {
                self.metrics.timeouts += 1;
                self.cancel_inner(id, &format!("OutputBlocked {bf} 步 ≥ 超时 {limit}"));
            }
        }
    }

    fn schedule(&mut self) -> Batch {
        // 同一 tick 可多次调度（在途 < D）：步迹按 tick 累积，不在此重置
        let admitted_before = self.last_step.admitted.len();
        let mut items: Vec<BatchItem> = Vec::new();
        let mut preempted_any = false;
        let mut prefill_used = 0usize;
        let mut decode_used = 0usize;

        // (a)+(b) 统一 FCFS 循环：按到达序遍历 Running，每请求至多一个 Chunk / 一个 Decode Token。
        //     全部按投影状态判定；最老（投影）Prefilling 保留至多一个 Prefill 子预算；Decode 只用非保留预算。
        //     受害者只会来自请求者之后（更年轻、尚未进入本批）的请求；已在途的输出不排空（#31 §6）。
        let running = self.ids_in(|r| r.state.is_running());
        let oldest_prefill = running.iter().copied().find(|&id| {
            let r = self.r(id);
            if r.state == State::OutputBlocked {
                return false;
            }
            !self.projected_decoding(id)
        });
        let mut reserved_pending = oldest_prefill.is_some();
        let mut prefill_waiters = 0usize;
        let mut decode_starved = 0usize;
        for &id in &running {
            let (prompt_len, gen, max_new, window, pending_conf, is_blocked, seq) = {
                let r = self.r(id);
                if !r.state.is_running() {
                    continue; // 本批内已被抢占为受害者：不再调度
                }
                (r.prompt.len(), r.gen, r.max_new, r.window, r.pending(), r.state == State::OutputBlocked, r.seq())
            };
            if is_blocked {
                continue;
            }
            let p = self.projected(id);
            if p.generated >= max_new {
                continue; // 投影 generated + 在途 Decode ≥ max_new：不再下发
            }
            if pending_conf + p.inflight_samples >= window {
                continue; // 投影 pending + 在途 ≥ window：不再下发
            }
            let p_target = prompt_len + p.generated;
            let projected_decoding = self.projected_decoding(id);
            if projected_decoding {
                let reserve = if reserved_pending {
                    self.cfg.prefill_sub_budget.saturating_sub(prefill_used)
                } else {
                    0
                };
                let avail = self.cfg.token_budget.saturating_sub(prefill_used + decode_used);
                if avail.saturating_sub(reserve) == 0 {
                    decode_starved += 1;
                    continue;
                }
                let need_total = ceil_div(p.computed + 1, self.cfg.block_size);
                if self.ensure_blocks(id, need_total, true, &mut preempted_any) {
                    let input = if p.inflight_samples > 0 {
                        Input::Pending
                    } else {
                        Input::Known(seq[p.computed])
                    };
                    items.push(BatchItem {
                        req: id,
                        gen,
                        kind: Kind::Decode,
                        input,
                        projected_prefix_len: p.computed,
                        sample_at: Some(p.generated),
                    });
                    decode_used += 1;
                } else {
                    let note = if self.r(id).state == State::Failed {
                        format!("decode #{id} 永久不足，已终止")
                    } else {
                        format!("decode #{id} 自抢占（FCFS 尾端，无更年轻受害者）")
                    };
                    self.last_step.notes.push(note);
                }
            } else {
                let remaining = p_target - p.computed;
                let is_oldest = Some(id) == oldest_prefill;
                let cap = self
                    .cfg
                    .prefill_sub_budget
                    .saturating_sub(prefill_used)
                    .min(self.cfg.token_budget.saturating_sub(prefill_used + decode_used));
                if cap == 0 {
                    prefill_waiters += 1;
                    continue;
                }
                let chunk = remaining.min(cap);
                let need_total = ceil_div(p.computed + chunk, self.cfg.block_size);
                if self.ensure_blocks(id, need_total, true, &mut preempted_any) {
                    items.push(BatchItem {
                        req: id,
                        gen,
                        kind: Kind::Prefill(chunk),
                        input: Input::Known(seq[p.computed]),
                        projected_prefix_len: p.computed,
                        sample_at: if p.computed + chunk == p_target { Some(p.generated) } else { None },
                    });
                    prefill_used += chunk;
                    if is_oldest {
                        reserved_pending = false;
                    }
                } else {
                    let note = if self.r(id).state == State::Failed {
                        format!("prefill #{id} 永久不足，已终止")
                    } else {
                        format!("prefill #{id} 自抢占（FCFS 尾端，无更年轻受害者）")
                    };
                    self.last_step.notes.push(note);
                }
            }
        }
        if prefill_waiters > 0 {
            self.last_step.notes.push(format!("{prefill_waiters} 个较年轻 Prefilling 本批无剩余子预算"));
        }
        if decode_starved > 0 {
            self.last_step.notes.push(format!(
                "{decode_starved} 个 Decode 本批无预算（Prefill 用掉 {prefill_used}/{}，子预算 {}）",
                self.cfg.token_budget, self.cfg.prefill_sub_budget
            ));
        }

        // (c) 本批发生抢占：不恢复 Preempted、不接纳 Waiting
        let cap_now = (self.cfg.token_budget - prefill_used - decode_used)
            .min(self.cfg.prefill_sub_budget.saturating_sub(prefill_used));
        if preempted_any {
            self.last_step
                .notes
                .push("本批发生抢占：跳过恢复与准入".into());
        } else if cap_now == 0 {
            if self.reqs.iter().any(|r| matches!(r.state, State::Queued | State::Preempted)) {
                self.last_step
                    .notes
                    .push("本批预算已用尽：推迟恢复与准入".into());
            }
        } else {
            // 恢复优先于新接纳：任一 Preempted 无法恢复，本批不得接纳任何 Waiting
            let preempted = self.ids_in(|r| r.state == State::Preempted);
            let mut all_resumed = true;
            for &id in &preempted {
                if self.cap_left(prefill_used, decode_used) == 0 {
                    self.last_step.notes.push("剩余预算不足：其余 Preempted 推迟恢复".into());
                    all_resumed = false;
                    break;
                }
                if self.try_resume(id) {
                    self.last_step.resumed.push(id);
                } else {
                    self.last_step.notes.push(format!("resume #{id} 暂不可行（槽位/水位/初始块或旧块仍待释放）→ 本批不接纳 Waiting"));
                    all_resumed = false;
                    break;
                }
            }
            if all_resumed {
                let queued = self.ids_in(|r| r.state == State::Queued);
                for &id in &queued {
                    if self.cap_left(prefill_used, decode_used) == 0 {
                        self.last_step.notes.push("剩余预算不足：其余 Waiting 推迟准入".into());
                        break;
                    }
                    if self.try_admit(id) {
                        self.last_step.admitted.push(id);
                    } else {
                        self.last_step
                            .notes
                            .push(format!("admit #{id} 暂不可行（槽位/水位/初始块），FCFS 停在此处"));
                        break;
                    }
                }
            }
            // (d) 其余 Prefilling（含新恢复/新准入）按年龄用剩余预算做 Chunk，
            //     每批 Prefill 总量仍 ≤ 子预算；不得触发抢占
            let mut rest: Vec<ReqId> = self
                .ids_in(|r| r.state == State::Prefilling)
                .into_iter()
                .filter(|id| !items.iter().any(|i| i.req == *id) && !self.projected_decoding(*id))
                .collect();
            rest.sort_by_key(|id| self.r(*id).arrival);
            for &id in &rest {
                let cap = (self.cfg.token_budget - prefill_used - decode_used)
                    .min(self.cfg.prefill_sub_budget.saturating_sub(prefill_used));
                if cap == 0 {
                    break;
                }
                let (prompt_len, gen, seq) = {
                    let r = self.r(id);
                    (r.prompt.len(), r.gen, r.seq())
                };
                let p = self.projected(id);
                let p_target = prompt_len + p.generated;
                let chunk = (p_target - p.computed).min(cap);
                let need_total = ceil_div(p.computed + chunk, self.cfg.block_size);
                let mut dummy = false;
                if self.ensure_blocks(id, need_total, false, &mut dummy) {
                    items.push(BatchItem {
                        req: id,
                        gen,
                        kind: Kind::Prefill(chunk),
                        input: Input::Known(seq[p.computed]),
                        projected_prefix_len: p.computed,
                        sample_at: if p.computed + chunk == p_target { Some(p.generated) } else { None },
                    });
                    prefill_used += chunk;
                } else {
                    self.last_step
                        .notes
                        .push(format!("#{id} 首个 Chunk 暂无 KV（不为新准入请求抢占），等待"));
                    break;
                }
            }
        }

        self.last_step.prefill_tokens = prefill_used;
        self.last_step.decode_tokens = decode_used;
        if prefill_used > self.cfg.prefill_sub_budget {
            self.violation(format!("本批 Prefill {prefill_used} Token 超过子预算 {}", self.cfg.prefill_sub_budget));
        }
        if prefill_used + decode_used > self.cfg.token_budget {
            self.violation(format!(
                "本批 Prefill {prefill_used} + Decode {decode_used} 超过总预算 {}",
                self.cfg.token_budget
            ));
        }
        if preempted_any && self.last_step.admitted.len() > admitted_before {
            self.violation("抢占批仍然接纳了 Waiting 请求".to_string());
        }
        Batch { id: self.next_batch, items }
    }

    /// 确保请求持有 need_total 块：空闲块 → 淘汰无引用缓存块 → 抢占 Running FCFS 尾端。
    /// 返回 true=已满足；false=暂时不足（等待）或永久不足（已终止该请求）。
    fn ensure_blocks(
        &mut self,
        id: ReqId,
        need_total: usize,
        allow_preempt: bool,
        preempted_any: &mut bool,
    ) -> bool {
        let cur = self.r(id).blocks.len();
        if need_total <= cur {
            return true;
        }
        let need = need_total - cur;
        if need_total > self.cfg.num_blocks {
            self.fail_request(id, format!("独占全部 KV 仍不足：需 {need_total} 块 > 总量 {}", self.cfg.num_blocks));
            return false;
        }
        let mut got = 0usize;
        let take_available = |eng: &mut Engine, got: &mut usize| {
            while *got < need {
                if let Some(b) = eng.take_free() {
                    eng.attach(id, b);
                    *got += 1;
                } else if let Some(b) = eng.lru.pop_front() {
                    eng.evict(b);
                    eng.last_step.evicted.push(b);
                    eng.attach(id, b);
                    *got += 1;
                } else {
                    break;
                }
            }
        };
        take_available(self, &mut got);
        if allow_preempt {
            // 受害者只能来自请求者之后的 FCFS 尾端（更年轻）：更老的请求不让位给更年轻的
            let requester_age = self.r(id).arrival;
            while got < need {
                let victim = self
                    .ids_in(|r| r.state.is_running())
                    .into_iter()
                    .filter(|v| *v != id && self.r(*v).arrival > requester_age)
                    .max_by_key(|v| self.r(*v).arrival);
                match victim {
                    None => break,
                    Some(v) => {
                        self.preempt(v);
                        *preempted_any = true;
                        self.last_step.preempted.push(v);
                        take_available(self, &mut got);
                    }
                }
            }
        }
        if got < need {
            if allow_preempt {
                // 请求者自身已是 FCFS 尾端且仍分不到块：重算型自抢占，释放其 KV（vLLM V1 语义）
                let (age, n, out) = {
                    let r = self.r(id);
                    (r.arrival, r.blocks.len(), r.generated.len())
                };
                self.preempt(id);
                *preempted_any = true;
                self.last_step.preempted.push(id);
                self.log.push(format!(
                    "preempt #{id}（自身为 FCFS 尾端，无更年轻受害者）：释放 {n} 块，保留年龄 {age} 与已生成 {out} Token"
                ));
            } else {
                let free = self.count_free();
                let cached = self.lru.len();
                let pending = self.count_pending();
                self.log.push(format!(
                    "#{id} 需 {need} 块，仅得 {got}（空闲 {free} / 缓存 {cached} / 待释放 {pending}）→ 等待",
                ));
            }
            return false;
        }
        true
    }

    /// 本批还剩多少 Prefill 预算（总预算余量与子预算余量取小）。
    fn cap_left(&self, prefill_used: usize, decode_used: usize) -> usize {
        self.cfg
            .prefill_sub_budget
            .saturating_sub(prefill_used)
            .min(self.cfg.token_budget.saturating_sub(prefill_used + decode_used))
    }

    /// 重算型抢占：离开 Running 代际 +1，迟到输出按代际丢弃；块按 after_batch 延迟释放。
    fn preempt(&mut self, id: ReqId) {
        let inflight_refs = self.inflight.iter().any(|b| b.items.iter().any(|i| i.req == id));
        let (age, n, gen_out) = {
            let r = self.rm(id);
            r.state = State::Preempted;
            r.preemptions += 1;
            r.recomputing = false;
            r.gen += 1;
            (r.arrival, r.blocks.len(), r.generated.len())
        };
        self.metrics.preemptions += 1;
        self.release_blocks(id);
        self.log.push(format!(
            "preempt #{id}：释放 {n} 块{}，保留 FCFS 年龄 {age} 与已生成 {gen_out} Token（重算型）",
            if inflight_refs { "（仍被在途批次引用 → 延迟释放，迟到输出丢弃）" } else { "" }
        ));
    }

    /// 释放请求的全部逻辑块（统一路径）：after_batch = 仍引用该请求的最大在途批次。
    /// 逆序释放：后缀块先入 LRU 队头，优先被淘汰，前缀块更易在重算时命中。
    fn release_blocks(&mut self, id: ReqId) {
        let (gen, blocks) = {
            let r = self.r(id);
            (r.gen, r.blocks.clone())
        };
        self.rm(id).blocks.clear();
        let after = self.max_inflight_referencing(id);
        let mut released = Vec::new();
        let mut pending = Vec::new();
        let mut cached_now = 0;
        for b in blocks.into_iter().rev() {
            let blk = &mut self.blocks[b as usize];
            if blk.refs == 0 {
                self.violation(format!("块 {b} 被 #{id} 释放时 refs 已为 0"));
                continue;
            }
            blk.refs -= 1;
            if blk.refs == 0 {
                released.push(b);
                let cache = match blk.hash {
                    Some(h) => self.table.get(&h) == Some(&b),
                    None => false,
                };
                match after {
                    Some(ab) => {
                        self.blocks[b as usize].pending_batch = Some(ab);
                        pending.push((b, cache));
                    }
                    None => {
                        self.free_or_cache(b, cache);
                        if cache {
                            cached_now += 1;
                        }
                    }
                }
            }
        }
        if released.is_empty() {
            return;
        }
        self.metrics.releases += 1;
        match after {
            Some(ab) => {
                let n_pending = pending.len();
                self.metrics.deferred_releases += 1;
                self.pending_releases.push(PendingRelease { req: id, gen, after_batch: ab, blocks: pending });
                self.log.push(format!(
                    "ReleaseBlocks #{id} (gen {gen}) 块 {released:?} after_batch=#{ab}（{n_pending} 块待该批输出消费后生效）"
                ));
            }
            None => self.log.push(format!(
                "ReleaseBlocks #{id} (gen {gen}) 块 {released:?} after_batch=None → 立即释放（{cached_now} 进缓存 / 其余空闲）"
            )),
        }
        self.outstanding.push((id, gen, released.len(), self.now));
        self.cmds.push(Command::ReleaseBlocks { req: id, gen, blocks: released, after_batch: after });
    }

    fn free_or_cache(&mut self, b: BlockId, cache: bool) {
        if cache && self.blocks[b as usize].hash.is_some() {
            self.lru_insert(b);
        } else {
            self.blocks[b as usize].hash = None;
        }
    }

    fn fail_request(&mut self, id: ReqId, detail: String) {
        let r = self.rm(id);
        r.state = State::Failed;
        r.fail = Some(Status::ResourceExhausted);
        r.gen += 1;
        let delivered = r.delivered;
        let status = if delivered > 0 {
            Status::StreamError
        } else {
            Status::ResourceExhausted
        };
        self.metrics.fails += 1;
        self.release_blocks(id);
        self.log.push(format!("fail #{id}：{detail}（已交付 {delivered} Token）"));
        self.cmds.push(Command::Respond { req: id, status, detail });
    }

    fn try_resume(&mut self, id: ReqId) -> bool {
        if self.active_count() >= self.cfg.max_active {
            return false;
        }
        // 水位同样约束 Preempted 恢复：避免刚释放又被抢占的抖动
        let usable_now = self.usable();
        if (usable_now as f32) < self.cfg.kv_watermark * self.cfg.num_blocks as f32 {
            return false;
        }
        let seq = self.r(id).seq();
        let max_b = (seq.len().saturating_sub(1)) / self.cfg.block_size;
        let (matched, last_h) = self.lookup_prefix(&seq, max_b);
        let matched_cached = matched
            .iter()
            .filter(|b| self.blocks[**b as usize].refs == 0)
            .count();
        let remaining = seq.len() - matched.len() * self.cfg.block_size;
        let chunk = remaining.min(self.cfg.prefill_sub_budget);
        let need_new = ceil_div(matched.len() * self.cfg.block_size + chunk, self.cfg.block_size) - matched.len();
        if self.usable() - matched_cached < need_new {
            return false;
        }
        let bs = self.cfg.block_size;
        for b in &matched {
            self.blocks[*b as usize].refs += 1;
            self.lru.retain(|x| x != b);
        }
        let hits = matched.len();
        {
            let r = self.rm(id);
            r.state = State::Prefilling;
            r.recomputing = true;
            r.blocks = matched;
            r.hashed_blocks = hits;
            r.last_block_hash = last_h;
            r.computed = hits * bs;
            r.hit_blocks = hits;
            r.blocked_for = 0;
        }
        self.metrics.hit_blocks += hits as u64;
        self.metrics.lookup_blocks += max_b as u64;
        self.log.push(format!(
            "resume #{id}：Prefix Cache 命中 {hits}/{max_b} 块，需重算 {} Token，已生成 {} Token 不重发",
            seq.len() - hits * self.cfg.block_size,
            self.r(id).generated.len()
        ));
        true
    }

    fn try_admit(&mut self, id: ReqId) -> bool {
        if self.active_count() >= self.cfg.max_active {
            return false;
        }
        let usable = self.usable();
        if (usable as f32) < self.cfg.kv_watermark * self.cfg.num_blocks as f32 {
            return false;
        }
        let seq = self.r(id).seq();
        let max_b = (seq.len().saturating_sub(1)) / self.cfg.block_size;
        let (matched, last_h) = self.lookup_prefix(&seq, max_b);
        let matched_cached = matched
            .iter()
            .filter(|b| self.blocks[**b as usize].refs == 0)
            .count();
        let remaining = seq.len() - matched.len() * self.cfg.block_size;
        let chunk = remaining.min(self.cfg.prefill_sub_budget);
        let need_new = ceil_div(matched.len() * self.cfg.block_size + chunk, self.cfg.block_size) - matched.len();
        if usable - matched_cached < need_new {
            return false;
        }
        for b in &matched {
            self.blocks[*b as usize].refs += 1;
            self.lru.retain(|x| x != b);
        }
        let hits = matched.len();
        let bs = self.cfg.block_size;
        {
            let r = self.rm(id);
            r.state = State::Prefilling;
            r.blocks = matched;
            r.hashed_blocks = hits;
            r.last_block_hash = last_h;
            r.computed = hits * bs;
            r.hit_blocks = hits;
        }
        self.metrics.hit_blocks += hits as u64;
        self.metrics.lookup_blocks += max_b as u64;
        self.log.push(format!(
            "admit #{id}：命中 {hits}/{max_b} 块，首个 Chunk 预留 {} 块",
            need_new
        ));
        true
    }

    /// 链式内容哈希前缀查找；最多匹配到倒数第二个 Token 所在的完整块之前。
    /// 待释放（pending_batch）中的块视为未命中（物理页可能仍被在途批次引用）。
    fn lookup_prefix(&self, seq: &[TokenId], max_blocks: usize) -> (Vec<BlockId>, u64) {
        let bs = self.cfg.block_size;
        let mut h = self.cfg.namespace;
        let mut matched = Vec::new();
        for i in 0..max_blocks {
            if (i + 1) * bs > seq.len() {
                break;
            }
            h = chain(h, &seq[i * bs..(i + 1) * bs]);
            match self.table.get(&h) {
                Some(&b) if self.blocks[b as usize].pending_batch.is_none() => matched.push(b),
                Some(_) => {
                    break;
                }
                None => break,
            }
        }
        let last_h = matched
            .last()
            .and_then(|b| self.blocks[*b as usize].hash)
            .unwrap_or(self.cfg.namespace);
        (matched, last_h)
    }

    /// 为已写满的块计算链式哈希并登记进缓存表（首个登记者独占表项）。
    fn fill_hashes(&mut self, id: ReqId) {
        let bs = self.cfg.block_size;
        loop {
            let (nb, computed, seq) = {
                let r = self.r(id);
                (r.hashed_blocks, r.computed, r.seq())
            };
            if (nb + 1) * bs > computed {
                break;
            }
            let h = chain(self.r(id).last_block_hash, &seq[nb * bs..(nb + 1) * bs]);
            let b = self.r(id).blocks[nb];
            let blk = &mut self.blocks[b as usize];
            if blk.hash.is_none() {
                blk.hash = Some(h);
                self.table.entry(h).or_insert(b);
            }
            let r = self.rm(id);
            r.last_block_hash = h;
            r.hashed_blocks += 1;
        }
    }

    fn lru_insert(&mut self, b: BlockId) {
        self.lru.retain(|x| *x != b);
        self.lru.push_back(b);
        while self.lru.len() > self.cfg.cache_capacity {
            if let Some(old) = self.lru.pop_front() {
                self.evict(old);
                self.last_step.evicted.push(old);
            }
        }
    }

    fn evict(&mut self, b: BlockId) {
        self.metrics.evictions += 1;
        if let Some(h) = self.blocks[b as usize].hash {
            if self.table.get(&h) == Some(&b) {
                self.table.remove(&h);
            }
        }
        self.blocks[b as usize].hash = None;
        self.blocks[b as usize].pending_batch = None;
    }

    fn take_free(&mut self) -> Option<BlockId> {
        let b = (0..self.cfg.num_blocks as BlockId).find(|&b| {
            let blk = &self.blocks[b as usize];
            blk.refs == 0 && blk.hash.is_none() && blk.pending_batch.is_none()
        })?;
        self.blocks[b as usize].refs = 1;
        Some(b)
    }

    fn attach(&mut self, id: ReqId, b: BlockId) {
        self.blocks[b as usize].refs = 1;
        self.rm(id).blocks.push(b);
    }

    fn count_free(&self) -> usize {
        (0..self.cfg.num_blocks)
            .filter(|&i| {
                let blk = &self.blocks[i];
                blk.refs == 0 && blk.hash.is_none() && blk.pending_batch.is_none()
            })
            .count()
    }
    fn count_cached(&self) -> usize {
        self.lru.len()
    }
    fn count_pending(&self) -> usize {
        (0..self.cfg.num_blocks)
            .filter(|&i| self.blocks[i].pending_batch.is_some())
            .count()
    }
    fn usable(&self) -> usize {
        self.count_free() + self.count_cached()
    }
    pub fn active_count(&self) -> usize {
        self.reqs.iter().filter(|r| r.state.is_running()).count()
    }
    pub fn waiting_count(&self) -> usize {
        self.reqs.iter().filter(|r| r.state == State::Queued).count()
    }
    /// 按到达序（FCFS）排列的满足条件请求 id。
    fn ids_in<F: Fn(&Request) -> bool>(&self, pred: F) -> Vec<ReqId> {
        let mut v: Vec<ReqId> = self.reqs.iter().filter(|r| pred(r)).map(|r| r.id).collect();
        v.sort_by_key(|id| self.r(*id).arrival);
        v
    }

    pub fn block_counts(&self) -> (usize, usize, usize, usize) {
        let mut free = 0;
        let mut live = 0;
        let mut cached = 0;
        let mut retiring = 0;
        for blk in &self.blocks {
            if blk.pending_batch.is_some() {
                retiring += 1;
            } else if blk.refs > 0 {
                live += 1;
            } else if blk.hash.is_some() {
                cached += 1;
            } else {
                free += 1;
            }
        }
        (free, live, cached, retiring)
    }

    /// 正确性门禁种子：资源账目与状态不变量。违反项追加到 `violations`（空=通过）。
    pub fn check_invariants(&mut self) {
        let bs = self.cfg.block_size;
        let d = self.cfg.max_inflight_batches;
        let mut v: Vec<String> = Vec::new();
        macro_rules! violation {
            ($e:expr) => {
                v.push(format!("tick {}: {}", self.now, $e))
            };
        }
        let (free, live, cached, retiring) = self.block_counts();
        if free + live + cached + retiring != self.cfg.num_blocks {
            violation!(format!(
                "块账目不平：free {free} + live {live} + cached {cached} + retiring {retiring} ≠ {}",
                self.cfg.num_blocks
            ));
        }
        for (i, blk) in self.blocks.iter().enumerate() {
            if blk.pending_batch.is_some() && blk.refs != 0 {
                violation!(format!("块 {i} 待释放但 refs={}", blk.refs));
            }
            if let Some(h) = blk.hash {
                if self.table.get(&h) != Some(&(i as BlockId)) && blk.refs == 0 && blk.pending_batch.is_none() && !self.lru.contains(&(i as BlockId)) {
                    violation!(format!("块 {i} 有哈希 {h} 但既不在缓存表也不在 LRU"));
                }
            }
        }
        let mut seen = std::collections::HashSet::new();
        for &b in &self.lru {
            let blk = &self.blocks[b as usize];
            if !seen.insert(b) {
                violation!(format!("块 {b} 在 LRU 中出现多次"));
            }
            if blk.refs != 0 || blk.hash.is_none() || blk.pending_batch.is_some() {
                violation!(format!("LRU 中的块 {b} 状态非法 refs={} hash={:?} pending={:?}", blk.refs, blk.hash, blk.pending_batch));
            }
        }
        if self.lru.len() > self.cfg.cache_capacity {
            violation!(format!("LRU 长度 {} 超过容量 {}", self.lru.len(), self.cfg.cache_capacity));
        }
        for (h, b) in &self.table {
            if self.blocks[*b as usize].hash != Some(*h) {
                violation!(format!("缓存表 {h} → 块 {b} 的哈希不匹配"));
            }
        }
        if self.active_count() > self.cfg.max_active {
            violation!(format!("活跃槽位 {} 超过 {}", self.active_count(), self.cfg.max_active));
        }
        // 在途深度与 BatchOutput 顺序
        if self.inflight.len() > d {
            violation!(format!("在途批次 {} 超过深度 D={}", self.inflight.len(), d));
        }
        let mut ids: Vec<BatchId> = self.inflight.iter().map(|b| b.id).collect();
        ids.sort_unstable();
        if ids.windows(2).any(|w| w[0] == w[1]) {
            violation!("在途批次 id 重复".to_string());
        }
        if let Some(&min_id) = ids.first() {
            if min_id < self.next_output {
                violation!(format!("在途批次 #{min_id} 小于下一个应收到的 BatchOutput #{}", self.next_output));
            }
        }
        // 待生效释放：每块 pending_batch 必须指向对应记录
        for p in &self.pending_releases {
            if !self.inflight.iter().any(|b| b.id == p.after_batch) {
                violation!(format!("#{} 的待生效释放指向非在途批次 #{}", p.req, p.after_batch));
            }
            for (b, _) in &p.blocks {
                if self.blocks[*b as usize].pending_batch != Some(p.after_batch) {
                    violation!(format!("块 {b} 的 pending_batch 与 #{} 的待生效释放不一致", p.req));
                }
            }
        }
        let mut outs = std::collections::HashSet::new();
        for (r, g, _, _) in &self.outstanding {
            if !outs.insert((*r, *g)) {
                violation!(format!("#{r} (gen {g}) 有多个未确认的 ReleaseBlocks"));
            }
        }
        // D=1 永不下发占位项
        if d == 1 && self.metrics.placeholder_tokens > 0 {
            violation!(format!("D=1 却下发了 {} 个占位项", self.metrics.placeholder_tokens));
        }
        for r in &self.reqs {
            if r.state.is_running() {
                for &b in &r.blocks {
                    if self.blocks[b as usize].refs == 0 {
                        violation!(format!("#{} 的块 {b} refs 为 0", r.id));
                    }
                }
                let p = self.projected(r.id);
                if r.blocks.len() * bs < p.computed {
                    violation!(format!(
                        "#{} 投影 computed {} 超出 Block Table 容量 {}",
                        r.id,
                        p.computed,
                        r.blocks.len() * bs
                    ));
                }
                // 块表恰好覆盖投影 computed（含在途项的需求）；Decode 位置可预先多占 1 块
                let want = ceil_div(p.computed, bs);
                let want_ahead = ceil_div(p.computed + 1, bs);
                if r.blocks.len() != want && !(self.projected_decoding(r.id) && r.blocks.len() == want_ahead) {
                    violation!(format!(
                        "#{} 块数 {} ≠ ceil(投影 computed {p_computed}/bs) = {want}（Decode 预占时 {want_ahead}）",
                        r.id,
                        r.blocks.len(),
                        p_computed = p.computed
                    ));
                }
                if p.generated > r.max_new {
                    violation!(format!("#{} 投影 generated {} 超过 max_new {}", r.id, p.generated, r.max_new));
                }
                if r.pending() > r.window + d - 1 {
                    violation!(format!(
                        "#{} 未读 {} 超过缓冲上界 window {} + (D−1)",
                        r.id,
                        r.pending(),
                        r.window
                    ));
                }
            } else if !r.blocks.is_empty() {
                violation!(format!("#{} 状态 {:?} 仍持有 {} 块", r.id, r.state, r.blocks.len()));
            }
            if r.hashed_blocks * bs > r.computed {
                violation!(format!("#{} 已哈希块超过 computed", r.id));
            }
            if r.generated.len() > r.max_new {
                violation!(format!("#{} 生成 {} 超过 max_new {}", r.id, r.generated.len(), r.max_new));
            }
            if r.delivered > r.generated.len() {
                violation!(format!("#{} 交付超过生成", r.id));
            }
            if r.state.is_running() {
                let p = self.projected(r.id);
                let prompt_len = r.prompt.len();
                let confirmed_gen = r.generated.len();
                // 投影：computed ≤ prompt + generated；有采样在途或已采样时 computed ≥ prompt + generated − 1
                if p.computed > prompt_len + p.generated || p.generated > r.max_new {
                    violation!(format!(
                        "#{} 投影 computed {} / generated {} 越过 prompt {prompt_len} + 投影 generated 或 max_new {}",
                        r.id,
                        p.computed,
                        p.generated,
                        r.max_new
                    ));
                }
                // 已采样（或在途采样）的位置必须已计算或在途：computed ≥ prompt + generated − 1。
                // 重算且采样尚未在途时例外（confirmed generated 的位置仍在重算中）。
                let sampling_inflight = p.generated > confirmed_gen;
                if p.generated > 0 && (!r.recomputing || sampling_inflight) && p.computed < prompt_len + p.generated - 1 {
                    violation!(format!(
                        "#{} 投影 computed {} < prompt {prompt_len} + 投影 generated {} − 1：已采样的位置尚未计算",
                        r.id,
                        p.computed,
                        p.generated
                    ));
                }
                let extra = p.generated.saturating_sub(confirmed_gen);
                if r.recomputing {
                    // 重算：确认序列 prompt + generated 尚未算完；采样块恰把投影 computed 带到 target
                    if r.computed >= prompt_len + confirmed_gen
                        || p.computed > prompt_len + confirmed_gen + extra.saturating_sub(1)
                        || extra > d
                    {
                        violation!(format!(
                            "#{} 重算中：确认 computed {} / 投影 computed {} vs target {}，投影 generated {} vs 确认 {confirmed_gen}",
                            r.id,
                            r.computed,
                            p.computed,
                            prompt_len + confirmed_gen,
                            p.generated
                        ));
                    }
                } else if confirmed_gen == 0 {
                    // 首 Token 之前：确认只算 prompt 的一部分；在途采样数 ≤ D
                    if r.computed >= prompt_len || extra > d {
                        violation!(format!(
                            "#{} 无确认输出：确认 computed {} / 投影 computed {} vs prompt {prompt_len}，投影 generated {}",
                            r.id,
                            r.computed,
                            p.computed,
                            p.generated
                        ));
                    }
                } else {
                    // Decode：确认满足 computed == prompt + generated − 1
                    if r.computed != prompt_len + confirmed_gen - 1 || extra > d {
                        violation!(format!(
                            "#{} computed {} ≠ prompt {prompt_len} + generated {confirmed_gen} − 1；投影 generated {}",
                            r.id,
                            r.computed,
                            p.generated
                        ));
                    }
                }
            }
            match r.state {
                State::OutputBlocked => {
                    if r.pending() < r.window {
                        violation!(format!("#{} OutputBlocked 但 pending {} < window {}", r.id, r.pending(), r.window));
                    }
                }
                State::Decoding => {
                    if r.pending() >= r.window {
                        violation!(format!("#{} Decoding 但 pending {} ≥ window {}", r.id, r.pending(), r.window));
                    }
                }
                _ => {}
            }
        }
        self.violations.extend(v);
    }
}

/// 模拟 Worker 的最小端口：多批在途、输出独立延迟、按 batch_id 升序上报、延迟释放确认。
pub trait WorkerPort {
    /// 本唤醒中全部可用事件：已完成的 BatchOutput（严格升序）与 BlocksReleased。
    fn take_events(&mut self, now: u64) -> Vec<WorkerEvent>;
    fn submit(&mut self, batch: Batch, now: u64);
    fn release(&mut self, req: ReqId, gen: Gen, blocks: &[BlockId], after_batch: Option<BatchId>, now: u64);
    fn is_poisoned(&self) -> bool;
    fn poison_reason(&self) -> &str;
}
