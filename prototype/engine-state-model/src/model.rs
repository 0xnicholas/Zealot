//! 一次性原型（Zealot wayfinder #27）—— 不是生产代码，永不合并。
//!
//! 问题：#22 冻结的调度与 KV Cache 语义（连续批处理、Chunked Prefill、重算型抢占、
//! 取消、Prefix Cache、Block 回收、OutputBlocked）在交错请求下是否自洽？
//!
//! 本模块是纯状态模型（无 I/O）：所有决策返回 `Command`，由 sim.rs 中的模拟 Worker /
//! 客户端消费。验证后可作为 `zealot-engine` 状态机与正确性门禁的种子。
//!
//! 对 #22 未明说之处的取舍（已在 #27 Resolution 中确认，2026-12-30）：
//! - Running 按到达序统一循环：最老 Prefilling 保留至多一个子预算，Decode 只用非保留预算，
//!   保留份额的剩余让给 Decode；每步 Prefill 总量 ≤ 子预算，年轻 Prefill 只能用剩余预算。
//! - 受害者只从请求者之后（更年轻、尚未调度）的 Running 选；请求者自身已是尾端且仍分不到块
//!   时自抢占（vLLM V1 语义）。任一 Preempted 无法恢复则本步不接纳任何 Waiting。
//! - KV 水位同时约束 Waiting 准入与 Preempted 恢复；没有剩余预算时不把请求移入 Running。
//! - 请求释放块按逆序进入 LRU：后缀块先淘汰，前缀块更易在重算时命中。
//! - Retiring 中的块对 Prefix 查找视为未命中；步边界上的释放视为 Event 已完成、立即生效，
//!   在途批次中被取消的请求则等结果到达后再等 event_delay 步。

#![allow(dead_code)]

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

/// `--digests <n>` 覆盖所有场景的 event_delay（用于 #41 的 D=1 等价基线：旧路径在 event_delay=0 下
/// 与新协议「BatchOutput 到达即写完成」语义对齐）。
pub static EVENT_DELAY_OVERRIDE: AtomicU64 = AtomicU64::new(2);

pub type ReqId = u32;
pub type Gen = u32;
pub type TokenId = u32;
pub type BlockId = u32;

#[derive(Clone, Debug)]
pub struct Config {
    /// 逻辑 KV Block 大小（Token 数），启动后固定。
    pub block_size: usize,
    /// 模拟的逻辑 KV Block 总数（KV 容量）。
    pub num_blocks: usize,
    /// 每步进入模型前向的 Token 总预算。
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
    /// 取消时仍在途的块：结果到达后再等待的 Event 完成步数。
    pub event_delay: u64,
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
            event_delay: EVENT_DELAY_OVERRIDE.load(Ordering::Relaxed),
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
}

impl Status {
    pub fn label(self) -> &'static str {
        match self {
            Status::QueueFull => "429 queue_full",
            Status::ResourceExhausted => "503 resource_exhausted（响应前）",
            Status::StreamError => "流内错误帧 resource_exhausted（响应后）",
            Status::Cancelled => "流关闭：取消/超时",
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

#[derive(Clone, Debug)]
pub struct BatchItem {
    pub req: ReqId,
    pub gen: Gen,
    pub kind: Kind,
}

#[derive(Clone, Debug)]
pub struct Batch {
    pub id: u64,
    pub items: Vec<BatchItem>,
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
        event_complete: bool,
        release_at: u64,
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
    /// 已有 KV 的序列位置数。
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
    pub retiring_until: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct Retiring {
    pub req: ReqId,
    pub gen: Gen,
    /// (块, 释放后是否进入 LRU 缓存)
    pub blocks: Vec<(BlockId, bool)>,
    pub release_at: u64,
}

#[derive(Default, Clone, Debug)]
pub struct Metrics {
    pub steps: u64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub evictions: u64,
    pub hit_blocks: u64,
    pub lookup_blocks: u64,
    pub preemptions: u64,
    pub recomputed_tokens: u64,
    pub late_outputs: u64,
    pub releases: u64,
    pub timeouts: u64,
    pub fails: u64,
    pub rejects_429: u64,
    pub rejects_503: u64,
    pub finished: u64,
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
    pub retiring: Vec<Retiring>,
    pub next_req: ReqId,
    pub next_batch: u64,
    pub arrival_counter: u64,
    /// 当前在途批次涉及的请求（用于判断取消是否需要 Retiring）。
    pub in_flight: Vec<ReqId>,
    /// 等待下一个调度步边界处理的取消。
    pub pending_cancels: Vec<(ReqId, String)>,
    pub last_step: StepTrace,
    pub metrics: Metrics,
    pub cmds: Vec<Command>,
    pub log: Vec<String>,
    pub violations: Vec<String>,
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
            retiring: Vec::new(),
            next_req: 1,
            next_batch: 1,
            arrival_counter: 0,
            in_flight: Vec::new(),
            pending_cancels: Vec::new(),
            last_step: StepTrace::default(),
            metrics: Metrics::default(),
            cmds: Vec::new(),
            log: Vec::new(),
            violations: Vec::new(),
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

    // ---------- 对外 API（Serving / 客户端侧调用，步间） ----------

    /// 接入新请求：进入有界等待队列；永远放不下的 Prompt 直接 503。
    pub fn submit(&mut self, prompt: Vec<TokenId>, max_new: usize) -> Result<ReqId, Status> {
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
            fail: None,
        });
        Ok(id)
    }

    pub fn cancel(&mut self, id: ReqId, why: &str) {
        if self.r(id).state.is_terminal() {
            return;
        }
        let in_flight = self.in_flight.contains(&id);
        self.cancel_inner(id, why, in_flight);
    }

    /// 调度步边界上的取消：结果已到达、页面 Event 已完成 → 完整块可立即进入 LRU 被复用。
    pub fn cancel_at_boundary(&mut self, id: ReqId, why: &str) {
        self.pending_cancels.push((id, why.to_string()));
    }

    fn cancel_inner(&mut self, id: ReqId, why: &str, in_flight: bool) {
        let r = self.rm(id);
        r.gen += 1;
        r.state = State::Cancelled;
        let gen = r.gen;
        let n = r.blocks.len();
        let delivered = r.delivered;
        let release_at = if in_flight {
            self.now + 1 + self.cfg.event_delay
        } else {
            self.now
        };
        self.release_blocks(id, in_flight, release_at);
        self.cmds.push(Command::Respond {
            req: id,
            status: Status::Cancelled,
            detail: why.to_string(),
        });
        let _ = delivered;
        self.log.push(format!(
            "cancel #{id}（{why}）gen→{gen}，{n} 块 {}",
            if in_flight {
                format!("进入 Retiring，结果到达后再等 {} 步（tick {release_at}）", self.cfg.event_delay)
            } else {
                "Event 已完成，立即释放".to_string()
            }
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

    // ---------- 调度步 ----------

    pub fn tick<W: WorkerPort>(&mut self, worker: &mut W) {
        self.now += 1;
        self.cmds.clear();
        self.log.clear();
        self.last_step = StepTrace::default();
        // 1. 上一批结果到达（MVP：下一批等待当前批结果）
        if let Some(batch) = worker.take_results(self.now) {
            self.apply_batch(&batch);
        }
        // 2. Retiring 块的 Event 完成 → 恰好一次释放
        self.apply_releases();
        // 2b. 步边界取消：上一批结果已到达，涉及页面 Event 已完成
        let pending = std::mem::take(&mut self.pending_cancels);
        for (id, why) in pending {
            self.cancel_inner(id, &format!("步边界：{why}"), false);
        }
        // 3. OutputBlocked 超时
        self.handle_timeouts();
        // 4. 调度
        let batch = self.schedule();
        self.in_flight = batch.items.iter().map(|i| i.req).collect();
        if !batch.items.is_empty() {
            worker.submit(batch, self.now);
        }
        self.metrics.steps += 1;
        self.check_invariants();
    }

    fn apply_batch(&mut self, batch: &Batch) {
        self.in_flight.clear();
        for item in &batch.items {
            let (state, gen) = {
                let r = self.r(item.req);
                (r.state, r.gen)
            };
            if state.is_terminal() || gen != item.gen {
                self.metrics.late_outputs += 1;
                self.log.push(format!(
                    "late output #{}（gen {} ≠ 当前 {} / 状态 {}）→ 丢弃",
                    item.req,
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
            if r.computed == r.target_len() {
                let pos = r.generated.len();
                let tok = sample_token(id, pos);
                r.generated.push(tok);
                if r.recomputing {
                    r.recomputing = false;
                }
                if r.state == State::Prefilling {
                    r.state = State::Decoding;
                }
                if r.generated.len() >= r.max_new {
                    let n = r.generated.len();
                    let id = r.id;
                    let gen = r.gen;
                    self.log.push(format!("finish #{id}：生成 {n} Token"));
                    self.cmds.push(Command::Finish { req: id, gen });
                    self.metrics.finished += 1;
                    self.rm(id).state = State::Completed;
                    self.release_blocks(id, false, self.now);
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
            if let Kind::Prefill(n) = item.kind {
                self.metrics.prefill_tokens += n as u64;
            } else {
                self.metrics.decode_tokens += 1;
            }
        }
    }

    fn apply_releases(&mut self) {
        let due: Vec<usize> = self
            .retiring
            .iter()
            .enumerate()
            .filter(|(_, e)| e.release_at <= self.now)
            .map(|(i, _)| i)
            .collect();
        for i in due.into_iter().rev() {
            let entry = self.retiring.remove(i);
            for (b, cache) in &entry.blocks {
                let (retiring, refs) = {
                    let blk = &self.blocks[*b as usize];
                    (blk.retiring_until, blk.refs)
                };
                if retiring.is_none() {
                    self.violation(format!(
                        "块 {b} 被 #{} 重复释放（Retiring 已清空）",
                        entry.req
                    ));
                    continue;
                }
                if refs != 0 {
                    self.violation(format!("块 {b} 释放时 refs={refs} ≠ 0"));
                }
                let blk = &mut self.blocks[*b as usize];
                blk.retiring_until = None;
                if *cache && blk.hash.is_some() {
                    self.lru_insert(*b);
                } else {
                    blk.hash = None;
                }
            }
            self.metrics.releases += 1;
            self.cmds.push(Command::BlocksReleased {
                req: entry.req,
                gen: entry.gen,
                blocks: entry.blocks.len(),
            });
            self.log.push(format!(
                "BlocksReleased #{}：{} 块 Event 完成（{} 进缓存 / 其余空闲）",
                entry.req,
                entry.blocks.len(),
                entry.blocks.iter().filter(|(_, c)| *c).count()
            ));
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
                self.cancel(id, &format!("OutputBlocked {bf} 步 ≥ 超时 {limit}"));
            }
        }
    }

    fn schedule(&mut self) -> Batch {
        let mut items: Vec<BatchItem> = Vec::new();
        let mut preempted_any = false;
        let mut prefill_used = 0usize;
        let mut decode_used = 0usize;

        // (a)+(b) 统一 FCFS 循环：按到达序遍历 Running，每请求至多一个 Chunk / 一个 Decode Token。
        //     最老 Prefilling 保留至多一个 Prefill 子预算；Decode 只用非保留预算，保留份额用剩的部分让给 Decode。
        //     受害者只会来自请求者之后（更年轻、尚未调度）的请求，已进入本步批次的请求不会被抢占。
        let running = self.ids_in(|r| r.state.is_running());
        let oldest_prefill = running.iter().copied().find(|&id| self.r(id).state == State::Prefilling);
        let mut reserved_pending = oldest_prefill.is_some();
        let mut prefill_waiters = 0usize;
        let mut decode_starved = 0usize;
        for &id in &running {
            let st = self.r(id).state;
            if st == State::OutputBlocked {
                continue;
            }
            match st {
                State::Prefilling => {
                    let (computed, target, gen) = {
                        let r = self.r(id);
                        (r.computed, r.target_len(), r.gen)
                    };
                    let remaining = target - computed;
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
                    let need_total = ceil_div(computed + chunk, self.cfg.block_size);
                    if self.ensure_blocks(id, need_total, true, &mut preempted_any) {
                        items.push(BatchItem {
                            req: id,
                            gen,
                            kind: Kind::Prefill(chunk),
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
                State::Decoding => {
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
                    let (computed, gen) = {
                        let r = self.r(id);
                        (r.computed, r.gen)
                    };
                    let need_total = ceil_div(computed + 1, self.cfg.block_size);
                    if self.ensure_blocks(id, need_total, true, &mut preempted_any) {
                        items.push(BatchItem {
                            req: id,
                            gen,
                            kind: Kind::Decode,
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
                }
                _ => {}
            }
        }
        if prefill_waiters > 0 {
            self.last_step.notes.push(format!("{prefill_waiters} 个较年轻 Prefilling 本步无剩余子预算"));
        }
        if decode_starved > 0 {
            self.last_step.notes.push(format!(
                "{decode_starved} 个 Decode 本步无预算（Prefill 用掉 {prefill_used}/{}，子预算 {}）",
                self.cfg.token_budget, self.cfg.prefill_sub_budget
            ));
        }

        // (c) 本步发生抢占：不恢复 Preempted、不接纳 Waiting
        let cap_now = (self.cfg.token_budget - prefill_used - decode_used)
            .min(self.cfg.prefill_sub_budget.saturating_sub(prefill_used));
        if preempted_any {
            self.last_step
                .notes
                .push("本步发生抢占：跳过恢复与准入".into());
        } else if cap_now == 0 {
            // 没有剩余预算就不把任何请求移入 Running（避免零 Token 准入后立刻自抢占）
            if self.reqs.iter().any(|r| matches!(r.state, State::Queued | State::Preempted)) {
                self.last_step
                    .notes
                    .push("本步预算已用尽：推迟恢复与准入".into());
            }
        } else {
            // 恢复优先于新接纳：任一 Preempted 无法恢复，本步不得接纳任何 Waiting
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
                    self.last_step.notes.push(format!("resume #{id} 暂不可行（槽位/水位/初始块）→ 本步不接纳 Waiting"));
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
            //     每步 Prefill 总量仍 ≤ 子预算；不得触发抢占
            let mut rest: Vec<ReqId> = self.ids_in(|r| r.state == State::Prefilling)
                .into_iter()
                .filter(|id| !items.iter().any(|i| i.req == *id))
                .collect();
            rest.sort_by_key(|id| self.r(*id).arrival);
            for &id in &rest {
                let cap = (self.cfg.token_budget - prefill_used - decode_used)
                    .min(self.cfg.prefill_sub_budget.saturating_sub(prefill_used));
                if cap == 0 {
                    break;
                }
                let (computed, target, gen) = {
                    let r = self.r(id);
                    (r.computed, r.target_len(), r.gen)
                };
                let chunk = (target - computed).min(cap);
                let need_total = ceil_div(computed + chunk, self.cfg.block_size);
                let mut dummy = false;
                if self.ensure_blocks(id, need_total, false, &mut dummy) {
                    items.push(BatchItem {
                        req: id,
                        gen,
                        kind: Kind::Prefill(chunk),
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
        let id = self.next_batch;
        self.next_batch += 1;
        Batch { id, items }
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
        let take_available = |eng: &mut Engine, got: &mut usize| {            while *got < need {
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
                self.preempt_inner(id);
                *preempted_any = true;
                self.last_step.preempted.push(id);
                self.log.push(format!(
                    "preempt #{id}（自身为 FCFS 尾端，无更年轻受害者）：释放 {n} 块，保留年龄 {age} 与已生成 {out} Token"
                ));
            } else {
                let free = self.count_free();
                let cached = self.lru.len();
                let retiring = self.retiring.iter().map(|e| e.blocks.len()).sum::<usize>();
                self.log.push(format!(
                    "#{id} 需 {need} 块，仅得 {got}（空闲 {free} / 缓存 {cached} / Retiring {retiring}）→ 等待",
                ));
            }
            return false;
        }
        true
    }

    /// 本步还剩多少 Prefill 预算（总预算余量与子预算余量取小）。
    fn cap_left(&self, prefill_used: usize, decode_used: usize) -> usize {
        self.cfg
            .prefill_sub_budget
            .saturating_sub(prefill_used)
            .min(self.cfg.token_budget.saturating_sub(prefill_used + decode_used))
    }

    fn preempt(&mut self, id: ReqId) {
        let (age, n, gen_out) = {
            let r = self.rm(id);
            r.state = State::Preempted;
            r.preemptions += 1;
            r.recomputing = false;
            (r.arrival, r.blocks.len(), r.generated.len())
        };
        self.metrics.preemptions += 1;
        self.release_blocks(id, false, self.now);
        self.log.push(format!(
            "preempt #{id}：释放 {n} 块，保留 FCFS 年龄 {age} 与已生成 {gen_out} Token（重算型）"
        ));
    }

    fn preempt_inner(&mut self, id: ReqId) {
        let (age, n, gen_out) = {
            let r = self.rm(id);
            r.state = State::Preempted;
            r.preemptions += 1;
            r.recomputing = false;
            (r.arrival, r.blocks.len(), r.generated.len())
        };
        self.metrics.preemptions += 1;
        self.release_blocks(id, false, self.now);
        let _ = (age, n, gen_out);
    }

    /// 释放请求的全部逻辑块。delayed=true：零引用块进入 Retiring 等待 Event 完成。
    /// 逆序释放：后缀块先入 LRU 队头，优先被淘汰，前缀块更易在重算时命中。
    fn release_blocks(&mut self, id: ReqId, delayed: bool, release_at: u64) {
        let (gen, blocks) = {
            let r = self.r(id);
            (r.gen, r.blocks.clone())
        };
        self.rm(id).blocks.clear();
        let mut entries = Vec::new();
        let mut released = Vec::new();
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
                if delayed {
                    blk.retiring_until = Some(release_at);
                    entries.push((b, cache));
                } else if cache {
                    self.lru_insert(b);
                } else {
                    blk.hash = None;
                }
            }
        }
        self.cmds.push(Command::ReleaseBlocks {
            req: id,
            gen,
            blocks: released,
            event_complete: !delayed,
            release_at,
        });
        if !entries.is_empty() {
            self.retiring.push(Retiring {
                req: id,
                gen,
                blocks: entries,
                release_at,
            });
        }
    }

    fn fail_request(&mut self, id: ReqId, detail: String) {
        let r = self.rm(id);
        r.state = State::Failed;
        r.fail = Some(Status::ResourceExhausted);
        let delivered = r.delivered;
        let status = if delivered > 0 {
            Status::StreamError
        } else {
            Status::ResourceExhausted
        };
        self.metrics.fails += 1;
        self.release_blocks(id, false, self.now);
        self.log.push(format!("fail #{id}：{detail}（已交付 {delivered} Token）"));
        self.cmds.push(Command::Respond {
            req: id,
            status,
            detail,
        });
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
    /// Retiring 中的块视为未命中（物理页可能仍在途）。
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
                Some(&b) if self.blocks[b as usize].retiring_until.is_none() => matched.push(b),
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
        self.blocks[b as usize].retiring_until = None;
    }

    fn take_free(&mut self) -> Option<BlockId> {
        let b = (0..self.cfg.num_blocks as BlockId).find(|&b| {
            let blk = &self.blocks[b as usize];
            blk.refs == 0 && blk.hash.is_none() && blk.retiring_until.is_none()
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
                blk.refs == 0 && blk.hash.is_none() && blk.retiring_until.is_none()
            })
            .count()
    }
    fn count_cached(&self) -> usize {
        self.lru.len()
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
            if blk.retiring_until.is_some() {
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
            if blk.retiring_until.is_some() && blk.refs != 0 {
                violation!(format!("块 {i} Retiring 但 refs={}", blk.refs));
            }
            if let Some(h) = blk.hash {
                if self.table.get(&h) != Some(&(i as BlockId)) && blk.refs == 0 && blk.retiring_until.is_none() && !self.lru.contains(&(i as BlockId)) {
                    // 有哈希、无引用、不在表也不在 LRU：孤立缓存块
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
            if blk.refs != 0 || blk.hash.is_none() || blk.retiring_until.is_some() {
                violation!(format!("LRU 中的块 {b} 状态非法 refs={} hash={:?}", blk.refs, blk.hash));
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
        if self.last_step.prefill_tokens > self.cfg.prefill_sub_budget {
            violation!(format!(
                "本步 Prefill {} Token 超过子预算 {}",
                self.last_step.prefill_tokens, self.cfg.prefill_sub_budget
            ));
        }
        if self.last_step.prefill_tokens + self.last_step.decode_tokens > self.cfg.token_budget {
            violation!(format!(
                "本步 Prefill {} + Decode {} 超过总预算 {}",
                self.last_step.prefill_tokens, self.last_step.decode_tokens, self.cfg.token_budget
            ));
        }
        for r in &self.reqs {
            if r.state.is_running() {
                for &b in &r.blocks {
                    if self.blocks[b as usize].refs == 0 {
                        violation!(format!("#{} 的块 {b} refs 为 0", r.id));
                    }
                }
                if r.blocks.len() * bs < r.computed {
                    violation!(format!(
                        "#{} computed {} 超出 Block Table 容量 {}",
                        r.id,
                        r.computed,
                        r.blocks.len() * bs
                    ));
                }
                // 非在途时块数应恰好覆盖 computed；在途时已为下一步预分配
                if r.blocks.len() != ceil_div(r.computed, bs) && !self.in_flight.contains(&r.id) {
                    violation!(format!(
                        "#{} 块数 {} ≠ ceil(computed {}/bs)",
                        r.id,
                        r.blocks.len(),
                        r.computed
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
            if r.generated.is_empty() {
                if r.computed > r.prompt.len() {
                    violation!(format!("#{} 无输出但 computed {} > prompt {}", r.id, r.computed, r.prompt.len()));
                }
            } else if r.recomputing {
                // 重算中：computed 从命中前缀重新追赶 target，尚未到末端
                if r.computed >= r.target_len() {
                    violation!(format!("#{} 重算中但 computed {} 已达 target {}", r.id, r.computed, r.target_len()));
                }
            } else if r.computed != r.prompt.len() + r.generated.len() - 1 {
                if r.state != State::Preempted && !r.state.is_terminal() {
                    violation!(format!(
                        "#{} computed {} ≠ prompt {} + generated {} - 1",
                        r.id,
                        r.computed,
                        r.prompt.len(),
                        r.generated.len()
                    ));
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
        // 本步发生抢占则不得接纳 Waiting
        if !self.last_step.preempted.is_empty() && !self.last_step.admitted.is_empty() {
            violation!("抢占步仍然接纳了 Waiting 请求".to_string());
        }
        self.violations.extend(v);
    }
}

/// 模拟 Worker 的最小端口：MVP 单批在途。
pub trait WorkerPort {
    fn take_results(&mut self, now: u64) -> Option<Batch>;
    fn submit(&mut self, batch: Batch, now: u64);
}
