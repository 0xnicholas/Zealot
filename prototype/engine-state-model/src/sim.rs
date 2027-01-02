//! 模拟 Worker（D ∈ {1,2} 多批在途：每批独立延迟、严格按 batch_id 升序上报、Stream 顺序补齐占位、
//! after_batch 延迟物理回收、恰好一次 BlocksReleased、Worker 侧协议校验与 Poisoned）
//! 与模拟客户端（输出窗口 / 读取），以及状态渲染：每个动作之后完整打印相关状态。

use crate::model::*;
use std::collections::{BTreeSet, HashMap, VecDeque};

/// 测试脚本可注入的 Worker 侧故障（每个只用一次）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// 跳过最早的在途批次、先上报第二个（Engine 应拒绝：BatchOutput 乱序）。
    ReportOutOfOrder,
    /// 把最早的批次上报两次（Engine 应拒绝：BatchOutput 重复）。
    ReportDuplicate,
    /// 丢弃已保存的采样结果，使下一个 Pending 无法补齐（Worker 应 Poisoned）。
    DropSamples,
}

impl Fault {
    pub fn parse(s: &str) -> Option<Fault> {
        match s {
            "ooo" | "out-of-order" => Some(Fault::ReportOutOfOrder),
            "dup" | "duplicate" => Some(Fault::ReportDuplicate),
            "drop" | "drop-samples" => Some(Fault::DropSamples),
            _ => None,
        }
    }
}

pub(crate) struct InFlight {
    batch: Batch,
    ready_at: u64,
}

pub struct Worker {
    pub inflight: Vec<InFlight>,
    /// 下一个应上报的 batch_id（严格升序上报；前一个未完成则后续等待）。
    pub next_report: BatchId,
    /// 下一个应收到的 ExecuteBatch id（Worker 侧顺序校验）。
    pub next_submit: BatchId,
    /// (req, gen) → 最近一次采样结果：Pending 补齐的唯一来源，随执行按 Stream 顺序更新。
    pub last_sample: HashMap<(ReqId, Gen), TokenId>,
    /// 等 after_batch 完成后物理回收的 ReleaseBlocks：(req, gen, 块数, after_batch)。
    pub pending_phys: Vec<(ReqId, Gen, usize, BatchId)>,
    /// 已物理回收、等待 Engine 确认的 BlocksReleased：(事件, 就绪 tick)。
    pub ready_released: Vec<(WorkerEvent, u64)>,
    /// 每批延迟计划（tick 数）；用尽后回到 default_delay。
    pub delays: VecDeque<u64>,
    pub default_delay: u64,
    pub fault: Option<Fault>,
    pub poisoned: Option<String>,
    pub executed: u64,
    pub placeholders_resolved: u64,
    pub reported: u64,
    pub phys_released: u64,
}

impl Worker {
    pub fn new() -> Self {
        Worker {
            inflight: Vec::new(),
            next_report: 1,
            next_submit: 1,
            last_sample: HashMap::new(),
            pending_phys: Vec::new(),
            ready_released: Vec::new(),
            delays: VecDeque::new(),
            default_delay: 1,
            fault: None,
            poisoned: None,
            executed: 0,
            placeholders_resolved: 0,
            reported: 0,
            phys_released: 0,
        }
    }

    fn poison(&mut self, reason: String) {
        if self.poisoned.is_none() {
            self.poisoned = Some(reason);
        }
    }

    fn attach_releases(&mut self, batch_id: BatchId, ev: &mut Vec<WorkerEvent>) {
        let mut i = 0;
        while i < self.pending_phys.len() {
            if self.pending_phys[i].3 == batch_id {
                let (r, g, n, _) = self.pending_phys.remove(i);
                self.phys_released += 1;
                ev.push(WorkerEvent::Released { req: r, gen: g, blocks: n });
            } else {
                i += 1;
            }
        }
    }

    pub fn inflight_ids(&self) -> Vec<BatchId> {
        self.inflight.iter().map(|f| f.batch.id).collect()
    }
}

impl WorkerPort for Worker {
    fn take_events(&mut self, now: u64) -> Vec<WorkerEvent> {
        let mut ev = Vec::new();
        // 立即回收 / 已完成回收的确认，按就绪时间
        let mut i = 0;
        while i < self.ready_released.len() {
            if self.ready_released[i].1 <= now {
                let (e, _) = self.ready_released.remove(i);
                ev.push(e);
            } else {
                i += 1;
            }
        }
        if self.poisoned.is_some() {
            return ev;
        }
        match self.fault {
            Some(Fault::ReportOutOfOrder) => {
                if self.inflight.len() >= 2 && self.inflight[1].ready_at <= now {
                    let f = self.inflight.remove(1);
                    self.reported += 1;
                    self.executed += 1;
                    let id = f.batch.id;
                    ev.push(WorkerEvent::Output(f.batch));
                    self.attach_releases(id, &mut ev);
                    self.fault = None;
                    return ev;
                }
            }
            Some(Fault::ReportDuplicate) => {
                if !self.inflight.is_empty() && self.inflight[0].ready_at <= now {
                    let f = self.inflight.remove(0);
                    self.next_report += 1;
                    self.reported += 1;
                    self.executed += 1;
                    let id = f.batch.id;
                    ev.push(WorkerEvent::Output(f.batch.clone()));
                    ev.push(WorkerEvent::Output(f.batch));
                    self.attach_releases(id, &mut ev);
                    self.fault = None;
                    return ev;
                }
            }
            _ => {}
        }
        // 正常：严格按 batch_id 升序上报；前面的批次未完成时，已完成的后续批次等待
        while let Some(f) = self.inflight.first() {
            if f.ready_at > now {
                break;
            }
            let f = self.inflight.remove(0);
            self.next_report += 1;
            self.reported += 1;
            self.executed += 1;
            let id = f.batch.id;
            ev.push(WorkerEvent::Output(f.batch));
            self.attach_releases(id, &mut ev);
        }
        ev
    }

    fn submit(&mut self, batch: Batch, now: u64) {
        if self.poisoned.is_some() {
            return;
        }
        if batch.id != self.next_submit {
            self.poison(format!(
                "ExecuteBatch #{} 乱序或重复（期望 #{}）",
                batch.id, self.next_submit
            ));
            return;
        }
        self.next_submit += 1;
        // 注入故障：第一个携带占位项的批次在补齐前丢失 Worker 保存的采样结果
        if self.fault == Some(Fault::DropSamples) && batch.items.iter().any(|i| i.input == Input::Pending) {
            self.last_sample.clear();
            self.fault = None;
        }
        // 占位补齐：本批 launch 之前，在同一条 Stream 上用 (req, gen) 最近一次采样结果填入输入槽
        let mut resolved = 0;
        for item in &batch.items {
            match item.input {
                Input::Pending if matches!(item.kind, Kind::Prefill(_)) => {
                    self.poison(format!("Prefill 项 #{} 出现 Pending", item.req));
                    return;
                }
                Input::Pending => match self.last_sample.get(&(item.req, item.gen)) {
                    Some(_) => resolved += 1,
                    None => {
                        self.poison(format!(
                            "Pending 无法补齐：#{} (gen {}) 没有可用的采样结果",
                            item.req, item.gen
                        ));
                        return;
                    }
                },
                Input::Known(_) => {}
            }
        }
        self.placeholders_resolved += resolved;
        // 执行（Stream 顺序 = batch_id 顺序）：产生采样的项把结果留在 Worker，供后续批次的 Pending 补齐
        for item in &batch.items {
            if let Some(pos) = item.sample_at {
                self.last_sample
                    .insert((item.req, item.gen), sample_token(item.req, pos));
            }
        }
        let delay = self.delays.pop_front().unwrap_or(self.default_delay);
        self.inflight.push(InFlight { batch, ready_at: now + delay });
    }

    fn release(&mut self, req: ReqId, gen: Gen, blocks: &[BlockId], after_batch: Option<BatchId>, now: u64) {
        if self.poisoned.is_some() {
            return;
        }
        let ev = WorkerEvent::Released { req, gen, blocks: blocks.len() };
        match after_batch {
            None => self.ready_released.push((ev, now)),
            Some(b) => {
                if b >= self.next_submit {
                    self.poison(format!("ReleaseBlocks #{req} (gen {gen}) 指向未知 after_batch #{b}"));
                    return;
                }
                if b < self.next_report {
                    // 收到时该批已完成 → 立即回收
                    self.ready_released.push((ev, now));
                } else {
                    self.pending_phys.push((req, gen, blocks.len(), b));
                }
            }
        }
    }

    fn is_poisoned(&self) -> bool {
        self.poisoned.is_some()
    }
    fn poison_reason(&self) -> &str {
        self.poisoned.as_deref().unwrap_or("")
    }
}

pub fn make_prompt(seed: u64, len: usize, prefix: usize) -> Vec<TokenId> {
    (0..len)
        .map(|i| {
            if i < prefix {
                1000 + i as TokenId
            } else {
                (hash_mix(seed, i as u64) & 0x3fff) as TokenId + 2000
            }
        })
        .collect()
}

/// `--digests` 模式下全局静默（场景函数内部自建 Sim）。
pub static GLOBAL_SILENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub struct Sim {
    pub eng: Engine,
    pub worker: Worker,
    pub held: BTreeSet<ReqId>,
    /// true：每步只打印一行摘要；false：打印完整请求表。
    pub quiet: bool,
    /// true：不打印，只记录 trace（用于可复现 digest）。
    pub silent: bool,
    pub trace: Vec<String>,
    /// 累计的不变量/协议错误记录（打印后仍保留，供场景断言）。
    pub violation_log: Vec<String>,
    /// 规范化状态轨迹（与日志措辞无关）：每步一条状态/账目快照 + 交付/响应事件顺序。
    pub canon: Vec<String>,
}

impl Sim {
    pub fn new(cfg: Config) -> Sim {
        Sim::try_new(cfg).expect("配置非法")
    }

    pub fn try_new(cfg: Config) -> Result<Sim, String> {
        let eng = Engine::new(cfg)?;
        Ok(Sim {
            eng,
            worker: Worker::new(),
            held: BTreeSet::new(),
            quiet: false,
            silent: false,
            trace: Vec::new(),
            violation_log: Vec::new(),
            canon: Vec::new(),
        })
    }

    pub fn say(&mut self, s: impl AsRef<str>) {
        let s = s.as_ref().to_string();
        if !self.silent && !GLOBAL_SILENT.load(std::sync::atomic::Ordering::Relaxed) {
            println!("{s}");
        }
        self.trace.push(s);
    }

    /// 规范化快照：tick、块账目、LRU、每请求（状态/已算/生成/已交付/块表）、关键指标。
    /// 不含代际与协议报文措辞：#31 §7 完成也递增代际，而代际只决定输出是否被接受，
    /// 在 D=1 下与旧原型的「状态判定」产生完全相同的接受/丢弃结果。
    pub fn canonical_line(&mut self) {
        let (free, live, cached, retiring) = self.eng.block_counts();
        let mut line = format!(
            "t{} b{}/{}/{}/{} lru{:?}",
            self.eng.now, free, live, cached, retiring,
            self.eng.lru.iter().collect::<Vec<_>>()
        );
        for r in &self.eng.reqs {
            line.push_str(&format!(
                " #{}:{}:{}:{}:{}:{:?}",
                r.id, r.state.label(), r.computed, r.generated.len(), r.delivered, r.blocks
            ));
        }
        let m = &self.eng.metrics;
        line.push_str(&format!(
            " m{}/{}/{}/{}/{}/{}/{}/{}",
            m.late_outputs, m.preemptions, m.hit_blocks, m.evictions, m.finished, m.fails, m.timeouts, m.recomputed_tokens
        ));
        self.canon.push(line);
    }

    pub fn canonical_digest(&self) -> u64 {
        let mut h = 0x811c_9dc5_49b2_11a1_u64;
        for line in &self.canon {
            for b in line.bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
            h ^= 0x0a;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        h
    }

    // ---------- 动作（每个动作之后都可 show） ----------

    pub fn admit(&mut self, prompt_len: usize, max_new: usize, prefix: usize) -> ReqId {
        let seed = self.eng.next_req as u64 * 7919 + self.eng.arrival_counter + 1;
        match self.eng.submit(make_prompt(seed, prompt_len, prefix), max_new) {
            Ok(id) => {
                let state = self.eng.r_pub(id).state;
                self.say(format!("admit #{id}：prompt {prompt_len} Token（共享前缀 {prefix}），max_new {max_new} → {state:?}"));
                id
            }
            Err(status) => {
                self.say(format!("admit 被拒绝：{}", status.label()));
                0
            }
        }
    }

    /// 在指定 generated 下标采样出停止 Token 的请求（EOS 完成路径夹具）。
    pub fn admit_eos(&mut self, prompt_len: usize, max_new: usize, eos_at: usize) -> ReqId {
        let seed = self.eng.next_req as u64 * 7919 + self.eng.arrival_counter + 1;
        match self.eng.submit_with(make_prompt(seed, prompt_len, 0), max_new, Some(eos_at)) {
            Ok(id) => {
                self.say(format!("admit #{id}：prompt {prompt_len} Token，max_new {max_new}，EOS 在第 {eos_at} 个输出"));
                id
            }
            Err(status) => {
                self.say(format!("admit 被拒绝：{}", status.label()));
                0
            }
        }
    }

    /// 与已有请求完全相同的 prompt（用于满命中 / 取消后复用）。
    pub fn admit_same(&mut self, src: ReqId, max_new: usize) -> ReqId {
        let prompt = self.eng.r_pub(src).prompt.clone();
        match self.eng.submit(prompt, max_new) {
            Ok(id) => {
                self.say(format!("admit #{id}：prompt 与 #{src} 相同，max_new {max_new}"));
                id
            }
            Err(status) => {
                self.say(format!("admit 被拒绝：{}", status.label()));
                0
            }
        }
    }

    pub fn cancel(&mut self, id: ReqId, why: &str) {
        self.eng.cancel(id, why);
        self.flush_log();
        self.flush_cmds();
    }

    /// 步边界取消：下一 tick 在途输出被消费后处理。
    pub fn cancel_at_boundary(&mut self, id: ReqId, why: &str) {
        self.eng.cancel_at_boundary(id, why);
        self.say(format!("   · 已排队：下一调度步边界取消 #{id}（{why}）"));
    }

    pub fn hold(&mut self, id: ReqId) {
        self.held.insert(id);
        self.say(format!("hold #{id}：客户端停止读取（窗口 {}）", self.eng.r_pub(id).window));
    }

    pub fn read(&mut self, id: ReqId, n: usize) {
        self.held.remove(&id);
        self.eng.read(id, n);
        self.flush_log();
        self.flush_cmds();
    }

    pub fn set_window(&mut self, id: ReqId, w: usize) {
        self.eng.set_window(id, w);
    }

    /// 接入指定 prompt（用于构造共享前缀）。
    pub fn admit_with(&mut self, prompt: Vec<TokenId>, max_new: usize, note: &str) -> ReqId {
        match self.eng.submit(prompt, max_new) {
            Ok(id) => {
                self.say(format!("admit #{id}：{note}，max_new {max_new}"));
                id
            }
            Err(status) => {
                self.say(format!("admit 被拒绝：{}", status.label()));
                0
            }
        }
    }

    /// 为接下来提交的批次设置延迟（tick 数），用尽后回到默认 1。
    pub fn set_delays(&mut self, delays: &[u64]) {
        self.worker.delays = delays.iter().copied().collect();
        self.say(format!("   · Worker 延迟计划：接下来各批 {:?}", delays));
    }

    pub fn inject_fault(&mut self, f: Fault) {
        self.worker.fault = Some(f);
        self.say(format!("   · 注入 Worker 故障：{f:?}"));
    }

    fn flush_log(&mut self) {
        for l in std::mem::take(&mut self.eng.log) {
            self.say(format!("   · {l}"));
        }
    }

    /// 打印命令；Worker 相关命令（ReleaseBlocks）实际投递给模拟 Worker。
    fn flush_cmds(&mut self) {
        let now = self.eng.now;
        for c in std::mem::take(&mut self.eng.cmds) {
            match &c {
                Command::Deliver { req, tokens, .. } => self.canon.push(format!("D#{req}:{tokens:?}")),
                Command::Respond { req, status, .. } => self.canon.push(format!("R#{req}:{status:?}")),
                Command::Finish { req, .. } => self.canon.push(format!("F#{req}")),
                _ => {}
            }
            if let Command::ReleaseBlocks { req, gen, blocks, after_batch } = &c {
                self.worker.release(*req, *gen, blocks, *after_batch, now);
            }
            self.say(format!("   → {}", fmt_cmd(&c)));
        }
    }

    fn flush_violations(&mut self) {
        let v = std::mem::take(&mut self.eng.violations);
        for x in v {
            self.violation_log.push(x.clone());
            self.say(format!("   !! 不变量违反：{x}"));
        }
    }

    fn inflight_line(&self) -> String {
        if self.eng.inflight.is_empty() {
            return "在途 无".to_string();
        }
        let parts: Vec<String> = self
            .eng
            .inflight
            .iter()
            .map(|b| {
                let items: Vec<String> = b.items.iter().map(|i| i.label()).collect();
                format!("b#{}[{}]", b.id, items.join(", "))
            })
            .collect();
        format!("在途 {}/{}：{}", self.eng.inflight.len(), self.eng.cfg.max_inflight_batches, parts.join(" | "))
    }

    /// 推进一个调度步：消费输出/确认 → 边界取消 → 超时 → 调度提交（≤ D）→ 投递释放命令；客户端自动读取未 hold 的请求。
    pub fn step(&mut self) {
        self.eng.tick(&mut self.worker);
        let auto: Vec<ReqId> = self
            .eng
            .reqs
            .iter()
            .filter(|r| r.state != State::Cancelled && r.pending() > 0 && !self.held.contains(&r.id))
            .map(|r| r.id)
            .collect();
        for id in auto {
            self.eng.read(id, usize::MAX);
        }
        let (f, d) = (self.eng.last_step.prefill_tokens, self.eng.last_step.decode_tokens);
        let (free, live, cached, retiring) = self.eng.block_counts();
        let n_pre = self.eng.reqs.iter().filter(|r| r.state == State::Preempted).count();
        let pending_rel = self.eng.pending_releases.iter().map(|p| p.blocks.len()).sum::<usize>();
        self.say(format!(
            "── tick {} ── 本批 Prefill {f} + Decode {d} ≤ {}（子预算 {}） │ 活跃 {}/{} 等待 {} Preempted {n_pre} │ 块 空闲 {free} 在用 {live} 缓存 {cached} 待释放 {retiring} / {} │ LRU {:?}",
            self.eng.now,
            self.eng.cfg.token_budget,
            self.eng.cfg.prefill_sub_budget,
            self.eng.active_count(),
            self.eng.cfg.max_active,
            self.eng.waiting_count(),
            self.eng.cfg.num_blocks,
            self.eng.lru.iter().collect::<Vec<_>>(),
        ));
        self.say(format!("   · {}", self.inflight_line()));
        self.say(format!(
            "   · 待生效释放 {} 条（{pending_rel} 块）│ 未确认 ReleaseBlocks {} │ Worker：{}",
            self.eng.pending_releases.len(),
            self.eng.outstanding.len(),
            if let Some(p) = &self.worker.poisoned { format!("Poisoned（{p}）") } else { format!("在途 {:?}，已补齐占位 {}", self.worker.inflight_ids(), self.worker.placeholders_resolved) }
        ));
        self.flush_log();
        for n in self.eng.last_step.notes.clone() {
            self.say(format!("   · {n}"));
        }
        let batch_lines: Vec<String> = self
            .eng
            .tick_batches
            .iter()
            .map(|b| {
                let items: Vec<String> = b.items.iter().map(|i| i.label()).collect();
                format!("   → ExecuteBatch #{}：{}", b.id, items.join(", "))
            })
            .collect();
        for line in batch_lines {
            self.say(line);
        }
        self.flush_cmds();
        self.flush_violations();
        if !self.quiet {
            self.show();
        }
        self.canonical_line();
    }

    pub fn steps(&mut self, n: usize) {
        for _ in 0..n {
            self.step();
        }
    }

    pub fn show(&mut self) {
        let mut lines = vec![format!(
            "   {:<4} {:<13} {:>4} {:>4} {:>4} {:>12} {:<14} {:>4}  备注",
            "id", "状态", "年龄", "目标", "已算", "输出(读/待/上限)", "块表", "命中"
        )];
        let held = self.held.clone();
        let pending_reqs: Vec<ReqId> = self.eng.pending_releases.iter().map(|p| p.req).collect();
        for r in &self.eng.reqs {
            let mut notes = vec![];
            let mut infl: Vec<String> = vec![];
            for b in &self.eng.inflight {
                for i in b.items.iter().filter(|i| i.req == r.id && i.gen == r.gen) {
                    infl.push(format!(
                        "b{}:{}",
                        b.id,
                        if i.input == Input::Pending { "Pending".to_string() } else { i.kind.label() }
                    ));
                }
            }
            if !infl.is_empty() {
                notes.push(format!("在途[{}]", infl.join(",")));
            }
            if pending_reqs.contains(&r.id) {
                notes.push("块待释放".to_string());
            }
            if r.preemptions > 0 {
                notes.push(format!("抢占{}次", r.preemptions));
            }
            if r.recomputed > 0 {
                notes.push(format!("重算{}Token", r.recomputed));
            }
            if r.state == State::OutputBlocked {
                notes.push(format!("阻塞{}步/超时{}", r.blocked_for, self.eng.cfg.output_timeout_ticks));
            }
            if held.contains(&r.id) {
                notes.push("客户端hold".to_string());
            }
            if let Some(f) = r.fail {
                notes.push(f.label().to_string());
            }
            lines.push(format!(
                "   {:<4} {:<13} {:>4} {:>4} {:>4} {:>12} {:<14} {:>4}  {}",
                format!("#{}", r.id),
                r.state.label(),
                r.arrival,
                r.target_len(),
                r.computed,
                format!("{}/{}/{}", r.delivered, r.pending(), r.max_new),
                format!("[{}]", r.blocks.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(",")),
                r.hit_blocks,
                notes.join(" ")
            ));
        }
        let s = lines.join("\n");
        self.say(s);
    }

    pub fn metrics_line(&self) -> String {
        let m = &self.eng.metrics;
        format!(
            "指标：步 {} 批 {} │ Prefill {} Decode {} Token │ 命中 {}/{} 块 淘汰 {} │ 抢占 {} 重算 {} Token │ 迟到输出 {} 浪费在途 {} 占位 {} │ 释放 {}（延迟 {}）确认 {} │ 超时 {} 失败 {} 拒绝 429×{} 503×{} 协议错误 {} │ 完成 {}",
            m.steps, m.batches, m.prefill_tokens, m.decode_tokens, m.hit_blocks, m.lookup_blocks, m.evictions, m.preemptions, m.recomputed_tokens, m.late_outputs, m.wasted_inflight_tokens, m.placeholder_tokens, m.releases, m.deferred_releases, m.blocks_released, m.timeouts, m.fails, m.rejects_429, m.rejects_503, m.protocol_errors, m.finished
        )
    }

    pub fn digest(&self) -> u64 {
        let mut h = 0x811c_9dc5_49b2_11a1_u64;
        for line in &self.trace {
            for b in line.bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
            h ^= 0x0a;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        h
    }
}

fn fmt_cmd(c: &Command) -> String {
    match c {
        Command::Deliver { req, tokens, .. } => {
            format!("Deliver #{req}: {} Token → 客户端 {tokens:?}", tokens.len())
        }
        Command::ReleaseBlocks { req, gen, blocks, after_batch } => format!(
            "ReleaseBlocks #{req} (gen {gen}) 块 {blocks:?} after_batch={}",
            match after_batch {
                Some(b) => format!("#{b}（该批输出被消费后生效）"),
                None => "None（立即回收）".to_string(),
            }
        ),
        Command::BlocksReleased { req, gen, blocks } => {
            format!("BlocksReleased #{req} (gen {gen}): {blocks} 块物理回收确认，恰好一次")
        }
        Command::Respond { req, status, detail } => {
            format!("Respond #{req}: {}（{detail}）", status.label())
        }
        Command::Finish { req, .. } => format!("Finish #{req}"),
    }
}
