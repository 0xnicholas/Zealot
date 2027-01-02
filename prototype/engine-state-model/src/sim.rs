//! 模拟 Worker（单批在途、结果下一步到达）与模拟客户端（输出窗口 / 读取），
//! 以及状态渲染：每个动作之后完整打印相关状态。

use crate::model::*;
use std::collections::BTreeSet;

pub struct Worker {
    pub in_flight: Option<(Batch, u64)>,
    pub executed: u64,
}

impl Worker {
    pub fn new() -> Self {
        Worker {
            in_flight: None,
            executed: 0,
        }
    }
}

impl WorkerPort for Worker {
    fn take_results(&mut self, now: u64) -> Option<Batch> {
        if let Some((_, at)) = &self.in_flight {
            if now >= *at {
                let (b, _) = self.in_flight.take().unwrap();
                self.executed += 1;
                return Some(b);
            }
        }
        None
    }
    fn submit(&mut self, batch: Batch, now: u64) {
        assert!(self.in_flight.is_none(), "MVP：只允许一个 ExecuteBatch 在途");
        self.in_flight = Some((batch, now + 1));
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
    /// 规范化状态轨迹（与日志措辞无关）：每步一条状态/账目快照 + 交付/响应事件顺序。
    pub canon: Vec<String>,
    last_batch_id: Option<u64>,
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
            canon: Vec::new(),
            last_batch_id: None,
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

    /// 步边界取消：下一 tick 结果到达后处理，页面 Event 已完成。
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

    fn flush_log(&mut self) {
        for l in std::mem::take(&mut self.eng.log) {
            self.say(format!("   · {l}"));
        }
    }

    fn flush_cmds(&mut self) {
        for c in std::mem::take(&mut self.eng.cmds) {
            match &c {
                Command::Deliver { req, tokens, .. } => self.canon.push(format!("D#{req}:{tokens:?}")),
                Command::Respond { req, status, .. } => self.canon.push(format!("R#{req}:{status:?}")),
                Command::Finish { req, .. } => self.canon.push(format!("F#{req}")),
                _ => {}
            }
            self.say(format!("   → {}", fmt_cmd(&c)));
        }
    }

    fn flush_violations(&mut self) {
        let v = std::mem::take(&mut self.eng.violations);
        for x in v {
            self.say(format!("   !! 不变量违反：{x}"));
        }
    }

    /// 推进一个调度步：结果到达 → 释放 → 超时 → 调度 → 提交；客户端自动读取未 hold 的请求。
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
        let inflight = self
            .worker
            .in_flight
            .as_ref()
            .map(|(b, _)| b.id)
            .unwrap_or(0);
        self.say(format!(
            "── tick {} ── Prefill {f} + Decode {d} = {} ≤ {}（子预算 {}） │ 活跃 {}/{} 等待 {} Preempted {} │ 块 空闲 {free} 在用 {live} 缓存 {cached} Retiring {retiring} / {} │ LRU {:?} │ 在途 batch#{inflight}",
            self.eng.now,
            f + d,
            self.eng.cfg.token_budget,
            self.eng.cfg.prefill_sub_budget,
            self.eng.active_count(),
            self.eng.cfg.max_active,
            self.eng.waiting_count(),
            self.eng.reqs.iter().filter(|r| r.state == State::Preempted).count(),
            self.eng.cfg.num_blocks,
            self.eng.lru.iter().collect::<Vec<_>>(),
        ));
        self.flush_log();
        for n in self.eng.last_step.notes.clone() {
            self.say(format!("   · {n}"));
        }
        let items: Vec<String> = self
            .worker
            .in_flight
            .as_ref()
            .map(|(b, _)| {
                self.last_batch_id = Some(b.id);
                b.items.iter().map(|i| format!("#{} {}", i.req, i.kind.label())).collect()
            })
            .unwrap_or_default();
        if !items.is_empty() {
            self.say(format!("   → ExecuteBatch: {}", items.join(", ")));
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
            "   {:<4} {:<13} {:>4} {:>4} {:>4} {:>4} {:>12} {:<14} {:>4}  备注",
            "id", "状态", "年龄", "目标", "已算", "代际", "输出(读/待/上限)", "块表", "命中"
        )];
        let held = self.held.clone();
        for r in &self.eng.reqs {
            let mut notes = vec![];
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
                "   {:<4} {:<13} {:>4} {:>4} {:>4} {:>4} {:>12} {:<14} {:>4}  {}",
                format!("#{}", r.id),
                r.state.label(),
                r.arrival,
                r.target_len(),
                r.computed,
                r.gen,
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
            "指标：步 {} │ Prefill {} Decode {} Token │ 命中 {}/{} 块 淘汰 {} │ 抢占 {} 重算 {} Token │ 迟到输出丢弃 {} 释放 {} │ 超时 {} 失败 {} 拒绝 429×{} 503×{} │ 完成 {}",
            m.steps, m.prefill_tokens, m.decode_tokens, m.hit_blocks, m.lookup_blocks, m.evictions, m.preemptions, m.recomputed_tokens, m.late_outputs, m.releases, m.timeouts, m.fails, m.rejects_429, m.rejects_503, m.finished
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
        Command::ReleaseBlocks { req, gen, blocks, event_complete, release_at } => format!(
            "ReleaseBlocks #{req} (gen {gen}) 块 {blocks:?} {}",
            if *event_complete {
                "Event 已完成 → 立即释放".to_string()
            } else {
                format!("仍在途 → Retiring 至 tick {release_at}")
            }
        ),
        Command::BlocksReleased { req, blocks, .. } => {
            format!("BlocksReleased #{req}: {blocks} 块恰好一次释放完成")
        }
        Command::Respond { req, status, detail } => {
            format!("Respond #{req}: {}（{detail}）", status.label())
        }
        Command::Finish { req, .. } => format!("Finish #{req}"),
    }
}
