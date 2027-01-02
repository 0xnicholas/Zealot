//! 引导式走查：每个场景对应 #22 冻结语义中的一个别扭情形。
//! 全部宿主侧模拟：不验证 kernel、显存或性能。

use crate::model::*;
use crate::sim::{make_prompt, Sim};
use std::sync::atomic::{AtomicU64, Ordering};

/// 最近一个结束的场景的规范化 digest（`--digests` 模式读取）。
pub static LAST_CANON: AtomicU64 = AtomicU64::new(0);

pub const SCENARIOS: &[(&str, &str)] = &[
    ("starvation", "长 Prefill 与持续 Decode 的防饿死（以及年轻 Prefill 的队头等待）"),
    ("budget", "动态进出与预算边界"),
    ("cache-hit", "Prefix Cache 满/部分命中与私有尾部"),
    ("lru-cancel", "LRU 淘汰与取消后复用"),
    ("preempt", "重算型抢占、FCFS 年龄保持与无重复输出"),
    ("output-blocked", "OutputBlocked 恢复与超时"),
    ("cancel-late", "取消、迟到输出、Event 延迟回收与恰好一次释放"),
    ("kv-short", "暂时/永久 KV 不足与非法配置"),
    ("repro", "固定操作序列下状态与资源账目可复现（压力随机）"),
];

pub fn run(name: &str) -> bool {
    match name {
        "starvation" => starvation(),
        "budget" => budget(),
        "cache-hit" => cache_hit(),
        "lru-cancel" => lru_cancel(),
        "preempt" => preempt(),
        "output-blocked" => output_blocked(),
        "cancel-late" => cancel_late(),
        "kv-short" => kv_short(),
        "repro" => repro(),
        _ => return false,
    }
    true
}

pub fn all() {
    for (name, desc) in SCENARIOS {
        println!("\n════════════════════════════════════════════════════════════════════");
        println!("场景 {name}：{desc}");
        println!("════════════════════════════════════════════════════════════════════");
        run(name);
    }
}

fn header(s: &mut Sim, title: &str, setup: &str) {
    s.say(format!("▶ {title}"));
    s.say(format!("  配置：{}", setup));
}

fn footer(s: &mut Sim, observe: &[&str]) {
    s.say(s.metrics_line());
    LAST_CANON.store(s.canonical_digest(), Ordering::Relaxed);
    s.say("  应观察到：");
    for o in observe {
        s.say(format!("   - {o}"));
    }
    if s.eng.violations.is_empty() {
        s.say("  不变量检查：通过（无违反项）");
    }
}

// 1. 长 Prefill 与持续 Decode 的防饿死 ---------------------------------------

fn starvation() {
    let mut s = Sim::new(Config {
        num_blocks: 24,
        token_budget: 20,
        prefill_sub_budget: 8,
        max_active: 4,
        cache_capacity: 8,
        ..Default::default()
    });
    header(
        &mut s,
        "A（prompt 100）到达时已有两个长 Decode 在跑；之后每 3 步来一个短请求",
        "block 16 Token / 24 块 / 总预算 20 / Prefill 子预算 8 / 活跃 4",
    );
    let s1 = s.admit(5, 40, 0);
    let s2 = s.admit(5, 40, 0);
    s.steps(2);
    let a = s.admit(100, 5, 0);
    s.quiet = true;
    let mut later = vec![];
    let mut a_first_token_tick = None;
    for t in 0..40 {
        if t % 3 == 0 && t < 9 {
            later.push(s.admit(5, 3, 0));
        }
        s.step();
        if a_first_token_tick.is_none() && !s.eng.r_pub(a).generated.is_empty() {
            a_first_token_tick = Some(s.eng.now);
            s.say(format!("   ★ A 的首个输出 Token 在 tick {}（TTFT = {} 步）", s.eng.now, s.eng.now));
        }
        if t == 6 {
            s.say("  ── 中途快照（tick 7）：A 每步稳定推进 8 Token；S1/S2 每步各 1 Decode Token；年轻短请求已准入但无剩余 Prefill 预算 ──");
            s.quiet = false;
            s.show();
            s.quiet = true;
        }
        if s.eng.metrics.finished >= 2 + later.len() as u64 && a_first_token_tick.is_some() {
            break;
        }
    }
    let _ = (s1, s2);
    s.quiet = false;
    s.say("  ── 结束快照 ──");
    s.show();
    footer(
        &mut s,
        &[
            "每步 Prefill ≤ 8、Prefill+Decode ≤ 20：长 Prompt 不会被 Decode 饿死，Decode 也始终拿到 ≥12 的预算。",
            "子预算 8 被 A 独占期间，后到的短请求已准入（占槽位、持 1 块）但首 Chunk 等待 —— 这是「每步仅一个保留 Chunk」的代价（队头等待）。",
            "A 完成 Prefill 后，年轻 Prefill 按到达序每步推进一个 Chunk。",
        ],
    );
}

// 2. 动态进出与预算边界 -------------------------------------------------------

fn budget() {
    let mut s = Sim::new(Config {
        num_blocks: 8,
        token_budget: 6,
        prefill_sub_budget: 3,
        max_active: 3,
        cache_capacity: 4,
        ..Default::default()
    });
    header(
        &mut s,
        "A(10)、B(7) 先后到达，C(4) 中途进入；所有请求完成前后逐帧观察每步账目",
        "block 16 / 8 块 / 总预算 6 / Prefill 子预算 3 / 活跃 3",
    );
    let _a = s.admit(10, 4, 0);
    let _b = s.admit(7, 3, 0);
    s.steps(3);
    s.say("  ── C 到达 ──");
    let _c = s.admit(4, 2, 0);
    s.steps(9);
    footer(
        &mut s,
        &[
            "每步 Prefill ≤ 3 且 Prefill+Decode ≤ 6；A 最后一个 Chunk 只有 1 Token，剩余 5 全部让给 Decode。",
            "新准入的 B/C 只能用剩余预算：A 用满子预算时 B 首 Chunk 为 0，下一步作为最老 Prefill 推进。",
            "请求完成后 Block 立即释放（完整块进 LRU，私有尾部回空闲），新请求随后被接纳。",
        ],
    );
}

// 3. Prefix Cache 满/部分命中与私有尾部 -----------------------------------------

fn cache_hit() {
    let mut s = Sim::new(Config::default());
    header(
        &mut s,
        "A(40) 跑完 → B 与 A 完全相同（满命中）→ C 与 A 共享前 20 Token（部分命中）→ D(10) 只有私有尾部",
        "block 16 / 12 块 / LRU 容量 4 / 命名空间固定",
    );
    let a = s.admit(40, 2, 0);
    s.steps(3);
    s.say("  ── A 完成：两个完整块进 LRU，私有尾部（8 Token）回收 ──");
    s.show();
    let b = s.admit_same(a, 2);
    s.steps(2);
    s.say(format!(
        "  B：命中 {} 块 → 已算 {}，只需重算最后 8 Token（倒数第二个 Token 之前可复用，最后一个 Token 必须重算）",
        s.eng.r_pub(b).hit_blocks,
        s.eng.r_pub(b).computed
    ));
    let mut c_prompt = s.eng.r_pub(a).prompt[..20].to_vec();
    c_prompt.extend(make_prompt(777, 20, 0).into_iter().map(|t| t + 50_000));
    let c = s.admit_with(c_prompt, 2, "prompt = A[0..20] + 20 个不同 Token（共享前缀 20）");
    s.steps(2);
    s.say(format!(
        "  C：命中 {} 块（第 0 块命中，第 1 块因 Token 20 起不同而未命中）→ 已算 {}",
        s.eng.r_pub(c).hit_blocks,
        s.eng.r_pub(c).computed
    ));
    let d = s.admit(10, 2, 0);
    s.steps(3);
    s.say(format!(
        "  D：命中 {} 块（prompt 不足一个完整块，不查缓存）；完成后无块进 LRU",
        s.eng.r_pub(d).hit_blocks
    ));
    s.show();
    s.say("  ── 边界：E 的 prompt 恰为 32 Token（两个完整块），两块都进缓存后再来同 prompt 的 F ──");
    let e = s.admit(32, 1, 0);
    s.steps(3);
    let f = s.admit_same(e, 1);
    s.step();
    s.say(format!(
        "  F：命中 {} 块（不是 2）：最后 1 个 Token 所在的第 1 块必须重算，已算 {}",
        s.eng.r_pub(f).hit_blocks,
        s.eng.r_pub(f).computed
    ));
    s.steps(2);
    footer(
        &mut s,
        &[
            "命中最多到倒数第二个 Token 所在完整块：40 Token 命中 2 块（已算 32，重算 8），绝不直接用缓存 logits 采样。",
            "prompt 恰为块大小整数倍时（32 Token）：只能命中 1/2 块，最后一个 Token 的块整体重算。",
            "共享前缀按块边界对齐：前 20 Token 相同只命中第 0 块。",
            "未写满的尾部块私有、从不进缓存，引用归零立即回空闲。",
        ],
    );
}

// 4. LRU 淘汰与取消后复用 -------------------------------------------------------

fn lru_cancel() {
    let mut s = Sim::new(Config {
        cache_capacity: 2,
        ..Default::default()
    });
    header(
        &mut s,
        "三个不同 prompt 依次跑完（LRU 只留 2 块）→ 第一个 prompt 回来未命中 → E 中途取消后同 prompt 命中",
        "block 16 / 12 块 / LRU 容量 2",
    );
    let ids: Vec<ReqId> = (0..3).map(|_| s.admit(32, 1, 0)).collect();
    let _ = ids;
    s.steps(8);
    s.say("  ── 三个请求完成，各缓存 2 块；容量 2 → 只有最后一个请求的块留在 LRU ──");
    s.show();
    let again = s.admit_same(ids[0], 1);
    s.step();
    s.say(format!("  重新接入第一个 prompt：命中 {} 块（已被 LRU 淘汰）", s.eng.r_pub(again).hit_blocks));
    s.steps(3);
    s.say("  ── E(48)：Prefill 到 32 Token（两个完整块已登记哈希）后在步边界取消（结果已到达，页面 Event 已完成） ──");
    let e = s.admit(48, 3, 0);
    s.steps(2);
    s.say(format!("  E 已算 {} Token，块表 {:?}，第 3 个 Chunk（16 Token）在途", s.eng.r_pub(e).computed, s.eng.r_pub(e).blocks));
    s.cancel_at_boundary(e, "客户端断开");
    s.step();
    s.show();
    let f = s.admit_same(e, 2);
    s.step();
    s.say(format!(
        "  F 与 E 同 prompt：命中 {} 块 → 已算 {}（E 取消后完整块立即进 LRU，F 只重算尾部）",
        s.eng.r_pub(f).hit_blocks,
        s.eng.r_pub(f).computed
    ));
    s.steps(2);
    s.say("  ── 对照：若取消发生在批次在途期间（见 cancel-late 场景），完整块须等 Event 完成，期间同 prompt 请求会未命中 ──");
    let g = s.admit(48, 3, 0);
    s.steps(2);
    s.cancel(g, "在途取消");
    let h = s.admit_same(g, 2);
    s.step();
    s.say(format!(
        "  H 与 G 同 prompt：命中 {} 块（G 的块仍在 Retiring → 视为未命中）",
        s.eng.r_pub(h).hit_blocks
    ));
    s.show();
    footer(
        &mut s,
        &[
            "完整块引用归零进 LRU；超过容量淘汰最久未用者，被淘汰者从缓存表移除、下次未命中。",
            "取消不清缓存：步边界取消的 E，完整块立即可被 F 复用，私有尾部直接回收。",
            "在途取消（G）的块进入 Retiring，直到 Event 完成才可复用：期间同 prefix 请求会未命中 —— 缓存查找必须把 Retiring 块视为未命中。",
        ],
    );
}

// 5. 重算型抢占、FCFS 年龄保持与无重复输出 ---------------------------------------

fn preempt() {
    let mut s = Sim::new(Config {
        num_blocks: 8,
        token_budget: 16,
        prefill_sub_budget: 15,
        max_active: 4,
        cache_capacity: 4,
        kv_watermark: 0.1,
        ..Default::default()
    });
    header(
        &mut s,
        "四个请求各自 Decode 到需要第 3 块时 KV（8 块）耗尽 → 抢占 FCFS 尾端 → 完成后按年龄恢复并重算",
        "block 16 / 8 块（128 Token）/ 总预算 16 / 子预算 15 / 活跃 4 / LRU 4 / 水位 0.1 / max_new 24",
    );
    let ids: Vec<ReqId> = (0..4).map(|_| s.admit(20, 24, 0)).collect();
    s.quiet = true;
    let mut snapshots = 0;
    let mut new_admitted_at = None;
    for t in 0..60 {
        if t == 18 && new_admitted_at.is_none() && s.eng.reqs.iter().any(|r| r.state == State::Preempted) {
            s.say("  ── 此时仍有请求处于 Preempted，新请求 E 到达：应排在恢复之后 ──");
            let e = s.admit(20, 3, 0);
            new_admitted_at = Some(e);
        }
        s.step();
        let m = s.eng.metrics.clone();
        if m.preemptions > 0 && snapshots == 0 {
            snapshots += 1;
            s.say("  ── 首次抢占后的快照 ──");
            s.quiet = false;
            s.show();
            s.quiet = true;
        }
        if s.eng.last_step.resumed.len() > 0 {
            s.say("  ── 恢复（resume）发生的快照 ──");
            s.quiet = false;
            s.show();
            s.quiet = true;
        }
        if m.finished >= 4 {
            break;
        }
    }
    s.quiet = false;
    if let Some(e) = new_admitted_at {
        let r = s.eng.r_pub(e);
        s.say(format!("  新请求 E：状态 {}，命中 {} 块", r.state.label(), r.hit_blocks));
    }
    s.say("  ── 结束快照 ──");
    s.show();
    for &id in &ids {
        let r = s.eng.r_pub(id);
        s.say(format!(
            "  #{}：抢占 {} 次，重算 {} Token，输出位置 0..{} 连续无重复（已交付 {}）",
            id,
            r.preemptions,
            r.recomputed,
            r.generated.len(),
            r.delivered
        ));
    }
    footer(
        &mut s,
        &[
            "受害者只从请求者之后的 FCFS 尾端（更年轻）选；请求者自身已是尾端且仍分不到块时自抢占（vLLM V1 语义）。",
            "保留原年龄与已生成 Token；恢复按年龄进行且先于任何新接纳：E 在 #3/#4 恢复前始终 Queued。",
            "重算把 Prompt + 已生成 Token 当输入重新 Prefill（受子预算约束），只在末端采样一个新 Token；已交付文本不重发。",
            "受害者释放的完整块进 LRU：恢复前未被淘汰则命中以减少重算（极端情况 2/2 命中只重算 1 Token），被更老请求的增长淘汰则全量重算。",
            "释放按块表逆序进 LRU：后缀块先淘汰，前缀块更易存活。",
        ],
    );
}

// 6. OutputBlocked 恢复与超时 ---------------------------------------------------

fn output_blocked() {
    let mut s = Sim::new(Config {
        num_blocks: 4,
        token_budget: 8,
        prefill_sub_budget: 7,
        max_active: 2,
        cache_capacity: 2,
        output_timeout_ticks: 4,
        ..Default::default()
    });
    header(
        &mut s,
        "A 的客户端只读 2 个 Token 就停（窗口 2）；先恢复读取，再让其超时",
        "窗口 2 / 超时 4 步（真实语义 30 秒）/ 4 块",
    );
    let a = s.admit(8, 10, 0);
    s.set_window(a, 2);
    s.hold(a);
    s.steps(3);
    s.say("  ── A 已生成 2 个未读 Token → OutputBlocked：不消耗预算、保留 KV ──");
    s.show();
    s.steps(2);
    s.say("  ── 客户端恢复读取 → 回到 Decoding ──");
    s.read(a, usize::MAX);
    s.show();
    s.steps(1);
    s.hold(a);
    s.say("  ── 再次停止读取，等待超时 ──");
    s.steps(6);
    s.show();
    footer(
        &mut s,
        &[
            "OutputBlocked 占活跃槽位但不进 ExecuteBatch；读走 Token 后立即恢复 Decoding。",
            "阻塞达到超时步数 → 取消：代际失效、块释放（完整块进 LRU，尾部回空闲）、流关闭。",
        ],
    );
}

// 7. 取消、迟到输出、Event 延迟回收与恰好一次释放 ---------------------------------

fn cancel_late() {
    let mut s = Sim::new(Config {
        event_delay: EVENT_DELAY_OVERRIDE.load(Ordering::Relaxed),
        num_blocks: 6,
        ..Default::default()
    });
    header(
        &mut s,
        "A、B 正在 Decode；在批次在途时取消 A → 下一步 A 的输出迟到被丢弃，块 Retiring 两步后释放",
        "event_delay 2 / 6 块",
    );
    let a = s.admit(8, 20, 0);
    let _b = s.admit(8, 20, 0);
    s.steps(2);
    s.say("  ── 本步刚提交的批次含 A、B 的 Decode，仍在途 ──");
    s.cancel(a, "客户端断开");
    s.show();
    s.steps(1);
    s.say("  ── 批次结果到达：A 的 Decode 输出代际不匹配 → 丢弃；A 的块 Retiring ──");
    s.show();
    s.steps(2);
    s.say("  ── Event 完成 → BlocksReleased，块回空闲；B 全程不受影响 ──");
    s.show();
    footer(
        &mut s,
        &[
            "取消立即 gen+1；在途块不能立即复用，进入 Retiring 直到 Event 完成。",
            "迟到输出按 (请求 ID, 代际) 丢弃，不计入任何请求。",
            "每个 Retiring 条目只释放一次；块账目 free+live+cached+retiring 始终等于总量。",
        ],
    );
}

// 8. 暂时/永久 KV 不足与非法配置 -------------------------------------------------

fn kv_short() {
    s_a();
    s_b();
    s_c();
    s_d();
}

fn s_a() {
    let mut s = Sim::new(Config {
        num_blocks: 4,
        cache_capacity: 2,
        ..Default::default()
    });
    header(
        &mut s,
        "(a) 暂时不足：A 跑完留下 2 个缓存块，B(48) 需要第 3 块时先淘汰缓存",
        "block 16 / 4 块 / LRU 2",
    );
    let _a = s.admit(32, 1, 0);
    s.steps(3);
    let b = s.admit(48, 2, 0);
    s.steps(4);
    let r = s.eng.r_pub(b);
    s.say(format!("  B 已算 {}，状态 {}；淘汰 {} 次", r.computed, r.state.label(), s.eng.metrics.evictions));
    footer(&mut s, &["分配顺序：空闲块 → 淘汰无引用缓存块 → 才考虑抢占；B 全程未被抢占。"]);
}

fn s_b() {
    let mut s = Sim::new(Config {
        num_blocks: 4,
        cache_capacity: 2,
        ..Default::default()
    });
    header(
        &mut s,
        "(b) 永久不足（接入时）：prompt 100 Token 需要 7 块 > 总量 4 块 → 直接 503，不进队列",
        "4 块",
    );
    let id = s.admit(100, 5, 0);
    s.say(format!("  返回 id = {id}（0 表示被拒绝），429×{} 503×{}", s.eng.metrics.rejects_429, s.eng.metrics.rejects_503));
}

fn s_c() {
    let mut s = Sim::new(Config {
        num_blocks: 4,
        cache_capacity: 0,
        ..Default::default()
    });
    header(
        &mut s,
        "(c) 永久不足（流中）：C(60) 独占 4 块，Decode 到第 65 个位置需第 5 块 → 独占全部 KV 仍不足 → 流内错误",
        "4 块 / 无缓存 / max_new 20",
    );
    let c = s.admit(60, 20, 0);
    s.quiet = true;
    s.steps(12);
    s.quiet = false;
    let r = s.eng.r_pub(c);
    s.say(format!("  C：状态 {}，已交付 {} Token，失败 = {:?}", r.state.label(), r.delivered, r.fail));
    s.show();
    footer(&mut s, &["只终止该请求本身；已响应（有交付）→ 流内错误帧，而非进程级故障。"]);
}

fn s_d() {
    println!("\n▶ (d) 非法配置在启动时被拒绝");
    for (name, cfg) in [
        ("token_budget = 0", Config { token_budget: 0, ..Default::default() }),
        ("prefill_sub_budget 64 > token_budget 32", Config { token_budget: 32, prefill_sub_budget: 64, ..Default::default() }),
        ("prefill_sub_budget 32 == token_budget 32（Decode 会饿死）", Config { token_budget: 32, prefill_sub_budget: 32, ..Default::default() }),
        ("prefill_sub_budget = 0", Config { prefill_sub_budget: 0, ..Default::default() }),
        ("max_active = 0", Config { max_active: 0, ..Default::default() }),
        ("cache_capacity 16 > num_blocks 12", Config { cache_capacity: 16, ..Default::default() }),
        ("kv_watermark = 1.5", Config { kv_watermark: 1.5, ..Default::default() }),
    ] {
        match Engine::new(cfg) {
            Ok(_) => println!("   {name}: 接受（不应发生）"),
            Err(e) => println!("   {name}: 拒绝启动 → {e}"),
        }
    }
}

// 9. 可复现 -----------------------------------------------------------------------

pub struct Lcg(u64);
impl Lcg {
    pub fn new(seed: u64) -> Lcg {
        Lcg(seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) | 1)
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    pub fn chance(&mut self, p: f64) -> bool {
        (self.next() % 10_000) as f64 / 10_000.0 < p
    }
}

/// 随机交错：接入（含共享前缀）、取消、hold/read；每步检查不变量。返回 digest。
pub fn stress(seed: u64, ticks: usize, silent: bool) -> (u64, usize, Metrics) {
    let mut s = Sim::new(Config {
        num_blocks: 10,
        token_budget: 24,
        prefill_sub_budget: 12,
        max_active: 4,
        max_waiting: 4,
        cache_capacity: 4,
        output_timeout_ticks: 4,
        event_delay: EVENT_DELAY_OVERRIDE.load(Ordering::Relaxed),
        ..Default::default()
    });
    s.silent = silent;
    s.quiet = true;
    let mut rng = Lcg::new(seed);
    let mut violations = 0usize;
    for _ in 0..ticks {
        if rng.chance(0.45) {
            let len = 1 + (rng.next() % 120) as usize;
            let prefix = if rng.chance(0.5) { (rng.next() % 48) as usize } else { 0 };
            let max_new = 1 + (rng.next() % 30) as usize;
            s.admit(len, max_new, prefix);
        }
        if rng.chance(0.12) {
            let alive: Vec<ReqId> = s.eng.reqs.iter().filter(|r| !r.state.is_terminal()).map(|r| r.id).collect();
            if !alive.is_empty() {
                let id = alive[(rng.next() as usize) % alive.len()];
                s.cancel(id, "stress");
            }
        }
        if rng.chance(0.10) {
            let alive: Vec<ReqId> = s.eng.reqs.iter().filter(|r| r.state.is_running()).map(|r| r.id).collect();
            if !alive.is_empty() {
                let id = alive[(rng.next() as usize) % alive.len()];
                s.held.insert(id);
            }
        }
        if rng.chance(0.12) {
            let held: Vec<ReqId> = s.held.iter().copied().collect();
            if !held.is_empty() {
                let id = held[(rng.next() as usize) % held.len()];
                s.read(id, usize::MAX);
            }
        }
        s.step();
        violations += s.eng.violations.len();
    }
    LAST_CANON.store(s.canonical_digest(), Ordering::Relaxed);
    (s.digest(), violations, s.eng.metrics.clone())
}

fn repro() {
    println!("▶ 同一随机种子跑两遍 150 步压力：状态、输出顺序与资源账目的 trace digest 应完全一致");
    let (d1, v1, m1) = stress(7, 150, true);
    let (d2, v2, _m2) = stress(7, 150, true);
    println!("   第一遍 digest {d1:016x}，不变量违反 {v1}");
    println!("   第二遍 digest {d2:016x}，不变量违反 {v2}");
    println!("   步数 {} / Prefill {} Decode {} / 抢占 {} 重算 {} / 迟到输出 {} / 释放 {} / 超时 {} / 完成 {}", m1.steps, m1.prefill_tokens, m1.decode_tokens, m1.preemptions, m1.recomputed_tokens, m1.late_outputs, m1.releases, m1.timeouts, m1.finished);
    let (d3, v3, _) = stress(8, 150, true);
    println!("   换种子 8 → digest {d3:016x}，不变量违反 {v3}（应不同）");
    println!("   结论：{}", if d1 == d2 && d1 != d3 { "可复现 ✔" } else { "不可复现 ✘" });
}
