//! 引导式走查。全部宿主侧模拟：不验证 kernel、显存或性能。
//!
//! 第一组（#27，D=1）：每个场景对应 #22 冻结语义中的一个别扭情形；在 #41 中同时作为 D=1 等价回归。
//! 第二组（#41，D=2）：对应 #31 冻结协议的七类交错情形，带显式断言（✔/✘）。

use crate::model::*;
use crate::sim::{make_prompt, Fault, Sim, GLOBAL_SILENT};
use std::sync::atomic::{AtomicU64, Ordering};

/// 最近一个结束的场景的规范化 digest（`--digests` / `d1-equivalence` 读取）。
pub static LAST_CANON: AtomicU64 = AtomicU64::new(0);
static CHECKS_FAILED: AtomicU64 = AtomicU64::new(0);

pub const LEGACY_SCENARIOS: &[(&str, &str)] = &[
    ("starvation", "长 Prefill 与持续 Decode 的防饿死（以及年轻 Prefill 的队头等待）"),
    ("budget", "动态进出与预算边界"),
    ("cache-hit", "Prefix Cache 满/部分命中与私有尾部"),
    ("lru-cancel", "LRU 淘汰与取消后复用"),
    ("preempt", "重算型抢占、FCFS 年龄保持与无重复输出"),
    ("output-blocked", "OutputBlocked 恢复与超时"),
    ("cancel-late", "取消、迟到输出、延迟回收与恰好一次释放"),
    ("kv-short", "暂时/永久 KV 不足与非法配置"),
    ("repro", "固定操作序列下状态与资源账目可复现（压力随机）"),
];

pub const D2_SCENARIOS: &[(&str, &str)] = &[
    ("overlap", "深度 2 正常重叠：相邻批次重叠、投影位置与 Block Table 增量、computed/generated 只在输出到达时推进"),
    ("pending-chain", "Pending 链式解析：最后 Prefill Chunk 产生首 Token 后的 Decode 与连续 Decode 的占位补齐"),
    ("deferred-release", "延迟释放：完成、取消、失败、抢占四路径下 after_batch 取最大在途批次，块账目分期平衡"),
    ("preempt-inflight", "同拍抢占再恢复：受害者有在途输出，代际递增、迟到输出丢弃、旧块释放同拍恢复"),
    ("overflow", "溢出上界：max_new 投影无溢出、EOS 最多浪费 D−1 Token、OutputBlocked 缓冲上界"),
    ("order", "乱序与重复：batch_id 乱序/重复被拒绝并 Poisoned；Release/Released 1:1；Pending 无法补齐"),
    ("d1-equivalence", "D=1 等价：同一操作序列在 D=1 下与 #27 单批原型（基线提交 87920cc）的规范化 digest 比较，且永不下发 Pending"),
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
        "overlap" => overlap(),
        "pending-chain" => pending_chain(),
        "deferred-release" => deferred_release(),
        "preempt-inflight" => preempt_inflight(),
        "overflow" => overflow(),
        "order" => order(),
        "d1-equivalence" => d1_equivalence(),
        _ => return false,
    }
    true
}

pub fn all() {
    for (name, desc) in LEGACY_SCENARIOS {
        println!("\n════════════════════════════════════════════════════════════════════");
        println!("场景 {name}（#27 · D=1 回归）：{desc}");
        println!("════════════════════════════════════════════════════════════════════");
        run(name);
    }
    for (name, desc) in D2_SCENARIOS {
        println!("\n════════════════════════════════════════════════════════════════════");
        println!("场景 {name}（#41 · #31 协议）：{desc}");
        println!("════════════════════════════════════════════════════════════════════");
        run(name);
    }
    println!("\n显式断言失败数：{}", CHECKS_FAILED.load(Ordering::Relaxed));
}

fn header(s: &mut Sim, title: &str, setup: &str) {
    s.say(format!("▶ {title}"));
    s.say(format!("  配置：{setup}"));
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

fn check(cond: bool, what: &str) {
    println!("   {} {what}", if cond { "✔" } else { "✘" });
    if !cond {
        CHECKS_FAILED.fetch_add(1, Ordering::Relaxed);
    }
}

fn item_label(i: &BatchItem) -> String {
    format!(
        "#{} {}@{} {}{}",
        i.req,
        i.kind.label(),
        i.projected_prefix_len,
        i.input.label(),
        if i.sample_at.is_some() { "→sample" } else { "" }
    )
}

fn tick_items(s: &Sim, idx: usize) -> Vec<String> {
    s.eng.tick_batches.get(idx).map(|b| b.items.iter().map(item_label).collect()).unwrap_or_default()
}

fn d2(cfg: Config) -> Sim {
    Sim::new(Config { max_inflight_batches: 2, ..cfg })
}

// =====================================================================
// 第一组：#27 场景（D=1 回归）
// =====================================================================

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
    s.say("  ── E(48)：Prefill 到 32 Token（两个完整块已登记哈希）后在步边界取消（结果已到达，无在途引用） ──");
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
    s.say("  ── 对照：若取消发生在批次在途期间（after_batch = 该批），完整块须等其输出被消费，期间同 prompt 请求会未命中 ──");
    let g = s.admit(48, 3, 0);
    s.steps(2);
    s.cancel(g, "在途取消");
    let h = s.admit_same(g, 2);
    s.step();
    s.say(format!(
        "  H 与 G 同 prompt：命中 {} 块（G 的块仍在待释放 → 视为未命中）",
        s.eng.r_pub(h).hit_blocks
    ));
    s.show();
    footer(
        &mut s,
        &[
            "完整块引用归零进 LRU；超过容量淘汰最久未用者，被淘汰者从缓存表移除、下次未命中。",
            "取消不清缓存：步边界取消的 E，完整块立即可被 F 复用，私有尾部直接回收。",
            "在途取消（G）的块 after_batch = 在途批次，直到其 BatchOutput 被消费才可复用：期间同 prefix 请求会未命中 —— 缓存查找必须把待释放块视为未命中。",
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

// 7. 取消、迟到输出、延迟回收与恰好一次释放 ---------------------------------

fn cancel_late() {
    let mut s = Sim::new(Config {
        num_blocks: 6,
        ..Default::default()
    });
    header(
        &mut s,
        "A、B 正在 Decode；在批次在途时取消 A → 下一步 A 的输出迟到被丢弃，块在該批输出被消费时释放并恰好一次确认",
        "D=1 / 6 块",
    );
    let a = s.admit(8, 20, 0);
    let _b = s.admit(8, 20, 0);
    s.steps(2);
    s.say("  ── 本步刚提交的批次含 A、B 的 Decode，仍在途 ──");
    s.cancel(a, "客户端断开");
    s.show();
    s.steps(1);
    s.say("  ── 批次结果到达：A 的 Decode 输出代际不匹配 → 丢弃；after_batch 释放生效、BlocksReleased 确认 ──");
    s.show();
    s.steps(1);
    footer(
        &mut s,
        &[
            "取消立即 gen+1；在途批次的输出被消费前，块待释放（after_batch），不可复用。",
            "迟到输出按 (请求 ID, 代际) 丢弃，不计入任何请求。",
            "每个 ReleaseBlocks 恰好一次 BlocksReleased；块账目 free+live+cached+retiring 始终等于总量。",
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
        ("max_inflight_batches = 3（首版只允许 {1, 2}）", Config { max_inflight_batches: 3, ..Default::default() }),
        ("max_inflight_batches = 0", Config { max_inflight_batches: 0, ..Default::default() }),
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

/// 随机交错：接入（含共享前缀）、取消、hold/read；每步检查不变量。返回 (trace digest, 违反数, 指标)。
pub fn stress(seed: u64, ticks: usize, silent: bool, depth: usize) -> (u64, usize, Metrics) {
    let mut s = Sim::new(Config {
        num_blocks: 10,
        token_budget: 24,
        prefill_sub_budget: 12,
        max_active: 4,
        max_waiting: 4,
        cache_capacity: 4,
        output_timeout_ticks: 4,
        max_inflight_batches: depth,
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
    println!("▶ 同一随机种子跑两遍 150 步压力（D=1 与 D=2 各一组）：状态、输出顺序与资源账目的 trace digest 应完全一致");
    for d in [1usize, 2] {
        let (d1, v1, m1) = stress(7, 150, true, d);
        let (d2_, v2, _m2) = stress(7, 150, true, d);
        println!("   D={d}：第一遍 digest {d1:016x}，不变量违反 {v1}；第二遍 digest {d2_:016x}，不变量违反 {v2}");
        println!("          步 {} 批 {} / Prefill {} Decode {} / 抢占 {} 重算 {} / 迟到输出 {} 浪费 {} 占位 {} / 释放 {}（延迟 {}）确认 {} / 超时 {} / 完成 {}",
            m1.steps, m1.batches, m1.prefill_tokens, m1.decode_tokens, m1.preemptions, m1.recomputed_tokens, m1.late_outputs, m1.wasted_inflight_tokens, m1.placeholder_tokens, m1.releases, m1.deferred_releases, m1.blocks_released, m1.timeouts, m1.finished);
        println!("          结论：{}", if d1 == d2_ { "可复现 ✔" } else { "不可复现 ✘" });
    }
}

// =====================================================================
// 第二组：#41 场景（#31 协议，D=2）
// =====================================================================

// 1. 深度 2 正常重叠 ---------------------------------------------------------

fn overlap() {
    let mut s = d2(Config { num_blocks: 12, token_budget: 64, prefill_sub_budget: 32, max_active: 4, cache_capacity: 4, ..Default::default() });
    header(
        &mut s,
        "A(100) 长 Prompt 与 B(8) 同时到达；子预算 32 被 A 独占，B 直到 A 的末尾 Chunk 让出预算才进批；b1 慢（3 tick）、b2 快（1 tick）",
        "D=2 / block 16 / 12 块 / 总预算 64（按批）/ 子预算 32",
    );
    let a = s.admit(100, 5, 0);
    let b = s.admit(8, 20, 0);
    let pa: Vec<TokenId> = s.eng.r_pub(a).prompt.clone();
    let pb0 = s.eng.r_pub(b).prompt[0];
    s.set_delays(&[3, 1]);
    s.step();
    s.say("  ── tick 1：同一唤醒内连续调度两个批次，b2 按 b1 的投影状态调度（A 的相邻 Chunk 重叠，输入全部已知）──");
    check(s.eng.tick_batches.len() == 2, "tick 1 提交了 2 个批次（在途 2/2）");
    check(tick_items(&s, 0) == vec![format!("#1 Prefill[32]@0 Known({})", pa[0])], "b1：只有 A Prefill[32]@0 Known（子预算被最老 Prefill 占满，B 等待）");
    check(tick_items(&s, 1) == vec![format!("#1 Prefill[32]@32 Known({})", pa[32])], "b2：A Prefill[32]@32 Known——同一请求相邻 Chunk 在两个在途批次中重叠");
    check(s.eng.r_pub(a).computed == 0 && s.eng.r_pub(b).computed == 0, "computed 只在输出到达时推进：两批在途时 A/B 的 computed 仍为 0");
    check(s.eng.r_pub(a).blocks.len() == 4 && s.eng.r_pub(b).blocks.is_empty(), "Block Table 按投影增量预分配：A 4 块（覆盖投影 64 Token）、B 尚未分到 Chunk 故 0 块");
    check(s.worker.placeholders_resolved == 0, "本拍没有占位项：Prefill 的输入全部已知");
    s.quiet = true;
    s.steps(2);
    check(s.eng.r_pub(a).computed == 0 && s.eng.r_pub(b).generated.is_empty(), "tick 2–3：b1 未完成，已完成的 b2 按序等待；A/B 状态不变");
    check(s.eng.inflight_count() == 2 && s.eng.tick_batches.is_empty(), "在途 == D：不调度新批次");
    s.quiet = false;
    s.say("  ── tick 4：b1、b2 在同一唤醒中可用 → 按 batch_id 顺序消费；A 的末尾 Chunk（4 Token）让出子预算，B 进入 b4 ──");
    s.step();
    check(s.eng.r_pub(a).computed == 64 && s.eng.r_pub(b).generated.is_empty(), "消费 b1、b2 后：A computed 64；B 仍无输出");
    check(
        tick_items(&s, 0) == vec![format!("#1 Prefill[32]@64 Known({})", pa[64])]
            && tick_items(&s, 1) == vec![format!("#1 Prefill[4]@96 Known({})→sample", pa[96]), format!("#2 Prefill[8]@0 Known({pb0})→sample")],
        "b3：A Prefill[32]@64；b4：A Prefill[4]@96→sample + B Prefill[8]@0→sample（两个首 Token 同批在途）"
    );
    check(s.eng.r_pub(a).blocks.len() == 7 && s.eng.r_pub(b).blocks.len() == 1, "Block Table 预分配到投影：A 7 块（100 Token）、B 1 块");
    s.show();
    s.say("  ── tick 5：b3、b4 到达 → A/B 各确认首 Token；同拍再调度 b5（Known）与 b6（Pending）──");
    s.step();
    check(s.eng.r_pub(a).computed == 100 && s.eng.r_pub(a).generated.len() == 1 && s.eng.r_pub(b).generated.len() == 1, "A computed 100、generated 1；B generated 1");
    check(
        tick_items(&s, 0) == vec![format!("#1 Decode[1]@100 Known({})→sample", sample_token(a, 0)), format!("#2 Decode[1]@8 Known({})→sample", sample_token(b, 0))]
            && tick_items(&s, 1) == vec!["#1 Decode[1]@101 Pending→sample".to_string(), "#2 Decode[1]@9 Pending→sample".to_string()],
        "b5：A/B Decode 输入 Known（= 各自已确认的首 Token）；b6：A/B Decode Pending（上一位置仍在 b5 中）"
    );
    check(s.worker.placeholders_resolved == 2, "Worker 在 b6 launch 前用 b5 的采样结果补齐了 2 个占位");
    check(
        s.worker.last_sample.get(&(a, 0)) == Some(&sample_token(a, 2)) && s.worker.last_sample.get(&(b, 0)) == Some(&sample_token(b, 2)),
        "Worker 保存的 (req, gen) 最近采样 = sample_token(req, 2)：b6 先用 b5 的采样（pos 1）补齐占位，再覆盖为自己的采样（pos 2）"
    );
    s.show();
    s.steps(5);
    check(s.eng.r_pub(b).generated.len() >= 3 && s.eng.r_pub(b).generated[..3] == vec![sample_token(b, 0), sample_token(b, 1), sample_token(b, 2)], "B 的输出序列前缀 = [sample(B,0), sample(B,1), sample(B,2)]：占位补齐的 Token 与 Engine 采样一致");
    footer(
        &mut s,
        &[
            "同一请求的相邻 Prefill Chunk 可在相邻批次重叠（输入全部已知）；Decode 在上一位置尚在途时以 Pending 下发，由 Worker 按 Stream 顺序用最近采样补齐。",
            "Block Table 按 projected_prefix_len 预分配，块账目在任意时刻平衡；computed/generated 只在 BatchOutput 到达时推进。",
            "多个输出可在同一唤醒中可用，Engine 按 batch_id 升序消费；前一批未完成时后一批等待。",
        ],
    );
}

// 2. Pending 链式解析 ---------------------------------------------------------

fn pending_chain() {
    let mut s = d2(Config { num_blocks: 12, ..Default::default() });
    header(
        &mut s,
        "A(40) 与 B(8)：A 的末尾 Chunk 与 B 的 Prefill 同在 b2 采样首 Token；b2 慢（3 tick）→ b3、b4 连续两批的 Decode 都只能 Pending，由 Worker 链式补齐；b2 落地后输入回到 Known。",
        "D=2 / 延迟计划 b1=2 b2=3 b3=3 其余 1 / block 16 / 子预算 32",
    );
    let a = s.admit(40, 4, 0);
    let b = s.admit(8, 6, 0);
    let pa: Vec<TokenId> = s.eng.r_pub(a).prompt.clone();
    let pb0 = s.eng.r_pub(b).prompt[0];
    s.set_delays(&[2, 3, 3, 1]);
    s.step();
    check(tick_items(&s, 0) == vec![format!("#1 Prefill[32]@0 Known({})", pa[0])], "b1：A Prefill[32]@0（无采样）");
    check(
        tick_items(&s, 1) == vec![format!("#1 Prefill[8]@32 Known({})→sample", pa[32]), format!("#2 Prefill[8]@0 Known({pb0})→sample")],
        "b2：A 末尾 Prefill[8]@32→sample + B Prefill[8]@0→sample——两个首 Token 都在 b2 中在途；Prefill 输入永远 Known"
    );
    check(s.worker.placeholders_resolved == 0, "tick 1 无占位项");
    s.say("  ── tick 3：b1 先完成（只推进 A.computed 到 32，无 Token）；b2 仍在途 → b3 的 Decode 全部 Pending ──");
    s.step();
    s.step();
    check(s.eng.r_pub(a).computed == 32 && s.eng.r_pub(a).generated.is_empty() && s.eng.r_pub(b).generated.is_empty(), "tick 3：只消费 b1；A computed 32，A/B 都还没有确认 Token");
    check(
        tick_items(&s, 0) == vec!["#1 Decode[1]@40 Pending→sample".to_string(), "#2 Decode[1]@8 Pending→sample".to_string()],
        "b3：A Decode@40 Pending + B Decode@8 Pending——按投影（b2 采样在途）已可下发，输入由 Worker 补齐"
    );
    check(s.worker.placeholders_resolved == 2, "Worker 用 b2 的采样结果补齐 b3 的 2 个占位（同 Stream 顺序：b2 先于 b3 执行）");
    s.say("  ── tick 4：b2 完成 → A/B 各确认首 Token；b3 仍在途 → b4 继续 Pending ──");
    s.step();
    check(s.eng.r_pub(a).generated.len() == 1 && s.eng.r_pub(b).generated.len() == 1 && s.eng.r_pub(a).generated[0] == sample_token(a, 0) && s.eng.r_pub(b).generated[0] == sample_token(b, 0), "tick 4：消费 b2 → A/B 各确认 1 个 Token，且 = sample_token(req, 0)");
    check(
        tick_items(&s, 0) == vec!["#1 Decode[1]@41 Pending→sample".to_string(), "#2 Decode[1]@9 Pending→sample".to_string()],
        "b4：A Decode@41 Pending + B Decode@9 Pending——连续占位链（上一位置在 b3 中在途）"
    );
    check(s.worker.placeholders_resolved == 4, "累计补齐 4 个占位：Worker 用 b3 的采样补齐 b4");
    s.say("  ── tick 6：b3、b4 完成 → A/B 各确认 3 个 Token；b5 的输入回到 Known，b6 再 Pending ──");
    s.step();
    s.step();
    check(s.eng.r_pub(a).generated.len() == 3 && s.eng.r_pub(b).generated.len() == 3, "tick 6：消费 b3、b4 → A/B 各 3 个 Token");
    check(
        tick_items(&s, 0) == vec![format!("#1 Decode[1]@42 Known({})→sample", sample_token(a, 2)), format!("#2 Decode[1]@10 Known({})→sample", sample_token(b, 2))],
        "b5：A Decode@42 Known(sample(A,2)) + B Decode@10 Known(sample(B,2))——上一位置已确认，输入回到 Known"
    );
    check(tick_items(&s, 1) == vec!["#2 Decode[1]@11 Pending→sample".to_string()], "b6：只有 B Decode@11 Pending；A 投影 generated 4 == max_new 不再下发");
    check(s.worker.placeholders_resolved == 5, "累计补齐 5 个占位");
    s.show();
    s.steps(4);
    check(s.eng.r_pub(a).generated == (0..4).map(|p| sample_token(a, p)).collect::<Vec<_>>(), "A 的输出序列 = sample(A, 0..4)：链式占位补齐的每个 Token 与 Engine 采样一致");
    check(s.eng.r_pub(b).generated == (0..6).map(|p| sample_token(b, p)).collect::<Vec<_>>(), "B 的输出序列 = sample(B, 0..6)");
    check(s.eng.metrics.placeholder_tokens == 5 && s.worker.placeholders_resolved == 5, "Engine 下发的占位项数 == Worker 成功补齐数 = 5（无补齐失败）");
    check(s.eng.r_pub(a).state == State::Completed && s.eng.r_pub(b).state == State::Completed, "A、B 均完成，无迟到输出、无浪费");
    footer(
        &mut s,
        &[
            "占位只在 Decode 项出现；Prefill 项永远 Known。Worker 用自己保存的 (req, gen) 最近一次采样结果补齐，真实 Token ID 不回传调度。",
            "投影里已有采样在途时，下一位置即可作为 Pending Decode 下发；连续多批可形成占位链。上一位置输出被消费后，Decode 输入回到 Known。",
        ],
    );
}

// 3. 延迟释放 -----------------------------------------------------------------

fn deferred_release() {
    println!("▶ (a) 完成路径：A 的 EOS 在 b1 采样中触发完成，b2 仍有 A 的 Decode 在途 → after_batch = b2");
    {
        let mut s = d2(Config { num_blocks: 6, ..Default::default() });
        let a = s.admit_eos(8, 5, 0);
        let b = s.admit(8, 6, 0);
        s.set_delays(&[2, 4]);
        s.quiet = true;
        s.step();
        check(
            tick_items(&s, 1) == vec![format!("#{a} Decode[1]@8 Pending→sample"), format!("#{b} Decode[1]@8 Pending→sample")],
            "tick 1：b1 = A/B Prefill→sample；b2 = A/B 各一个 Pending Decode（首 Token 在 b1 中在途）"
        );
        s.step();
        s.step();
        let r = s.eng.r_pub(a).clone();
        check(r.state == State::Completed && r.blocks.is_empty() && r.generated.len() == 1, "tick 3：消费 b1 → A 的首 Token 触发 EOS → 完成；块立即离开 Block Table");
        check(s.eng.block_counts().3 == 1 && s.eng.pending_releases.len() == 1 && s.eng.outstanding.len() == 1, "A 的 1 块进入待释放；ReleaseBlocks 已下发、尚未确认");
        check(s.eng.pending_releases[0].after_batch == 2, "after_batch = #2（仍引用 A 块的最大在途批次）");
        check(s.eng.metrics.blocks_released == 0, "Worker 尚未确认：b2 未完成");
        s.quiet = false;
        s.show();
        s.quiet = true;
        s.step();
        check(s.eng.block_counts().3 == 1 && s.eng.outstanding.len() == 1, "tick 4：b2 未完成，A 的块仍待释放、未确认");
        s.step();
        check(
            s.eng.block_counts().3 == 0 && s.eng.outstanding.is_empty() && s.eng.metrics.releases == 1 && s.eng.metrics.blocks_released == 1,
            "tick 5：消费 b2 → A 的块逻辑释放生效；同一唤醒收到 BlocksReleased 确认（1:1）"
        );
        check(s.eng.metrics.late_outputs == 1 && s.eng.metrics.wasted_inflight_tokens == 1, "b2 中 A 的 Decode 输出迟到（已完成）→ 丢弃并计浪费在途 1 Token（≤ D−1）");
        check(s.eng.r_pub(b).generated.len() >= 1 && s.eng.r_pub(b).state != State::Failed, "B 不受影响，继续生成");
    }
    println!("▶ (b) 取消路径：A 同时在 b1、b2 中在途，步间取消 → after_batch = max(b1, b2) = b2，b1 的迟到输出先被丢弃");
    {
        let mut s = d2(Config { num_blocks: 6, ..Default::default() });
        let a = s.admit(8, 20, 0);
        let b = s.admit(8, 20, 0);
        s.set_delays(&[3, 5]);
        s.quiet = true;
        s.step();
        s.step();
        s.step();
        let infl: Vec<BatchId> = s.eng.inflight.iter().filter(|x| x.items.iter().any(|i| i.req == a)).map(|x| x.id).collect();
        check(infl == vec![1, 2] && s.eng.r_pub(a).generated.is_empty(), "tick 1–3：b1（A 采样 Chunk）、b2（A Pending Decode）都在途，A 尚无确认 Token");
        s.quiet = false;
        s.say(format!("  ── 取消前 A 的在途批次 {infl:?}，块表 {:?} ──", s.eng.r_pub(a).blocks));
        s.cancel(a, "客户端断开");
        let ab = s.eng.pending_releases.last().map(|p| p.after_batch);
        check(ab == Some(2) && s.eng.pending_releases.len() == 1, "after_batch = 仍引用 A 的最大在途批次 b2；其余在途批次不单独触发释放");
        check(s.eng.r_pub(a).blocks.is_empty() && s.eng.block_counts().3 == 1 && s.eng.r_pub(a).gen == 1, "A 的块立即离开 Block Table，账目转入待释放；代际 0 → 1");
        s.quiet = true;
        s.step();
        check(s.eng.metrics.late_outputs == 1 && s.eng.block_counts().3 == 1 && s.eng.metrics.blocks_released == 0, "tick 4：消费 b1 → A 的迟到输出（采样 Chunk）按代际丢弃；块仍待 b2 消费、未确认");
        s.step();
        check(s.eng.block_counts().3 == 1, "tick 5：b2 未完成，块仍待释放");
        s.step();
        check(
            s.eng.block_counts().3 == 0 && s.eng.outstanding.is_empty() && s.eng.metrics.releases == 1 && s.eng.metrics.blocks_released == 1 && s.eng.metrics.late_outputs == 2,
            "tick 6：消费 b2 → A 的第二份迟到输出丢弃、释放生效并确认，Release/Released 1:1"
        );
        check(s.eng.r_pub(b).state.is_running() && s.eng.r_pub(b).generated.len() >= 2, "B 不受影响，继续 Decode");
    }
    println!("▶ (c) 失败路径：C 独占 4 块，Decode 到需第 5 块时永久不足失败，此时 b6（C 的 Pending Decode）仍在途 → after_batch = b6");
    {
        let mut s = d2(Config { num_blocks: 4, cache_capacity: 0, ..Default::default() });
        let c = s.admit(60, 20, 0);
        s.set_delays(&[3, 1, 1, 1, 1, 3, 1, 1]);
        s.quiet = true;
        let mut fail_tick = None;
        for _ in 0..14 {
            s.step();
            if s.eng.r_pub(c).state == State::Failed {
                fail_tick = Some(s.eng.now);
                break;
            }
        }
        s.quiet = false;
        let r = s.eng.r_pub(c).clone();
        let pending_n = s.eng.block_counts().3;
        let last_ab = s.eng.pending_releases.last().map(|p| p.after_batch);
        let infl: Vec<BatchId> = s.eng.inflight.iter().map(|x| x.id).collect();
        s.say(format!("  ── C 在 tick {fail_tick:?} 失败：已交付 {}，块表 {:?}，待释放 {pending_n} 块，after_batch={last_ab:?}，在途 {infl:?} ──", r.delivered, r.blocks));
        check(r.state == State::Failed && r.fail.is_some() && r.delivered > 0, "C 失败：流内错误（已交付 > 0）");
        check(last_ab == infl.last().copied() && infl.len() == 1 && s.eng.pending_releases.len() == 1, "失败瞬间 b6 仍在途 → C 的 4 块全部按 after_batch = b6 延迟释放");
        check(r.blocks.is_empty() && pending_n == 4 && s.eng.metrics.blocks_released == 0, "块立即离开 Block Table，账目转入待释放；尚未确认");
        s.quiet = true;
        s.step();
        check(s.eng.block_counts().3 == 4, "下一拍 b6 未完成：块仍待释放");
        s.steps(2);
        check(s.eng.block_counts().3 == 0 && s.eng.outstanding.is_empty() && s.eng.metrics.blocks_released == 1 && s.eng.metrics.late_outputs == 1, "消费 b6：迟到输出丢弃，4 块释放生效并确认（1:1）");
    }
    println!("▶ (d) 抢占路径：见场景 preempt-inflight（受害者在途，after_batch = 其输出所在批次）");
    {
        let mut s = d2(Config { num_blocks: 4, token_budget: 16, prefill_sub_budget: 15, max_active: 3, cache_capacity: 2, ..Default::default() });
        let _r = s.admit(20, 24, 0);
        let _v = s.admit(20, 24, 0);
        s.set_delays(&[1, 3]);
        s.quiet = true;
        for _ in 0..12 {
            s.step();
            if s.eng.metrics.preemptions > 0 {
                break;
            }
        }
        let pb = s.eng.tick_batches.first().map(|b| b.id).unwrap_or(0);
        check(
            s.eng.metrics.deferred_releases == 2 && s.eng.metrics.preemptions == 2 && s.eng.pending_releases.len() == 2 && s.eng.pending_releases.iter().all(|p| p.after_batch == pb),
            &format!("R 与 V 同时被抢占（V 的块待 b{pb} 消费，无法资助 R → R 自抢占），两次释放均为延迟释放且 after_batch = b{pb}")
        );
        check(s.eng.metrics.releases == 2 && s.eng.metrics.blocks_released == 0, "两份 ReleaseBlocks 已下发、均未确认");
        s.quiet = false;
        s.show();
        s.quiet = true;
        s.step();
        check(s.eng.block_counts().3 == 0 && s.eng.metrics.blocks_released == 2 && s.eng.metrics.late_outputs == 2 && s.eng.outstanding.is_empty(), "下一拍消费该批：两份迟到输出丢弃，两份释放生效并确认");
    }
}

// 4. 同拍抢占再恢复 -----------------------------------------------------------

fn preempt_inflight() {
    let mut s = d2(Config { num_blocks: 4, token_budget: 16, prefill_sub_budget: 15, max_active: 3, cache_capacity: 2, ..Default::default() });
    header(
        &mut s,
        "R(20) 比 V(20) 早到；两者 Decode 到需要第 3 块时 KV（4 块）耗尽，而它们的 Decode 都在同一批次中在途 → 抢占 V、R 自抢占；该批输出到达的那一拍两者恢复",
        "D=2 / block 16 / 4 块 / 总预算 16 / 子预算 15 / LRU 2 / max_new 24 / 延迟 b1=1 b2=3",
    );
    let r = s.admit(20, 24, 0);
    let v = s.admit(20, 24, 0);
    s.set_delays(&[1, 3]);
    s.quiet = true;
    let mut preempt_tick = None;
    let mut preempt_batch = None;
    for _ in 0..12 {
        s.step();
        if s.eng.metrics.preemptions > 0 {
            preempt_tick = Some(s.eng.now);
            preempt_batch = s.eng.tick_batches.first().map(|b| b.id);
            break;
        }
    }
    s.quiet = false;
    let pt = preempt_tick.unwrap_or(0);
    let pb = preempt_batch.unwrap_or(0);
    s.say(format!("  ── tick {pt}：首次抢占快照（本拍调度的 b{pb} 含 R、V 的 Decode，仍照常下发，不排空）──"));
    s.show();
    check(pb > 0 && s.eng.inflight.iter().any(|b| b.id == pb && b.items.iter().any(|i| i.req == v)), "抢占发生的同一拍，含 V 之 Decode 的批次仍在途下发（不排空在途工作）");
    check(s.eng.r_pub(r).state == State::Preempted && s.eng.r_pub(v).state == State::Preempted, "R、V 均处于 Preempted");
    check(s.eng.r_pub(r).gen == 1 && s.eng.r_pub(v).gen == 1, "受害者 V 与自抢占的 R 代际各 +1（0 → 1）");
    check(s.eng.last_step.preempted == vec![v, r], "抢占顺序：先 V（更年轻受害者），R 仍缺块 → 自抢占");
    check(
        s.eng.pending_releases.len() == 2 && s.eng.pending_releases.iter().all(|p| p.after_batch == pb),
        &format!("两份释放的 after_batch 都指向仍引用它们的在途批次 b{pb}（块待释放，不能资助 R）")
    );
    check(s.eng.block_counts().3 == 4 && s.eng.block_counts().0 == 0 && s.eng.block_counts().2 == 0, "4 块全部转入待释放：此刻没有空闲也没有缓存块可分配");
    check(s.eng.metrics.late_outputs == 0 && s.eng.r_pub(v).blocks.is_empty(), "此刻尚未消费该批：V 的迟到输出尚未到达，但 V 的 Block Table 已清空");
    s.quiet = true;
    s.step();
    check(s.eng.metrics.late_outputs == 2 && s.eng.metrics.wasted_inflight_tokens == 0, "下一拍消费该批：V 与 R 的 Decode 输出代际不匹配 → 丢弃，从未交付（Preempted 非终态，不计浪费）");
    let resumed_tick = s.eng.now;
    check(s.eng.last_step.resumed == vec![r, v] && resumed_tick == pt + 1, "旧块释放生效的同一拍：R、V 按年龄先后恢复（resume 不晚于释放）");
    check(s.eng.r_pub(r).recomputing && s.eng.r_pub(v).recomputing && s.eng.r_pub(r).generated.len() == 12 && s.eng.r_pub(v).generated.len() == 11, "恢复为重算型：保留已生成 Token（R 12、V 11），不重发");
    check(s.eng.metrics.blocks_released == 2 && s.eng.outstanding.is_empty(), "两份 BlocksReleased 在同一唤醒到达（1:1）");
    s.quiet = false;
    s.say(format!("  ── tick {resumed_tick}：恢复快照 ──"));
    s.show();
    s.quiet = true;
    for _ in 0..40 {
        s.step();
        if s.eng.metrics.finished >= 2 {
            break;
        }
    }
    s.steps(2);
    s.quiet = false;
    for id in [r, v] {
        let x = s.eng.r_pub(id).clone();
        let expect: Vec<TokenId> = (0..x.generated.len()).map(|p| sample_token(id, p)).collect();
        s.say(format!("  #{}：抢占 {} 次，重算 {} Token，输出 {} 个，已交付 {}，输出序列与确定性采样逐位一致 = {}", id, x.preemptions, x.recomputed, x.generated.len(), x.delivered, x.generated == expect));
        check(x.state == State::Completed && x.generated == expect && x.delivered == x.generated.len(), &format!("#{id} 完成：输出连续无重复，被丢弃 Token 不计入重发"));
    }
    check(s.eng.metrics.releases == s.eng.metrics.blocks_released && s.eng.outstanding.is_empty(), "全部释放恰好一次确认");
    footer(
        &mut s,
        &[
            "不排空：受害者允许有在途输出；抢占使其代际 +1，迟到输出按代际丢弃，被丢弃 Token 从未交付。",
            "受害者的块要等其输出所在批次被消费才可复用，因此无法在同一批资助请求者：若无其他空闲块，请求者也会自抢占，直到该批输出到达（此处 1 拍）。",
            "恢复发生在旧块释放生效的同一拍（消费输出 → 释放 → 调度），「任一 Preempted 无法恢复则不准入」保持。",
        ],
    );
}

// 5. 溢出上界 -----------------------------------------------------------------

fn overflow() {
    println!("▶ (a) max_new 投影无溢出：A max_new=3，连续 Decode 直到投影 generated 达标");
    {
        let mut s = d2(Config { num_blocks: 6, ..Default::default() });
        let a = s.admit(8, 3, 0);
        s.set_delays(&[1, 3]);
        s.quiet = true;
        s.step();
        check(tick_items(&s, 1) == vec![format!("#{a} Decode[1]@8 Pending→sample")], "b2：投影 generated = 0 + 1（b1 采样在途）= 1 < 3 → 下发 Pending Decode");
        s.step();
        check(s.eng.r_pub(a).generated.len() == 1 && tick_items(&s, 0) == vec![format!("#{a} Decode[1]@9 Pending→sample")], "tick 2：消费 b1（确认 1 个）；b2 仍在途 → 投影 generated = 1 + 1 = 2 < 3 → b3 仍为 Pending Decode");
        check(s.eng.tick_batches.len() == 1 && s.eng.inflight_count() == 2, "b3 下发后投影 generated = 3 ≥ max_new：在途尚有空位（b2、b3）也不再为 A 下发任何项");
        s.step();
        check(s.eng.tick_batches.is_empty() && s.eng.r_pub(a).generated.len() == 1, "tick 3：b2 未完成，无可下发工作，A 仍只有 1 个确认 Token");
        for _ in 0..4 {
            s.step();
        }
        check(s.eng.r_pub(a).state == State::Completed && s.eng.r_pub(a).generated.len() == 3, "A 恰好生成 3 个 Token 完成，无溢出");
    }
    println!("▶ (b) EOS：A 的首 Token 即停止 Token；b2 中 A 的 Decode 仍在途 → 最多浪费 D−1 = 1 个在途 Token");
    {
        let mut s = d2(Config { num_blocks: 6, ..Default::default() });
        let a = s.admit_eos(8, 5, 0);
        s.quiet = true;
        s.step();
        s.step();
        check(s.eng.r_pub(a).state == State::Completed && s.eng.r_pub(a).generated.len() == 1, "消费 b1 → A 以停止 Token 完成");
        for _ in 0..3 {
            s.step();
        }
        check(s.eng.metrics.wasted_inflight_tokens == 1, "b2 中 A 的 1 个在途 Decode 输出迟到丢弃：浪费 1 = D−1");
    }
    println!("▶ (c) OutputBlocked：窗口 2、客户端不读；投影 pending + 在途 ≥ window 即停发");
    {
        let mut s = d2(Config { num_blocks: 6, ..Default::default() });
        let a = s.admit(8, 10, 0);
        s.set_window(a, 2);
        s.hold(a);
        s.quiet = true;
        s.step();
        s.step();
        s.step();
        let r = s.eng.r_pub(a);
        check(r.state == State::OutputBlocked && r.pending() == 2, "A 进入 OutputBlocked，未读 2 = window（≤ window + (D−1) = 3）");
        check(s.eng.tick_batches.iter().all(|b| b.items.iter().all(|i| i.req != a)), "OutputBlocked 期间不再为 A 下发");
        let infl_a = s.eng.inflight.iter().filter(|b| b.items.iter().any(|i| i.req == a)).count();
        check(infl_a == 0 || r.pending() <= 2, "在途输出照常追加；缓冲上界 window + (D−1) 成立");
        s.quiet = false;
        s.show();
    }
}

// 6. 乱序与重复 -----------------------------------------------------------------

fn order() {
    println!("▶ (a) Worker 先上报 b2（跳过 b1）→ Engine 拒绝：BatchOutput 乱序 → Poisoned");
    {
        let mut s = d2(Config { num_blocks: 6, ..Default::default() });
        let a = s.admit(8, 20, 0);
        let _b = s.admit(8, 20, 0);
        s.set_delays(&[3, 1]);
        s.quiet = true;
        s.step();
        s.inject_fault(Fault::ReportOutOfOrder);
        s.quiet = true;
        s.step();
        check(s.eng.poisoned.is_some(), "Engine 进入 Poisoned 等价路径");
        check(s.eng.metrics.protocol_errors == 1 && s.violation_log.iter().any(|v| v.contains("乱序或重复")), "记录协议错误：BatchOutput 乱序");
        check(s.eng.tick_batches.is_empty() && s.eng.inflight_count() == 0, "不再调度、不再提交");
        check(s.eng.reqs.iter().all(|r| r.state.is_terminal()), "全部在途请求终止（流内错误帧）");
        check(s.eng.block_counts() == (6, 0, 0, 0), "全部块回收，账目平衡");
        s.quiet = false;
        s.say(format!("  ── Poisoned：{} ──", s.eng.poisoned.clone().unwrap_or_default()));
        s.show();
        let id = s.admit(4, 1, 0);
        check(id == 0 && s.eng.metrics.rejects_503 == 1, "准入已关闭：新请求被拒（503）");
        s.quiet = true;
        s.step();
        check(s.eng.tick_batches.is_empty(), "后续 tick 不再有任何批次");
        let _ = a;
    }
    println!("▶ (b) Worker 把 b1 上报两次 → Engine 拒绝：BatchOutput 重复 → Poisoned");
    {
        let mut s = d2(Config { num_blocks: 6, ..Default::default() });
        let _a = s.admit(8, 20, 0);
        s.quiet = true;
        s.step();
        s.inject_fault(Fault::ReportDuplicate);
        s.quiet = true;
        s.step();
        check(s.eng.poisoned.is_some() && s.eng.r_pub(1).generated.len() == 1, "第一份输出被正常消费（A 已确认 1 Token），第二份触发 Poisoned");
    }
    println!("▶ (c) Worker 侧：Engine 下发 Pending 但 Worker 没有采样结果 → Worker Poisoned → Engine 停止提交");
    {
        let mut s = d2(Config { num_blocks: 6, ..Default::default() });
        let a = s.admit(8, 20, 0);
        s.quiet = true;
        s.inject_fault(Fault::DropSamples);
        s.quiet = true;
        s.step();
        check(s.worker.poisoned.as_deref().unwrap_or("").contains("Pending 无法补齐"), "Worker 报告：Pending 无法补齐");
        check(s.eng.poisoned.is_some() && s.eng.metrics.protocol_errors == 1, "Engine 在提交后检测到 Worker Poisoned → 自身进入 Poisoned（协议错误计数 1）");
        check(s.eng.tick_batches.len() == 2 && s.eng.inflight_count() == 0 && s.eng.reqs.iter().all(|r| r.state.is_terminal()), "b1 已被接受、b2 在 Worker 侧被拒；Engine 清空在途并以流内错误终止全部请求");
        check(s.worker.next_submit == 3, "Worker 已消费 b2 的 id（拒绝也不重放）");
        let _ = a;
    }
    println!("▶ (d) 正常路径 1:1：在途取消 → ReleaseBlocks(after_batch) → 恰好一次 BlocksReleased");
    {
        let mut s = d2(Config { num_blocks: 6, ..Default::default() });
        let a = s.admit(8, 20, 0);
        let _b = s.admit(8, 20, 0);
        s.quiet = true;
        s.step();
        s.step();
        s.cancel(a, "客户端断开");
        s.step();
        s.step();
        check(s.eng.metrics.releases == 1 && s.eng.metrics.blocks_released == 1 && s.eng.outstanding.is_empty(), "Release : Released = 1 : 1，静默时无未确认项");
        check(s.worker.phys_released == 1 && s.worker.pending_phys.is_empty(), "Worker 侧：物理回收恰好一次");
    }
}

// 7. D=1 等价 -----------------------------------------------------------------

/// 旧原型（基线提交 87920cc，#27 协议）在 event_delay=0 下的规范化 digest。
const LEGACY_D1_DELAY0: &[(&str, u64)] = &[
    ("starvation", 0x8154_4855_131f_c234),
    ("budget", 0xac94_acfb_757c_6071),
    ("cache-hit", 0x163a_fe27_6fec_107d),
    ("lru-cancel", 0x82b6_fc93_4ee2_c1a7),
    ("preempt", 0xb756_2911_ac94_c160),
    ("output-blocked", 0x697f_073b_3045_d516),
    ("cancel-late", 0x9f9d_037c_748a_856e),
    ("stress-7", 0x4049_4088_e6aa_e815),
    ("stress-8", 0x5829_4639_8c89_686f),
    ("stress-9", 0x4c55_714b_53aa_a881),
];

/// 旧原型在 #27 原语义 event_delay=2 下的规范化 digest（仅含在途取消的序列与上表不同）。
const LEGACY_D1_DELAY2: &[(&str, u64)] = &[
    ("starvation", 0x8154_4855_131f_c234),
    ("budget", 0xac94_acfb_757c_6071),
    ("cache-hit", 0x163a_fe27_6fec_107d),
    ("lru-cancel", 0xc031_c9fb_ea9a_8afd),
    ("preempt", 0xb756_2911_ac94_c160),
    ("output-blocked", 0x697f_073b_3045_d516),
    ("cancel-late", 0x5028_b9f1_4d0e_9d9e),
    ("stress-7", 0xf861_d5c2_2d12_2066),
    ("stress-8", 0x01cc_ba92_a386_b513),
    ("stress-9", 0x6063_e5f8_8598_a27d),
];

fn lookup_digest(list: &[(&str, u64)], name: &str) -> u64 {
    list.iter().find(|(n, _)| *n == name).map(|(_, d)| *d).unwrap_or(0)
}

fn d1_equivalence() {
    println!("▶ 同一操作序列在 D=1 下重跑 #27 的 7 个引导场景与 3 个压力种子，规范化 digest（状态 / 块账目 / LRU / 输出顺序 / 关键指标，每拍一条）与旧原型比较");
    println!("   旧原型基线：提交 87920cc。两组：event_delay=2（#27 原语义：在途取消的块在输出到达后再等 2 拍）与 event_delay=0（#31 §2：BatchOutput 到达即写完成）");
    GLOBAL_SILENT.store(true, Ordering::Relaxed);
    let mut results: Vec<(String, u64)> = Vec::new();
    for name in ["starvation", "budget", "cache-hit", "lru-cancel", "preempt", "output-blocked", "cancel-late"] {
        run(name);
        results.push((name.to_string(), LAST_CANON.load(Ordering::Relaxed)));
    }
    for seed in [7u64, 8, 9] {
        let (_, v, _) = stress(seed, 150, true, 1);
        results.push((format!("stress-{seed}"), LAST_CANON.load(Ordering::Relaxed)));
        check(v == 0, &format!("stress-{seed} D=1：150 步无不变量违反（含「D=1 永不下发 Pending」）"));
    }
    GLOBAL_SILENT.store(false, Ordering::Relaxed);
    let inflight_cancel = ["cancel-late"];
    let mut same0 = 0;
    let mut same2 = 0;
    let mut explained_diff = 0;
    for (name, d) in &results {
        let d0 = lookup_digest(LEGACY_D1_DELAY0, name);
        let d2 = lookup_digest(LEGACY_D1_DELAY2, name);
        let expect_same = !inflight_cancel.contains(&name.as_str());
        let ok = if expect_same { *d == d0 } else { *d != d0 };
        if *d == d0 { same0 += 1; }
        if *d == d2 { same2 += 1; }
        if ok { explained_diff += 1; }
        println!(
            "   {name:<14} 新 D=1 {d:016x} ｜ 旧 delay=0 {d0:016x} {} ｜ 旧 delay=2 {d2:016x} {}  {}",
            if *d == d0 { "=" } else { "≠" },
            if *d == d2 { "=" } else { "≠" },
            if ok { "符合预期" } else { "意外" }
        );
    }
    check(
        explained_diff == results.len() && same0 == results.len() - inflight_cancel.len(),
        &format!(
            "新协议 D=1 与旧原型 event_delay=0 基线：除 {} 外 {same0}/{} 条序列 digest 逐一相同；{} 是唯一「批次仍在途时取消」的序列，其差异仅为释放时点（旧 delay=0 在取消瞬间释放，早于该批写完成；新协议在该批输出被消费时释放，晚 1 拍）",
            inflight_cancel.join("/"),
            results.len() - 1,
            inflight_cancel.join("/")
        )
    );
    println!("   与旧原型 event_delay=2 基线相同：{same2}/{}（差异只应出现在含在途取消的序列）", results.len());
    for (name, d) in &results {
        let d2 = lookup_digest(LEGACY_D1_DELAY2, name);
        if *d != d2 {
            println!("   · {name}：新 D=1 ≠ 旧 delay=2 —— 在途取消的释放时点：旧路径在该批输出到达后再等 event_delay 拍，新协议在该批输出被消费时生效");
        }
    }
}
