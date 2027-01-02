//! 一次性原型（Zealot wayfinder #27 → #41）—— 不是生产代码，永不合并。
//!
//! #27 问题：#22 冻结的调度与 KV Cache 语义在交错请求下是否自洽？（单批在途）
//! #41 问题：#31 冻结的多批在途协议（D ∈ {1, 2}：占位 Token、投影状态调度、异步输出代际、
//!         after_batch 延迟释放）在交错事件下是否自洽？
//! 只验证硬件无关协议与状态语义；不验证设备 kernel、真实显存或性能。
//!
//! 运行：
//!   cargo run                         # 自由操作（REPL）：admit / step / cancel / hold / read / delay / fault / show …
//!   cargo run -- --scenario <name>    # 引导走查：#27 九个（D=1 回归）+ #41 七个（overlap pending-chain
//!                                     #   deferred-release preempt-inflight overflow order d1-equivalence）
//!   cargo run -- --all                # 全部场景
//!   cargo run -- --stress <seed> <ticks> [D]
//!   cargo run -- --digests            # D=1 规范化 digest（与 d1-equivalence 中记录的旧原型基线比较）
//!
//! 取舍：原型技能的逻辑分支默认产出单文件 HTML；本票要求为 Rust Crate/Trait 提供证据并
//! 跑压力场景，因此做成零依赖 Rust 命令行（REPL = 自由操作，scenario = 引导走查）。

mod model;
mod scenarios;
mod sim;

use model::Config;
use sim::Sim;
use std::io::{self, BufRead, Write};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(i) = args.iter().position(|a| a == "--scenario") {
        let name = args.get(i + 1).cloned().unwrap_or_default();
        if !scenarios::run(&name) {
            eprintln!(
                "未知场景 {name}；可选：{}",
                scenarios::LEGACY_SCENARIOS
                    .iter()
                    .chain(scenarios::D2_SCENARIOS.iter())
                    .map(|(n, _)| *n)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            std::process::exit(2);
        }
        return;
    }
    if args.iter().any(|a| a == "--all") {
        scenarios::all();
        return;
    }
    if let Some(i) = args.iter().position(|a| a == "--stress") {
        let seed = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(7);
        let ticks = args.get(i + 2).and_then(|s| s.parse().ok()).unwrap_or(200);
        let depth = args.get(i + 3).and_then(|s| s.parse().ok()).unwrap_or(1);
        let (d, v, m) = scenarios::stress(seed, ticks, false, depth);
        println!("digest {d:016x}，不变量违反 {v}，D={depth}，批 {}，占位 {}，延迟释放 {} / 确认 {}", m.batches, m.placeholder_tokens, m.deferred_releases, m.blocks_released);
        return;
    }
    if args.iter().any(|a| a == "--digests") {
        sim::GLOBAL_SILENT.store(true, std::sync::atomic::Ordering::Relaxed);
        println!("canonical digests（D=1）");
        for name in ["starvation", "budget", "cache-hit", "lru-cancel", "preempt", "output-blocked", "cancel-late"] {
            scenarios::run(name);
            println!("  {name:<14} {:016x}", scenarios::LAST_CANON.load(std::sync::atomic::Ordering::Relaxed));
        }
        for seed in [7u64, 8, 9] {
            scenarios::stress(seed, 150, true, 1);
            println!("  stress-{seed:<7} {:016x}", scenarios::LAST_CANON.load(std::sync::atomic::Ordering::Relaxed));
        }
        return;
    }
    repl();
}

fn help() {
    println!(
        "\
命令：
  admit <prompt_len> <max_new> [shared_prefix]        接入请求（共享前缀的 Token 与其他请求相同）
  eos <prompt_len> <max_new> <eos_pos>                  接入在第 eos_pos 个输出采样出停止 Token 的请求
  same <id> [max_new]                                   接入与某请求完全相同的 prompt
  step [n]                                              推进 n 个调度步（默认 1），每步打印完整状态
  cancel <id>                                           取消（代际失效；有在途引用则 after_batch 延迟释放）
  hold <id>                                             客户端停止读取（触发 OutputBlocked）
  read <id> [n]                                         客户端读走 n 个 Token（默认全部），解除 hold
  window <id> <n>                                       设置输出窗口
  delay <n>...                                          设置接下来各批的延迟（tick），用尽后回到 1
  fault <ooo|dup|drop>                                  注入 Worker 故障：乱序上报 / 重复上报 / 丢弃采样结果
  show | metrics | inflight                             打印状态表 / 指标 / 在途批次
  cfg <field> <value>                                   修改配置并重置（block_size num_blocks token_budget
                                                        prefill_sub_budget max_active max_waiting kv_watermark
                                                        cache_capacity output_timeout_ticks max_inflight_batches）
  scenario <name> | scenarios                           运行引导走查 / 列出场景
  reset                                                 重置（保留配置）
  help | quit
"
    );
}

fn repl() {
    println!("Zealot 原型 · Engine Core 多批在途协议状态模型（wayfinder #27 → #41，一次性）");
    println!("问题：#31 冻结的 D ∈ {{1,2}} 协议（占位 Token / 投影状态 / after_batch 释放）在交错事件下是否自洽？输入 help 查看命令。");
    println!("默认配置：D=1 / block 16 Token / 12 块 / 总预算 64 / 子预算 32 / 活跃 4 / LRU 4（cfg max_inflight_batches 2 切换深度）");
    let mut cfg = Config::default();
    let mut sim = Sim::new(cfg.clone());
    let stdin = io::stdin();
    loop {
        print!("\nzealot[{} D={} 在途{}]> ", sim.eng.now, sim.eng.cfg.max_inflight_batches, sim.eng.inflight_count());
        let _ = io::stdout().flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        let num = |i: usize| -> Option<usize> { toks.get(i).and_then(|s| s.parse().ok()) };
        let rid = |i: usize| -> Option<model::ReqId> { num(i).map(|x| x as model::ReqId) };
        match toks[0] {
            "help" | "h" | "?" => help(),
            "quit" | "q" | "exit" => break,
            "admit" => {
                if let (Some(len), Some(max_new)) = (num(1), num(2)) {
                    sim.admit(len, max_new, num(3).unwrap_or(0));
                } else {
                    println!("用法：admit <prompt_len> <max_new> [shared_prefix]");
                }
            }
            "eos" => {
                if let (Some(len), Some(max_new), Some(pos)) = (num(1), num(2), num(3)) {
                    sim.admit_eos(len, max_new, pos);
                } else {
                    println!("用法：eos <prompt_len> <max_new> <eos_pos>");
                }
            }
            "same" => {
                if let Some(id) = rid(1) {
                    sim.admit_same(id, num(2).unwrap_or(8));
                }
            }
            "step" => {
                let n = num(1).unwrap_or(1);
                if n > 1 {
                    sim.quiet = true;
                }
                sim.steps(n);
                sim.quiet = false;
                if n > 1 {
                    sim.show();
                }
            }
            "cancel" => {
                if let Some(id) = rid(1) {
                    sim.cancel(id, "user");
                    sim.show();
                }
            }
            "hold" => {
                if let Some(id) = rid(1) {
                    sim.hold(id);
                }
            }
            "read" => {
                if let Some(id) = rid(1) {
                    sim.read(id, num(2).unwrap_or(usize::MAX));
                    sim.show();
                }
            }
            "window" => {
                if let (Some(id), Some(w)) = (rid(1), num(2)) {
                    sim.set_window(id, w);
                    println!("窗口已设置");
                }
            }
            "delay" => {
                let ds: Vec<u64> = toks[1..].iter().filter_map(|s| s.parse().ok()).collect();
                if ds.is_empty() {
                    println!("用法：delay <n>...");
                } else {
                    sim.set_delays(&ds);
                }
            }
            "fault" => {
                match toks.get(1).and_then(|s| sim::Fault::parse(s)) {
                    Some(f) => sim.inject_fault(f),
                    None => println!("用法：fault <ooo|dup|drop>"),
                }
            }
            "show" => sim.show(),
            "metrics" => println!("{}", sim.metrics_line()),
            "inflight" => {
                for b in &sim.eng.inflight {
                    let items: Vec<String> = b.items.iter().map(|i| i.label()).collect();
                    println!("  b#{}: {}", b.id, items.join(", "));
                }
                for p in &sim.eng.pending_releases {
                    println!("  待生效释放 #{} (gen {}) after_batch=#{} 块 {:?}", p.req, p.gen, p.after_batch, p.blocks.iter().map(|(b, _)| b).collect::<Vec<_>>());
                }
                println!("  未确认 ReleaseBlocks：{:?}；Worker：{:?}（Poisoned={:?}）", sim.eng.outstanding, sim.worker.inflight_ids(), sim.worker.poisoned);
            }
            "scenario" => {
                if let Some(name) = toks.get(1) {
                    if !scenarios::run(name) {
                        println!(
                            "未知场景；可选：{}",
                            scenarios::LEGACY_SCENARIOS.iter().chain(scenarios::D2_SCENARIOS.iter()).map(|(n, _)| *n).collect::<Vec<_>>().join(", ")
                        );
                    }
                }
            }
            "scenarios" => {
                for (n, d) in scenarios::LEGACY_SCENARIOS {
                    println!("  {n:<14} {d}");
                }
                for (n, d) in scenarios::D2_SCENARIOS {
                    println!("  {n:<14} {d}");
                }
            }
            "reset" => {
                sim = Sim::new(cfg.clone());
                println!("已重置");
            }
            "cfg" => {
                if let (Some(k), Some(v)) = (toks.get(1), toks.get(2)) {
                    let f = v.parse::<f64>().unwrap_or(f64::NAN);
                    let u = f as usize;
                    match *k {
                        "block_size" => cfg.block_size = u,
                        "num_blocks" => cfg.num_blocks = u,
                        "token_budget" => cfg.token_budget = u,
                        "prefill_sub_budget" => cfg.prefill_sub_budget = u,
                        "max_active" => cfg.max_active = u,
                        "max_waiting" => cfg.max_waiting = u,
                        "kv_watermark" => cfg.kv_watermark = f as f32,
                        "cache_capacity" => cfg.cache_capacity = u,
                        "output_timeout_ticks" => cfg.output_timeout_ticks = u,
                        "max_inflight_batches" => cfg.max_inflight_batches = u,
                        _ => println!("未知配置项 {k}"),
                    }
                    match Sim::try_new(cfg.clone()) {
                        Ok(s) => {
                            sim = s;
                            println!("配置已更新并重置：{k} = {v}");
                        }
                        Err(e) => println!("拒绝启动：{e}（配置保持不变）"),
                    }
                }
            }
            _ => println!("未知命令 {0}，help 查看命令", toks[0]),
        }
    }
}
