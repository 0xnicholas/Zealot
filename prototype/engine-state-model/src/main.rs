//! 一次性原型（Zealot wayfinder #27）—— 不是生产代码，永不合并。
//!
//! 问题：#22 冻结的调度与 KV Cache 语义在交错请求下是否自洽？
//! 连续批处理、Chunked Prefill、重算型抢占、取消、Prefix Cache、Block 回收、OutputBlocked。
//! 只验证硬件无关状态语义；不验证设备 kernel、真实显存或性能。
//!
//! 运行：
//!   cargo run                         # 自由操作（REPL）：admit / step / cancel / hold / read / show …
//!   cargo run -- --scenario <name>    # 引导走查：starvation budget cache-hit lru-cancel preempt
//!                                     #                output-blocked cancel-late kv-short repro
//!   cargo run -- --all                # 全部场景
//!   cargo run -- --stress <seed> <ticks>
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
            eprintln!("未知场景 {name}；可选：{}", scenarios::SCENARIOS.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", "));
            std::process::exit(2);
        }
        return;
    }
    if args.iter().any(|a| a == "--all") {
        scenarios::all();
        return;
    }
    if let Some(i) = args.iter().position(|a| a == "--digests") {
        let d = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(2);
        model::EVENT_DELAY_OVERRIDE.store(d, std::sync::atomic::Ordering::Relaxed);
        sim::GLOBAL_SILENT.store(true, std::sync::atomic::Ordering::Relaxed);
        println!("canonical digests（event_delay = {d}）");
        for name in ["starvation", "budget", "cache-hit", "lru-cancel", "preempt", "output-blocked", "cancel-late"] {
            scenarios::run(name);
            println!("  {name:<14} {:016x}", scenarios::LAST_CANON.load(std::sync::atomic::Ordering::Relaxed));
        }
        for seed in [7u64, 8, 9] {
            scenarios::stress(seed, 150, true);
            println!("  stress-{seed:<7} {:016x}", scenarios::LAST_CANON.load(std::sync::atomic::Ordering::Relaxed));
        }
        return;
    }
    if let Some(i) = args.iter().position(|a| a == "--stress") {
        let seed = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(7);
        let ticks = args.get(i + 2).and_then(|s| s.parse().ok()).unwrap_or(200);
        let (d, v, _) = scenarios::stress(seed, ticks, false);
        println!("digest {d:016x}，不变量违反 {v}");
        return;
    }
    repl();
}

fn help() {
    println!(
        "\
命令：
  admit <prompt_len> <max_new> [shared_prefix]   接入请求（共享前缀的 Token 与其他请求相同）
  same <id> [max_new]                            接入与某请求完全相同的 prompt
  step [n]                                       推进 n 个调度步（默认 1），每步打印完整状态
  cancel <id>                                    取消（代际失效；在途块 Retiring）
  hold <id>                                      客户端停止读取（触发 OutputBlocked）
  read <id> [n]                                  客户端读走 n 个 Token（默认全部），解除 hold
  window <id> <n>                                设置输出窗口
  show                                           打印当前状态表
  metrics                                        打印累计指标
  cfg <field> <value>                            修改配置并重置（block_size num_blocks token_budget
                                                 prefill_sub_budget max_active max_waiting kv_watermark
                                                 cache_capacity output_timeout_ticks event_delay）
  scenario <name> | scenarios                    运行引导走查 / 列出场景
  reset                                          重置（保留配置）
  help | quit
"
    );
}

fn repl() {
    println!("Zealot 原型 · Engine Core 调度与 KV Cache 状态模型（wayfinder #27，一次性）");
    println!("问题：#22 冻结的调度与 KV Cache 语义在交错请求下是否自洽？输入 help 查看命令。");
    println!("默认配置：block 16 Token / 12 块 / 总预算 64 / Prefill 子预算 32 / 活跃 4 / LRU 4 / event_delay 2");
    let mut cfg = Config::default();
    let mut sim = Sim::new(cfg.clone());
    let stdin = io::stdin();
    loop {
        print!("\nzealot[{}]> ", sim.eng.now);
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
        let rid = |i: usize| num(i).map(|x| x as model::ReqId);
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
            "show" => sim.show(),
            "metrics" => println!("{}", sim.metrics_line()),
            "scenario" => {
                if let Some(name) = toks.get(1) {
                    if !scenarios::run(name) {
                        println!("未知场景；可选：{}", scenarios::SCENARIOS.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", "));
                    }
                }
            }
            "scenarios" => {
                for (n, d) in scenarios::SCENARIOS {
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
                        "event_delay" => cfg.event_delay = u as u64,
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
