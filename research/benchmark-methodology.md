# 候选性能数字溯源核验与可复现 CUDA Benchmark 方法

- 票据：[Zealot #17 核验候选性能数字并定义可复现 Benchmark 方法](https://github.com/0xnicholas/Zealot/issues/17)
- 关联地图：[Zealot #12](https://github.com/0xnicholas/Zealot/issues/12)（本研究不修改地图正文）
- 研究分支：`research/benchmark-methodology`
- 研究日期：2026-12-24
- 术语对齐：遵循 `GLOSSARY.md` 中「性能基线」「性能验收矩阵」「全面提升」「参考环境」「无损解码」的定义。vLLM 是 CUDA 硬性能基线；mistral.rs 是 Rust 工程辅助对照，不是 vLLM 的替代基线，也不因此成为 Zealot 的上游基线。

## 证据分级与实测边界

- **[官方文档/源码]**：引擎官方文档、官方仓库固定 commit/tag 文件、官方模型卡与 `config.json`、GitHub 官方 API 返回的元数据。
- **[已核验的一手测量报告]**：发布方仓库内附带命令、硬件、版本与原始数据的基准报告（仅证明该报告自身，不外推到其他硬件/模型）。
- **[推断]**：基于上述事实的算术推导或工程判断，未经 GPU 实测。
- **[未证实]**：未找到可核实一手出处，或现有证据不足以确认/排除。

本研究在未配备 CUDA 参考环境的 macOS 研究机上完成，**未执行任何 GPU 推理实测**。文中所有性能数值引用均指名出处与测量条件；建议的参考环境与 SLO 数值属于**方法提案**，需由 [#25](https://github.com/0xnicholas/Zealot/issues/25) 落地环境、[#26](https://github.com/0xnicholas/Zealot/issues/26) 实测后，再由 [#23](https://github.com/0xnicholas/Zealot/issues/23) 冻结为验收矩阵。

---

## 结论摘要（TL;DR）

1. **四个候选硬目标均无已证实的一手来源，且不能构成同一组测量条件下的结果** [未证实 + 推断]：
   - 在 GitHub Issues、GitHub 代码（含 Markdown 限定）与公开 Web 搜索中，未找到任何官方文档、论文、模型卡或引擎基准报告同时或分别给出「8K Prefill 1940 TPS（+63%）」「TTFT 200→153 ms」「单流代码解码 74.1 TPS（+21%）」「8 并发原始批处理 215.7 TPS」这组测量结论。精确字符串 `"215.7"` 与 `"153ms"` 的 GitHub Issues 搜索在 Zealot 仓库内仅命中本票据 #17（`"153ms"` 另有少量无关 issue）。
   - 它们最早可见的书面载体是地图 #12 正文本身；仓库 `origin/main` 仅有 `LICENSE`（初始提交 `d55c438`），`AGENTS.md` / `GLOSSARY.md` 在主工作区为未跟踪文件，早期 `.scratch/` Markdown 票据已不存在，因此**规划阶段的原始推导记录已不可考**。
   - 数字之间存在明显的**口径冲突**（详见 §1.3）：若 1940 TPS 指 8K（8192 token）单请求 prefill 吞吐，则单请求 prefill 计算耗时约 **4.22 s**；而 TTFT 200→153 ms 若对应同一未命中缓存的 8K 输入，则隐含 prefill 处理速率须达到 **40,960→53,542 tok/s**（相差 21–27.6 倍）。两组数字只有在「完全不同输入长度/并发/缓存口径」或「纯规划估计/拼接转述」下才能并存。
2. **四个数字连同其隐含基线与提升百分比，全部必须在锁定的 CUDA 参考环境中重建，一个也不能继承为硬门槛**：
   - 隐含基线分别为 Prefill ≈ 1190.2 TPS（1940/1.63）、TTFT 200 ms、解码 ≈ 61.24 TPS（74.1/1.21）；它们的模型、精度、GPU 型号与卡数、并发、输入输出长度、分位数口径全部缺失。
   - 地图正文写 `TTFT 200→153ms（-23%）`，而精确降幅是 `(200-153)/200 = 23.5%`；`+63%` 与 `+21%` 的未取整基线也已丢失。这类取整值只能当**待证伪的候选假设**，不能当实测基线。
3. **mistral.rs v0.9.5 不能作为目标模型 DeepSeek-V4.1-Flash 的运行基线** [官方文档/源码]：
   - mistral.rs 官方支持模型表只列出 DeepSeek-V2（`DeepseekV2ForCausalLM`）与 DeepSeek-V3/R1（`DeepseekV3ForCausalLM`），**没有** `DeepseekV41ForCausalLM`（DeepSeek-V4.1-Flash 的架构名）。官方页面明确要求不在列表中的架构须先请求模型支持。
   - 因此目标模型的 vLLM 硬基线照常建立；mistral.rs v0.9.5 仅在同机**辅助夹具模型**（本报告指定 `Qwen/Qwen3-8B` BF16 固定 revision）上做 Rust 工程辅助对照。夹具模型的数字**不得**充当 DeepSeek-V4.1-Flash 的性能基线。
4. **目标模型物理上无法在单张 CUDA GPU 上运行，参考环境必须是多卡单机单实例** [官方文档/源码 + 推断]：
   - checkpoint 张量总字节 510.29 GB，其中非 Engram 权重及 scale 约 307.53 GB，超过任何单张数据中心 HBM（H200 141 GB / B200 180 GB）。
   - 建议首轮锁定的 CUDA 参考环境为：**同一 NVLink 域内 4×NVIDIA H200 SXM 141GB，`tensor_parallel_size=4`，单个 `vllm serve` 进程、单个 OpenAI 端点**，与 vLLM 官方配方 H200 `single_node_tp` 配置（TP4 + Engram CPU offload）一致。Zealot 被测时也必须以同样的单实例、单端点形态对比；禁止拿「2×TP4 副本」或「P/D 分离多引擎集群」的吞吐去对比单引擎。
5. **统一以客户端 HTTP 流式测量作为跨引擎主口径**，引擎 `/metrics` Prometheus 指标作诊断与吞吐交叉核对：
   - vLLM 官方文档明确 `TTFT` 为发送请求到收到首个流式输出，`TPOT=(E2E-TTFT)/(N_out-1)` 每请求一次再聚合，`ITL` 为相邻流式输出间隔并跨请求汇总样本；投机解码一次输出多个 token 时 ITL 与 TPOT 会分离，必须同时报告。
   - `mistralrs bench` 与 `vllm bench serve` 测量层级不同（前者离线内部计时、默认仅 1 warmup + 3 iterations；后者在线 HTTP 客户端计时）。跨引擎主对比必须让**同一个 vLLM v0.35.0 `vllm bench serve` 客户端**（或与其计时逻辑完全一致的 Zealot 基准工具）分别打 vLLM 和 mistral.rs 的 OpenAI 兼容端点。

---

## 1. 候选性能数字溯源与口径核验

### 1.1 已执行的检索范围与覆盖度

| 检索通道 | 查询与对象 | 结果 | 覆盖度说明 |
| --- | --- | --- | --- |
| GitHub Issues API | `search/issues`：`"215.7"`、`"153ms"`、`"74.1" "decode"`、`"200" "153" "TTFT"`、`"1940" "prefill"` | `"215.7"` 在 Zealot 内仅命中 #17；`"153ms"` 在 Zealot 内仅命中 #17，其余为毫秒时间戳等无关字符串；其余命中均为编号恰为 1940 或含数值列表的无关 PR/issue | 全 GitHub 公开 issue 索引 |
| GitHub Code Search API | `"1940" "215.7"`、`"215.7"`、`"74.1" mistral.rs`、`"215.7" mistral.rs`、`"1940" mistral.rs`、`"74.1" decode vllm` 等 | 无 LLM 基准命中组合。限定 `language:Markdown` 后，`"1940" "74.1"` 与 `"1940" "215.7" "74.1"` 仅命中经济计量数据集（如 `andrea-luciani/bimets`）、法律/变更日志等非推理文档；其余为代理 IP 列表与随机数/地学/测序数据文件 | 仅索引各仓库默认分支 HEAD，不覆盖历史 commit、未索引分支、图片表格、PDF 或非公开材料 |
| mistral.rs 官方仓库文件 | 固定读取 `master`（HEAD `3de766de0d2742f8362eef532d76f2be354bf9aa`）的 `README.md` 与完整 `releases/v0.8.2/report.md`；另下载了 362 个文本候选中的 42 个保存到本地逐一正则匹配 | `README.md` 与 `v0.8.2/report.md` 中均**不含** `1940`、`215.7`、`74.1`；部分已保存文件中也无 `200→153` TTFT 或 `+63%`/`+21%` 提升数字 | **未穷举**：362 个目标文本文件中仅 42 个在网络超时/限流前成功落盘；mistral.rs 历史 tag/历史 commit 中的旧 README 表格未完成全历史穷举 |
| DeepSeek-V4.1-Flash 官方模型卡 | `-1214` @ `1589ebaad349c28fa53ee02584ff0b48c1728522` 与初始版 @ `314113f8a7dadb388215396ba5fbee2c610a04d6` 的 `README.md` | 模型卡只有质量/agentic benchmark 表。初始版出现 `74.1` 的地方是 **MMLU-Pro (EM) = 74.1**（准确率分数），**不是解码 TPS**；未见 1940 TPS、215.7 TPS 或 200→153 ms TTFT | 两个核心 checkpoint 的模型卡正文 |
| DeepInfer 官方 README | `deepseek-ai/DeepInfer` README（2026-12-24 读取） | README 性能部分为 SM100 / Ascend 950 的 Pareto 曲线图，且明确 **SM100 基准 Prefill 用 4 GPU、Decode 用 64 GPU**，Ascend 950 用 8 NPU prefill / 64 NPU decode。正文未给出上述四个数字 | 与地图「单机单卡/单节点在线 Serving」口径不一致 |
| vLLM / NVIDIA 官方配方实测页 | [NVIDIA Dynamo DeepSeek-V4.1-Flash 配方](https://docs.nvidia.com/dynamo/dev/recipes/deepseek-v4-1-flash)；[vLLM 官方配方 YAML](https://github.com/vllm-project/recipes/blob/d1cfd498cc2fc8c82a85fea438bbae15472df154/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml) | Dynamo 页面有 TTFT P50 `135.12–286.75 ms`、单用户输出 P50 `50.63–82.12 tok/s`、H200 聚合 TTFT P50 `153.68 ms`，以及一处「disaggregated serving delivers **21%** more output tok/s/GPU」。**这些是 64K 输入/400 输出、并发 56–184 下的集群测量，不是候选数字的出处**：153.68 ms 是 H200 高并发 P50 TTFT 而非 200→153 优化前后对比，21% 是系统输出 tok/s/GPU 差异而非单流代码解码 +21% | 已逐表核对 |
| 公开 Web 搜索 | `"1940" "TPS" prefill "63%"`、`"215.7" TPS LLM`、`"74.1" TPS decode LLM`、`"153ms" "200ms" TTFT`、`"74.1" "21%" decode` 等 | 无匹配来源。`"215.7"` 在推理语境仅见于无关社区结果（如双 3090 NVFP4 Qwen3.6-27B 长上下文 decode `168.0 / 215.7`、他人单次采样列表中的一次 215.7 tok/s），均非「8 并发原始批处理」口径 | 通用网页索引 |

**仍需保留的不确定性（明确未解决）**：
- 候选数字可能来自未被搜索引擎索引的私有会话、内部演示幻灯片截图、视频口播、付费报告或已删除网页；这些渠道本研究无法证伪其存在，只能确认**在公开官方一手资料与 GitHub 索引中没有可复核出处**。
- mistral.rs 全 git 历史与其他引擎（SGLang、TensorRT-LLM、llama.cpp、Candle 等）的历史 commit 未做全量 `git log -S` 穷举。不过下文 §1.3 的算术矛盾表明：即便某个数字曾单独出现在某次跑分里，**它们也不是同一环境、同一负载下可同时成立的一组指标**。

### 1.2 逐项候选数字的口径缺口与近似反推

| 候选数字（地图 #12 原文） | 若按字面成立，隐含基线与算术 [推断] | 缺失/歧义的测量口径 | 已排除或易混淆的相近数字 |
| --- | --- | --- | --- |
| **Prefill 8K 1940 TPS（+63%）** | 基线 = 1940 / 1.63 ≈ **1190.2 TPS**（若基线取 1190，则 1190×1.63=1939.7）。若 1940 为单序列 prefill token 速率，8192/1940 ≈ **4.223 s** prefill 计算时间 | (a) TPS 分子是 `8192/单次prefill耗时` 还是 `并发×8192/总窗口时间`（后者是含并发聚合的系统吞吐）？(b) 分母是否含排队、tokenize、HTTP、采样与首 token detokenize？(c) 是否开启 Prefix Cache（命中后 prefill 计算量骤降，TPS 虚高）？(d) Chunked Prefill 的块大小与并发数？(e) 硬件与精度完全未知 | mistral.rs v0.8.2 报告中 8192 prompt 的 prefill 吞吐在 GB10 BF16 约 6667.5 TPS、B200 BF16 58656.6 TPS、H100 Q4 8192 约 30229.6 TPS，均非 1940；单序列 1940 TPS 也可能只是某台小模型或低端 GPU 上的一次数值 |
| **TTFT 200→153 ms** | 200→153 的精确变化为 **-23.5%**（地图四舍五入写 -23%）。若 TTFT 纯由 8K prefill 构成（忽略 HTTP/排队/tokenize），则 8K 对应 prefill 速率从 8192/0.2=**40,960 TPS** 提升到 8192/0.153≈**53,542 TPS** | (a) 输入长度多少？（若是短输入如 128/512/1024 token，则与 8K Prefill 根本不是同一负载，必须分开写）(b) 报的是 mean、P50、P95 还是 P99？(c) 并发与到达模式（离线单请求循环 vs 在线并发流）？(d) Prefix Cache / KV offload / P-D 分离状态？(e) 客户端流式首 token 还是引擎内部 `scheduled→first_token`（见 mistral.rs v0.8.2 报告脚本：`metrics.first_token_ts - metrics.scheduled_ts`，它**排除了排队时间**）？ | Dynamo 官方页 H200 聚合 64K/400、并发 56 的 TTFT P50 为 153.68 ms（同页并发 168 的 B200 为 178.66 ms、GB200 为 286.75 ms）——只是数值接近 153，工况完全不同 |
| **单流无损代码解码 74.1 TPS（+21%）** | 基线 = 74.1 / 1.21 ≈ **61.24 TPS**（61.2×1.21=74.052，四舍五入即 74.1，说明原数很可能由约 61.2 与 +21% 相乘或对应两组一位小数读数） | (a) 「单流」是 `concurrency=1` 串行请求，还是高并发系统中的「每用户速度（per-user tok/s）」？两者相差可达数倍（Dynamo 表中系统每 GPU 输出 tok/s 与用户 tok/s 不同口径）。(b) 解码上下文深度（初始 prompt 长度 + 已生成位置）——74.1 TPS 在 depth=128 与 depth=32K 下完全不同。(c) **是否开启投机解码**（DSpark / MTP）及草稿长度、接受长度、采样温度？随机 token prompt 测出的投机接受率与真实代码 prompt 截然不同。(d) 分子分母：`OSL/(t_last-t_first)` 还是 `(OSL-1)/(t_last-t_first)`（vLLM 官方与 mistral.rs v0.8.2 脚本均采用 `(generated-1)`，首 token 不计入 decode）。(e)「无损」的正确性门禁标准未定义 | DeepSeek-V4.1-Flash 模型卡 `74.1` 为 MMLU-Pro 准确率；mistral.rs v0.8.2 报告 Gemma 4 26B Q4 GB10 decode 在 63–71.1 TPS 区间（未达 74.1） |
| **8 并发原始批处理 215.7 TPS** | 若 215.7 为 8 路聚合输出吞吐，平均每流 **26.96 tok/s**；若 215.7 是单流速度，则 8 路聚合为 1725.6 TPS，两种读法相差 8 倍 | (a)「原始批处理」中文含义不明：指**静态/离线批处理（static batch，`llm.generate` 一次提交 8 条，等整批完成）**，还是**在线连续批处理下的 `--max-concurrency 8` 闭环**？或指「原始（未优化）版本在 batch=8」？(b) 吞吐是 output tok/s、total tok/s（含 prompt）还是 req/s？(c) 输入输出长度与 EOS 策略（自然停止长度不齐会让静态批尾空转）？(d) 测量窗口是稳态还是含 ramp-up/drain 的整轮墙钟时间 | 公开索引中 `215.7` 与 8 并发 LLM 原始批处理无匹配组合；`club-3090` 的 `215.7 decode TPS` 是双 3090 TP2 NVFP4 特定上下文 decode 读数，非本口径 |

### 1.3 内部一致性检验：四个数字不能来自同一组 8K 单请求测量

由字面关系直接推导（`[推断]`，算术核对）：

1. 若 `8K Prefill = 1940 TPS` 是单序列非缓存 8K prefill 吞吐，则每个 8K 序列仅 prefill 就要约 **4.22 s**。
2. 同一模型同一硬件若对同一 8K 非缓存输入报告 `TTFT = 200 ms`（甚至 153 ms），则 prefill 阶段有效吞吐必须达到 `8192 / 0.2 = 40,960 TPS`（或 `8192 / 0.153 = 53,542 TPS`），是 1940 TPS 的 **21.1 倍（或 27.6 倍）**。即便扣除排队与 HTTP 开销也无法弥合一个数量级以上的差距。
3. 唯一不矛盾的解释是：它们要么来自**不同输入长度/并发/缓存策略的不同实验**（例如 TTFT 是短输入小并发指标，1940 TPS 是多并发聚合 prefill 吞吐），要么是在规划阶段由不同材料/估计拼接而成。无论哪种情况，**把四个数字并列写成同一参考环境下的候选硬目标都会误导后续验收**。

### 1.4 现成第三方报告为什么不能直接充当 Zealot 基线

以已完整读取的 [mistral.rs v0.8.2 report](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/releases/v0.8.2/report.md) 为一手反面教材，它本身的可复核性远高于普通博客，但仍不满足 Zealot 的「性能基线」定义：

- **模型与硬件不同**：测的是 `google/gemma-4-E4B-it` 与 `google/gemma-4-26B-A4B-it`，硬件是 GB10、B200、H100 SXM（单卡），不是 DeepSeek-V4.1-Flash 多卡 TP。
- **对比双方非同期同状态重跑**：报告原文明确写明 GB10/B200 的 mistral.rs 行在 2026-06-01 因 KV-sharing 正确性修复而重跑，但 **vLLM 对比行沿用 2026-05-31 旧 sweep 未重跑**；H100 vLLM 行也是直接复制的旧结果。
- **计时口径离线且排除排队**：其 vLLM 脚本用离线 `LLM.generate` 单请求循环，`prefill = first_token_ts - scheduled_ts`（从引擎调度开始算，不含请求在 waiting 队列的排队时间），`decode_tps = (generated - 1) / (last_token_ts - first_token_ts)`，每点仅 `warmup=1, iterations=3`，且 prefill 测速用 `output_len=1`、decode 用 256 token 的平均 6 个长度点。
- **分支与 release 不完全等同**：该报告 mistral.rs 行跑在分支 `cuda_graphs_v1`（commit `8b49f963...`），对照 vLLM 为 `0.21.0`（commit `73dd2f33...`），均不是本报告冻结的版本。

同理，DeepInfer 官方 README 的 Pareto 基准在 SM100 上用 **4 卡 prefill、64 卡 decode**；Dynamo 官方配方用 **2×TP4 或 P/D 分离多引擎 + KV-aware 路由**，并发 56–184，输入 64K。它们都是有价值的工程参照，但按 `GLOSSARY.md`「性能基线」定义，**都不能替代在相同硬件、权重、精度、输入输出分布与并发下本地实测的固定版本 vLLM 基线**。

---

## 2. 锁定的 CUDA 参考环境（提案，待 #25 落地、#23 确认）

> 地图规定「首轮只锁定一套 CUDA 参考环境」。以下参数一经写入环境 manifest 与基线报告即视为冻结；任何一项改变都构成**新的参考环境**，旧基线不得沿用。

### 2.1 硬件与拓扑

| 项目 | 锁定值 | 依据与说明 |
| --- | --- | --- |
| GPU 与数量 | **4× NVIDIA H200 SXM（141 GB HBM3/卡，共 564 GB HBM）** | 官方 vLLM 配方将 H200 标为 `verified`，`single_node_tp` 在 H200 上取 **TP=4**，Engram 表放主机内存（`cpu_offload:true`），驻留权重约 81.2 GiB/GPU、KV 池约 38.5 GiB/GPU（配方注释估算约 20M token KV 容量）。4 卡 TP4 恰好构成**一个**完整引擎副本 |
| 互联与拓扑 | 4 卡位于**同一物理节点、同一 NVSwitch/NVLink 域**；固定物理 GPU UUID（若整机为 8×H200，用 `--gpus` / `CUDA_VISIBLE_DEVICES` 固定索引 0–3，其余 4 卡全程空闲、禁止跑第二个副本或其他负载） | 排除跨节点 RDMA/IB、P/D 分离 KV 传输与多副本负载均衡路由变量，匹配 Zealot 首版单实例 Serving 对比 |
| 并行形态 | **单引擎实例、单 OpenAI HTTP 端点，TP=4，PP=1，DP=1，EP 关闭（或显式固定默认非 EP 配置）** | Dynamo 的 `2×TP4`（8 卡两副本）或 P/D disagg（1 prefill TP4 + 1 decode TP4）是另一种系统形态；如未来要测这些形态，必须单独立项并建立同形态 vLLM 基线 |
| CPU / 内存 | x86_64 主机，内存 ≥ **512 GB（建议 1 TB）**，其中可用于 Engram pinned host offload 的页锁定内存充足；NUMA 与 4 张选定 GPU 亲和性固定（记录 `nvidia-smi topo -m` 与 NUMA node） | Engram FP8 表约 183 GiB（TP4 下每 rank 主机侧约 23.6 GiB pinned DRAM，按配方注释），主机内存不足会直接失败或 swap |
| 时钟 / 功耗 / 散热 | 持久化模式 `persistence-mode=1` 开启；锁定功耗上限并记录瓦特数；SM 时钟策略固定（或全程记录 `nvidia-smi dmon -s pucm` 1s 采样以证明无热降频）；环境温度稳定 | 消除频率漂移与热节流造成的 run 间方差；不得为跑基线临时超频、跑对比时再恢复默认 |
| 软件与系统基线 | 容器内 CUDA / cuBLAS / NCCL / PyTorch / FlashInfer / Triton 版本以 vLLM 官方镜像固定；宿主机 NVIDIA Driver 版本、Linux kernel、CPU governor（`performance`）、透明大页（THP）设置写入 manifest 后锁定 | 不依赖宿主 pip 环境漂移；所有容器内组件版本由镜像 digest 锁定 |

**备选参考环境（不启用则不测；启用即全量重建基线）**：若无法获得 4 卡 H200 同 NVLink 域环境，备选为 **8×H100 80GB SXM 单节点 TP=8**，参数按官方 YAML `h100` 覆盖：`--engram-config '{"cpu_offload":true}' --max-num-batched-tokens 4096 --gpu-memory-utilization 0.92`，环境变量 `VLLM_USE_V2_MODEL_RUNNER=1`、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（配方注释说明 H100 8×80 GB 是官方最小 NVIDIA 节点，且必须把 indexer 的 `[max_num_batched_tokens, max_model_len]` logits buffer 通过 `max-num-batched-tokens=4096` 限制到约 8 GiB，否则无法启动）。**8×H100 TP8 与 4×H200 TP4 是两个不同参考环境，数字不可混用。**

### 2.2 对照引擎版本、容器与镜像 digest

| 组件 | 锁定版本与 commit（已用 GitHub API 核实 tag 指向） | 镜像与构建锁定规则 |
| --- | --- | --- |
| **vLLM（硬基线）** | Release **`v0.35.0`**（发布于 2026-12-08），commit [`4cc0dd4cb95e7cbe783e2532778520cfda95b914`](https://github.com/vllm-project/vllm/tree/4cc0dd4cb95e7cbe783e2532778520cfda95b914) | 官方镜像 `vllm/vllm-openai:v0.35.0`，运行时**必须以 digest 引用**：`vllm/vllm-openai:v0.35.0@sha256:<实测digest>`。本研究未拉取镜像（研究机无 Docker GPU 环境），digest 留作 #25 必填项（获取命令见 §2.6），严禁编造 digest。客户端基准工具也从这个固定镜像内运行 `vllm bench serve`，保证客户端与被测服务端严格同版本 |
| **mistral.rs（Rust 工程辅助对照）** | Release **`v0.9.5`**（发布于 2026-10-19），commit [`465191d0b0a7e2432d327b0de06204ab3f94d3a2`](https://github.com/EricLBuehler/mistral.rs/tree/465191d0b0a7e2432d327b0de06204ab3f94d3a2) | 官方 CUDA 镜像命名规则（[Docker 官方文档](https://docs.mistralrs.dev/guides/deploy/docker/)）为 `ghcr.io/ericlbuehler/mistral.rs:cuda<ver>-sm<cc>-<X.Y.Z>`，Hopper 对应 `sm90`。拟用 `ghcr.io/ericlbuehler/mistral.rs:cuda132-sm90-0.9.5@sha256:<实测digest>`（若 `cuda132` tag 不存在则选该 release 实际发布的最新 `cuda13x-sm90-0.9.5`，解析并记录 digest；也可按 `Dockerfile.cuda` 从固定 commit 构建，`WITH_FEATURES=cuda,cudnn,flash-attn`、`CUDA_COMPUTE_CAP=90`，记录构建上下文 hash）。`cuda13x` 选择一次后写入 manifest 锁定 |
| **统一基准客户端** | 固定使用 **vLLM v0.35.0 镜像内的 `vllm bench serve`**（服务端 mistral.rs 在夹具模型上也用同一客户端打 HTTP） | 客户端容器与两台被测引擎运行在不同 CPU 核集合上（`taskset` / `--cpuset-cpus` 隔离至少 8–16 个物理核给客户端），客户端与本机服务端通过 loopback 通信，禁止跨公网/跨节点发包测亚秒级 TTFT |
| 辅助工具版本 | Prometheus（抓取间隔固定 `1s`）或本地自研 1s `/metrics` 采集器；`nvidia-smi` 随驱动固定；DCGM（若用于 SM/DRAM 利用率旁证）版本记录 | Zealot 自研基准客户端验收前，先用同一组 mock/回放响应验证其 TTFT/TPOT/ITL 计算与 `vllm bench serve --save-detailed` 输出逐请求一致（容差 < 0.5 ms） |

### 2.3 模型 artifact、精度与 tokenizer 锁定

| 项目 | 锁定值 | 依据与注意事项 |
| --- | --- | --- |
| **正式目标模型（用于 vLLM 硬基线与 Zealot 验收）** | **`deepseek-ai/DeepSeek-V4.1-Flash-1017`**，HF commit SHA **`08c8657f02291e11b6f6b63e0e16014f8e748518`**，ModelScope 同名仓库作备用下载源；下载到本地目录 `/models/DeepSeek-V4.1-Flash-1017-08c8657f/` 并以**本地路径**传给所有引擎 | 官方 vLLM 配方 `default` 变体与 DeepInfer 默认下载均指向 `-1017`（[官方 YAML](https://github.com/vllm-project/recipes/blob/d1cfd498cc2fc8c82a85fea438bbae15472df154/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml) 注释明确说明 default 为 2026-10-17 权重更新）。初始版 `-0909` 仅用于复现标注了 `314113f8...` 的旧结果，不混入本基线；最新 `-1214` 若被地图改用，须整套重测。下载后生成全部文件 SHA-256 清单并归档 |
| **模型精度（禁止笼统写“BF16”）** | **checkpoint 原生混合量化精度**：vLLM 官方 YAML 描述为 MXFP4 MoE 专家权重 + MXFP8 分块量化稠密权重（`UE8M0` scale），`config.json` 内 `dtype` 与 `quantization_config` 原样加载，服务端权重 dtype 用 `--dtype auto`（vLLM） | 该 checkpoint **不是纯 FP8 也不是 BF16**，落盘总字节 510.29 GB。KV cache dtype 单独显式锁定（见 §2.4），不能用模型卡宣传的「FP4 KV ~890 B/token」直接假设引擎分配格式 |
| **文本-only 范围与 prompt 编码** | 服务端固定 `--language-model-only`（跳过视觉编码器，仅文本输入）与 `--tokenizer-mode deepseek_v41`；跨引擎请求统一走 **`POST /v1/completions`**（不是 chat template 各自渲染的 `/v1/chat/completions`），输入 prompt 字符串由离线脚本用固定版本 DeepSeek 官方 `encoding/encoding.py` 预渲染并落盘为 JSONL | `deepseek_v41` 的权威 prompt 编码是 `encoding/` Python 代码而非 Jinja chat template；预渲染成纯文本 prompt 走 completions 可彻底消除两侧 chat template / thinking 前缀 / tool parser 差异。所有 prompt 的 token 数用服务端 `usage.prompt_tokens` 复核，误差 >0（对固定长度场景）即判定该次运行无效。注：vLLM v0.35.0 `bench serve` 文档中 `--tokenizer-mode` choices 仅列 `auto,hf,mistral,deepseek_v32`，因此不要在客户端强传 `--tokenizer-mode deepseek_v41`（会被客户端 argparse 拒绝），而由服务端启动参数承担 |
| 采样参数（性能与无损基线主口径） | `temperature=0`（贪心）、`top_p=1.0`、`top_k=-1`（或不传，关闭 top_k 截断差异）、`n=1`、重复/频率惩罚全为 0；请求体统一 `max_tokens=OSL`、`ignore_eos=true`、`stream=true`；客户端 `--ignore-eos` 与 `--extra-body` 对齐 | 贪心解码是「无损解码」最可判定的基准（逐 token 对比目标模型标准自回归输出）。固定长度必须靠 `ignore_eos=true` + `max_tokens` 保证，**不能依赖 `min_tokens`**：mistral.rs OpenAPI 中有 `ignore_eos`（语义为忽略模型 EOS 但仍服从显式 stop 与 token 上限），但**没有 `min_tokens` 字段**，也没有 `cache_salt` 字段（上述三字段检查基于 mistral.rs master `3de766de` 的 `docs/openapi.json`；#26 开跑前必须从运行中的 v0.9.5 实例拉取 `GET /api-doc/openapi.json` 再次确认 `ignore_eos` 存在） |
| **mistral.rs 辅助夹具模型（仅用于 Rust 工程对照，不作目标模型基线）** | **`Qwen/Qwen3-8B`**，精度 **BF16 safetensors（`--dtype bf16`）**，固定 HF commit SHA 由 #25 下载时解析并写入 manifest（模型文件 SHA-256 清单归档）；本地路径传给 `-m` | mistral.rs 官方支持表含 `Qwen3ForCausalLM`。官方 Docker 文档明确提示 `-m` 拉取模型 `main` 分支且无 revision flag，因此**必须预下载精确 revision 并传本地目录路径**。若 #25 源码核验发现 mistral.rs v0.9.5 意外支持 `DeepseekV41ForCausalLM`（本研究在官方支持列表未见到），仍须先在 Dense 夹具上验证客户端流程，再另立「同模型对照」子矩阵 |

### 2.4 服务端启动参数冻结（消除默认值漂移）

官方文档核对到的 vLLM v0.35.0 参数拼写与取值如下。**原则：显式写出每一个影响性能/内存的 flag，绝不依赖「默认值」（vLLM 不同子命令的默认 prefix caching 值就不一致，如 `bench latency` 文档默认 False 而 V1 serving 默认开启）**。

**vLLM 目标模型非投机基线（主对照）**：

```bash
# 在 4×H200 (GPU UUID 固定) 上运行；模型路径为预下载的 -1017 commit 本地快照
vllm serve /models/DeepSeek-V4.1-Flash-1017-08c8657f \
  --served-model-name dsv41-flash-1017-baseline \
  --tokenizer-mode deepseek_v41 \
  --dtype auto \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 1 \
  --engram-config '{"cpu_offload":true}' \
  --language-model-only \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 65536 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --performance-mode balanced \
  --custom-histogram-buckets '{"time_to_first_token":[0.01,0.025,0.05,0.075,0.1,0.153,0.2,0.3,0.5,1,2,5,10],"request_latency":[0.05,0.1,0.2,0.5,1,2,5,10,30,60],"inter_token_latency":[0.005,0.01,0.02,0.03,0.05,0.075,0.1,0.2,0.5,1]}' \
  --host 127.0.0.1 --port 8000 \
  --disable-log-requests
```

参数选择与需要保持一致的细节：

- `--engram-config '{"cpu_offload":true}'`、`--tensor-parallel-size 4`、`--tokenizer-mode deepseek_v41` 直接来自官方 vLLM 配方 H200 `single_node_tp` 覆盖项；`--language-model-only` 来自官方 `text_only` 特性（ Zealot 首版只做文本）。
- `--kv-cache-dtype fp8` 是显式选择（v0.35.0 choices 含 `fp8`、`fp8_ds_mla` 等）。它与官方 YAML H200 段「未显式设置时 runtime default」的做法不同：本方法主动锁定 `fp8` 以避免 `auto` 语义随版本漂移。**Zealot 被测时若只能以另一种 KV dtype 运行（例如 BF16 KV），KV 池大小与注意力带宽都不同，必须先对齐 KV dtype 再比性能，或将 KV dtype 作为显式变量分表报告**；一旦改 KV dtype 就生成独立基线行。
- `--max-model-len 65536`：覆盖本方法最大输入+输出（16384+4096=20480），同时固定 indexer logits buffer 与 KV 池预分配规模。不要用 1M 默认上下文去和小上下文配置混比。
- **投机解码基线**：非投机基线**不传 `--speculative-config`**，并在归档启动日志/配置中确认 `speculative_config` 为 None。
- **DSpark 投机候选组（单独一行配置，绝不与非投机基线混比）**：另起一个服务端实例，追加官方 `spec_decoding` 特性的精确参数：
  `--speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}'`。
  注意 `temperature=0` 贪心与 `draft_sample_method:"probabilistic"` / `rejection_sample_method:"block"` 组合的无损性需按 GLOSSARY「无损解码」单独门禁验证；性能测试同时报告投机指标（vLLM `vllm:spec_decode_num_accepted_tokens_per_pos` / 引擎日志接受率，计算平均接受长度）。**任何把「开启 DSpark」带来的加速归因给调度/引擎架构的数字都必须标注为「投机 vs 非投机」跨配置对比，不可作为无损解码纯架构收益。**
- **Prefix Caching 双档**：上表给的是 `prefix_caching=ON` 的常规 Serving 基线；**8K 冷 Prefill 与冷启动核验场景必须显式改为 `--disable-prefix-caching`** 并重启服务（见 §3.3 工作负载 `P-8K-COLD`），防止前缀命中虚增 prefill TPS 和压低 TTFT。

**mistral.rs v0.9.5 辅助夹具启动形态（仅 Qwen3-8B BF16）**：

```bash
# 在同样的 4×H200（或单机 1×H200 固定 GPU0，记录卡数——TP=1 时基线必须同为 TP=1）上运行
mistralrs serve --port 1234 \
  -m /models/Qwen3-8B-<pinned_sha> \
  --dtype bf16 \
  --paged-attn on \
  --pa-cache-type auto \
  --gpu-memory-utilization 0.90 \
  --max-model-len 65536 \
  --pa-block-size 32
```

- 参数名来自 [mistral.rs bench/serve 官方 CLI 文档](https://docs.mistralrs.dev/reference/cli/bench/)（`--dtype`、`--paged-attn`、`--pa-cache-type`、`--gpu-memory-utilization`、`--pa-block-size`）与 [HTTP API 文档](https://docs.mistralrs.dev/reference/http-api/)（`/metrics` 默认开启，不传 `--disable-metrics` 即启用）。`--max-model-len` 以 `mistralrs serve --help` 在 v0.9.5 容器内实际输出复核后执行；KV 池 token 容量（`mistralrs_kv_cache_blocks_total × 32`）必须记录并与 vLLM 对照时注明是否一致。
- mistral.rs 的 TP/多卡参数若采用单机单卡夹具（推荐，隔离 CUDA kernel/连续批处理实现差异），则 vLLM 对照组也**另起一个 TP=1 实例**跑同夹具，**禁止用 4 卡 TP4 的 vLLM 吞吐对比 1 卡 mistral.rs**。
- 夹具对照用于观察 Zealot Rust 工程链路相对 mistral.rs 的调度/批处理开销；目标模型硬性能门槛只看同模型 vLLM 基线。

### 2.5 运行时开关对齐清单（每次对比前逐项打勾）

以下功能在两侧要么同时开启并给相同预算，要么同时关闭；任何不对称都使「提升百分比」失效：

- **Prefix Caching**：ON 或 OFF 一致；OFF 时两侧都显式关闭并重启清空缓存，不靠「换 prompt 大概不命中」。
- **Chunked Prefill 与 Token Budget**：vLLM `--max-num-batched-tokens 8192` 固定；Zealot 的 Token Budget 在基线对齐阶段设为同值（优化 Token Budget 本身属于后续消融实验，不与引擎基线对比混跑）。
- **投机解码**：默认 OFF（对齐非投机自回归）；DSpark/MTP 单独开专项行。
- **量化 / KV 精度 / attention 后端**：权重精度与 KV dtype 一致；MoE backend、attention backend 若使用引擎各自默认，必须完整记录启动日志中的最终选定 backend（如 `vllm:cache_config_info` 标签与启动日志 backend 行），并在报告中展示。
- **CUDA Graph / `torch.compile`**：vLLM v0.35.0 固定 `--performance-mode balanced`；注意官方 YAML 注释指出 `DeepseekV41ForCausalLM` 不支持常规 `torch.compile`（`VLLM_COMPILE` 模式需按运行时实际日志确认是否回退），以 vLLM 启动日志打印的最终编译/cudagraph 模式为准归档，Zealot 不强制对齐内部实现但需记录各自模式。
- **多实例 / 网关**：两侧均单进程单引擎单端点，前面不挂额外负载均衡代理（客户端直连容器映射端口）；访问日志关闭或保持两侧一致（mistral.rs 有 `--disable-access-log`，vLLM 服务端关闭请求日志，避免控制台 I/O 干扰尾延迟）。

### 2.6 环境准备时补齐并归档的指纹（#25 交付物）

下列值本研究不臆造，#25 必须在参考机器上生成并提交/归档为只读 `manifest.json`：

1. `vllm/vllm-openai:v0.35.0` 的 `RepoDigests`（命令：`docker buildx imagetools inspect vllm/vllm-openai:v0.35.0`，或拉取后 `docker inspect --format='{{index .RepoDigests 0}}'`）；mistral.rs 镜像同理。
2. 容器内实测版本：`python -c "import vllm,torch,transformers; print(vllm.__version__, torch.__version__, transformers.__version__)"`、`nvcc --version` / `nvidia-smi`（驱动与 CUDA Version）、NCCL 版本、`rustc --version`（mistral.rs 源码构建时）。
3. 硬件指纹：`nvidia-smi -q -x`（GPU UUID、VBIOS、显存、功耗上限、ECC）、`nvidia-smi topo -m`、`lscpu`、可用内存（`free -h`）、NUMA 拓扑、内核版本（`uname -a`）。
4. 模型快照指纹：本地路径、HF commit SHA、全部 safetensors/config/tokenizer/`encoding/*` 文件 SHA-256 清单文件自身的 SHA-256。
5. 从运行中的 mistral.rs v0.9.5 拉取的 `GET /api-doc/openapi.json`（确认 `ignore_eos`、`stream_options.include_usage` 在该二进制中确实存在），以及 mistral.rs v0.9.5 源码中模型注册表是否含 `DeepseekV41ForCausalLM` 的最终核验结果（`git grep` 固定 commit `465191d0...`）。

---

## 3. 指标定义与测量口径（八项必测指标全覆盖）

### 3.1 总原则：测量点、时钟与有效请求

1. **主口径在客户端测**：所有跨引擎验收指标以基准客户端在同一进程内用单调时钟（`time.monotonic_ns()`，不跨进程比较单调时间戳——vLLM [Metrics 设计文档](https://docs.vllm.ai/en/stable/design/metrics/) 专门指出不同进程的 monotonic clock 基准点不可直接相减）打点为准。引擎 `/metrics` 的内部时间戳仅用于归因（排队、prefill 计算、decode 计算拆分）。
2. **流式 token 事件识别**：使用 `POST /v1/completions`，请求体含 `stream: true`、`stream_options: {"include_usage": true}`。
   - 客户端收到 SSE 帧后解析 JSON：仅当 `choices[i].text` 非空（或对 chat 端点 `delta.content` / reasoning 内容非空，若启用 thinking 需事先约定 reasoning token 是否计入输出 token——**本方法非 thinking 模式或统一计入模型实际输出 token，并在表中固定**）时记为一个「非空流式输出事件」。
   - 跳过 SSE keep-alive 注释帧（mistral.rs 默认每 10s 发送 `: keep-alive` 注释帧，见官方 HTTP 文档）、`data: [DONE]` 和空字符串 bookkeeping chunk。vLLM 与 mistral.rs 的 Prometheus 导出器也都明确不把 keep-alive/`[DONE]` 计为 ITL/TTFT 样本。
   - 由于投机解码下一个流式 chunk 可能含多个 token，**`t_first_token` 与 `t_last_token` 用事件到达时间，token 数用服务端 `usage.completion_tokens` 或引擎 decode token counter 差值校准**；同时记录客户端收到的 chunk 数与 token 数之比，若 `ignore_eos=true` 时 `usage.completion_tokens != OSL`（±1 截断除外需查明原因），该请求标为无效样本，不进入统计。
3. **失败与取消请求**：所有非 2xx、连接中断、超时（客户端超时阈值设为该工作负载基线 E2EL P99 的 5 倍且 ≥ 60s）的请求均计入**失败率**；成功率 < 99.5%（或出现 HTTP 429/503 拒绝）的运行**整轮作废**，不允许「剔除慢请求后只平均成功请求」美化尾延迟。vLLM `bench serve` 已提供 `failed` / `failed_by_status` 汇总字段（见官方 Benchmark CLI 文档）。
4. **测量窗口 `T`**：
   - 闭环（closed-loop，`--request-rate inf --max-concurrency C`）：测量窗口从第 1 个被测请求（不含 warmup）发出时开始，到最后 1 个被测请求完成时结束（`t_last_complete - t_first_send`）。这是「首发到末完」窗口，吞吐计算会含最后一批的 drain 尾部；因此必须同时保证 `N` 足够大（N ≥ 25×C，使 ramp/drain 占比可界定），并报告稳态窗口吞吐作对照。
   - 开环（open-loop，`--request-rate R`）：为获得稳态 Goodput，舍弃到达开始后前 60 s 与最后一批未完成请求的 drain 区间（或采用固定时间窗内到达的队列完成口径——统一采用：**分母 `T` 为被统计请求的完成时间最大值减去最早发送时间**，同时报告固定时间窗 counter 吞吐作交叉核对）。所有报告行必须带 `arrival_mode`（`closed_loop_concurrency` 或 `open_loop_poisson`）字段。

### 3.2 时延三指标（TTFT / TPOT / ITL）与吞吐

定义来源：[vLLM 官方 Benchmark CLI — Understanding the Latency Metrics](https://docs.vllm.ai/en/latest/benchmarking/cli/) 与 [vLLM Metrics 设计文档](https://docs.vllm.ai/en/stable/design/metrics/)（`stable` 在 2026-12-24 核验时对应最新 release `v0.35.0`）。

| 指标 | 符号与精确定义（客户端主口径） | 统计与汇总方式 | 常见误用与门禁规则 |
| --- | --- | --- | --- |
| **TTFT**（首 token 时延，ms） | `TTFT_i = t_first_nonempty_output_i - t_send_i`（从客户端发出 HTTP 请求到收到首个非空生成 token 输出） | 跨全部有效完成请求统计 mean、P50、P95、P99、标准差；单位 ms。`vllm bench serve` 原生输出 mean/median/percentile（`--metric-percentiles 50,95,99`） | ① 不用「首个 SSE chunk」当首 token（首 chunk 可能只含 `role` 或空 `text`）；② 引擎 Prometheus `vllm:time_to_first_token_seconds` 从 tokenization 开始处的 `arrival_time` 算（[官方设计文档](https://docs.vllm.ai/en/stable/design/metrics/)），而 mistral.rs `mistralrs_time_to_first_token_seconds` 是从请求开始到首个 engine token step——两者内部边界不同，只作诊断旁证；③ 默认 Prometheus TTFT bucket 最小边界偏大（官方 `request_latency` 最小桶 0.3s 说明），测 153 ms 目标必须靠客户端逐请求样本或 §2.4 的自定义桶 |
| **TPOT**（每输出 token 时延，ms/token） | 每请求计算一次：`TPOT_i = (t_last_output_i - t_first_output_i) / (N_out_i - 1)`（等价于 `(E2E_i - TTFT_i)/(N_out_i - 1)`） | 对 `N_out_i >= 2` 的请求求 TPOT 序列后统计 mean、P50、P95、P99（ms/token）；单流 decode 速度 `UserDecodeTPS = 1000 / mean(TPOT_ms)` 与 `(N_out-1)/(t_last-t_first)` 同时给出并注明口径 | ① **`N_out <= 1` 的处理官方就不一致**：vLLM Prometheus 记 TPOT=0，而 `vllm bench serve` 把这类请求排除在 TPOT 统计外——所以本方法跨引擎验收统一**只纳入 `N_out>=2` 的请求**（OSl=1 的纯 prefill 场景本来就不报 TPOT）；② 投机解码下 TPOT 把所有输出 token 摊平，是单用户解码速度的正确主指标，而 ITL 会失真 |
| **ITL**（相邻输出间隔，ms） | 对每个请求的相邻非空流式输出事件：`ITL_{i,j} = t_{i,j} - t_{i,j-1}`（`j` 从第 2 个输出事件到最后一个） | **把所有有效请求的相邻间隔样本池化（token/output-weighted pooling）**后统计 mean、P50、P95、P99 和 max（ms）——这正是官方 `vllm bench serve` 的 ITL 汇总口径 | ① 与「每请求 ITL 均值再平均」区分，本方法固定为官方池化口径；② 投机解码下一个 chunk 含 k 个 token 时，ITL 只记录 chunk 间隔、不补 k−1 个 0 间隔（官方文档明确说明），因此 DSpark/MTP 开启时 **ITL 分布会呈双峰且 P99 变长，必须与 TPOT 一起解读**，不能拿 ITL P50 当解码速度；③ 开启 P/D 分离或高负载抢占时，额外关注 **ITL P99 / max** 作为长卡顿指标 |
| **吞吐 Throughput**（三种严格分列） | ① `Request Throughput (req/s)` = 窗口内成功完成请求数 / `T`；② `Output Token Throughput (output tok/s)` = `Σ N_out_i / T`（分子用 `usage.completion_tokens` 之和，并与服务端 decode token counter 增量核对，差 >1% 报警）；③ `Total Token Throughput (total tok/s)` = `Σ (N_in_i + N_out_i) / T` | 报告稳态/首末窗口吞吐（req/s、output tok/s、total tok/s 三列分开）与 5 次重复的中位数及范围 | ① 「TPS」一词在候选数字里含义混杂：是 total token、prompt token 还是 output token 完全没写。本方法所有表格**禁用裸写「TPS」**，列名必须写 `output_tok_s`、`prefill_input_tok_s` 或 `total_tok_s`；② Prefill 吞吐的精确定义见下方 3.3 节 |

### 3.3 8K Prefill 吞吐与冷 Prefill TTFT 专项口径

「Prefill 1940 TPS」这种数字最常见的造假/误读来源是把「单请求 prefill 计算吞吐」「多并发聚合 prompt 吞吐」和「含 prefix cache 命中的 TTFT 倒数」混为一谈。固定三个并列指标：

1. **单请求冷 Prefill 计算吞吐 `prefill_compute_tok_s`**：
   `P_i = L_uncached,i / t_prefill_engine_i`，其中 `L_uncached,i` 为本次 prefill 实际新计算的 prompt token 数（vLLM 用 `vllm:request_prefill_kv_computed_tokens` / `vllm:prompt_tokens_by_source` 或请求级 prefill 计算 token 计数核对，冷缓存下等于 `usage.prompt_tokens`），`t_prefill_engine_i` 为引擎内 prefill 计算区间（vLLM `vllm:request_prefill_time_seconds` 均值，或离线 `bench latency` / CUDA event 计时）。
2. **单请求端到端冷 Prefill 表观吞吐 `prefill_e2e_tok_s`**：`L_in,i / TTFT_i`（客户端口径，含排队、HTTP、tokenize；闭环并发 C 下每个请求的 TTFT 含其他请求抢占/分块等待）。
3. **系统聚合冷 Prefill 吞吐 `system_prefill_input_tok_s`**：测量窗口内新计算 prompt token 总数 / `T`（用 `vllm:prompt_tokens_total` 或 `prompt_tokens_by_source` 中 computed 部分增量除以窗口秒数；同时核对 `prompt_tokens_cached` 增量 = 0）。

测量规则：
- `P-8K-COLD` 场景必须 `--disable-prefix-caching`（或服务端等价关闭）并重启引擎，请求间无共享前缀（`--random-prefix-len 0`，输入 token 序列随机生成、互不相同），并在 Prometheus 端验证 `Δprefix_cache_hits == 0`。若 prefix caching 开启，则把 `prefix_cache_hit_rate` 一并报告，且冷 Prefill 数字作废。
- 同时跑 `ISL=8192, OSL=1`（隔离 prefill，不报 TPOT）与 `ISL=8192, OSL=128`（贴近真实 prefill+首段 decode，客户端 TTFT 受 decode 排队影响需注明）两档，并发 `C ∈ {1, 8}`。
- 离线补充用 vLLM 官方 `vllm bench latency --model <本地模型路径> --input-len 8192 --output-len 1 --batch-size <1或8> --num-iters-warmup 10 --num-iters 50`（参数名来自 [vLLM v0.35.0 bench latency 文档](https://docs.vllm.ai/en/v0.35.0/cli/bench/latency/)，默认 `num-iters-warmup=10, num-iters=30`，这里提高样本量到 50）。`bench latency` 是进程内离线测量，**只作微基准参考，不替代在线 HTTP 基线**，表中必须标 `bench_kind=offline_latency`。

### 3.4 Goodput（SLO 达标吞吐）

vLLM `vllm bench serve` 原生支持 `--goodput KEY:VALUE`（允许键为 `ttft`、`tpot`、`e2el`，单位 ms），官方文档指向 DistServe（[arXiv:2401.09670](https://arxiv.org/pdf/2401.09670)）定义。

为避免「Goodput」在不同文献里指吞吐或请求速率两种含义，本方法**两个数值都算、都报告**，并以输出吞吐口径作硬验收指标：

- **请求级 SLO 达标条件（Good Request predicate）**：请求 `i` 成功完成，且同时满足所有配置的 SLO 阈值：
  - 默认提案阈值（标 `SLO-PROFILE-1`，最终数值由 #23 冻结）：`TTFT_i ≤ 500 ms` 且 `TPOT_i ≤ 50 ms`（对 `N_out>=2` 请求；`N_out=1` 只看 TTFT）且 `E2EL_i ≤ 10000 ms`。
  - 对 8K 长输入专项另设长输入 SLO 档 `SLO-PROFILE-8K`（例如 `TTFT ≤ 2000 ms`、`TPOT ≤ 100 ms`），**所有阈值在跑分前写死进配置文件，绝不根据跑分结果倒推阈值**。
- **SLO 达标请求速率（`goodput_req_s`）**：满足上述谓词的请求数 / 测量窗口 `T`（对应 vLLM `--goodput ttft:500 tpot:50 e2el:10000` 的达标请求吞吐口径；执行时用 `--goodput` 同时生成原生 JSON 字段归档）。
- **SLO 达标有效输出吞吐（`goodput_output_tok_s`，主验收口径）**：`Σ_{i ∈ 达标请求} N_out_i / T`（单位 output tok/s）。它兼顾了「达标了多少请求」和「每个请求有效交付了多少输出」，不会被短失败请求刷高。
- **SLO 达标率（`slo_attainment_ratio`）**：`达标请求数 / 已完成请求总数`（0–1）。报告时同时给出目标负载下要求的最低达标率（提案 ≥ 90%，由 #23 定稿）。
- **Goodput 曲线**：在 `M-MIX` 负载上做开环到达率扫描（见 §4.2），把系统能达到的最高 `goodput_output_tok_s`（要求 `slo_attainment_ratio ≥ 90%` 且成功率 ≥ 99.5%）记为**最大 Goodput（peak Goodput）**。只报并发打满时的裸吞吐而不报 SLO 达标率的数字一律不称为 Goodput。

### 3.5 KV 利用率（KV Cache Utilization）

KV 利用率是**诊断指标而非越高越好的得分**：持续贴近 100% 且 waiting 队列增长通常预示抢占即将发生（mistral.rs 官方文档也用 `used/total` 持续 1.0 加等待队列增长作为抢占前兆）。每个运行报以下子项：

1. **服务端 KV block 使用率时间序列（1s 固定间隔采样 Prometheus `/metrics`）**：
   - vLLM：Gauge `vllm:kv_cache_usage_perc`（取值 0–1，官方文档定义 1 表示 100% KV cache blocks 使用；注意在启用了 prefix caching 时，前缀缓存保留块是否计入「已用」取决于引擎块池口径，必须同时看 active 占用与命中率）。
   - mistral.rs：按官方文档原式 `mistralrs_kv_cache_blocks_used / mistralrs_kv_cache_blocks_total`，并额外报告 `mistralrs_kv_cache_blocks_active / mistralrs_kv_cache_blocks_total`（active 只含被 running 序列引用的物理块，不含仅前缀缓存保留的块）。
   - Zealot：必须暴露与 vLLM 同语义的 Prometheus gauge（建议命名 `zealot:kv_cache_usage_perc`，以及 `zealot:kv_cache_blocks_active` / `zealot:kv_cache_blocks_total`），并在基线工具适配层映射到统一字段名 `kv_cache_usage_perc`。
2. **汇总统计**：在测量窗口 `T` 内的**时间加权均值**（`mean_kv_util`）与 **P95**（`p95_kv_util`），以及窗口内最大值 `max_kv_util`。不要用瞬时值或「只取 batch 稳态几张截图」。
3. **KV 池绝对容量（必须同时报告）**：从启动日志/`cache_config_info` 记录 `kv_cache_capacity_tokens`（可分配 KV token 总容量）、`block_size`（vLLM 启动参数 `--block-size`，mistral.rs `--pa-block-size` 默认 32，vLLM 官方配方在部分后端用 128 或默认）与 KV 池字节数（GiB）。**不同引擎 `block_size` 不同或 KV dtype 不同时，`usage_perc=0.5` 不代表同样多的有效上下文容量**。归一化比较指标：`有效活跃 KV token 数均值 / kv_cache_capacity_tokens`（active 占用率，剔除前缀缓存保留块后的真实工作集占用）。
4. **Prefix Cache 命中率（配套指标，防 KV 数字误读）**：
   - vLLM：`rate(vllm:prefix_cache_hits_total[window]) / rate(vllm:prefix_cache_queries_total[window])`（官方 Counter 名为 `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries`，OpenMetrics 暴露带 `_total` 后缀；也检查 `vllm:prompt_tokens_cached` 增量）。
   - mistral.rs：官方文档给的是序列级 lookup/hit counter（`mistralrs_prefix_cache_hits_total / mistralrs_prefix_cache_lookups_total`），与 vLLM 的 token/block 级口径不同——**表注中明确标口径，冷 Prefill 场景两者都必须为 0**。
5. **驻留/驱逐采样指标（可选进阶）**：vLLM 开启 `--kv-cache-metrics`（需日志 stats 开启）后可采集 `vllm:kv_block_lifetime_seconds` 等（官方设计文档），用于分析缓存块驻留与复用间隔，开销由采样参数控制，不纳入必测验收分。

### 3.6 Batch 效率（Batch Efficiency）

官方没有单一名为「Batch efficiency」的指标，本方法用**三个精确定义的子指标**组合报告，禁止只报一个含糊的「批效率」：

1. **平均运行批大小与槽位占用（Active Batch Size & Slot Occupancy）**：
   - 从 1s `/metrics` 采样的 running 请求数做时间加权平均：`B_run_mean`（vLLM：`vllm:num_requests_running`；mistral.rs：`mistralrs_sequences_running`；Zealot 同口径导出）。
   - 槽位占用率：`slot_occupancy = B_run_mean / max_num_seqs_config`（配置的最大并发序列数，vLLM `--max-num-seqs`；mistral.rs 可用 `mistralrs_sequences_running / mistralrs_sequences_capacity` 交叉核对，官方已有该 capacity gauge）。
2. **每引擎步处理 token 数（Tokens per Engine Step）**：
   - vLLM 用官方 Histogram `vllm:iteration_tokens_total`（`engine_step` 每步 token 数直方图）：步均 token 数 = `Δ(vllm:iteration_tokens_total_sum) / Δ(vllm:iteration_tokens_total_count)`，并用 `rate(sum)/rate(count)` 在窗口内求均值与分布（注意 Chunked Prefill 开启时分子含 chunk 的 prompt token，因此同时报告纯 decode 区间的值，或从引擎步统计中分离 decode-only 步均值 `decode_tokens_per_step`）。
   - mistral.rs 若未暴露逐步 histogram，则用 `Δmistralrs_decode_tokens_processed_total / Δ引擎步数` 或客户端在纯 decode 稳态下按 `(B_run_mean × decode_step_rate)` 换算；若拿不到精确步数，明确标 `null` 并在报告中说明缺失，不用 `num_requests_running` 冒充 tokens/step。
3. **批扩展效率（Batch Scaling Efficiency，受控深度微基准，主跨引擎可比口径）**：
   在固定模型、精度、固定初始 prompt 深度 `L_depth`（如 2048）与固定生成长度 `OSL`（如 256）下，令系统处理相互独立、无共享前缀的并发请求组，测得纯 decode 阶段聚合输出吞吐 `TPS_decode(B)`（排除 prefill 区间：`Σ(N_out-1) / (decode结束时间 - 首个被测请求首token时间)` 或在 decode-only 稳态窗口内测得），与同一引擎同一配置的 `B=1` 比较：
   - **批扩展比**：`BatchScaling(B) = TPS_decode(B) / TPS_decode(1)`
   - **批效率（相对线性上限）**：`BatchEfficiency(B) = TPS_decode(B) / (B × TPS_decode(1))`（B=1 时定义为 1.0）。理想无开销线性扩展为 1.0，实际受 HBM 带宽共享与算子效率影响随 B 增大通常 < 1；因此在带宽已饱和的 GPU 上批效率下降不等于调度差，**必须连同 `TPS_decode(B)` 绝对吞吐与 P50 TPOT 一起报告**。本指标在 `B ∈ {1, 2, 4, 8, 16, 32}` 扫描，直接覆盖「8 并发原始批处理」的 `BatchEfficiency(8)`。
4. **GPU 硬件旁证（辅助列，不进主门禁）**：用 `nvidia-smi dmon -s pucm -d 1` 或 DCGM 1s 采样 `sm_util`、`mem_util`（显存控制器活跃度）与功耗；不开昂贵 kernel profiling（nsys 全量 trace 会改变时延，除单独归因外禁止在正式计分轮开启）。

### 3.7 抢占率（Preemption Rate）

vLLM V1 抢占策略以**重算（recompute）**为主（官方设计文档说明 V1 已移除 CPU swap 模式 `--swap-space`，抢占请求回到 waiting 队列并在后续重新 prefill，已生成的 KV 通过 prefix cache 部分复用时影响仍会计入区间指标）。因此抢占同时伤害吞吐和时延，必须报告以下统一口径：

1. **累计抢占事件 Counter（Prometheus 差值法，避免重启清零误差）**：
   - vLLM：官方生产指标名 `vllm:num_preemptions`（Counter，OpenMetrics 文本暴露为 `vllm:num_preemptions_total`），描述为「Cumulative number of preemption from the engine」。
   - mistral.rs：官方指标 `mistralrs_paged_preemptions_total`（Counter，含义：paged attention 下被抢占并退回 waiting 队列的 running 序列数）。注意 mistral.rs 的 `mistralrs_speculative_staged_drops_total`（原因含 preemption）统计的是被丢弃的投机草稿提案，**不是抢占次数本身**，不要混用。
   - Zealot：必须导出 `zealot:preemptions_total`（被抢占并退回等待队列的请求次数）。若 Zealot 支持 swap 与 recompute 两种抢占模式，必须分别带 label（如 `mode="recompute"`）并合计报告。
2. **抢占事件速率 `preemptions_per_min`**：`(Counter_end - Counter_start) / T_seconds × 60`。非整数扫描间隔用窗口首尾单调对齐的两次 scrape 差值。
3. **请求平均抢占次数 `preemptions_per_completed_request`（跨引擎统一的「率」主口径）**：
   `Δ抢占事件 Counter / Δ完成请求 Counter`（vLLM 完成请求用 `sum(vllm:request_success_total)`；mistral.rs 用 `sum(mistralrs_sequences_completed_total)`；Zealot 对应完成请求 counter）。含义：平均每完成一个请求，系统发生了多少次抢占。0 表示无抢占；>0 表示负载超出 KV 或调度容量。
4. **请求级辅助口径（引擎支持时）**：vLLM 有 Histogram `vllm:request_num_preemptions`（每请求被抢占次数分布）：
   - 平均每请求抢占次数（按完成请求计）也可用 `Δvllm:request_num_preemptions_sum / Δvllm:request_num_preemptions_count` 交叉核对；
   - 「被抢占过的请求占比」= `1 - le="0" 桶计数增量 / _count 增量`（Histogram 桶为累计计数，取增量后用 `histogram_quantile` 之外的精确桶差计算）。
   mistral.rs 无同名 per-request histogram 时，该子项记 `n/a`，跨引擎只强制比较第 2、3 项。
5. **抢占与配置联动披露**：报告必须同时写明 `kv_cache_usage_perc` P95、waiting 队列均值（vLLM `vllm:num_requests_waiting`，mistral.rs `mistralrs_sequences_waiting`）以及 decode ITL P99 是否因重算出现尖刺。vLLM 官方设计文档明确指出：**decode 阶段发生抢占时，因已生成 token 被复用重算，该中断会计入 ITL、decode 与 inference 区间；prefill 阶段抢占会计入 TTFT 与 prefill 区间**。因此严禁通过「把抢占时延从 ITL 中剔除」来美化指标。

---

## 4. 固定工作负载、并发、预热、样本量与统计方法

### 4.1 客户端统一调用方式

跨引擎在线 Serving 对比统一用固定 vLLM v0.35.0 镜像内的 `vllm bench serve`，核心公共参数如下（所有 flag 均已在 [vLLM v0.35.0 `vllm bench serve` 官方参数文档](https://docs.vllm.ai/en/v0.35.0/cli/bench/serve/) 核实存在）：

- 通用 HTTP 参数：`--backend openai --endpoint /v1/completions --base-url http://127.0.0.1:<PORT> --model <served-model-name> --host 127.0.0.1 --port <PORT>`
- 固定流式与采样：`--ignore-eos --temperature 0 --top-p 1 --num-prompts <N> --seed 42 --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 --save-result --save-detailed --result-dir <ARTIFACT_DIR>`，加 `--extra-body '{"stream_options":{"include_usage":true}}'`（若客户端自身请求模板已含 `stream_options`，以 `bench serve` 实际发出的请求体抓包/curl 核对一次为准，避免重复键）。
- 随机 token 负载：`--dataset-name random --random-input-len <ISL> --random-output-len <OSL> --random-range-ratio 0 --random-prefix-len 0 --seed 42`（`--random-range-ratio` 支持单浮点数，`0` 表示输入输出长度均为固定值）。对需要非均匀/混合长度分布的场景，不用 random-range-ratio 近似，改用预先落盘的 **`--dataset-name custom --dataset-path <SHA256已归档的JSONL>`** 并在 JSONL 中逐样本写入 prompt 与目标输出长度（custom 输出长度默认 `--custom-output-len 256`，除非 CLI 在该版本支持从数据集字段读取，#26 预检时用 5 个请求试跑核对 `usage.completion_tokens`；若不能按样本自定义 OSL，则在自定义薄客户端中实现完全相同的请求循环并做等价性校验）。
- 并发与到达模式：
  - **闭环固定最大并发 C**：`--request-rate inf --max-concurrency C`（官方说明 `request_rate=inf` 表示所有请求立即尝试发送，`--max-concurrency` 限制同时执行数——闭环 C 语义）。
  - **开环 Poisson 到达（Goodput 曲线）**：`--request-rate R --burstiness 1.0`（官方说明 `burstiness=1` 为 Poisson 过程，`<1` 更突发、`>1` 更均匀），且**不加** `--max-concurrency`（或设为远大于 R×E2EL 的值，防止客户端信号量静默限流扭曲到达过程）。
- custom 数据集防重复：使用 `--dataset-name custom` 时，保证语料池中**不同 prompt 数量 ≥ `--num-prompts`**（例如 `D-CODE-1` 每个长度桶备 ≥ 256 条互不相同的代码 prompt），或显式评估重复是否影响 prefix cache；不得让客户端因 oversample 反复发送同一 prompt 后在 prefix caching=ON 档位虚增命中、或在 OFF 档位造成解码上下文分布偏移。
- 预热：`--num-warmups <W>`。官方文档明确 `bench serve` 的 warmup 每次重发首个请求并带唯一 `cache_salt`（不污染 prefix cache），且若服务端因 HTTP 400/422 拒绝 `cache_salt` 会自动不带 `cache_salt` 重试——这正好兼容不支持 `cache_salt` 的 mistral.rs。但注意：**如果开启 prefix caching 且 `cache_salt` 被拒退回，重发的第一个 prompt 会命中它自己的 prefix cache**！因此冷 Prefill 测试服务端必须显式关闭 prefix caching，并且在客户端 warmup 之后再人工打 4 个独立唯一 prompt 确认引擎缓存状态符合预期。
- 投机解码下分位数与 token 计数：客户端 `--save-detailed` 会保存逐请求 `ttfts`、`tpots`、`itls`（官方参数说明），这些原始数组必须随报告归档，以便用统一后处理脚本重算（尤其用来强制过滤 `N_out<=1` 的 TPOT 和重算自定义 SLO 的 Goodput）。

### 4.2 固定工作负载矩阵（覆盖四个候选场景 + 地图要求的短输入/长输出/混合长度）

所有长度单位均为 **token**；`ISL` 为服务端 `usage.prompt_tokens` 复核后的输入长度，`OSL` 为目标输出 token 数（`ignore_eos=true`）。每个 cell 至少跑 **R=5 个独立重复轮次**（见 §4.3 交错顺序）。表中「测量样本量 N」指**单轮次、剔除 warmup 后计入统计的成功完成请求数**。

| 场景 ID | 目的 / 对应候选数字 | 输入分布（`--random-*` 或固定文件 SHA-256） | 输出分布 | 并发与到达模式 | 每轮 Warmup（丢弃） | 每轮测量 N（P50/P95/P99 统计基础） |
| --- | --- | --- | --- | --- | --- | --- |
| **`P-8K-COLD-OSL1`** | 候选 ①「8K Prefill 1940 TPS」冷 Prefill 纯吞吐与冷 TTFT | 固定 `ISL=8192`（`random-range-ratio=0`），`random-prefix-len=0`；**服务端 `--disable-prefix-caching`**，引擎重启清缓存 | `OSL=1`（只报 TTFT、prefill 计算吞吐、prefill E2E 吞吐，不报 TPOT） | 闭环 `--request-rate inf --max-concurrency C`，`C ∈ {1, 8}` 两组 | `W = 32` 条 8K 请求（4×C=8 的完整批） | `N = 500`（C=1）/ `N = 400`（C=8）；满足微基准均值/ P95 稳定，P99 仅作参考并附 bootstrap CI |
| **`P-8K-MIX`** | 8K 输入带 decode 的真实 TTFT/TPOT/ITL 与吞吐 | 固定 `ISL=8192`，prefix caching **ON** 与 **OFF** 分两行（行内两侧配置一致） | 固定 `OSL=128` | 闭环 `max-concurrency C`，`C ∈ {1, 8}` | `W = 32` 条 | `N = 300`（C=1）/ `N = 400`（C=8） |
| **`D-CODE-1`** | 候选 ③「单流无损代码解码 74.1 TPS」；**无损门禁主场景** | **真实代码 prompt 语料**（不用随机 token）：固定开源代码指令/函数补全 prompt 集，例如 HumanEval/MBPP 风格题面加少量上下文文件拼接（具体仓库与 commit 由 #25 选定并写入 manifest；或 NVIDIA 官方 `nvidia/SPEED-Bench` 的代码子集固定 snapshot，vLLM `bench serve` 原生有 `speed_bench` / `spec_bench` 数据集选项）。为消除聊天模板歧义，用离线 `encoding/encoding.py` 预渲染为纯文本 prompt JSONL（SHA-256 固定），并分长度桶 `ISL ∈ {1024, 8192}` 两档（固定桶内长度波动 ≤ ±5%，服务端复核） | `OSL=512`，贪心 `temperature=0`（无损核验主档）；另设模型卡采样参数档 `temperature=1.0, top_p=0.95` 仅作非贪心性能敏感性对照，不作无损门禁主口径 | **串行单流闭环**：`--request-rate inf --max-concurrency 1`（等效每请求完成后立即发下一个） | 每个长度桶 `W = 32` 个独立代码请求 | 每桶 `N = 256`（OSL=512），分 **4 轮独立进程级块**（或 5 轮重启重复），总样本 ≥ 1024 请求/桶；报告 TPOT、ITL（非投机才要求 ITL≈TPOT；投机必同时报）、单用户 output tok/s 及投机接受长度。深度敏感性在 depth=128/2048/8192 处用 `mistralrs bench`/`bench latency` 固定 depth 微基准旁证 |
| **`B-8-STATIC`** | 候选 ④「8 并发原始批处理 215.7 TPS」的**静态/离线批处理**解释 | 固定 `ISL=2048`（另加 `ISL=512` 一档），8 个独立随机 prompt | `OSL=256` 固定（`ignore_eos`），避免静态批提前 EOS 空转 | **离线整批提交**（无队列重叠）：`vllm bench latency`（或其 OpenAI 后端等价整批接口）以 `--batch-size 8` 整批发送，批与批之间串行执行；另用 HTTP 客户端同时发 8 个请求并等 8 个全部完成作为一轮（barrier 同步整批） | 离线 `--num-iters-warmup 10`；HTTP 版丢弃前 10 个完整批次（80 请求） | 离线 `--num-iters 100`（100 批 × 8 = 800 序列）；HTTP barrier 版 `N = 800` 请求（100 整批）。分子统一用 `(N_out-1)` 或 `N_out` 之一写死（建议 `Σ output_tokens / T_batch`，并注明包含整批同步 drain），报 `BatchEfficiency(8)` |
| **`B-8-SERVE`** | 候选 ④的**在线闭环连续批处理**解释（`max-concurrency=8`） | 固定 `ISL=2048` | 固定 `OSL=512` | 闭环 `--request-rate inf --max-concurrency 8` | `--num-warmups 24`（3 整批），随后丢弃启动后前 60 s 作稳态核对（或标 steady_state 字段） | `N = 1000`（125 个 8 请求波次）；同时报聚合 output tok/s、每流 `1000/TPOT_ms`、req/s、`BatchScaling(8)` 与 `BatchEfficiency(8)` |
| **`S-SHORT`** | 短输入交互负载 + Goodput（TTFT 候选口径候选来源：短输入才可能有 200 ms 级 TTFT） | 固定 `ISL=512`（补 `ISL=128` 一档） | 固定 `OSL=128` | ① 闭环 `C ∈ {1, 8, 32}`；② 开环 Poisson：`request_rate R ∈ {1, 2, 4, 8, 16} req/s`（去掉 R 超过饱和能力的无效点） | 闭环每 C `W=64`；开环每 R 预热 60 s（丢弃） | 闭环 `N ≥ 1000`/点；开环每 R `N ≥ 5000`（保证 P99 有 ~50 个尾样本），单轮运行时长 < 600 s 时延长 N 至 ≥ 600 s 稳态（N 取较大者） |
| **`L-LONG`** | 长输出 decode 持续性与 KV 驻留/抢占 | 固定 `ISL=1024` | 固定 `OSL=4096` | 闭环 `C ∈ {1, 8, 32}` | `W = 16` 条 | `N = 200`（C=1、8）/ `N = 320`（C=32，10 整波） |
| **`M-MIX`** | 混合长度综合压力与 **Goodput / KV 利用率 / 抢占率**主场景 | 固定比例混合分布（预生成 JSONL 并锁 SHA-256，随机种子 `np.random.default_rng(42)`）：ISL 按离散权重抽取 `{512: 0.5, 4096: 0.3, 16384: 0.2}`，各桶内均匀整数 `±10%`；`--custom-output-len` 若客户端限制固定值，则用固定配比子集交错或自研客户端按样本设 `max_tokens`（同样锁 seed=42） | OSL 与 ISL 独立按权重 `{256: 0.5, 1024: 0.3, 4096: 0.2}` 抽取 | ① 闭环 `C ∈ {8, 32, 64}`；② 开环 Poisson 扫描 `R`：以 pilot 测得的最大可持续 req/s（P95 TPOT 与 P95 TTFT 刚不爆的点）为基准，取 `{0.5, 0.7, 0.85, 1.0} × R_max`（burstiness=1.0） | 每配置先跑 `≥ 120 s` 或 `≥ 4×max_context` 排空时间的 warmup（计入 `--num-warmups` 和启动预热两阶段） | 闭环 `N ≥ 2000`/点；开环每 R **运行稳态 ≥ 600 s（10 分钟）且完成请求 ≥ 5000**（保证 Goodput 与 P99 的置信区间有效）。本场景同时验证 `vllm:kv_cache_usage_perc` 高水位与 `preemptions_per_completed_request` |

**关于 `D-CODE-1` 与无损门禁的特别约束**：
- 按 `GLOSSARY.md`，无损解码要求固定权重、精度、采样参数、随机种子下输出满足约定的输出一致性与统计质量，且不改变采样语义。
- 贪心档（`temperature=0`）性能测量与**逐 token 精确匹配门禁**一起跑：同一 prompt 集在无投机 vLLM 参考实例上先跑出参考输出 token IDs（同样 `ignore_eos` + `max_tokens=512`），被测引擎（含 DSpark 开启时）必须逐位置匹配率 100%（或按 #23 冻结的容差；若浮点非确定性导致个别近并列 logit 分叉，须先用 batch-invariant/确定性采样设置验证，不得直接放宽语义）。注意 DeepInfer 官方 README 也强调确定性采样需开 `DEEPINFER_BATCH_INVARIANT=1` 并关闭 MTP varlen 等条件，说明「投机/变批与逐字节一致」不是天然同时成立的——这正要把无损门禁放在性能数字之前验收。
- 非贪心档若开启投机解码，概率草稿采样 + block rejection（vLLM 官方 `draft_sample_method:"probabilistic", rejection_sample_method:"block"`）是否严格保持目标分布，需要按投机采样数学定义做统计检验（如卡方/KS 或重复分布矩检验，由 #23 定标准），**不能默认它是无损**。

### 4.3 预热、缓存、重复、交错与统计判定规则

1. **两层预热（启动预热 + 负载预热）**：
   - **启动预热（容器/进程重启后必做）**：加载模型 → readiness 检查（HTTP 200 且 `/v1/models` 显示模型 `loaded`；vLLM `bench serve --ready-check-timeout-sec` 可用但本方法额外跑自己的带唯一前缀探测请求）→ 运行 CUDA graph 捕获/JIT 触发的形状预热：对将要测到的典型 `(ISL, OSL, batch)` 桶（特别是 1、2、4、8、16、32 序列 decode batch）先发一轮热身批，确保所有 CUDA graph 桶已捕获、JIT kernel 已编译，然后才开始客户端正式 `--num-warmups`。
   - 官方文档说明 DeepSeek V4.1 首次权重加载与 kernel autotune 可能超过默认 10 分钟超时（Dynamo 配方把 `VLLM_ENGINE_READY_TIMEOUT_S` 设为 `3600`）。就绪超时可以调大，但**正式计时开始后禁止发生引擎重启、权重 offload 换页或 lazy compile**。
   - **负载预热**：每个 cell 按表 4.2 的 `W` 丢弃；预热完成后要求 GPU SM 频率稳定、无未结束请求（`/metrics` 中 `num_requests_running` 与 `num_requests_waiting` 在预热结束到正式开跑之间短暂回落或在闭环切换瞬间可控，正式窗口 `Counter` 差值只取窗口内值）。
2. **每次跨引擎对比必须重启被测服务（冷启动服务、热 kernel 缓存）**：vLLM → 停容器/进程并确认显存释放（`nvidia-smi --query-gpu=memory.used --format=csv` 归零到基线占用）→ 启动 mistral.rs / Zealot。清除 prefix cache、内存碎片与块分配器状态差异。注意「重启进程」不等于清磁盘 JIT cache（`TORCHINDUCTOR_CACHE_DIR`、Triton cache 目录在容器内预热一次后保留；若刻意测冷编译时间则另行立项，性能计分轮一律用已预热的 JIT cache）。
3. **交错重复顺序（抗热漂移）**：对每个 cell 做 R=5 轮，顺序用拉丁方轮换，例如 5 轮顺序分别为：
   - 轮 1：`vLLM基线 → Zealot → mistral.rs(仅夹具)`
   - 轮 2：`Zealot → mistral.rs → vLLM`
   - 轮 3：`mistral.rs → vLLM → Zealot`
   （在纯目标模型对比中没有可运行的 mistral.rs，就只做 `vLLM ↔ Zealot` 两两 ABBA 交错：`A, B, B, A` 为一个 block，共 5 个 block。）
   **严禁「先把 vLLM 连续跑 3 小时，再把 Zealot 连续跑 3 小时」后直接比均值**。参考引擎基线在每个对比 block 中重新实测（呼应 §1.4 mistral.rs 报告跨日复制旧基线行的教训）。
4. **统计量与置信区间**：
   - 延迟类（TTFT/TPOT/ITL/E2EL）主报告：**5 轮各自 P50、P95、P99 的中位数**，并给出 5 轮的 min–max（或 IQR）；请求级 `mean` 与 `stddev` 同时给出。对于 C=1 单流 decode，另给「对全部逐 token TPOT/ITL 池化」和「每请求 TPOT 再平均」两个口径并标明。
   - 吞吐与 Goodput 类：报告 5 轮均值的中位数、min–max，以及**相对基线比值的 95% bootstrap 置信区间**（以轮次均值重采样 10,000 次且固定 RNG seed，或块自助法；比值 CI 用 `log(ratio)` 重采样更稳）。
   - 样本量下限规则：**N < 500 不报告 P99**（只报 P50/P95 并标样本不足）；P99 验收门槛要求 N ≥ 5000（本矩阵在 `S-SHORT`/`M-MIX` 开环验收点满足；`N=200–400` 的微基准只用于均值吞吐和 P50/P95 对比，不用 P99 做验收）。
5. **「复现候选提升」与「验收通过」的严格判定公式**：
   - 吞吐型候选（如「1940 TPS（+63%）」）：设本地同条件实测的 vLLM 基线吞吐 5 轮中位数为 `B`，被测引擎中位数为 `T`，相对提升 `r = T/B - 1`。只有当 `r` 的 **95% CI 下界 ≥ 目标提升（如 +63%）** 时才宣称复现该提升；同时必须报告 `T` 是否 ≥ 1940 output tok/s（或对应吞吐列）。若 `B` 本身就远高于或远低于隐含基线（如隐含 1190.2 TPS），**提升百分比达标与绝对数值达标必须分开写结论**——例如基线本地实测若为 3000 TPS，则达到 +63% 需要 4890 TPS，而不是 1940 TPS（1940 TPS 相对 3000 TPS 反而是退化 35%）。
   - 时延型候选（如「TTFT 200→153 ms」）：时延越低越好，判定条件为 `TTFT_target / TTFT_baseline` 的 **95% CI 上界 ≤ 153/200 = 0.765**（对应地图的 -23% 门槛则 ≤ 0.77，以 #23 冻结值为准），同时报告 `TTFT_target` 的 P50 与 P95 是否都 ≤ 153 ms（候选原文未指定分位数，验收矩阵冻结时须明确是 P50 还是 P95——**禁止用 P50 达标去宣称 P99 也达标**）。
   - 任何性能对比通过的前置条件是**无损/正确性门禁通过**（成功率 ≥ 99.5%、输出长度符合设定、贪心输出一致性或统计无损达标）；性能提升不得用降低输出长度、提前 EOS、降低模型精度（暗换量化权重）换取。
6. **稳健环境校验（跑前/跑后自动断言）**：
   - 确认无其他 GPU 进程：`nvidia-smi --query-compute-apps=pid,used_memory --format=csv` 仅含当前被测引擎 PID。
   - 确认 clock throttle reasons 无热降频（`nvidia-smi --query-gpu=clocks_throttle_reasons.active --format=csv` 在跑后采样）；若出现热节流或硬件掉卡，本轮作废重跑。
   - 客户端 CPU 利用率 < 80% 单核饱和（压测客户端自身不能成为瓶颈，尤其 OSL=512 高速流式输出或高并发时；若客户端 CPU 打满，增加客户端进程分片并合并逐请求时间戳数据）。

---

## 5. 原始数据、可复核命令与归档规范

### 5.1 每个 cell 必须落盘的文件结构

```text
results/<run_id>/<scenario_id>/<engine>/<repetition_idx>/
  command.sh                 # 实际执行的服务端与客户端完整命令行（含所有环境变量）
  server_args.json           # 服务端最终生效参数（vLLM 可从启动日志/配置导出）
  client_result.json         # vllm bench serve --save-result 输出（含 request_throughput, output_throughput 等）
  client_detailed.json       # --save-detailed 输出（逐请求 ttfts, tpots, itls, 完成 token 数等；体积大，压缩归档）
  metrics_1s.jsonl           # 1s 间隔抓取的原始 /metrics 文本快照（带客户端单调时间戳与墙钟时间）
  nvidia_smi_dmon.csv        # 1s 功耗/温度/SM 利用率/显存/时钟采样
  server.log                 # 被测服务端完整 stdout/stderr（含 backend、KV 池大小、cudagraph、编译配置行）
  summary.json               # 统一后处理脚本输出的本报告口径汇总（8 项指标 + 样本量 + 失败数 + 配置哈希）
run_manifest.json            # §2.6 全部硬件/驱动/容器 digest/模型 commit+SHA256/工具 commit 的只读清单
```

`run_id` 格式：`<日期UTC>-<参考环境ID>-<git短SHA>`。所有原始文件计算 SHA-256 写入 `SHA256SUMS`；大文件（`client_detailed.json` 若含响应文本）可压缩后存对象存储，但 `summary.json`、后处理脚本 git commit、原始逐请求 `ttfts/tpots/itls` 数组必须保留在仓库或可追溯的 release 附件中（若含响应文本不便公开，归档时剥离 `response` 文本只保留 token 数与时间戳字段，保留文件 hash 映射）。

### 5.2 可直接套用的命令模板（#26 实施起点）

以下模板使用 vLLM v0.35.0 官方参数，`<...>` 由 #25/#26 用 manifest 中的实际值替换。**正式跑分前先在参考容器内执行 `vllm bench serve --help` 核对参数拼写与 `bench serve` 版本**（容器 digest 已锁定，理论上一致）。

```bash
# 0) 进入固定 vLLM 客户端容器（客户端跑在与服务端不同 CPU 核集合上）
#    所有在线对比统一打 OpenAI /v1/completions 流式接口。

# 1) 8K 冷 Prefill（服务端启动时加 --disable-prefix-caching，C=1）
vllm bench serve \
  --backend openai --endpoint /v1/completions \
  --base-url http://127.0.0.1:8000 --port 8000 \
  --model dsv41-flash-1017-baseline \
  --dataset-name random --seed 42 \
  --random-input-len 8192 --random-output-len 1 --random-range-ratio 0 --random-prefix-len 0 \
  --ignore-eos --temperature 0 --top-p 1 \
  --request-rate inf --max-concurrency 1 \
  --num-warmups 32 --num-prompts 500 \
  --percentile-metrics ttft,e2el --metric-percentiles 50,95,99 \
  --metadata engine=vllm version=0.35.0 scenario=P-8K-COLD-OSL1 tp=4 prefix_cache=off \
  --save-result --save-detailed --result-dir "$ARTIFACT_DIR" \
  --result-filename vllm-P-8K-COLD-OSL1-rep1.json

# 2) 单流真实代码无损解码（代码 prompt 预渲染 JSONL，SHA256 已写入 run_manifest）
#    custom 数据集格式与 output 长度控制在 #26 用 5 条样本预检后锁定
vllm bench serve \
  --backend openai --endpoint /v1/completions \
  --base-url http://127.0.0.1:8000 --port 8000 \
  --model dsv41-flash-1017-baseline \
  --dataset-name custom --dataset-path "$CODE_PROMPTS_JSONL" --disable-shuffle \
  --ignore-eos --temperature 0 --top-p 1 \
  --request-rate inf --max-concurrency 1 \
  --num-warmups 32 --num-prompts 256 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
  --goodput ttft:500 tpot:50 e2el:10000 \
  --metadata engine=vllm scenario=D-CODE-1 spec=dspark_k5 \
  --save-result --save-detailed --result-dir "$ARTIFACT_DIR" \
  --result-filename vllm-D-CODE-1-rep1.json

# 3) 8 并发在线闭环批处理（另用 §4.2 的离线 barrier/ bench latency 模板覆盖静态批解释）
vllm bench serve \
  --backend openai --endpoint /v1/completions \
  --base-url http://127.0.0.1:8000 --port 8000 \
  --model dsv41-flash-1017-baseline \
  --dataset-name random --seed 42 \
  --random-input-len 2048 --random-output-len 512 --random-range-ratio 0 --random-prefix-len 0 \
  --ignore-eos --temperature 0 --top-p 1 \
  --request-rate inf --max-concurrency 8 \
  --num-warmups 24 --num-prompts 1000 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
  --metadata engine=vllm scenario=B-8-SERVE \
  --save-result --save-detailed --result-dir "$ARTIFACT_DIR" \
  --result-filename vllm-B-8-SERVE-rep1.json

# 4) 离线静态批吞吐补充（vLLM 进程内离线工具；--batch-size 8 已核实默认 8、支持指定）
vllm bench latency \
  --model /models/DeepSeek-V4.1-Flash-1017-08c8657f \
  --tokenizer-mode deepseek_v41 \
  --tensor-parallel-size 4 \
  --input-len 2048 --output-len 256 --batch-size 8 \
  --num-iters-warmup 10 --num-iters 100 \
  --disable-log-stats=false \
  --output-json "$ARTIFACT_DIR/offline-b8.json"
```

**参数注意**：
- `bench latency` 的 `--tokenizer-mode` choices 在 v0.35.0 文档中包含 `deepseek_v41`，但上述模板中的服务端显式 flag（如 `--kv-cache-dtype`、`--engram-config` 等）需透传给 `bench latency` 时，也要先 `bench latency --help` 确认该子命令支持同名 engine args（通常 vLLM `bench latency` 继承 ModelConfig/LoadConfig 参数）；若离线工具无法复刻完全相同的 TP/Engram offload 参数，**放弃该离线子项，把静态批解释统一用 HTTP barrier 整批客户端实现**——保持「对照引擎用同一服务端二进制配置」优先于多一个离线工具。
- `--disable-log-stats=false` 写法在不同 FlexibleArgumentParser 版本可能有差异，若报错改为不加该 flag（默认 log stats 就是开启的），以 `--help` 为准。
- `vllm bench serve` 的 `--goodput` 原生输出按请求键统计；本方法的 `goodput_output_tok_s` 用 `--save-detailed` 的逐请求数据由后处理脚本统一重算，确保 vLLM、mistral.rs、Zealot 三侧算法逐字节一致（用 Python 参考实现 + 单元测试固定公式，测试样例手工核算）。

---

## 6. 必须在参考环境中重建的基线清单（明确回答「哪些数字要重测」）

**结论：四个候选数字本身、它们的基线值、它们的提升百分比，全部要在参考环境重建；没有任何一个可以跳过实测直接写进性能验收矩阵。** 原因逐项如下：

| 数字 / 指标 | 是否可沿用现有值作为基线或门槛 | 必须重建的内容 | 重建时所用的场景 ID 与基线对象 |
| --- | --- | --- | --- |
| **8K Prefill 1940 TPS 与 +63%**（隐含基线 ≈1190.2 TPS） | **不可**。来源未证实；与 200→153 ms TTFT 存在 21–27.6 倍速率矛盾；隐含基线 1190.2 TPS 亦无出处 | 在锁定的 4×H200 TP4、`DeepSeek-V4.1-Flash-1017` 固定 commit、KV dtype `fp8` 下，分别实测 vLLM 的：① 单请求冷 prefill 计算吞吐；② 系统聚合冷 prefill input tok/s；③ 冷/暖 TTFT。由实测基线决定 `1940` 对应哪一种口径（或是否在新硬件上根本不适用），再计算新基线上的百分比 | `P-8K-COLD-OSL1`、`P-8K-MIX`（vLLM `v0.35.0` 实测；mistral.rs 因不支持目标架构**不能重建此基线**） |
| **TTFT 200→153 ms（-23%）** | **不可**。200 ms 基线的模型/硬件/ISL/分位数/并发全未知；200→153 实为 -23.5% | 在明确输入长度（`ISL=512` 短输入与 `ISL=8192` 长输入分开）和明确并发下，实测 vLLM 的客户端 TTFT **P50、P95、P99 与 mean**（vLLM 为基线，Zealot 与 Zealot 的相对提升另算）。先把地图目标改写为「在某明确负载下 TTFT Pxx 从实测 B ms 降到目标 T ms」，再由 #23 决定是否采用 -23% 相对目标或绝对 ms 目标 | `S-SHORT`（ISL=512/128 短输入，C=1/8/32 与 Poisson）、`P-8K-MIX`（ISL=8192） |
| **单流无损代码解码 74.1 TPS（+21%）**（隐含基线 ≈61.24 TPS） | **不可**。缺上下文深度、代码语料、投机解码开关与接受率、采样温度、TPOT 分母公式；且无损门禁未定义 | 实测非投机自回归（`spec=OFF`）与 DSpark 投机（官方 `k=5` 配置）两组 vLLM 单流代码 TPOT 与单用户 output tok/s；同时跑贪心逐 token 一致性与非贪心分布检验。确定新基线 `B_tps` 后，74.1 TPS 或 `B_tps×1.21` 哪个作为目标由 #23 裁决（地图「全面提升」定义下应相对同环境 vLLM 基线定提升，而非死守脱离基线的绝对数） | `D-CODE-1`（ISL=1024 与 8192 两桶，非投机主基线 + DSpark 专项） |
| **8 并发原始批处理 215.7 TPS** | **不可**。「原始批处理」含义歧义（静态整批 vs 闭环连续批处理），215.7 是聚合还是单流未知，输入输出长度未知 | 按两种明确解释各建一套 vLLM 基线：① `B-8-STATIC`（8 请求 barrier 静态整批，报告整批 output tok/s 与批效率 `BatchEfficiency(8)`）；② `B-8-SERVE`（在线 `--max-concurrency 8` 闭环连续批处理，报告聚合 output tok/s、req/s、单流 TPOT）。建基线后建议废弃「原始批处理」措辞，直接写精确场景名 | `B-8-STATIC`、`B-8-SERVE` |
| **Goodput、KV 利用率、Batch 效率、抢占率** | **无历史值可沿用**，从零建立 | 在 `S-SHORT`、`M-MIX`、`B-8-SERVE` 上实测 vLLM 基线的 `goodput_output_tok_s`、`goodput_req_s`、KV 时间加权均值与 P95、BatchScaling/BatchEfficiency 曲线、preemptions_per_min 与 preemptions_per_completed_request。注意 KV 利用率与抢占率不是「越高/越低越好」的独立门指标，而是解释吞吐/时延退化的容量与调度健康度约束（例如 Zealot 吞吐提升若靠把 KV 撑满并引发 10 倍抢占和 TTFT 尾延迟飙升，会在 Goodput/时延门禁上暴露） | `M-MIX`（Goodput/抢占/KV 主场景）、`B-8-SERVE`（Batch 效率） |
| **mistral.rs 对照基线** | **原无任何可复现 mistral.rs 基线值**（mistral.rs v0.8.2 报告是 Gemma 4 旧版本且非同批重跑） | ① 目标模型上：**无法建**（mistral.rs v0.9.5 不支持 `DeepseekV41ForCausalLM`）。② 辅助夹具上：在同一参考环境对 `Qwen3-8B` BF16 固定 commit 分别实测 vLLM（与 mistral.rs 相同 TP/单卡配置）与 mistral.rs v0.9.5 的 TTFT/TPOT/ITL/吞吐/Goodput/夹具可用 KV 与抢占指标，建立辅助对照基线 | `D-CODE-1`、`B-8-SERVE`（Dense 夹具专用子表，明确标注 `fixture_model=Qwen3-8B`） |

**需要返回地图/下游决策的问题（本报告不修改 #12，交由地图维护者与对应票据决策）**：

1. **参考环境与地图「单 CUDA 设备」表述的冲突**：地图 Destination 写「先完成单 CUDA 设备端到端推理」，但目标 checkpoint 非 Engram 权重已 307.53 GB、整包 510.29 GB，单 GPU 物理不可行（与 #13 核验发现一致）。性能基线与验收必须锁定在多卡参考环境（本报告建议 4×H200 TP4 单引擎），地图中的「单 CUDA 设备」措辞需由地图维护者调整为「单节点多卡 TP（单引擎实例）」，或由 #13/#23 推动正式首发模型目的地调整。
2. **DSpark 投机与非投机口径选择**：候选「单流无损代码解码 74.1 TPS（+21%）」若实际来自开投机解码的对比，必须把验收项拆成「非投机自回归基线」和「投机解码加速（满足无损门禁前提）」两项，避免用投机加速冒充通用引擎架构提速。
3. **mistral.rs 的角色落点**：既然 mistral.rs v0.9.5 不能跑 DeepSeek-V4.1-Flash，#23 冻结性能验收矩阵时应明确：硬基线指标只看同模型 vLLM；mistral.rs 仅在夹具模型上提供 Rust 工程辅助参照，且若 Zealot 架构后续使某些在 mistral.rs 上不可比的场景没有意义，可降级为代码/设计参考而非每轮必跑门。

---

## 7. 后续票据交接清单

- **交给 #25（准备 CUDA 参考环境、模型 artifact 与对照引擎）**：
  1. 确认或申请 4×H200（同 NVSwitch 域）机器；若只能用 8×H100 或其他机型，明确记录为另一参考环境并通知本方法调整配置。
  2. 拉取 `vllm/vllm-openai:v0.35.0` 与 mistral.rs `v0.9.5` CUDA 镜像，解析并回填 `RepoDigests`（sha256）到 `manifest.json`；验证客户端容器跑 `vllm bench serve --help` 含本报告使用的全部 flag。
  3. 下载 `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `08c8657f02291e11b6f6b63e0e16014f8e748518` 到本地盘并生成全文件 SHA-256 清单（预留 ≥ 600 GB NVMe 存储与充足内存给 Engram host offload，建议 ≥ 512 GB RAM / 1 TB 更佳）。下载 `Qwen/Qwen3-8B` 固定 revision 作夹具。
  4. 在 mistral.rs v0.9.5 固定 commit `465191d0...` 源码 grep `DeepseekV41` 完成最终模型支持确认；启动 mistral.rs 拉 `GET /api-doc/openapi.json` 确认 `ignore_eos` 与 `include_usage`。
  5. 固定宿主机驱动、锁频/功耗策略、CPU governor、客户端 CPU 核隔离，预下载并预热容器内 Triton/Inductor JIT 缓存。
- **交给 #26（复现 vLLM 与 mistral.rs 基线并校准候选性能目标）**：
  1. 严格按 §2.4 服务端参数、§4 工作负载与 R=5 交错重复跑基线；先跑 `D-CODE-1` 贪心无损参考输出。
  2. 执行前做 5 请求 smoke test：核对 `/v1/completions` 流式帧结构（首个非空 `text` 字段）、`usage.completion_tokens` 与 `OSL` 一致、`ignore_eos` 生效、`--custom` 数据集逐样本 OSL 行为、`cache_salt` 兼容回退。
  3. 用统一 Python 后处理函数从逐请求数据重算八项指标（并写最小单元测试验证 TPOT 排除 `N_out<2`、Goodput 阈值严格小于或小于等于边界、Prometheus Counter 重启差值处理）。结果按 §1 表格格式给出「复现 / 证伪 / 口径不成立」的判定，并给出新基线建议值供 #23 裁决。
- **交给 #23（冻结首版支持矩阵、正确性门禁与性能验收矩阵）**：
  1. 冻结 Goodput 的 SLO 数值（本报告 `SLO-PROFILE-1` 只是提案起点）与最小达标率；冻结 P99 样本量门槛、回归容差（例如 ≥3% 或 CI 下界规则）以及各指标必须超 vLLM 还是允许持平。
  2. 确认性能验收矩阵中的参考环境拓扑（单引擎 TP4 vs 2×TP4 多副本）、KV dtype、Prefix Cache 档位、DSpark 是否进入首发无损门禁。

---

## 8. 一手来源索引（访问/核验日期均为 2026-12-24）

- Zealot 仓库内票据：[#12 地图](https://github.com/0xnicholas/Zealot/issues/12)、[#13 模型 artifact 核验](https://github.com/0xnicholas/Zealot/issues/13)、[#17 本票据](https://github.com/0xnicholas/Zealot/issues/17)、[#23 性能验收矩阵](https://github.com/0xnicholas/Zealot/issues/23)、[#25 参考环境准备](https://github.com/0xnicholas/Zealot/issues/25)、[#26 基线实测](https://github.com/0xnicholas/Zealot/issues/26)。
- vLLM 官方：
  - Release `v0.35.0` tag 指向 commit `4cc0dd4cb95e7cbe783e2532778520cfda95b914`（GitHub Git Ref API 核验）：<https://github.com/vllm-project/vllm/tree/4cc0dd4cb95e7cbe783e2532778520cfda95b914>
  - `vllm bench serve` 参数文档（固定 v0.35.0）：<https://docs.vllm.ai/en/v0.35.0/cli/bench/serve/>
  - `vllm bench latency` 参数文档（固定 v0.35.0，含 `--batch-size`、`--num-iters-warmup`、`--num-iters`、`--tokenizer-mode deepseek_v41`、`--disable-prefix-caching`、`--kv-cache-dtype` choices、`--language-model-only`、`--performance-mode`、`--custom-histogram-buckets`、`--kv-cache-metrics`）：<https://docs.vllm.ai/en/v0.35.0/cli/bench/latency/>
  - Benchmark CLI 与 `Understanding the Latency Metrics`（TTFT/ITL/TPOT 官方定义与投机解码差异、失败统计）：<https://docs.vllm.ai/en/latest/benchmarking/cli/>
  - Production Metrics（`vllm:kv_cache_usage_perc`、`vllm:num_preemptions`、`vllm:request_num_preemptions`、`vllm:num_requests_running`、`vllm:iteration_tokens_total`、spec decode 指标、`--custom-histogram-buckets`）：<https://docs.vllm.ai/en/stable/usage/metrics/>
  - Metrics 设计文档（monotonic clock 同进程原则、TPOT 公式、Prometheus TPOT=0 与 `bench serve` 排除差异、ITL 与投机输出关系、抢占计入 TTFT/ITL 区间、V1 recompute 取代 swap）：<https://docs.vllm.ai/en/stable/design/metrics/>
  - DeepSeek-V4.1-Flash 官方 vLLM 配方 YAML（固定 commit `d1cfd498cc2fc8c82a85fea438bbae15472df154`；含 `min_vllm_version: 0.31.0`、`--tokenizer-mode deepseek_v41`、`text_only`/`spec_decoding` opt-in 参数、H200 TP4 + `--engram-config '{"cpu_offload":true}'`、H100 TP8 内存约束与 DSpark JSON）：<https://github.com/vllm-project/recipes/blob/d1cfd498cc2fc8c82a85fea438bbae15472df154/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml>
- mistral.rs 官方：
  - Release `v0.9.5` tag 指向 commit `465191d0b0a7e2432d327b0de06204ab3f94d3a2`（GitHub Git Ref API 核验）：<https://github.com/EricLBuehler/mistral.rs/tree/465191d0b0a7e2432d327b0de06204ab3f94d3a2>
  - 支持模型列表（DeepSeek 仅列 V2/V3，架构匹配规则原文）：<https://docs.mistralrs.dev/reference/supported-models/>
  - `mistralrs bench` CLI 参数（`--prompt-len`、`--gen-len`、`--depth`、`--iterations` 默认 3、`--warmup` 默认 1、`--paged-attn`、`--pa-block-size`、`--gpu-memory-utilization`）：<https://docs.mistralrs.dev/reference/cli/bench/>
  - Docker 镜像 tag 规则与模型 revision 固定注意事项（`-m` 默认拉 main，需本地目录固定）：<https://docs.mistralrs.dev/guides/deploy/docker/>
  - 可观测性与 Prometheus 指标目录（`mistralrs_time_to_first_token_seconds`、`mistralrs_inter_token_latency_seconds` 按 engine token step 测量、KV blocks 系列 gauge、`mistralrs_paged_preemptions_total`、`mistralrs_sequences_capacity` 等）：<https://docs.mistralrs.dev/guides/deploy/observability/>
  - HTTP API 参考（SSE keep-alive 10s、`/api-doc/openapi.json` 按 build 提供、`/metrics` 行为、`usage` 扩展字段）：<https://docs.mistralrs.dev/reference/http-api/>
  - v0.8.2 发布基准报告（完整读取；用于对比口径批判，不作为 Zealot 基线）：<https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/releases/v0.8.2/report.md>
  - 模型支持列表说明：本研究同时核对了 mistral.rs master `3de766de0d2742f8362eef532d76f2be354bf9aa` 的 `docs/openapi.json` 中 `ignore_eos` schema（`ignore model EOS tokens while still honoring explicit stops and the token limit`）及 `min_tokens`/`cache_salt` 缺失情况。
- DeepSeek 官方：
  - `DeepSeek-V4.1-Flash-1017` 固定 commit：<https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518>
  - `DeepSeek-V4.1-Flash-1214` 模型卡与 commit（`74.1` 为初始版 MMLU-Pro 分数的核验来源为初始版 README）：<https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522> · <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md>
  - DeepInfer 官方 README（硬件支持范围 SM100 / Ascend 950，Pareto 基准卡数与 DSpark/确定性采样说明）：<https://github.com/deepseek-ai/DeepInfer>
- NVIDIA 官方：
  - Dynamo DeepSeek-V4.1-Flash 配方与实测性能表（8×B200/GB200/H200，2×TP4 与 P/D 分离拓扑，64K/400 负载）：<https://docs.nvidia.com/dynamo/dev/recipes/deepseek-v4-1-flash>
- Goodput 学术出处（由 vLLM `--goodput` 官方文档引用）：DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving，<https://arxiv.org/pdf/2401.09670>；Hao AI Lab 解读，<https://hao-ai-lab.github.io/blogs/distserve>。
