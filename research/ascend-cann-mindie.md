# 研究 vLLM Ascend、CANN 与 MindIE 的适配和基线路线

- **对应票据**：[Zealot #18「研究 vLLM Ascend、CANN 与 MindIE 的适配和基线路线」](https://github.com/0xnicholas/Zealot/issues/18)（标签 `wayfinder:research`，父地图 [#12](https://github.com/0xnicholas/Zealot/issues/12)）
- **调查日期**：2026-12-24（文中“当前/最新”均以该日期为准）
- **研究分支**：`research/ascend-cann-mindie`
- **术语对齐**：遵循工作区 `GLOSSARY.md`——「设备后端」「官方对照（当前指 MindIE LLM）」「性能基线」「参考环境」「支持矩阵」「无损解码」「参考实现」；MindIE LLM 是官方对照而非上游基线，vLLM / vLLM Ascend 是参考实现与 CUDA 基线。
- **研究方式与边界**：本机为 macOS、无昇腾硬件，**未在 NPU 上实测**任何 CANN/HCCL/Ascend C/MindIE 调用或性能。一手证据来自：① 固定 tag 的 `vllm-ascend` 官方源码（`raw.githubusercontent.com` 拉取的文件原文，本地逐行核对）；② CANN 官方开源仓 `gitcode.com/cann/*` 固定 commit 的 C 头文件与发布说明原文；③ 官方 Sphinx 静态文档（`docs.vllm.ai`）正文。本机到 GitHub `git clone` / tarball / 部分 raw 大文件的网络连接不稳定（多次超时或 DNS 丢包），少数文件未能取到原文，已在 §10 逐条列出为 `[未核验]`，不做猜测性补全。
- **证据分级**：
  - `[官方源码]`：已读取指定 tag / commit 的源码或头文件原文，引用链接指向对应版本路径。
  - `[官方文档]`：已读取官方文档站或发布说明正文。
  - `[社区生态]`：crates.io 第三方包、公开 issue/PR 等，非华为官方承诺。
  - `[旧票引用]`：引自本仓库既有研究分支报告（调查日期 2026-11-22 ~ 11-25）中已核实的官方事实，本次未在目标机器复验。
  - `[推断]` / `[建议]`：基于已核实事实的分析或工程建议，非官方陈述。
  - `[未核验]`：本次未能从一手来源确认的事实，落地前必须补验。

---

## 0. 结论速览

1. **版本基线必须整行冻结，且要区分“正式稳定行”与“模型驱动预发布行”。**
   - **正式稳定行（候选 A）**：vLLM `v0.30.0` + vllm-ascend `v0.30.0.post2`（2026-12-08 发布）+ CANN `9.2.1` + Ascend HDK `26.2.RC1` + PyTorch `2.10.0` / torch_npu `2.10.0.post7` + triton-ascend `3.6.0.post2`，Python 3.12（官方矩阵支持 `>=3.10,<3.13`）。`v0.30.0.post2` 的 `pyproject.toml` 固定 `torch==2.10.0`、`torch-npu==2.10.0.post7`、`triton-ascend==3.6.0.post2` `[官方源码]`。官方规则要求 vLLM 与 vllm-ascend 版本号一一对应、整行选用、禁止跨行混装 `[官方文档]`。
   - **模型驱动预发布行（候选 B，仅用于跟踪 V4.1-Flash 新特性）**：vLLM `v0.35.0` + vllm-ascend `v0.35.0rc1`（2026-12-22）锁定 CANN `9.3.0_20261203200000`（带日期戳的构建）、torch `2.13.0` / torch_npu `2.13.0.post1+dev20261216`（dev 构建，官方策略只允许 rc 用 dev 版 torch_npu）、triton-ascend `3.6.0+dev20261215`。CANN 官方发布说明仓里 `9.3.0/release-notes.md` 标题仍标注“（开发中）”（配套驱动 `26.3.0`），而 `9.2.5` 发布说明已存在（配套驱动同为 `26.2.RC1`），但 CANN 9.2.5 是否进入 vllm-ascend `v0.30.0.post2` 官方验证矩阵本次未核对 `[未核验]`——**不要自行把 9.2.5 替换进稳定行而不验证**。
2. **DeepSeek-V4.1-Flash 在昇腾上的主力落点是 Ascend 950DT，A2/A3 不能按 950DT 路径直接外推。**
   vllm-ascend `v0.35.0rc1` 把 **DeepSeek-V4.1-Flash** 列为核心模型，但其 Release Scope 表明确写的是 **950DT Products**（MXFP 权重、原生 FlashMLA attention、Engram、DSpark 投机解码、最高 1M 上下文等），主力精度/互联能力依赖 950 代。同一 release notes 的 Documentation 条目说明新增了 A2、A3、950DT 的部署与调优指导（包括 A2 的 `weight_nz_mode` 与 launcher 参数、A3 配置），说明 A2/A3 有部署指导路径；但 **A2（910B）上支持的精度格式、最小单机卡数/EP 规模与性能水平本次未读取到模型指南正文 `[未核验]`**，必须交由 #13（模型 artifact）与 #25（参考环境）核实。910B 也不具备 DeepEP-Ascend 要求的 950 UBMEM/URMA 硬件路径（见 `research/deepinfer-reusability`）。
3. **vLLM Ascend 是 vLLM 的 OOT（Out-Of-Tree）Python 插件，不是可独立剥离的 C++ 引擎。**
   它通过 setuptools entry points（`vllm.platform_plugins` + 4 个 `vllm.general_plugins`）挂入 vLLM V1，核心落点是 `NPUPlatform`（`PlatformEnum.OOT`、`device_type="npu"`、PyTorch `dispatch_key="PrivateUse1"`）、Worker / ModelRunner（V1 与 V2 双路径）、NPU AttentionBackend、`torch.ops._C_ascend` pybind11 扩展（链接 `torch`/`torch_npu`/`ascendcl`/`opapi` 等）以及 `torch.npu.NPUGraph` 图封装，并且大量使用 **monkey-patch** 修改 vLLM 配置与 Engine Core 行为。Zealot 的 Rust 设备后端**不能复用这一层 Python/PyTorch 对象边界**，只能复用其下层的 **CANN C API（ACL Runtime / ACLNN / HCCL）与 Ascend C 算子**，以及参考其行为做验证。
4. **CANN 的设备/内存/Stream/Event/Graph 均有稳定的 `extern "C"` C ABI，适合 Rust `dlopen` FFI，但有一批硬约束。**
   - 生命周期：`aclInit` 每进程只能调一次；Context 是线程状态，`aclrtSetDevice` 隐式建默认 context。
   - 内存：除 `aclrtMalloc` 外，vllm-ascend 自己的自定义分配器 `camem_allocator.cpp` 用 VMM（`ReserveMemAddress` → `MallocPhysical` → `MapMem` → `MemSetAccess`）实现显存虚拟映射。
   - Graph：CANN 原生 C 图捕获是 `aclmdlRI*`（CaptureBegin → CaptureEnd 直接产出可执行 `aclmdlRI` → `ExecuteAsync` → `Destroy`），**与 PyTorch 层 `torch.npu.NPUGraph` 和 GE `ge::Graph`/`aclgrph*`（C++ API）是三件不同的事**。ACL Graph 捕获有流资源上限（错误码 `207008` Stream resources insufficient），且全图重放要求输入地址固定。
5. **ACLNN 是 Rust 直接调内置算子的主通道；CANN 9.2 把部分算子拆到 `libopapi_transformer.so`，且枚举值跨库不通用。**
   - ACLNN 两阶段接口（`*GetWorkspaceSize` + 执行函数）与 `aclCreateTensor`/`aclOpExecutor` 都是不透明 C 指针类型，纯 C 可调。vllm-ascend 实际用 `dlopen(RTLD_LAZY)` + `dlsym` 查找，顺序为 `libcust_opapi.so`（自定义目录）→ `libcust_opapi.so`（默认目录）→ **`libopapi_transformer.so`（CANN 9.2 从 `libopapi.so` 拆出 transformer ACLNN 入口）** → `libopapi.so` `[官方源码]`。
   - **枚举陷阱（实证）**：BF16 在 `aclDataType` 中是 **`ACL_BF16 = 27`**，在 HCCL 中却是 **`HCCL_BFLOAT16 = 11`**——把 ACL 枚举直接传给 HCCL 会传错类型。必须分别映射。
   - **符号冲突实证**：`v0.35.0rc1` 把自带 Sparse Flash MLA 算子改名加 `_vllm` 后缀，因为原 ACLNN 符号与 CANN 内置符号冲突。自定义算子库与 CANN 内置库同名符号必须隔离。
6. **Rust 接入推荐路线：纯 `libloading` 运行时 `dlopen` 核心库 + 预编译 Ascend C 自定义算子包，避免把 PyTorch/GE 链进 Rust 主进程。**
   - 未发现华为官方 CANN Rust crate；crates.io 上的 `cann`/`cann-sys`（0.1.3，下载量仅约 200–270）和 `ruda-driver-cann`（0.3.4，libloading dlopen，下载约 2300）均为社区小项目，可参考其模式（尤其 `ruda-driver-cann` 的 `attach()`/`open_exclusive()` 区分所有权），不宜未经审计直接作为核心依赖。
   - `cann-sys/build.rs` 实证了链接期 `-l` 路线的痛苦：符号分散在 `libascendcl`/`libacl_rt`/`libopapi` 等多个库、传递依赖需 `-Wl,-rpath-link`、需 `--allow-shlib-undefined` 甚至全 `lib64` `--no-as-needed` 闭合，还依赖 `driver/lib64` 与插件/op_tiling 目录。运行时 `dlopen` + 正确配置容器 `LD_LIBRARY_PATH`（source CANN `set_env.sh`）让 Rust 主二进制在无 NPU/无 SDK 机器也能编译与跑单测。
7. **MindIE LLM 作为官方对照存在两个必须先向 #23/#24 暴露的硬风险：生命周期冻结 + 目标模型支持存疑。**
   - MindIE LLM 自 **3.1.0（2026-08）起官方宣布暂停功能演进，不再支持新模型和新特性**，最新镜像停在 3.1.0，官方推荐改为 MindIE Motor + vLLM Ascend；MindIE Motor 本身对接 vLLM Ascend / SGLang，不自带引擎 `[官方文档，经旧票核实]`。
   - MindIE LLM 3.1.0 官方 CANN 配套只到 `9.0.0/9.0.1/9.1.0`，910B 官方镜像内置 **CANN 9.0.1**（openEuler 24.03），与 vllm-ascend 稳定行 CANN 9.2.1 无交集，同机对照必须**两个独立容器**。
   - **更关键的是模型支持**：MindIE LLM 在 2026-08 已冻结新模型支持，本次未找到 MindIE LLM 官方支持 `DeepSeek-V4.1-Flash` 的证据 `[未核验]`。若 #13 确认首发模型确为 DeepSeek-V4.1-Flash，MindIE LLM 3.1.0 很可能无法承担该模型的「官方对照 / 性能基线」。地图 #12 与 `GLOSSARY.md` 目前把昇腾基线写死为 MindIE LLM——这一点必须在后续 #23/#24 决策票据中做预案（见 §7.5），本报告不修改地图。
8. **Benchmark 对照工具链首选 AISBench + 同一 OpenAI 压测客户端打两边，指标与正确性门禁分离。**
   AISBench 是 MindIE LLM 镜像内置的官方评测工具，vLLM Ascend 官方也有专门教程。其 `VLLMCustomAPIChat` 等 `attr="service"` 模型类型本质是 OpenAI Chat Completions HTTP 客户端，可同一套配置分别打 MindIE LLM 与 vLLM Ascend 服务；支持 `--mode perf --summarizer default_perf` 性能测试（输出汇总 `.csv`/`.json` 和逐请求明细 `_details.h5`/`_details.json`）以及真实数据集精度测试（可作无损/质量门禁）。跑 MindIE 时必须显式调大 `maxSeqLen`（默认只有 2560）等调度参数并注意 `httpsEnabled` 默认 true 与 Prefix Cache/SplitFuse 互斥。
9. **mistral.rs 没有昇腾支持，不能作为昇腾路径来源。**
   mistral.rs 基于 Candle，官方列出的加速器构建为 CUDA、Metal（以及 CPU/MKL/Accelerate），无 CANN/Ascend 后端 `[官方文档/仓库信息]`。GitHub 代码搜索 `ascend`/`npu` 的命中经核对来自 `descending`/`input` 等子串误报。昇腾设备后端只能自建 CANN FFI，不要从 mistral.rs 找昇腾实现。

---

## 1. 固定版本与官方兼容矩阵事实

### 1.1 已核实的发布与依赖（截至 2026-12-24）

| 组合 | 版本与发布日期 | CANN / 驱动 HDK | PyTorch / torch_npu / 其他 | 状态与依据 |
|---|---|---|---|---|
| 稳定候选 A | vLLM `v0.30.0`（2026-09-22）+ vllm-ascend `v0.30.0.post2`（2026-12-08） | CANN `9.2.1`（v0.30.0 官方矩阵），配套驱动 `26.2.RC1` | torch `2.10.0` / torch_npu `2.10.0.post7`；triton-ascend `3.6.0.post2`；`pyproject.toml` 另列 `transformers==5.14.1`、`memfabric-hybrid==1.3.0`、`memcache-hybrid==1.3.0` | v0.30.0 线有 post1（12-04）、post2（12-08）修复；`releases/v0.30.0` 为维护分支。依据：`[官方源码]` [pyproject.toml@v0.30.0.post2](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/pyproject.toml)、`[官方文档]` [CANN 9.2.1 release-notes](https://gitcode.com/cann/release-management/blob/master/9.2.1/release-notes.md)、[Versioning Policy](https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html) |
| 模型预发布行 B | vLLM `v0.35.0`（2026-12-08）+ vllm-ascend `v0.35.0rc1`（2026-12-22） | CANN `9.3.0_20261203200000`（镜像内预装或华为云镜像仓 CANN 基础镜像 `swr.cn-north-12.myhuaweicloud.com/atlas_inference/cann:9.3.0_20261203200000-*`） | torch `2.13.0` / torch_npu `2.13.0.post1+dev20261216`；triton-ascend `3.6.0+dev20261215`（nightly PyPI 源）；Python 3.12（镜像基线） | Release Candidate，不作正式性能基线承诺。依据：`[官方文档]` [v0.35.0rc1 Release Notes](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.35.0rc1) |

补充事实：
- vLLM 正式版已到 `v0.35.0`，但 vllm-ascend 正式稳定 tag 最新仍是 `v0.30.0.post2`（GitHub Releases 中排在它之后的正式 tag 只有旧线的 post 版；`v0.34.0rc1`（2026-12-03）与 `v0.35.0rc1` 都是预发布）——vllm-ascend 正式版对齐的是部分 vLLM 版本，且官方禁止跨行混装（版本不匹配报 `InvalidVersion`）`[官方文档/仓库 API]`。
- CANN 9.2.1 官方配套驱动为 **Ascend HDK 26.2.RC1**，并给出 CANN 8.5.2 / 9.0.X / 9.1.X / 9.2.X 与 HDK 25.0~26.2.RC1 的 Y/N 兼容矩阵（例如 CANN 9.1.X 不支持 HDK 25.0.X）`[官方文档]`。CANN 9.2.1 还给出独立组件版本与兼容矩阵：如 `cann-hccl 9.2.1`（GitCode tag `v9.2.1`）声明兼容 CANN 9.2.x / 9.1.x / 9.0.x / 8.5.2；`cann-bisheng-compiler` 为独立发布组件 `[官方文档]`。含义：HCCL 与编译器组件有自己的版本矩阵，查兼容时不能只看 Toolkit 一个大版本号。
- CANN 源码/头文件许可证：本次核对的 CANN 开源仓（`cann/runtime`、`cann/hccl`）头文件头部为 **CANN Open Software License Agreement Version 2.0**（Copyright Huawei）`[官方源码]`；vllm-ascend 代码为 **Apache-2.0** `[官方源码]`；MindIE LLM 代码仓为 **Mulan PSL v2**，但其文档标注 CC BY-SA 4.0、容器镜像下载需华为账号登录且公开页未展示镜像许可正文 `[旧票引用]`。对 Zealot（Apache-2.0）：引用/链接 CANN 动态库没问题，但若 vendor CANN 头文件或 MindIE 代码/文档需按各自许可证处理，尤其不要整段复制 CC BY-SA 4.0 文档进代码仓。

### 1.2 DeepSeek-V4.1-Flash 与硬件代际的关系

- vllm-ascend `v0.30.0.post2` 源码树中已存在 `vllm_ascend/models/deepseek_v41/`、`dsa_v41_cp.py`、`dsv4_skips_indexer_topk` 等实现 `[官方源码]`，说明 DeepSeek V4.1 适配并非只出现在 12-22 的 rc 中。
- 但 `v0.35.0rc1` 的核心性能特性（原生 FlashMLA on Ascend 950、MXFP 权重、Engram 跨 DP HBM/主机 offload、DeepEP 共享主机存储、MegaMoE DeepGEMM 等）都以 **Ascend 950DT** 为测量与发布范围 `[官方文档]`。A2（910B）能否跑 DeepSeek-V4.1-Flash、用什么权重精度与 `weight_nz_mode`、需要多少卡做 EP/TP，本报告未取得模型指南正文，标 `[未核验]`。
- 对 Zealot 地图“首轮只锁定一套 CUDA 参考环境、昇腾后适配”的直接影响（`[推断]`）：昇腾适配立项时应先按 #13/#25 核实首发模型在昇腾上的**硬件代际与最低卡数**（是 910B/A2 可行，还是必须 950DT），再决定 CANN 行与 Ascend C `SOC_VERSION`（`ascend910b1` vs `ascend950...`）；不同代际的算子包、注意力路径和图能力差异很大（例如 vllm-ascend CMake 对 `ascend950` 跳过 `vllm_ascend_kernels` 编译、且 `op_kernel` 分 `arch22`/`arch35` 两套目录）。

---

## 2. vLLM Ascend 硬件插件边界（基于 `v0.30.0.post2` 源码）

### 2.1 插件挂接机制：entry points + 全局 monkey-patch

`setup.py` 末尾的 `entry_points` 原文如下 `[官方源码]`（[setup.py](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/setup.py)）：

```python
entry_points={
    "vllm.platform_plugins": ["ascend = vllm_ascend:register"],
    "vllm.general_plugins": [
        "ascend_kv_connector = vllm_ascend:register_connector",
        "ascend_model_loader = vllm_ascend:register_model_loader",
        "ascend_service_profiling = vllm_ascend:register_service_profiling",
        "ascend_model = vllm_ascend:register_model",
    ],
    "ms_service_metric.providers": [
        "vllm-ascend = vllm_ascend.observability:get_metric_provider",
    ],
}
```

对应 `vllm_ascend/__init__.py` `[官方源码]`（[\_\_init\_\_.py](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/vllm_ascend/__init__.py)）：

- `register()` 只返回字符串 `"vllm_ascend.platform.NPUPlatform"`，由 vLLM 平台发现机制实例化。
- 其他 4 个 general plugin 入口都会调用 `_ensure_global_patch()` → `adapt_patch(is_global_patch=True)`。文件内 docstring 明确解释了原因：**vLLM 会在 Engine Core 子进程中加载 general plugins，所以影响调度器和引擎的全局 monkey-patch 必须通过这些入口在子进程内重新应用**。
- `register_connector()` 注册 KV transfer connector 与权重传输 engine；`register_model_loader()` 注册 netloader / rfork 权重加载器；`register_model()` 调用 `vllm_ascend.models.register_model()` 注册自有模型类（例如 DeepSeek V4/V4.1 的非通用实现）。
- `__init__.py` 顶层还做了 `triton.experimental.gluon` 兼容桩与 `_aggregate` 兼容补丁——说明插件导入本身就会改变 Python 进程全局状态。

### 2.2 `NPUPlatform` 边界与配置改写

`vllm_ascend/platform.py` 中 `NPUPlatform(Platform)` 的类属性与关键方法 `[官方源码]`（[platform.py](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/vllm_ascend/platform.py)）：

| 类别 | 具体实现 |
|---|---|
| 平台标识 | `_enum = PlatformEnum.OOT`；`device_name = "npu"`；`device_type = "npu"`；`ray_device_key = "NPU"`；`device_control_env_var = "ASCEND_RT_VISIBLE_DEVICES"`；`dispatch_key = "PrivateUse1"`（PyTorch 私有后端 dispatch key） |
| 编译栈 | `simple_compile_backend = "eager"`（关掉 inductor）；`get_compile_backend()` 返回自定义编译后端（内部用 `npugraph_ex` 或 FX 融合 pass），`get_pass_manager_cls()` 返回 `vllm_ascend.compilation.graph_fusion_pass_manager.GraphFusionPassManager` |
| 设备与内存钩子 | `set_device` / `manual_seed_all` / `get_device_name` / `get_device_capability` / `num_compute_units` / `get_device_total_memory` / `get_current_memory_usage` / `is_sleep_mode_available` / `is_cumem_allocator_available` / `is_pin_memory_available` / `get_device_uuid`（底层走 torch_npu / ACL） |
| 执行与通信后端选择 | `get_attn_backend_cls`（按 `hardware_profile` 和特性选 `attention_v1`/`mla_v1`/`sfa_v1` 等）/ `get_device_communicator_cls` / `get_static_graph_wrapper_cls`（返回 `vllm_ascend.compilation.acl_graph.ACLGraphWrapper`）/ `import_kernels` |
| 配置介入 | `pre_register_and_update` / `apply_config_platform_defaults` / `update_block_size_for_backend` / `check_and_update_config` / `_fix_incompatible_config` / `set_additional_forward_context` |

几个体现“深度耦合而非薄适配”的细节：
- 文件顶部直接 `os.environ["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"`，并默认把 `VLLM_USE_BREAKABLE_CUDAGRAPH` 设为 `"0"`（注释说明 upstream 对某些架构会默认打开 Breakable CUDAGraph，Ascend 上保持 opt-in）。
- `patch/platform/patch_use_v2_model_runner.py` 直接替换 `VllmConfig.use_v2_model_runner` property 与校验方法：在 Ascend 上 **MRV2 完全由 `VLLM_USE_V2_MODEL_RUNNER` 环境变量决定（未设置则返回 False）**，绕过上游按模型架构白名单/Triton 可用性做的门禁 `[官方源码]`。
- `ops/register_custom_ops.py` 使用 vLLM 的 `direct_register_custom_op` 注册自定义算子，闭包内直接读取 `vllm.forward_context.get_forward_context()`、`get_dp_group()`/`get_ep_group()` 做 MoE/EP all-gather 与 padding——**算子语义与 vLLM 全局并行组、forward context 深度绑定**。

### 2.3 Native（C++/Ascend C）扩展边界

根 `CMakeLists.txt` 与 `setup.py` 给出了插件原生部分的精确组成 `[官方源码]`（[CMakeLists.txt](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/CMakeLists.txt)）：

1. **`vllm_ascend_C`（pybind11 模块）**：由 `csrc/*.cpp`（含 171 KB 的 `torch_binding.cpp`、`torch_binding_meta.cpp`）与 `csrc/aclnn_torch_adapter/*.cpp` 编译。链接库清单为：
   - `torch`、`torch_npu`（C++ 张量与调度器耦合）；
   - `ascendcl`（ACL）；
   - `opapi`（ACLNN 算子库）；
   - `tiling_api`、`register`、`platform`、`ascendalog`（CANN 算子 tiling/注册/平台/日志库）；
   - `dl`，以及非 310P 时的 `vllm_ascend_kernels`。
   - rpath 设为 `$ORIGIN:$ORIGIN/lib:$ORIGIN/_cann_ops_custom/vendors/custom_transformer/op_api/lib` —— 指向随包构建的自定义 ACLNN 算子库目录。
   - CMake 在编译期做 CANN 能力探测（`check_cxx_source_compiles`）：如 `aclrtGetPhyDevIdByUserDevId`（用户逻辑设备 ID 与物理设备 ID 映射，映射 `CANN_DEVICE_ID_MAPPING` 宏）和 `aclrtMemcpyBatchAsync`（CANN 8.5+ 批量异步拷贝，不支持则回退 `aclrtMemcpyAsync` 循环）。**这是 Zealot 写 CANN FFI 时应照搬的做法：对 CANN 次版本间新增 API 做符号/能力探测，不假定全版本存在。**
2. **`vllm_ascend_kernels`（Ascend C 共享库）**：根 `CMakeLists.txt` 把 `csrc/kernels/*.cpp`（本地可见 `bgmv_expand.cpp`、`bgmv_shrink.cpp`、`sgmv_expand.cpp`、`sgmv_shrink.cpp` 等 LoRA 相关核）通过 `ascendc_library(vllm_ascend_kernels SHARED ...)` 编译成 `.so` 链接进 `vllm_ascend_C`（310P 与 950 跳过）。非 310P/950 编译时定义 `-DVLLM_ENABLE_ATB_AND_DIRECT_KERNELS` —— 说明除 Ascend C 与 ACLNN 外，插件还直接使用 **ATB（Ascend Transformer Boost）** 与直调 kernel 路径（ATB 是 C++ API，见 §5.3）。
3. **`build_aclnn` 步骤**：`setup.py` 在 CMake 构建前调用 `subprocess.check_call(["bash", "csrc/build_aclnn.sh", ROOT_DIR, envs.SOC_VERSION])` `[官方源码]` —— 说明大量自定义算子是以**标准 CANN 自定义算子包 + ACLNN 接口**形式构建安装的（`op_host` + `op_kernel`），而不是全部塞进 pybind11。

**边界小结（对 Zealot）**：vLLM Ascend 对上游 vLLM 的复用集中在**调度器、KV Cache 管理器、Engine Core、OpenAI Server、模型加载骨架**；它替换的是 Platform、Worker、ModelRunner、AttentionBackend、通信器、算子实现、量化与图封装，外加 monkey-patch 补丁层。Zealot 的「引擎核心」在 Rust 中自研，不需要 vllm-ascend 的 Platform/Worker/forward_context 层；真正可对照和剥离参考的是：`platform.py` 的能力参数与默认值选择、`csrc` 里对 ACL/ACLNN/HCCL 的具体调用方式，以及注意力/采样/MoE 算子的选型。

---

## 3. CANN 接口核验（设备 / 内存 / Stream / Event / 集合通信 / Graph）

### 3.1 通用约定与生命周期

除特别说明外，本节 C 原型均核对自 `gitcode.com/cann/runtime` 分支 `9.2.0` 的 commit [`07aea78d7394acf904ef9f893c4f8b395cc00eb8`](https://gitcode.com/cann/runtime/tree/07aea78d7394acf904ef9f893c4f8b395cc00eb8) 下的头文件（主要位于 `include/external/acl/`）`[官方源码]`：
- [`acl_rt.h`](https://gitcode.com/cann/runtime/blob/07aea78d7394acf904ef9f893c4f8b395cc00eb8/include/external/acl/acl_rt.h)、[`acl_base_rt.h`](https://gitcode.com/cann/runtime/blob/07aea78d7394acf904ef9f893c4f8b395cc00eb8/include/external/acl/acl_base_rt.h)、[`acl_rt_allocator.h`](https://gitcode.com/cann/runtime/blob/07aea78d7394acf904ef9f893c4f8b395cc00eb8/include/external/acl/acl_rt_allocator.h)。

通用性质：
- 函数以 `ACL_FUNC_VISIBILITY` 导出，包在 `#ifdef __cplusplus extern "C" {` 中；返回类型统一为 `aclError`（0 为 `ACL_SUCCESS`，非 0 为错误码）。
- 不透明句柄 typedef 为 `void*`：`aclrtStream`、`aclrtEvent`、`aclrtContext`（`acl_base_rt.h:46-49`）。对 Rust FFI 来说这些就是 `*mut c_void` 的非零包装类型。
- 最近错误详情：`ACL_FUNC_VISIBILITY const char* aclGetRecentErrMsg();`（`acl_rt.h:1136`）。错误消息是线程局部的 C 字符串指针，Rust 侧**必须立即 `CStr::to_string_lossy().into_owned()` 拷贝**，再调下一次 CANN API。
- 版本查询：`aclrtGetVersion` 在 CANN 9.2.0 已被标记废弃（计划 2027-09-30 后删除），官方替代是 `aclsysGetVersionNum` / `aclsysGetVersionStr` `[官方文档]`（CANN 9.2.1 release-notes）。同理，老教程里的 `rt*` legacy Runtime API（`rt_base.h` 中的 `rtMalloc`、`rtKernelLaunch` 等）在 CANN 9.x 已废弃并有明确删除时间表，**新 Rust 封装严禁使用 `rt*` legacy API，一律用 `aclrt*`/`acl*`**。

初始化与 Context：
```c
aclError aclInit(const char* configPath);          // 头文件注释明确：进程内只能调用一次；configPath 可为 NULL
aclError aclFinalize();
aclError aclrtCreateContext(aclrtContext* context, int32_t deviceId);
aclError aclrtDestroyContext(aclrtContext context);
aclError aclrtSetCurrentContext(aclrtContext context);
aclError aclrtGetCurrentContext(aclrtContext* context);
aclError aclrtSetDevice(int32_t deviceId);
aclError aclrtResetDevice(int32_t deviceId);
aclError aclrtGetDevice(int32_t* deviceId);
aclError aclrtGetDeviceCount(uint32_t* count);
aclError aclrtGetPhyDevIdByUserDevId(const int32_t userDevId, int32_t* const phyDevId); // line 5226
```
关键语义（直接取自头文件注释）：
- 若未显式调用 `aclrtCreateContext`，系统在 `aclrtSetDevice` 时隐式创建默认 context。
- 一个进程可建多个 context，但**当前线程同一时刻只能使用一个**（current context 是线程局部状态）；官方建议显式 `aclrtSetCurrentContext` 提高可维护性。
- `aclrtSetDevice` 多次对同一 device 调用只需一次 `aclrtResetDevice` 复位；同一 device 可被不同进程/线程使用。

### 3.2 设备内存（常规分配、Host 内存、VMM）

**线性/物理分配与 Host 内存**（`acl_rt.h`）：
```c
aclError aclrtMalloc(void** devPtr, size_t size, aclrtMemMallocPolicy policy);
aclError aclrtFree(void* devPtr);
aclError aclrtMallocHost(void** hostPtr, size_t size);
aclError aclrtFreeHost(void* hostPtr);
aclError aclrtHostRegister(void* ptr, uint64_t size, aclrtHostRegisterType type, void** devPtr);
aclError aclrtHostRegisterV2(void* ptr, uint64_t size, uint32_t flag);  // DeepInfer 亦通过 ctypes 直调此接口做 host pinning
aclError aclrtMemcpy(void* dst, size_t destMax, const void* src, size_t count, aclrtMemcpyKind kind);
aclError aclrtMemcpyAsync(void* dst, size_t destMax, const void* src, size_t count, aclrtMemcpyKind kind, aclrtStream stream);
aclError aclrtMemset(void* devPtr, size_t maxCount, int32_t value, size_t count);
aclError aclrtGetMemInfo(aclrtMemAttr attr, size_t* free, size_t* total);
aclError aclrtMemGetAllocationGranularity(...);  // line 3449，VMM 页粒度查询
```
- `aclrtMemcpyKind` 包含 `ACL_MEMCPY_HOST_TO_HOST`、`HOST_TO_DEVICE`、`DEVICE_TO_HOST`、`DEVICE_TO_DEVICE`、`DEFAULT` 及跨设备/内传类型。`destMax` 与 `count` 分离是 CANN 的防越界缓冲长度参数。
- `aclrtMemMallocPolicy` 有 `ACL_MEM_MALLOC_HUGE_FIRST`（默认首项）、`HUGE_ONLY`、`NORMAL_ONLY`、`HUGE1G_ONLY` 及 P2P 变体——昇腾显存分配有**大页（Huge Page）策略**，显存碎片与大页策略会影响 KV block 分配行为。
- `aclrtGetMemInfo` 的 `attr` 取 `ACL_HBM_MEM`（或 `ACL_HBM_MEM_HUGE`/`NORMAL`；另有 `ACL_DDR_MEM` 系列）——查询 HBM 剩余/总量用于 KV 容量规划时用 `ACL_HBM_MEM`。
- 流序内存分配（`aclrtMallocAsync`/`aclrtFreeAsync`）：`cann-sys` 的 allocator 模块和 `acl_rt_allocator.h` 存在，但本次未在已下载头文件中 grep 到 `aclrtMallocAsync` 原型，标记 `[未核验]`，落地时以容器内 `acl_rt*.h` 为准。

**VMM（虚拟内存管理）—— vllm-ascend `camem_allocator.cpp` 实证路径** `[官方源码]`（[camem_allocator.cpp](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/csrc/camem_allocator.cpp)）：

vllm-ascend 实现 `my_malloc`/`my_free` 自定义分配器时用的就是 VMM：
1. 分配粒度：`aclrtMemGetAllocationGranularity(&prop, ...)`，按粒度向上对齐 `size`（`alignedSize`）。
2. 预留虚拟地址：`aclrtReserveMemAddress(&d_mem, alignedSize, 0, nullptr, 0)`。
3. 分配物理内存句柄：`aclrtMallocPhysical(p_memHandle, size, &prop, 0)`（`aclrtPhysicalMemProp` 参数结构体）。
4. 映射：`aclrtMapMem(d_mem, size, 0, *p_memHandle, 0)`，随后 `aclrtMemSetAccess(virPtr, size, desc, count)` 设置访问权限。
5. 释放反向执行：`aclrtUnmapMem` → `aclrtFreePhysical(handle)` → `aclrtReleaseMemAddress(virPtr)`。

该文件还展示了一个重要的 Rust 并发细节：回调里先 `aclrtGetCurrentContext(&pctx)`，若不存在则 `aclrtCreateContext(&pctx, device)` 并 `aclrtSetCurrentContext(pctx)`——**因为分配器回调可能在非初始化线程触发，线程当前 context 必须自行确保**。

### 3.3 Stream

`acl_rt.h` 核实签名：
```c
aclError aclrtCreateStream(aclrtStream* stream);
aclError aclrtCreateStreamWithConfig(aclrtStream* stream, uint32_t priority, uint32_t flag);
aclError aclrtCreateStreamV2(aclrtStream* stream, const aclrtStreamConfigHandle* handle);
aclError aclrtDestroyStream(aclrtStream stream);
aclError aclrtSynchronizeStream(aclrtStream stream);
aclError aclrtSynchronizeStreamWithTimeout(aclrtStream stream, int32_t timeout);
aclError aclrtStreamQuery(aclrtStream stream, aclrtStreamStatus* status);
aclError aclrtStreamWaitEvent(aclrtStream stream, aclrtEvent event);
```
- 常用 flag：`ACL_STREAM_FAST_LAUNCH (0x1)`、`ACL_STREAM_FAST_SYNC (0x2)`、`ACL_STREAM_CPU_SCHEDULE (0x10)`、`ACL_STREAM_DEVICE_USE_ONLY (0x20)` 等（`acl_rt.h:36-41`）。
- **销毁安全约束（头文件原文）**：`aclrtDestroyStream` 注释明确写 *“Can only destroy streams created through the aclrtCreateStream interface”*，且 *“Before calling the aclrtDestroyStream interface to destroy the specified Stream, you need to call the aclrtSynchronizeStream interface to ensure that the tasks in the Stream have been completed.”* 紧随其后另有 force destroy 声明。
  - **对 Rust `Drop` 的要求**：Stream 包装类型必须记录创建方式以配对销毁函数；普通 `Drop` 不能静默在仍在排队的异步任务上销毁流（应在安全点先同步，或由 Worker 在同步后统一回收；`Drop` 里阻塞同步要在文档与超时策略中写明，避免关停卡死）。

### 3.4 Event

`acl_rt.h` 核实签名：
```c
aclError aclrtCreateEvent(aclrtEvent* event);
aclError aclrtCreateEventWithFlag(aclrtEvent* event, uint32_t flag);
aclError aclrtDestroyEvent(aclrtEvent event);
aclError aclrtRecordEvent(aclrtEvent event, aclrtStream stream);
aclError aclrtRecordEventWithFlag(aclrtEvent event, aclrtStream stream, uint32_t flag);
aclError aclrtQueryEvent(aclrtEvent event, aclrtEventStatus* status);
aclError aclrtSynchronizeEvent(aclrtEvent event);
aclError aclrtEventElapsedTime(float* ms, aclrtEvent startEvent, aclrtEvent endEvent);
```
- **注意不是 `aclrtEventQuery` 而是 `aclrtQueryEvent`**（C++ 社区记忆常写错，以头文件为准）。
- `acl_rt_api.h` 中存在 `static inline aclError aclrtSynchronizeEvent(aclrtEvent event, int32_t timeout)` —— 这是 **C++ header-only 内联重载**，符号表里导出的 C 函数只有单参数版本 `aclrtSynchronizeEvent(aclrtEvent)`（详见 §5.2 C++ 重载陷阱）。
- 常用 flag（`acl_rt.h:28-32`）：`ACL_EVENT_SYNC = 0x1`、`ACL_EVENT_CAPTURE_STREAM_PROGRESS = 0x2`、`ACL_EVENT_TIME_LINE = 0x8`（做 `EventElapsedTime` 计时用的事件标志）、`ACL_EVENT_IPC = 0x40`、`ACL_EVENT_EXTERNAL = 0x20`。`aclrtRecordEventWithFlag` 对应 flag 宏为 `ACL_EVENT_RECORD_DEFAULT = 0x0`、`ACL_EVENT_RECORD_EXTERNAL = 0x1`。
- 版本演进：`ACL_EVENT_EXTERNAL` 自 CANN 9.3.0 起被标记废弃，建议改用 `aclrtRecordEventWithFlag` 路径（见 `cann/runtime` [PR !5655](https://gitcode.com/cann/runtime/pull/5655)`[社区/官方仓 PR]`）。同时 `cann/runtime` issue [#1426](https://gitcode.com/cann/runtime/issues/1426)（2026-11）专门讨论修正 `aclrtDestroyEvent` 对未完成任务销毁的说明——佐证**销毁未完成的 event 存在生命周期风险**，Rust Event 包装销毁前应确认已 record 的任务完成或已同步。

### 3.5 集合通信：HCCL

来源：
- `gitcode.com/cann/hccl` 分支 `9.2.0`（commit [`c1ff07355d1e5f0bb7211c059be40fb2f110ac0c`](https://gitcode.com/cann/hccl/blob/c1ff07355d1e5f0bb7211c059be40fb2f110ac0c/include/hccl.h)）的 `include/hccl.h` 原文 `[官方源码]`；
- vllm-ascend `v0.30.0.post2` 的 [`pyhccl_wrapper.py`](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/vllm_ascend/distributed/device_communicators/pyhccl_wrapper.py) 与 [`pyhccl.py`](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/vllm_ascend/distributed/device_communicators/pyhccl.py)（用 Python `ctypes.CDLL` 动态加载并调用 `libhccl.so`）`[官方源码]`。

动态库加载：`HCCLLibrary` 通过 `ctypes.CDLL(so_file)` 加载 `find_hccl_library()` 找到的路径（或参数指定，找不到时报错提示可设环境变量 **`HCCL_SO_PATH`**），并全局缓存 `CDLL` 句柄避免重复加载。

`hccl.h` 头文件本身 `extern "C"`，并 `#include <hccl/hccl_types.h>`、`<hccl/hccl_comm.h>`、`<acl/acl.h>`。已核实的集合通信函数原型（`hccl.h` 原文）：
```c
HcclResult HcclAllReduce(void* sendBuf, void* recvBuf, uint64_t count, HcclDataType dataType, HcclReduceOp op, HcclComm comm, aclrtStream stream);
HcclResult HcclBroadcast(void* buf, uint64_t count, HcclDataType dataType, uint32_t root, HcclComm comm, aclrtStream stream);
HcclResult HcclReduceScatter(...);   // 另有 HcclReduceScatterV（变长）
HcclResult HcclAllGather(...);       // 另有 HcclAllGatherV（变长）
HcclResult HcclSend(void* sendBuf, uint64_t count, HcclDataType dataType, uint32_t destRank, HcclComm comm, aclrtStream stream);
HcclResult HcclRecv(void* recvBuf, uint64_t count, HcclDataType dataType, uint32_t srcRank, HcclComm comm, aclrtStream stream);
HcclResult HcclBatchSendRecv(HcclSendRecvItem* sendRecvInfo, uint32_t itemNum, HcclComm comm, aclrtStream stream);
```
从 `pyhccl_wrapper.py` 的 ctypes `argtypes` 核实的初始化/销毁接口：
- `const char* HcclGetErrorString(HcclResult code);`（`HcclResult` 为 `c_int`，`HcclComm` 为 `void*`）。
- `HcclResult HcclGetRootInfo(HcclRootInfo* rootInfo);` —— vllm-ascend 把 `hcclUniqueId` 定义为 `ctypes.c_byte * 4108`（4108 字节不透明结构）。**Rust 不要手写 4108，应在目标 CANN 头文件上用 bindgen 生成并 `static_assert` size/align**；4108 字节也未在本报告的 `hccl_types.h` 原文中二次核对（`[未核验]` 官方字段定义，但 vllm-ascend 生产代码如此使用）。
- `HcclResult HcclCommInitRootInfo(uint32_t nRanks, const HcclRootInfo* rootInfo, uint32_t rank, HcclComm* comm);`（注意最后一个参数是指向 `HcclComm` 的指针，即二级指针）。
- `HcclResult HcclCommDestroy(HcclComm comm);`。
- `HcclCommInitAll` / `HcclGetRankSize` / `HcclGetRankId` 本次未在源码片段中核实，标 `[未核验]`；`HcclCommInitRootInfo` 方案本身已足够支持 Rust 多进程 rank 各自传入 rank id 初始化（RootInfo 由 rank 0 生成后经任意带外通道如 TCP 广播）。

枚举映射（来自 `pyhccl_wrapper.py` 实测表，与 `acl_base_rt.h` 对比）：

| 类型 | `HcclDataType` 值 | `aclDataType`（`acl_base_rt.h`）对比 |
|---|---|---|
| FP16 | 3 (`hcclFloat16`) | `ACL_FLOAT16 = 1` |
| FP32 | 4 (`hcclFloat32`) | `ACL_FLOAT = 0` |
| **BF16** | **11 (`hcclBfloat16`)** | **`ACL_BF16 = 27`** |
| INT8 / UINT8 | 0 / 7 | `ACL_INT8 = 2` |

`HcclReduceOp`：`hcclSum=0`、`hcclProd=1`、`hcclMax=2`、`hcclMin=3`（注意与 MPI/NCCL 的枚举顺序不同，勿照搬 NCCL `ncclSum=0, ncclProd=1, ncclMax=2, ncclMin=3` 以外的记忆值——这里恰好前 4 个值与常见顺序相似但 dtype 完全不同，必须显式写映射表）。

HCCL 与 Rust 设备后端的交互语义（结合 `pyhccl.py`）：
- HCCL 原语都接收 `aclrtStream stream` —— **集合通信是异步提交到指定 stream 的**，同步靠 stream/event，而不是 CPU 阻塞返回。Rust 设备后端的 `all_reduce(stream, ...)` 语义可以直接建立在 HCCL stream 语义上（与 CUDA NCCL 高度同构）。
- `PyHcclCommunicator` 在 `world_size == 1` 时直接 `available=False, disabled=True`（单卡退化为空操作）；`[建议]` Zealot 通信抽象对 `world_size=1` 在引擎内做短路。
- 若同一进程混用 PyTorch `torch.distributed` 的 HCCL 后端与自管 HCCL，vllm-ascend 断言 `PyHcclCommunicator` 只能挂在**非 HCCL backend** 的 ProcessGroup 或 `StatelessProcessGroup` 上，避免进程组状态冲突。纯 Rust 后端自己持有 `HcclComm`、不与 PyTorch 共进程，可完全避开此冲突。
- 相关环境变量（来自 `platform.py` 与官方 Graph Mode 文档示例）：`ASCEND_RT_VISIBLE_DEVICES`（指定可见 NPU 卡号）、`HCCL_BUFFSIZE`（通信缓冲 MB 数，如 `1024`）、`HCCL_OP_EXPANSION_MODE`（如 `AIV`）、`HCCL_SO_PATH`。单机多卡走 HCCS（Atlas 800I A2 8 卡 Full mesh 拓扑见 `research/ascend-qwen-support`），跨机 RoCE 不在首发范围。

### 3.6 Graph：C 捕获接口 vs PyTorch ACLGraph vs GE 图编译

这是 CANN 里最容易混淆的一层，必须拆成三个独立概念：

**A. CANN 运行时流捕获（`aclmdlRI*`）—— 纯 C ABI，Rust 可直接用**

`acl_rt.h:4772` 起核实：
```c
typedef void* aclmdlRI; // 见头文件类型定义，模型实例句柄
aclError aclmdlRICaptureBegin(aclrtStream stream, aclmdlRICaptureMode mode);
aclError aclmdlRICaptureGetInfo(aclrtStream stream, aclmdlRICaptureStatus* status, aclmdlRI* modelRI);
aclError aclmdlRICaptureEnd(aclrtStream stream, aclmdlRI* modelRI);
aclError aclmdlRIExecuteAsync(aclmdlRI modelRI, aclrtStream stream);
aclError aclmdlRIExecute(aclmdlRI modelRI, int32_t timeout);          // 同步执行（带 timeout）
aclError aclmdlRIDestroy(aclmdlRI modelRI);
// 注意：aclmdlRICaptureEnd 直接返回可执行的 modelRI，无需再走离线模型 aclmdlLoadFromFile 流程
```
（注：`acl_rt.h` 还提供 `aclmdlRICaptureThreadExchangeMode(aclmdlRICaptureMode* mode)` 交换线程捕获模式，以及 `aclmdlRIKernelTaskParams`、`aclmdlRIEventRecordTaskParams` 等任务参数结构体——支撑捕获后任务参数更新。）

**关键区分**：`aclmdlLoadFromFile` / `aclmdlExecute`（文件加载离线模型执行）与这里的 `aclmdlRI*`（Model Runtime Instance 流捕获/实例执行）虽然前缀都是 `aclmdl`，但机制完全不同。`aclmdlRICaptureBegin` 到 `aclmdlRICaptureEnd` 之间在该 stream 上 launch 的 kernel/事件任务被录制成图实例，之后用 `aclmdlRIExecuteAsync` 重放到指定 stream。

**B. vLLM Ascend / torch_npu 的 ACLGraph —— 基于 `torch.npu.NPUGraph` 的上层封装**

官方 [Graph Mode Guide（v0.30.0 文档路径，检索于 2026-12-24）](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/graph_mode.html) 与 [`compilation/acl_graph.py`](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/vllm_ascend/compilation/acl_graph.py) 源码事实 `[官方文档/源码]`：

- 默认运行时图机制是 **`torch.npu.NPUGraph`**（capture/replay）。`ACLGraphEntry` 按 `BatchDescriptor`（batch/token 形状描述）缓存 `torch.npu.NPUGraph`，并记录 capture 时输入地址以在 replay 前校验地址一致性；capture 代码使用 `with torch.npu.graph(aclgraph, pool=self.graph_pool):`。
- 编译期优化与运行时捕获分离：
  - `Npugraph_ex`：编译期 FX 图优化（把 add+rms_norm 融合成 `npu_add_rms_norm` 等），`force_eager=True` 编译、本身不做捕获；Ascend 设 `use_inductor=False`。
  - `cudagraph_mode`：`NONE`（eager）、`PIECEWISE`（分段 capture/replay，segment 之间走 eager/attention op）、`FULL` / `FULL_DECODE_ONLY`（全图 capture/replay）、`FULL_AND_PIECEWISE`（混合批走 piecewise、均匀 decode 走全图，默认策略）。
  - **DeepSeek V4 / V4.1 Flash 默认使用 Breakable ACLGraph**（`VLLM_USE_BREAKABLE_CUDAGRAPH=1`），且文档说明这些模型已不使用 `torch.compile` 模型编译路径；官方同时公告 vLLM Ascend 的 `torch.compile` model compilation 路径及编译融合 passes 已废弃、计划下一版本移除（`v0.35.0rc1` release notes 同样公告了这条 deprecation，并建议试用 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`）。Breakable ACLGraph 选 `CompilationMode.NONE`、关闭 npugraph_ex，由 TorchNPU helper 在图 warmup 阶段收集 eager 算子做 static kernel 编译后再捕获，要求 **CANN ≥ 9.1** 和支持隔离静态 kernel 安装的 torch_npu。
  - 可选 `XliteGraph`（第三方/独立 `xlite` 包）按预分配 token budget 接管 decode-only 或全 batch，超出预算回退到原生路径；官方标注仍在大演进中。
- 注意力后端图模式兼容级别（官方表）：`attention_v1` 为 `ALWAYS`（支持混合 prefill/decode 批的图执行），`mla_v1`、`sfa_v1` 及其 CP 版本为 `UNIFORM_BATCH`（限制均匀 batch，全图更受限制）。平台可能在兼容性检查中把 `FULL` 降级为混合/分段甚至关闭图模式。
- **流资源耗尽（硬约束）**：ACL Graph 捕获受运行时流资源限制，超出时报错包含 **`207008`** 与 `Stream resources are insufficient` / `Insufficient_Stream_Resources`（`acl_graph.py` 的 `_is_stream_resource_capture_error` 也在匹配这些字符串）。官方缓解手段：升级 HDK/CANN；减少 `cudagraph_capture_sizes` / 降低 `max_cudagraph_capture_size`；以均匀 decode 为主的负载用 `FULL` / `FULL_DECODE_ONLY`；或 `enforce_eager=True` 临时关闭图。
- **Static kernel / SuperKernel**：可选静态 kernel 编译（默认关闭）在启动 warmup 时为固定 shape 编译算子二进制；SuperKernel 在静态 kernel + ACLGraph 捕获之上做算子二进制级合并，减少调度与启动开销。官方警告 `enable_static_kernel` 会让启动增加**数分钟到数十分钟**，且默认缓存目录为工作目录下 `./static_kernel_compile_outputs/`（改 CANN/torch_npu/自定义算子后需清缓存或用 `VLLM_DISABLE_COMPILE_CACHE=1`）。

**C. GE 图引擎（`aclgrph*` / `ge::Graph`）—— C++ API，不要与上面混淆**

`cann-sys` 源码与 `build.rs` 实证：`aclgrphParseONNX`、`aclgrphBuildModel` 等属于 GE 图构建/编译接口，头文件在 `include/parser/`、`include/ge/`，参数和类是 C++ 类型（如 `ge::Graph`），不能直接 `extern "C"` 绑定（`cann-sys` 专门写了 `ge_shim.cc` 用 C++17 编译成静态库并链 `libstdc++`）。Zealot Rust 引擎不需要 GE 构图，应只用 **A 层 `aclmdlRI*` C 捕获接口**（以及离线工具链预编译的算子二进制）。

**对 Zealot Rust 图能力的映射结论 `[推断]`**：
- Rust 侧 Graph 抽象应对应「可捕获一段 stream 上的 kernel 序列 → 产出可重放句柄 → 在 stream 上 replay」，底层用 `aclmdlRICapture*` / `aclmdlRIExecuteAsync`（CUDA 对应 CUDA Graph 的 `cudaStreamBeginCapture`/`cudaGraphLaunch`）。
- 支撑全图重放的前提是**输入地址与 KV metadata 指针固定**：引擎需预分配固定 input buffer（token ids、positions、block tables、slot mapping 等）并在每次 replay 前用异步 H2D 拷贝原地刷新，而不是每次新建 tensor；分段图（piecewise）只捕获层内可融合算子段，attention/动态调度部分保持 eager launch。
- 捕获需要的显存池与 stream 必须专用，且不同 shape bucket 的图数量要设上限（防 `207008` 与显存膨胀），提供 eager 回退开关。

---

## 4. 算子路径：ACLNN、Ascend C 与 ATB

### 4.1 ACLNN 两阶段调用协议（Rust 直接调算子的首选通道）

`vllm-ascend` 的 [`csrc/aclnn_torch_adapter/op_api_common.h`](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/csrc/aclnn_torch_adapter/op_api_common.h)（`EXEC_NPU_CMD` 宏与 `ConvertType`）给出了与 torch_npu 解耦也能看懂的纯 C 协议 `[官方源码]`：

1. **不透明 C 类型**（该文件第 43-58 行 typedef）：
   ```c
   typedef struct aclOpExecutor aclOpExecutor;
   typedef struct aclTensor aclTensor;
   typedef struct aclScalar aclScalar;
   typedef struct aclIntArray aclIntArray;
   typedef struct aclTensorList aclTensorList;
   ```
   全部是 forward-declared 不透明 struct 指针，Rust 用 `*mut c_void`（或 `#[repr(C)]` 空 struct 指针）即可表示，**无需任何 C++ 布局知识**。
2. **创建张量描述 `aclCreateTensor`**（函数指针 typedef 原文）：
   ```c
   aclTensor* (*aclCreateTensor)(
       const int64_t* view_dims, uint64_t view_dims_num,
       aclDataType data_type,
       const int64_t* stride, int64_t offset, aclFormat format,
       const int64_t* storage_dims, uint64_t storage_dims_num,
       void* tensor_data);   // 设备地址指针
   // 对应销毁：int (*aclDestroyTensor)(const aclTensor* tensor);
   ```
   注意 `tensor_data` 是**裸设备地址**，`aclTensor` 只是 view/dtype/strides/format 描述符，不负责释放底层显存（显存生命周期由 Zealot 的 Buffer 所有者管）。`aclCreateTensor` / `aclDestroyTensor` 的符号在 `libascendcl.so` 还是其他 nnopbase 库中，由 `cann-sys` 的符号探测和 vllm-ascend 的动态 dlsym 实践共同说明：**它们常不在 `libascendcl.so` 里**，需通过下面的 op_api 库组查找。官方声明头文件具体路径（`acl_meta.h` / nnopbase 头文件）本次未取原文，标 `[未核验]`，在目标容器 `$ASCEND_HOME_PATH/include` 下核实。
3. **两段式执行**：
   - 第一段：`aclnnXxxGetWorkspaceSize(输入 aclTensor*..., ..., uint64_t* workspaceSize, aclOpExecutor** executor)`，返回 0 表示成功并算出 workspace 字节数与 executor。
   - 第二段：分配 `workspaceSize` 字节设备内存（可为 0 传 null），调用 `aclnnXxx(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)` 提交到 stream。函数签名 typedef 原文为 `int (*)(void*, uint64_t, aclOpExecutor*, const aclrtStream)`，返回非 0 时用 `aclGetRecentErrMsg()` 取错误信息。
   - 临时参数释放：`aclDestroyTensor` 等销毁描述符；nnopbase 大内存机制涉及 `InitHugeMemThreadLocal` / `UnInitHugeMemThreadLocal` / `ReleaseHugeMem`（vllm-ascend 在调用前后调用，做 workspace 复用时应注意其线程局部状态）。
   - **异步生命周期**：`aclnnXxx` 返回只代表任务**入队 stream**，`workspace` 和输入/输出设备内存必须在 stream 完成（Event/Sync）前保持有效。`executor` 能否跨多次 launch 复用取决于算子与模式（静态图/动态 shape），未核实前按「每次调用或按 shape 缓存并在 stream 同步后销毁」保守处理 `[推断]`。
4. **动态库与符号查找顺序（CANN 9.2 必知）**：`GetOpApiFuncAddr` 用 `dlopen(name, RTLD_LAZY)` + `dlsym`，顺序为：
   1. 自定义算子路径列表中的 `libcust_opapi.so`；
   2. 默认自定义路径中的 `libcust_opapi.so`；
   3. **`libopapi_transformer.so`**（源码注释原文：*“CANN 9.2 splits transformer ACLNN entry points out of libopapi.so.”* 并且这样也允许 CANN 9.2 的 ops-transformer 包跑在 CANN 9.1 base image 上）；
   4. **`libopapi.so`**（通用算子）。
   这套顺序可以直接翻译成 Rust `libloading` 的 `Symbol` 查询循环，彻底避开静态 `-lopapi` 找不到 transformer 算子或自定义算子的问题。
5. **命名冲突风险**：`v0.35.0rc1` release notes 明确把内置的 Sparse Flash MLA 算子改名为 `sparse_flash_mla_vllm` / `sparse_flash_mla_metadata_vllm`，原因是原 ACLNN 符号与 CANN 自带符号冲突（同时保留 `torch.ops._C_ascend` 接口不变）`[官方文档]`。Zealot 自定义 Ascend C 算子的算子名/ACLNN 前缀必须与 CANN 内置前缀隔离（建议统一 `zealot_` 前缀），Rust 加载自定义算子时显式指定 `libcust_opapi.so` 完整路径而非依赖全局符号可见性（`RTLD_LOCAL`）。

### 4.2 Ascend C 编程模型与两种交付路径

以 `csrc/kernels/bgmv_shrink.cpp` 为实证 `[官方源码]`（[bgmv_shrink.cpp](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/csrc/kernels/bgmv_shrink.cpp)）：
- 头文件 `#include "kernel_operator.h"`；kernel 实现为 `__aicore__` 类/成员函数，构造接收 `AscendC::TPipe* pipe`，通过 `pipe_->InitBuffer(inQueueX_, BUFFER_NUM, TILE_LENGTH * sizeof(X_T))` 管理片上缓冲（UB），通过 `__gm__` 指针调用 `SetGlobalBuffer` 映射全局显存；`TILE_LENGTH`（如 11776）等分块参数由 host tiling 配合决定。
- **CANN 9.2.1 的 Ascend C API 清理（直接影响新算子写法）** `[官方文档]`（[CANN 9.2.1 release-notes 删除和废弃特性](https://gitcode.com/cann/release-management/blob/master/9.2.1/release-notes.md)）：
  - 废弃所有以 `_sync` 结尾的同步接口（asc-devkit !5789）；
  - 废弃 v1~v4 接口并提供替代（!3710）；
  - 废弃 `asc_get_block_num` / `asc_get_block_idx`，指引使用编译器关键字（!5216）。
  结论：不要照抄 2024/2025 年网上的 Ascend C 示例里的 `_sync` 同步或 `asc_get_block_num`；新 kernel 按锁定 CANN 版本的 `asc-devkit` 文档写。

**路径一：标准 CANN 自定义算子包 + ACLNN 接口（推荐用于 Rust）**

在 vllm-ascend 中体现为 `csrc/build_aclnn.sh` + `csrc/<类别>/<算子名>/` 目录结构 `[官方源码]`：
- `op_host/`：
  - `*_def.cpp`（算子定义与注册，`OP_ADD` 类宏）、`*_infershape.cpp`（shape 推导）、`*_tiling.cpp` / `*_tiling.h` / `*_tiling_register.cpp`（host 侧 tiling 计算与注册）；
  - `op_api/aclnn_<name>.cpp` / `.h`：手写或 `msopgen` 生成的 ACLNN 封装，最终把核函数 launch 到 `aclrtStream`。
- `op_kernel/`：Ascend C 核函数源码（`op_kernel/*.cpp`、`arch22/`、`arch35/` 分代目录、`*_tiling_data.h`）。
- 构建产物安装为带 vendor 名的算子包，对外暴露 **`libcust_opapi.so`** 与自定义 tiling/proto 库，运行时由 ACLNN 调用链（`GetOpApiFuncAddr` 的第一优先级）或 `torch_npu` 自定义算子注册调用。vllm-ascend 的 CMake rpath 明确包含 `vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib`。
- CANN 官方还提供 `msopgen`（算子工程生成工具，GitHub `Ascend` 组织有 `msopgen` 仓 `[官方生态]`）生成上述骨架。

**路径二：直接编译 Ascend C 为共享库（`ascendc_library`）并直调 kernel**

根 `CMakeLists.txt` 的定位逻辑（已逐行核实）：
```cmake
if(EXISTS ${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake)
elseif(EXISTS ${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
elseif(EXISTS ${ASCEND_HOME_PATH}/ascendc_devkit/tikcpp/samples/cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_HOME_PATH}/ascendc_devkit/tikcpp/samples/cmake)
else()
    message(FATAL_ERROR "ascendc_kernel_cmake does not exist...")
endif()
include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)
ascendc_library(vllm_ascend_kernels SHARED ${VLLM_ASCEND_CUSTOM_OP})
```
- 编译入口需要 `SOC_VERSION`（`setup.py` 默认从本机芯片探测，可显式指定）：文档注释给出示例 A2 `ascend910b1`、A3 `ascend910_9391`、300I `ascend310p1`、A5 为 `ascend950` 开头 `[官方源码]`。
- 工具链组件：Ascend C cmake 包（`ascendc_kernel_cmake`）、`bisheng` 编译器（CANN 9.2.1 组件表 `cann-bisheng-compiler`）与 `ccec`（vllm-ascend `csrc/cmake/func.cmake` 中出现 `ccec_g`、`ccec_O0` 选项）`[官方源码/文档]`。根 CMake 还要求 `CMAKE_CXX_STANDARD 17`、`cmake_minimum_required(VERSION 3.16)`（`pyproject.toml` build-system 要求 `cmake>=3.26`）。
- 核函数加载后可用 C API 直调：`aclrtLaunchKernel` 原型已在 `acl_rt.h:3353` 核实：
  ```c
  typedef void* aclrtFuncHandle;
  aclError aclrtLaunchKernel(aclrtFuncHandle funcHandle, uint32_t numBlocks,
                             const void* argsData, size_t argsSize, aclrtStream stream);
  ```
  它接收打包好的参数 buffer（`argsData` + `argsSize`）与 block 数，纯 C 可调。**但如何从 Ascend C 编译产物获取 `aclrtFuncHandle`（binary 加载/函数查找 API）本次未核对头文件，标 `[未核验]`**；直调还需自己用 host 侧 `tiling_api` 算 tiling 并按 ABI 排布参数内存，工作量与维护成本高于 ACLNN 两段式。

**路径三：ATB（Ascend Transformer Boost）—— MindIE 主要在用，C++ 接口**

- vllm-ascend 在非 310P/950 编译中定义 `VLLM_ENABLE_ATB_AND_DIRECT_KERNELS` `[官方源码]`；MindIE LLM 的模型执行库就是 ATB Models（`atb_llm`）`[旧票引用]`。
- ATB 的公开编程接口是 C++（`atb::Operation`、图/张量 C++ 对象与命名空间），不像 `aclrt`/`aclnn` 那样是平坦 C ABI；Rust 直接调用需要一层 `extern "C"` C++ shim 动态库，并承担 libstdc++ ABI 一致性风险。`[建议]` 首发阶段 Rust 后端优先用 ACLNN + 必要自定义 Ascend C 算子，ATB 仅作为理解 MindIE 性能来源的参考；若未来某个融合大算子只在 ATB 有，可封装成独立 C++ shim `.so` 用 `dlopen` 隔离加载，而非静态链进 Rust 二进制主体。

### 4.3 Ascend C 与 Rust 工具链分工建议

`[建议]` 按解耦程度从高到低排序：
1. **首选：算子包与 Rust 二进制分离构建。** 自定义 Ascend C 算子在含 CANN Toolkit 的固定构建容器（按目标 `SOC_VERSION` 交叉或原生编译）里用官方 CMake / `ascendc.cmake` / `msopgen` 预编译成 vendor 算子包；部署时安装/挂载该包与 `libcust_opapi.so`；Rust 侧完全用 `libloading` 在运行时加载并走 `aclnn<Name>GetWorkspaceSize` + `aclnn<Name>` FFI。Cargo 的 `build.rs` 只负责（可选地）记录期望的算子包版本/哈希，**不在 `cargo build` 时现场跑 `bisheng`**。好处：
   - 开发机/CI 无 CANN 也能 `cargo build` 与跑非设备单测；
   - Ascend C 编译错误与 Rust 编译错误解耦；
   - 支持矩阵（芯片 + `SOC_VERSION` + 算子包版本 + CANN 版本）清晰可查（符合 GLOSSARY「支持矩阵」）。
2. **可选：build.rs 调 CMake 构建独立 `.so` 再由 Rust `dlopen`**（不链接进 Rust 主可执行文件，只产出 `.so` 放 `OUT_DIR` 并在运行期 `libloading` 打开）。这样能避开 §5.1 的传递链接地狱，同时保持一键构建；前提是构建环境已 source CANN `set_env.sh` 且设好 `SOC_VERSION`。
3. **不推荐：把 `vllm_ascend_C` / `torch_npu` C++ 扩展当 Rust 后端库链接。** 那会把 PyTorch 的 `at::Tensor`、Python/GIL 和 `torch_npu` 生命周期带进 Zealot 进程，Rust 引擎核心会被 Python 对象模型反向绑架。

---

## 5. Rust CANN FFI 约束与工具链评估

### 5.1 链接模型：为什么推荐 `dlopen` / `libloading` 而不是静态 `-l` 链接

三种方式的真实依据：
- **静态/链接期链接 `libascendcl.so`**（`cann-sys 0.1.3` 的 `build.rs` 实证了全部细节，[源码 crate](https://crates.io/crates/cann-sys/0.1.3)，仓库 [cann-rs/cann-rs](https://github.com/cann-rs/cann-rs)）：
  - 查找 SDK 靠环境变量优先级 `ASCEND_TOOLKIT_HOME` → `ASCEND_HOME_PATH` → `ASCEND_AICPU_PATH` → `ASCEND_HOME` → `ASCEND_OPP_PATH`（取父目录），要求同时存在 `include/acl/acl_rt.h` 与 `lib64/libascendcl.so`。
  - **符号库归属漂移**：`aclsysGetVersionStr`/`aclsysGetVersionNum` 在部分版本不在 `libascendcl.so` 而在 `libacl_rt.so` / `libascend_common.so`；`aclCreateTensor`、`aclnnMatmul` 等更在 `libopapi.so`/`libnnopbase.so` 等其他库里。`cann-sys` 被迫自己解析 ELF `.dynsym` 来探测哪个 `.so` 真正导出符号（而不是字符串搜索头文件，因为头文件声明不代表库导出）。
  - **传递依赖不闭合**：`libascendcl.so` 依赖 `liberror_manager` 等，GNU ld 解析 `DT_NEEDED` 时不看 `-rpath` 只看 **`-rpath-link`**；插件/op_tiling 目录（`lib64/plugin/opskernel`、`lib64/plugin/nnengine`、`opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux`）以及 `/usr/local/Ascend/driver/lib64` 都要进搜索路径；还需要 `-Wl,--allow-shlib-undefined`，最终 `cann-sys` 甚至用 `--no-as-needed` 把 `lib64` 下全部库链一遍来闭合 `libdvpp_op_base`/`gert` 等交叉引用。
  - **头文件声明与 C++ inline 并存**：`acl_rt_api.h` 有 7 个重载和 16 个模板函数（见 CANN runtime 仓相关 PR 描述与本地 `acl_rt_api.h` 内容），bindgen 不加分流配置容易生成无法链接的 C 声明。
- **运行时 `dlopen`（`libloading`）**：
  - 实证案例 1：vllm-ascend 自己的 `pyhccl_wrapper.py` 对 HCCL 就是纯 `ctypes.CDLL` + 函数指针签名表（dlopen HCCL，HCCL 内部再依赖 ACL stream），ACLNN 也是 `op_api_common.h` 的 `dlopen`/`dlsym`。
  - 实证案例 2：社区 crate `ruda-driver-cann 0.3.4`（[crates.io](https://crates.io/crates/ruda-driver-cann/0.3.4)，2026-12-20 发布，累计下载约 2299 次，仓库 [shuqi2077/RUDA](https://github.com/shuqi2077/RUDA)）——描述明确写 *“Dynamically loaded AscendCL interfaces; no SDK is needed at build time”*，仅依赖 `libloading 0.8.9`；区分 `borrowed attach()`（生命周期归调用方）与 `open_exclusive()`（拥有 `aclInit`/`aclFinalize` 生命周期）；文档自述也坦承 *“This is still not a complete generic Runtime/Backend”*。
  - 实证案例 3：社区 crate `velta-cann 0.1.0` / `burn-cann 0.1.0`（gitcode `u011089432/velta`）——宣传用 runtime `dlopen` 提供 CANN runtime、ACLNN 绑定与 AclGraph 封装，并给 Burn 写了 `burn-cann` 后端；但发布仅 6 / 3 次下载，极早期 `[社区生态]`。
  - **结论**：`dlopen` 路线在 CANN 生态里不仅有第三方 Rust 实践，vLLM Ascend 自身的 HCCL 和 ACLNN 调用就是这么做的。运行时库搜索路径由容器环境（`set_env.sh` 导出的 `LD_LIBRARY_PATH`）和显式候选路径共同决定，不依赖链接器闭合整个 CANN `.so` 依赖图。
  - 环境变量注意：CANN 9.2 安装布局除传统 `${ASCEND_HOME_PATH}/lib64` 外，release notes 还出现了 `${install_path}/cann/include/acl/...` 的新路径写法——dlopen 查找函数应支持「显式配置路径 → `ASCEND_TOOLKIT_HOME`/`ASCEND_HOME_PATH` 下已知 `lib64` 子目录 → `LD_LIBRARY_PATH` → 系统默认 dlopen 名」多候选回退，不要写死单一路径。

### 5.2 ABI / C++ 边界与类型陷阱清单

| 约束 | 证据 | 对 Rust 的具体要求 |
|---|---|---|
| `acl_rt.h` / `acl_base_rt.h` / `hccl.h` 是 `extern "C"` | 头文件原文 | `extern "C"` 或 `libloading` 声明安全直接；句柄 `void*` 包装为不透明 newtype |
| `acl_rt_api.h` 的重载/模板只是 C++ inline 包装 | `acl_rt_api.h:22`（`aclrtSynchronizeStreamWithTimeout` 的 inline 转发）、`:76`（`aclrtMemcpyAsync<T,U>` 模板） | bindgen 必须 blocklist 这些模板/重载头文件（只 bind 纯 C 头），只声明 C 函数本体，避免调用不存在的重载符号 |
| GE 图引擎（`aclgrph*`/`ge::`）与 ATB（`atb::`）是 C++ API | `cann-sys` `ge_shim.cc` 需 C++17 + `libstdc++` | 不进主 FFI 面；确需调用时用独立 C++ `.so` 导出 `extern "C"` 薄函数，`dlopen` 隔离 |
| `vllm_ascend_C` 与 `torch_npu` 绑定全是 `at::Tensor` C++ ABI | `CMakeLists.txt` 链接 `Torch`、`torch_npu` | Rust 不链入；跨进程或纯 C 自定义 shim 边界都不传 `at::Tensor` |
| `aclDataType` ≠ `HcclDataType` | `ACL_BF16=27` vs `hcclBfloat16=11` | 写显式的 `From<RustDtype> for AclDataType` 与 `for HcclDataType` 两张映射表，加单元测试断言数值 |
| 结构体大小敏感（如 `HcclRootInfo` 4108B 字节数组） | `pyhccl_wrapper.py` `c_byte * 4108` | 在固定 CANN 版本容器内跑 `bindgen` 生成结构体，或在生成绑定里写 `const _: [(); 4108] = [(); size_of::<HcclRootInfo>()]` 类编译期断言；禁止手估 padding |
| CANN 次版本 API 增删与废弃 | `aclrtMemcpyBatchAsync`（8.5+）、`aclrtGetPhyDevIdByUserDevId` 的 CMake 探测；`aclrtGetVersion` 9.2 废弃；`ACL_EVENT_EXTERNAL` 9.3 起废弃 | FFI 绑定采用「必选核心符号 + 可选符号 `Option<Symbol>` 探测」；对可选 API（批量 memcpy 等）在无符号时优雅回退循环实现；废弃符号一律不用 |
| CANN 自带 ACLNN 符号与自定义算子同名冲突 | `v0.35.0rc1` 将 sparse_flash_mla 改名为 `_vllm` 避免冲突 | 自定义算子前缀 `zealot_`；`libloading` 以库句柄 + `dlsym` 精确取符号，不用全局 `dlsym(RTLD_DEFAULT, ...)` |

### 5.3 生命周期、线程、内存安全与 Rust 异步运行时

1. **全局单例与 `aclInit`/`aclFinalize`**：
   - `aclInit` 每进程一次；多个动态库各自 `aclFinalize` 会摧毁同进程其他用户状态（参考 `ruda-driver-cann` 区分 `attach`/`open_exclusive`）。
   - Rust 侧用 `OnceLock<Arc<CannRuntime>>`（内部持 `libloading::Library` 句柄与初始化标志）管理进程级运行时；`aclFinalize` 只在进程退出/显式全局 shutdown 且无活跃设备资源时由 owner 调用，普通 `Drop` 不碰它。`Library` 句柄必须活得比所有函数指针/句柄久（`Arc` 引用计数绑定到每个 `Device`/`Stream`/`Comm` 上）。
2. **线程与 Context 亲和**：
   - 当前 context 属于 OS 线程。Tokio worker 是多线程池，**绝不能在任意 Tokio task 迁移线程后直接调 `aclrtSetDevice` 或 launch kernel** 并假定后续还在同一线程。
   - `[建议]` 每个 NPU device 绑定专属执行线程（OS thread 或单线程 actor 队列），在启动时 `aclrtSetDevice(deviceId)` / 创建并绑定 context；所有算子 launch、graph capture/replay、同步、Stream/Event/HCCL 操作与资源 `Drop` 都通过 channel 投递到该 device 线程执行（这与 NCCL/CUDA Rust 后端的 device worker thread 模式一致，也与 `camem_allocator.cpp` 回调中显式检查 context 的做法呼应）。引擎核心只需拿到 channel handle（`Send + Sync`），底层裸句柄类型本身不实现 `Send`/`Sync`（除非明确只在锁保护的 device 线程上下文访问）。
3. **异步缓冲区与 Event fence**：
   - `aclrtMemcpyAsync`（尤其 H2D 的 host 源内存）、ACLNN workspace、kernel 参数缓冲、输出缓冲，在 stream 完成前禁止释放或复用。Host 临时参数若传给异步接口，要么用 pinned host buffer（`aclrtMallocHost`）+ 事件回收池，要么先拷入设备常驻 staging buffer。
   - Event 的 Rust 包装状态机建议为 `Created → Recorded(stream)`：对 `Recorded` 状态调用 `Drop` 时，若句柄不可安全销毁（如未完成任务销毁约束，issue #1426），应交给 device 线程在 stream fence 后延迟回收（reclaim queue）。这正是 GLOSSARY「设备后端」要避免“仅同步最低接口”的地方——设备后端内部提供异步 fence，引擎核心 KV block 释放挂钩到 fence 完成回调/轮询，而不是每次 block 释放都同步整卡。
4. **FFI 回调安全**：若注册 host 内存分配器回调、stream 状态回调或任务异常回调（`acl_rt.h` 有 `aclrtStreamStateCallback` 类型定义）：
   - 回调 extern "C" 函数内部必须 `std::panic::catch_unwind` 包裹，禁止 Rust panic 穿越 C 栈（UB）；
   - 回调线程不可假设已有 context（参照 `camem_allocator.cpp` 先查/建 context），也不可在回调里直接同步等待同一 stream（自死锁）。
5. **错误处理与超时/取消**：
   - 所有返回码检查 `== 0`（`ACL_SUCCESS`）/`HcclResult` 成功码（用 `HcclGetErrorString` 取描述）；错误消息立刻转 Rust 字符串。
   - 卡死防护：用 `aclrtSynchronizeStreamWithTimeout(stream, timeout_ms)` 和 `aclrtSetOpWaitTimeout`（`acl_rt.h:3107`）设置算子等待超时（vllm-ascend `v0.35.0rc1` 也新增了 `npu_op_timeout_seconds` 配合容错框架）。设备后端应把「stream 超时/异常」上报引擎核心做 worker 隔离或故障处理，而不是让调度线程无限阻塞。
   - 取消语义：CANN 层取消一个已提交 stream 的安全方式有限，在线推理请求取消应落在**引擎核心调度层**（当前 decode step 跑完后把请求从 batch 剔除，后续 slot/KV 回收等 fence），不要为了即时取消强杀 stream/device（会连带杀掉同 batch 其他请求）。
6. **多进程与 HCCL**：每个 NPU rank 一个独立进程（与 vLLM/vllm-ascend 和 Zealot 多 worker 思路一致）时，各自进程 `aclInit`/`SetDevice(local_rank)`；跨进程显存共享如需 KV transfer 可用 `aclrtIpcMem`（DeepInfer 用 `aclrtIpcMemImportByKey` 等，注意其注释记录的 2MB 对齐与 peer access 约束 `[旧票引用]`）或 HCCL，不走共享内存指针直传。

### 5.4 所需工具链与环境矩阵（汇总）

| 阶段 | 必需工具/环境 | 非必需（因为推荐 dlopen/预编译解耦） |
|---|---|---|
| Rust 引擎核心与 FFI 封装开发（macOS/x86 Linux 开发机） | Rust stable toolchain（目标 Linux 用 `x86_64-unknown-linux-gnu` 或 `aarch64-unknown-linux-gnu`），`libloading` | **无需** CANN SDK、**无需** PyTorch/torch_npu、无需 NPU（运行期动态加载，符号用常量表或 `cfg` 门控） |
| 生成/校验 Rust FFI 绑定 | 在锁定 CANN 版本的容器内用 `bindgen` 针对纯 C 头（`acl/acl_rt.h`、`acl/acl_base_rt.h`、`hccl/hccl.h` 及其依赖头、opbase 的 acl_tensor/acl_meta 相关头）生成；建议把生成后的 `.rs` 提交进仓库（`cann-sys-sys` 式 vendor 绑定），CI 用脚本定期对锁定 CANN 镜像重生成比对 | 不需要在每个开发者的 build.rs 里跑 bindgen + libclang（避免 libclang 版本差异与 CANN include 路径依赖） |
| Ascend C 自定义算子编译 | 目标 `SOC_VERSION` 对应的 Linux CANN Toolkit + Ops（含 `tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake` 或 `compiler/...`）、`bisheng` 编译器、Ascend C 头（`kernel_operator.h`）、`cmake`（建议对齐 `>=3.26`）、系统 GCC/Clang（C++17）、`SOC_VERSION` 与 `ASCEND_HOME_PATH`/`ASCEND_TOOLKIT_HOME` 环境 | 若不在 Cargo build 中现场编译，Rust 构建本身不依赖 `bisheng` |
| 运行参考环境（对应地图「参考环境」概念） | 与目标卡型号匹配的 Ascend HDK 驱动/固件（如 CANN 9.2.1 配套 `26.2.RC1`），宿主机安装；容器内匹配整行矩阵的 CANN Toolkit + Ops（+ NNAL，如 `9.2.1`）、自定义 `zealot` 算子 vendor 包、正确的 `LD_LIBRARY_PATH`（source `set_env.sh`） | 运行 Zealot Rust 推理本体**不需要 Python、torch、torch_npu、vLLM、triton-ascend**（除非额外引入 Python 侧工具） |
| 容器设备与驱动挂载（对照 MindIE/vllm-ascend 官方部署指南） | `/dev/davinci0..N`（按需指定卡号）、`/dev/davinci_manager`、`/dev/devmm_svm`、`/dev/hisi_hdc`，设备权限 `rwm`；只读挂 `/usr/local/Ascend/driver`、`/usr/local/dcmi`、`/usr/local/bin/npu-smi`、`/usr/local/sbin`；`--net=host` 与足够的 `--shm-size` | 参考 `[旧票引用]`（MindIE LLM 与 vllm-ascend 官方容器指南一致） |

---

## 6. 可复用语义 vs vLLM 专属实现（给 #20 / #24 的直接输入）

### 6.1 语义映射表

| 领域 | 可复用语义（进 Zealot 设备后端核心接口） | CANN 具体实现细节（封装在 CANN 后端内） | vLLM Ascend 专属（**不进** Zealot 设备后端） |
|---|---|---|---|
| 平台/设备发现 | 设备数量、设备 ID（逻辑 ordinal）与物理 ID 映射、SoC/型号名、HBM 总/空闲容量、compute units 数（用于 SM/AICore 级能力判断） | `aclrtGetDeviceCount`、`aclrtSetDevice`、`aclrtGetDevice`、`aclrtGetPhyDevIdByUserDevId`、`aclrtGetSocName`、`aclrtGetMemInfo(ACL_HBM_MEM,...)` | `NPUPlatform` 类、`PlatformEnum.OOT`、`ray_device_key`、PyTorch `torch.device("npu")` / `PrivateUse1` dispatch |
| Context 与线程 | 设备上下文绑定、线程亲和保证（每个设备执行上下文可安全调用） | `aclInit`（进程一次）、`aclrtCreateContext`/`SetCurrentContext`/`GetCurrentContext`、`aclrtResetDevice` | vLLM 多进程 worker env 初始化、`torch.npu.set_device` |
| 内存分配与释放 | Device Buffer 句柄与所有权、Host pinned Buffer、异步 D2H/H2D/D2D copy、memset、容量查询、可选 VMM/池化扩展 | `aclrtMalloc`/`Free`（含 HugePage policy）、`aclrtMallocHost`/`FreeHost`、`aclrtMemcpyAsync`/`BatchAsync`（可选符号探测）、VMM `Reserve/MallocPhysical/MapMem/MemSetAccess` | `is_cumem_allocator_available` 接 vLLM 的显存统计、`torch_npu` caching allocator 的 Python 配置钩子 |
| Stream | 创建（可带优先级/fast launch 参数）、句柄传递、同步/超时同步、查询状态、`Stream` 间等待（`wait_stream` 语义可由 Event 组合） | `aclrtCreateStream`/`WithConfig`/`DestroyStream`（配对销毁 + 先同步约束）/`SynchronizeStreamWithTimeout`/`StreamQuery` | `torch.npu.Stream` 对象、`current_stream()` 从 Python 线程局部状态读取 |
| Event | 创建（可请求计时精度）、record 到 stream、`stream_wait_event`、query 状态、host synchronize、elapsed time（ms）；支持跨流 fence 以延后释放 KV block | `aclrtCreateEventWithFlag`（`ACL_EVENT_TIME_LINE`）、`RecordEvent`/`WithFlag`、`StreamWaitEvent`、`QueryEvent`、`SynchronizeEvent`、`EventElapsedTime` | PyTorch `torch.npu.Event` 与 vLLM `forward_context` 里的事件池 |
| 集合通信 | Comm 初始化（rank/world_size/设备绑定/root info 交换）、destroy、`all_reduce`/`all_gather`/`reduce_scatter`/`broadcast`/`send`/`recv` **异步下发到指定 Stream**、dtype 与 reduce op 抽象、`world_size=1` 退化 | `libhccl.so` dlopen、`HcclGetRootInfo`/`HcclCommInitRootInfo`、`HcclAllReduce` 等；BF16=11 等 HCCL 专属枚举映射；`ASCEND_RT_VISIBLE_DEVICES` | `PyHcclCommunicator` 对 `torch.distributed.ProcessGroup` 的断言、`StatelessProcessGroup`、vLLM `get_tp_group()`/`get_ep_group()` 全局单例 |
| Graph | 捕获上下文（在专用 stream 上 begin/end capture）、可重放 Graph 句柄、`replay(stream)`、按 shape/bucket 缓存策略（后端内部或 Worker 层）、固定地址输入约定、eager 回退开关 | `aclmdlRICaptureBegin`/`CaptureEnd`/`ExecuteAsync`/`Destroy`；`aclmdlRI` 更新结构（后续可选）；VMM 图内存池与流资源上限（`207008` 错误识别） | `torch.npu.NPUGraph`、`torch.npu.graph(..., pool=...)`、`ACLGraphWrapper`（包装 `BatchDescriptor`/`CUDAGraphMode`）、`Npugraph_ex` FX 编译、`VllmConfig` compilation_config 改写、`xlite` |
| 算子执行 | 张量视图描述（shape/strides/offset/dtype/format/device ptr）→ 算子 launch 到指定 Stream + workspace 需求；后端内建算子调度 | ACLNN 两段式 `GetWorkspaceSize` + launch；`aclCreateTensor`/`DestroyTensor`；`libcust_opapi.so`/`libopapi_transformer.so`/`libopapi.so` dlopen 顺序；Ascend C vendor 算子包 | `torch.ops._C_ascend` pybind11 函数、`torch.library`/`direct_register_custom_op` 注册、`forward_context`/`_EXTRA_CTX` 隐式传参、`csrc/torch_binding.cpp` 的 meta tensor 注册（`torch_binding_meta.cpp` 是给 PyTorch fake tensor/meta 推导用的） |

### 6.2 需要为昇腾保留的硬件专属能力（不要压平成最小公共接口）

GLOSSARY 明确「设备后端」要 *“允许后端保留硬件专属优化能力”*，避免 *“统一接口屏蔽硬件特性”*。对照调研，CANN 侧应保留的能力扩展点（`[建议]`）：
- **流捕获粒度与模式**：CANN 支持全图、分段（piecewise）以及 Breakable 思路（即不依赖编译器融合 pass，只把连续 kernel 段捕获成图），且均匀 decode batch 与混合 batch 的最优模式不同（`FULL_DECODE_ONLY` 思想）。
- **VMM 与可扩展显存段**：`aclrtReserveMemAddress` + 物理页映射允许 KV cache 以虚拟连续、物理分页方式增长，配合大页策略管理 TLB。
- **HugePage 分配策略与内存属性查询**：`aclrtMemMallocPolicy` 的大页选项对 KV 大池分配和跨卡 P2P 行为有影响。
- **多流并行与跨流 Event**：HCCL 通信流、KV offload 拷贝流与计算流重叠（vllm-ascend 有 multistream overlap 和 update_stream 机制）；设备后端 Stream/Event API 必须原生一等公民支持。
- **算子原语融合选择**：CANN 有专门的融合算子（如 `npu_add_rms_norm`、融合 RoPE/量化算子、FlashAttention/PagedAttention 融合算子）；设备后端允许模型执行层通过后端特定算子接口调用这些融合算子，而不是拆成通用逐元素算子丧失性能。
- **图内存池与捕获预算控制**：提供图捕获专用显存池与最大 bucket 数配置，防 `207008` 流资源耗尽。

---

## 7. MindIE LLM 作为官方对照的 Benchmark 能力与基线路线

### 7.1 官方对照的定位冲突与生命周期事实

地图 #12 和 `GLOSSARY.md` 把「官方对照」定义为 **MindIE LLM**（在同一硬件与模型上校准正确性和性能上界），把「性能基线」定义为昇腾对照 MindIE LLM 的实测结果。本研究核实到以下必须进入决策视野的事实：

1. **MindIE LLM 已冻结新模型与新特性演进** `[官方文档，经旧票核实]`：
   - 官方原文（MindIE LLM `v3.1.0` 发布分支文档 `docs/zh/user_guide/user_manual/introduction.md`）：*“MindIE LLM 组件自3.1.0版本起暂停后续功能演进，现有功能维持维护状态，不再支持新特性和新模型。推荐使用 MindIE Motor+vLLM Ascend 部署推理服务。”*（链接：<https://gitcode.com/Ascend/MindIE-LLM/blob/v3.1.0/docs/zh/user_guide/user_manual/introduction.md>；镜像 tag 说明也写明最新镜像为 3.1.0，之后不再发布新镜像：<https://gitcode.com/Ascend/MindIE-LLM/blob/master/docker/support_tag.md>）。
   - 3.1.0 发布于 2026-08-19，发布说明标注维护周期三个月；代码为 Mulan PSL v2（可修改自用），但引擎演进已停止。
   - **MindIE Motor 不是替代引擎**：MindIE Motor 是面向 PD 分离/多实例的请求调度编排层，官方明确对接 **vLLM Ascend** 和 SGLang，自身不带推理引擎（3.2.0 已删除 EngineServer 模块）`[官方文档，经旧票核实]`。
2. **软件栈版本行与 vLLM Ascend 稳定行没有交集**：
   - MindIE LLM 3.1.0 官方 CANN 配套表只列 `9.0.0 / 9.0.1 / 9.1.0`；910B 已发布官方镜像 tag 为 `3.1.0-cann9.0.1-torch_npu2.9.0.post4-910b-openeuler24.03_lts-py3.11`（即 910B 官方镜像实际是 **CANN 9.0.1 + torch_npu 2.9.0.post4 + openEuler 24.03 + Python 3.11**）。
   - vllm-ascend `v0.30.0.post2` 验证行是 **CANN 9.2.1 + torch_npu 2.10.0.post7**。
   - 含义（`[推断]`）：同一台昇腾机器上跑对照，宿主机只装一份驱动/固件（HDK），但**必须在两个独立容器里分别运行 MindIE LLM 官方镜像和 vllm-ascend 官方镜像**，每个容器内绑定各自匹配的 CANN 运行时。宿主机驱动 HDK 能否同时满足 CANN 9.0.1（MindIE 镜像）与 CANN 9.2.1（vllm-ascend）：CANN 9.2.1 release notes 的兼容表显示 CANN 9.0.X 兼容多代 HDK，但 26.2.RC1 与 CANN 9.0.1 的具体 Y/N 格及 MindIE 官方对高版本 HDK 的支持需实测确认 `[待验证]`（CANN 驱动向后兼容老 CANN 通常是设计目标，但 MindIE 冻结后的验证范围官方不再扩展）。
3. **目标模型匹配风险（最大不确定项）**：
   - MindIE LLM 3.1.0 模型支持列表（`docs/zh/user_guide/model_support_list.md`，2026-11 核实版本）以 Qwen2/Qwen3、DeepSeek-V3/R1 等为主，本次未找到其官方支持 `DeepSeek-V4.1-Flash` 的条目 `[未核验]`。
   - 由于它自 3.1.0 起“不再支持新模型”，而 DeepSeek-V4.1-Flash 的昇腾主力优化集中在后续 CANN 9.2/9.3 + 950DT 生态，**MindIE LLM 3.1.0 很可能根本无法加载 DeepSeek-V4.1-Flash**。
   - 若确实如此，地图 #12 的「昇腾对照 MindIE LLM」与 GLOSSARY 的「官方对照当前指 MindIE LLM」对首发模型就不成立。这是需要在 #23（支持矩阵/性能验收矩阵）和 #24（CANN 与昇腾接入路线）明确裁决的决策点，本研究给出预案（§7.5），不擅自修改地图。

### 7.2 MindIE LLM 对外服务接口（压测可打的面）

来源 `[官方文档，经旧票核实]`（<https://gitcode.com/Ascend/MindIE-LLM/blob/master/docs/zh/user_guide/user_manual/service_APIs_usage_guidance.md> 与 `service_parameter_configuration.md`）：

- OpenAI 兼容接口：`POST /v1/chat/completions`、`POST /v1/completions`，另有 `GET /v1/models`、`POST /generate`（TGI/vLLM 风格）、`/health`、`/metrics` 等。
- `openAiSupport` 默认值为 `"vllm"` —— 即 `/v1/chat/completions` 默认使用 **vLLM 兼容的 OpenAI 方言**（这对复用 AISBench 的 `VLLMCustomAPIChat` 客户端、vLLM 压测脚本和 Zealot 自己的 OpenAI 压测客户端很有利；改成其他值才是原生 OpenAI 严格语义）。
- 注意 MindIE Server 的 HTTPS 与安全配置：`httpsEnabled` 默认是 **true**（默认要求 CA、服务证书、私钥、CRL、KMC 密钥库，支持双向 TLS）。在内网同机压测时必须按官方安全文档显式关闭 HTTPS 或让压测客户端配好证书/跳过校验（跳过证书校验的具体配置以 AISBench 客户端与 MindIE 安全参数文档为准），否则会直接握手失败。

### 7.3 官方 Benchmark 工具：AISBench（同时适用于 MindIE 与 vLLM Ascend）

AISBench 在 MindIE LLM 官方镜像内已集成（`pip show ais_bench_benchmark` 可查安装路径）`[旧票引用，官方快速入门]`；vLLM Ascend 官方文档站也有《Using AISBench》教程，本次已读取全文 `[官方文档]`（<https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/evaluation/using_ais_bench.html>）。AISBench 源码仓：<https://github.com/AISBench/benchmark>，官方文档：<https://ais-bench-benchmark.readthedocs.io/en/latest/>。

已核实的具体用法（来自 vLLM Ascend 官方教程及 AISBench 官方文档/配置）：
- **安装**：
  ```bash
  git clone https://github.com/AISBench/benchmark.git
  cd benchmark/
  pip3 install -e ./ --use-pep517
  pip3 install -r requirements/api.txt -r requirements/extra.txt
  ais_bench -h
  ```
- **模型配置**（编辑 `ais_bench/benchmark/configs/models/vllm_api/` 下对应 `.py` 文件）：模型类型用 `VLLMCustomAPIChat`（对应非流式/流式配置名 `vllm_api_general_chat`、`vllm_api_general_stream`、`vllm_api_stream_chat` 等；AISBench 官方运行模式文档示例给出 `ais_bench --models vllm_api_general_stream --datasets synthetic_gen --mode perf`，官方运行模式页：<https://ais-bench-benchmark.readthedocs.io/en/latest/base_tutorials/all_params/mode.html>）。
  官方教程中的模型字典字段（已核实）：
  ```python
  from ais_bench.benchmark.models import VLLMCustomAPIChat
  models = [
      dict(
          attr="service",                     # "service"=服务端推理，"local"=本地推理
          type=VLLMCustomAPIChat,
          abbr="vllm-api-general-chat",       # 结果目录与文件前缀名
          path="/path/to/weights",            # tokenizer/模型路径（视配置而定）
          model="model_name",                 # 服务端 model 名
          request_rate=0,                     # 0 = 不限速发压（尽快打满），>0 按指定速率发请求
          retry=2,
          host_ip="localhost",
          host_port=8000,                     # 打 MindIE 时改为 MindIE Server 端口与 IP
          max_out_len=32768,                  # max_out_len + 输入长度需 < 服务端 max_model_len
          batch_size=32,                      # 并发请求批量
          trust_remote_code=False,
          generation_kwargs=dict(temperature=0.6, top_k=10, top_p=0.95, seed=None, repetition_penalty=1.03),
      )
  ]
  ```
  （性能压测时把 `generation_kwargs` 固定为确定性采样（如 greedy/temperature=0）并配合固定输出长度，避免随机停止长度污染吞吐对比。）
- **负载生成（`synthetic_gen` 合成数据集）**：vLLM Ascend 官方文档给出的 `synthetic_config.py` 片段可生成指定长度分布的随机/合成 prompt：
  ```python
  synthetic_config = {
      "Type": "string",
      "RequestCount": 5,
      "TrustRemoteCode": False,
      "StringConfig": {
          "Input": {
              "Method": "uniform",
              "Params": {"MinValue": 131072, "MaxValue": 131072}
          },
          # 输出长度对应 StringConfig 下的 Output 段（同结构配置）；
          # 具体 Output 键名/默认值以锁定 AISBench 版本的 synthetic_config.py 原文为准 [未逐行核验]
      }
  }
  ```
  来源：<https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/dynamic_chunk_pipeline_parallel.html>（教程中同时指向 AISBench 性能评估文档）。固定 `MinValue == MaxValue` 即可构造**精确固定输入长度**（如 8K = 8192）；Output 同理固定长度即可测严格对齐的 Prefill/Decode 吞吐。
- **执行与产物**：
  - 性能模式命令（官方教程原文格式）：
    `ais_bench --models vllm_api_general_chat --datasets <dataset_config> --summarizer default_perf --mode perf`
    （`synthetic_gen` 负载也可按官方运行模式文档用 `--datasets synthetic_gen`；是否加 `--summarizer default_perf` 以该版本默认 summarizer 配置为准。）
  - 性能结果目录 `outputs/default/<timestamp>/` 下包含：
    - `configs/`（合并后的完整配置快照，天然适合存档复现条件）；
    - `logs/performances/...`；
    - `performances/<abbr>/`：**`.csv`、`.json`（汇总指标）、`_details.h5` 与 `_details.json`（逐请求详细数据！）、`.html` 图（含 RPS 分布图）**。有逐请求明细意味着 Zealot 可自己重算任意分位数并核验口径，不依赖工具默认汇总方式。
  - 精度模式：`ais_bench --models ... --datasets ceval_gen_0_shot_cot_chat_prompt.py --mode all --dump-eval-details --merge-ds`（支持 C-Eval、MMLU、GPQA、MATH-500、LiveCodeBench、AIME 2024、GSM8K 等），输出 `predictions/`（原始输出文本）、`results/`（评分）、`summary/`（csv/md/txt 总分表）——**同一工具可承担昇腾侧正确性/精度门禁**。
- **指标口径**：MindIE 与 vllm-ascend 官方均使用 **TTFT（首 token 时延）、TPOT（每输出 token 时延）、E2EL（端到端请求时延）、Request Throughput、Output Token Throughput（输出 token/s）**；AISBench `default_perf` 通常还汇总 ITL 及 P50/P90/P99 等统计分位（具体列名/键名以锁定版本的 `.json` 输出实测为准，标 `[字段名未逐项核验]`）。报告 Zealot 单流解码指标时，同时写 `TPOT(ms)` 与换算 `1 / TPOT(s)` 的 `tok/s`，避免与「整批吞吐 TPS」混淆（呼应地图中 74.1 TPS 单流解码口径）。

### 7.4 MindIE LLM 侧跑基准必须改的配置与互斥约束

来源 `[官方文档，经旧票核实]`（`service_parameter_configuration.md`、`prefix_cache.md`、`split_fuse.md` 与 `release_notes.md`，链接见 §11）：

- **默认调度参数远小于模型标称能力**，不改就会截断或拒绝长上下文负载：
  - `maxSeqLen = 2560`、`maxInputTokenLen = 2048`、`maxIterTimes = 512`（全局最大输出长度）；
  - `maxBatchSize = 200`（decode 最大 batch）、`maxPrefillBatchSize = 50`、`maxPrefillTokens = 8192`（单次 prefill 总 token 上限）；
  - `maxQueueDelayMicroseconds = 5000`、`maxFirstTokenWaitTime = 2500 ms`；
  - `npuMemSize`（NPU 显存分配预算）与上述 batch/token 上限、KV block 数直接相关，需按可用 HBM 调整。
  例如跑 8K 输入、并发 8 的基线，必须显式设置 `maxSeqLen >= 8192 + 输出长度`、`maxInputTokenLen >= 8192`、合理 `maxIterTimes` 与 `maxPrefillTokens`。
- **特性互斥（对照公平性硬约束）**：
  - Qwen 上 Prefix Cache 与 SplitFuse（chunked prefill）、Multi-LoRA 存在互斥（以官方特性矩阵与 3.1.0 release notes 为准）；SplitFuse 还不能与 Function Call、并行解码/MTP、长序列特性同时开启。
  - 图模式：MindIE LLM 自身模型多用 `atbgraph`（例如 Qwen3-8B 官方矩阵 `atbgraph` ✅、`aclgraph` ❌ `[旧票引用]`）——它的默认执行图后端与 vLLM Ascend 的 ACLGraph 不是同一种机制，对比时记录各自实际生效的图模式与配置。
  - 对比 vLLM Ascend 与 MindIE 时，必须显式对齐或成对报告：Prefix Cache 开/关、Chunked Prefill（SplitFuse）开/关与 chunk size（对应 vLLM 的 `max_num_batched_tokens`）、MTP/投机解码开/关、量化格式、最大并发与 batch 上限。不能一边开着 Prefix Cache 跑重复前缀、另一边关着比吞吐。

### 7.5 可复现的昇腾对照基线规程与路线预案 `[建议]`

**通用规程（无论最终官方对照选谁，都可复用）**：
1. **固定参考环境**：记录并锁定硬件型号与 HBM 容量（如 Atlas 800I A2 64GB HCCS 款，排除 32GB 款混入）、CPU 架构与 governor、宿主机 HDK 驱动/固件版本、两个容器镜像的 tag + digest、容器内 CANN/torch_npu 版本。容器通过 `ASCEND_VISIBLE_DEVICES` 或 `ASCEND_RT_VISIBLE_DEVICES` 锁定**同一组物理 NPU**。
2. **模型与权重一致性**：同一个模型权重文件目录（只读挂载给两个容器共享使用，保证字节级一致），同一 tokenizer、`trust_remote_code=False`、同一精度/量化格式。若 MindIE 用 BF16 而 vLLM Ascend 某特性依赖量化权重，两类配置不能放在同一组性能基线对比，须分开列矩阵。
3. **公平负载矩阵**：用 AISBench `synthetic_gen` 固定 Input/Output 长度（例如 Prefill 8K 输入 + 固定输出，Decode 单流 8K 上下文固定输出 token 数等），扫描并发档位（1、8、16… 或按模型定位定）；Prefix Cache 默认**关闭**做冷前缀基线，Prefix Cache 命中场景作为独立场景单列；每个点跑若干 warmup 请求（含触发 graph capture）→ 正式跑 `RequestCount` 足够大（并覆盖多个 batch 周期）的请求 → 重复至少 3 次取中位或报告均值+区间，所有原始 `_details.json` 归档。
4. **指标与正确性双门禁**：
   - 性能：TTFT（均值与 P90/P99）、TPOT / 单流 decode tok/s、Output Token Throughput、Request Throughput、E2EL、实际并发、失败/超时请求数（非 0 错误率的轮次作废或单独标注）。
   - 正确性/无损：先用 AISBench 数据集模式（如 GSM8K / C-Eval 等，固定 `seed` 与 `generation_kwargs`）核验 MindIE、vLLM Ascend、Zealot 三者的精度差距在约定阈值内，再测性能——满足 GLOSSARY「无损解码」与地图「正确性与性能提升独立门禁」。

**给 #23 / #24 的基线路线预案（回应地图与现实的冲突）**：

- **预案 A：MindIE LLM 3.1.0 实测支持目标模型 + 目标精度 + 目标硬件。**
  按地图执行双容器同机对照：MindIE LLM 3.1.0（CANN 9.0.1 官方镜像）作为「官方对照/性能基线」，vLLM Ascend（对应模型官方可用版本行）作为第二参照与功能验证参照；两者都用 AISBench 同一客户端配置打 OpenAI 端口。
- **预案 B（当前看可能性不低）：MindIE LLM 3.1.0 不支持 DeepSeek-V4.1-Flash（或仅在特定硬件如 950 支持而 Zealot 验证机不满足）。**
  此时不要拿另一个模型的 MindIE 跑分冒充首发模型基线（违反 GLOSSARY「同一模型」定义）。建议后续 #23/#24 裁决以下二选一（或组合）：
  1. 将昇腾首发模型的**可复现性能基线**调整为「同硬件、同模型、同精度下的 vLLM Ascend 固定官方行实测」，同时把 **MindIE LLM 3.1.0 保留为昇腾原生实现的设计/算子参考与部分重叠模型上的辅助对照**（同步修订 GLOSSARY「官方对照」措辞）；
  2. 若 DeepSeek-V4.1-Flash 在昇腾只有 950DT 路线可行而 MindIE LLM 冻结期不支持它，则昇腾对照需按硬件代际重定义（例如参考 DeepInfer 官方在 950 的离线结果仅作背景参考而非基线，因 DeepInfer 也不是在线服务实现）。
  无论选哪个，都应在进入昇腾实施前先在目标机器实测拉起 MindIE LLM 3.1.0 加载目标权重做一次**冒烟验证**（半天内可证伪），把「MindIE 是否支持该模型」从推测变成实测事实。

---

## 8. 对 mistral.rs 与 Rust 生态昇腾支持的核实

- **mistral.rs**：官方仓库（<https://github.com/EricLBuehler/mistral.rs>）README 与发布说明列出的硬件加速 wheel 为 **CUDA、Metal**（以及 CPU 侧的 MKL、Accelerate），其张量/设备抽象建立在 Candle（`candle_core::Device`）之上；未发现 CANN/Ascend NPU 设备类型或后端。先前通过 GitHub API 搜索 `ascend`、`npu` 得到的大量命中，抽查路径为 `sort.rs`、`radix_topk.cuh`、`default_scheduler.rs` 等，是 `descending`（降序排序）和 `input` 的子串误报，不是昇腾支持。
- **结论**：不能也不应假定 mistral.rs 支持昇腾；Zealot 的昇腾后端没有任何可搬的 mistral.rs 现成设备层。Rust 社区现有可借鉴的只有第三方 CANN FFI crate 的工程模式（`dlopen` 加载、ACLNN 两阶段封装、VMM 池化、事件回收），全部需要按锁定 CANN 版本自行审计和重写测试。

---

## 9. 给后续票据的分阶段落地建议 `[建议]`

1. **#20（Crate 边界、Engine Core/Worker 与 Device Backend 核心接口）**：
   - Device Backend 核心接口围绕 §6.1 的「可复用语义」列建模（Device/Buffer/Stream/Event/Comm/Graph/OpLaunch），类型里不出现 `torch.Tensor`、`NPUGraph`、`aclTensor*` 等后端私有类型；后端私有资源句柄封装在关联类型或 trait object 内。
   - 设备后端操作异步下发到显式 `Stream` 句柄，禁止把「隐式当前流/全局同步」作为默认语义；Event 提供跨流等待与 `poll`/`query`（供引擎核心异步回收 KV block）以及同步等待。
   - 增加 `BackendCapabilities` 查询（如支持的图捕获模式、VMM 页粒度、最大 stream 优先级、可用量化/数据类型集合），昇腾特有优化经扩展 trait 暴露，不在核心 trait 写 CANN 枚举。
2. **#24（确定 CANN 与昇腾后端接入及 MindIE 对照路线）**：
   - 拍板 FFI 边界：Rust 主进程只用 `libloading` 加载 `libascendcl.so`（及其下层所需运行时库）、`libopapi_transformer.so`/`libopapi.so`/`libcust_opapi.so` 与 `libhccl.so`，纯 C ABI；不链 PyTorch/GE C++。明确进程级 `aclInit` 单例与 device 线程模型。
   - 拍板 Ascend C 交付：自定义算子做成独立 vendor 包预编译（绑定 `SOC_VERSION`），通过 `libcust_opapi.so` + ACLNN 两段式调用；先盘点首发模型每层算子能否由 CANN 内置 ACLNN 覆盖（GEMM、RMSNorm、RoPE、激活、采样等），只为缺口（如特定 attention/稀疏索引/采样融合算子）写 Ascend C。采样 TopK/TopP 是 Ascend C 的已知高发需求点——MindIE 官方也在 3.1.0 把采样 TopK/TopP 从软件实现替换成了自定义 Ascend C 算子 `[旧票引用]`。
   - 先把 MindIE LLM 3.1.0 对首发模型的支持冒烟测试列为 #24 决策的**前置验证项**，据结果在预案 A/B 中选路。
3. **#25 / #26（参考环境准备与基线复现）**：
   - 参考环境除 CUDA 环境外，为昇腾单独建矩阵行（硬件型号+HBM、HDK 驱动、CANN、容器 digest、算子包版本），与 CUDA 参考环境分开管理；早期冒烟可固定 vllm-ascend 官方稳定镜像 `quay.io/ascend/vllm-ascend:v0.30.0.post2`（若目标模型在该行已可用，否则按官方模型教程指定行），MindIE 用其官方 3.1.0 镜像独立容器。
   - 压测统一用 AISBench（或同一自研客户端双跑校验一致性）打 OpenAI HTTP 接口，输出原始逐请求明细归档，把 warmup（含图捕获/静态 kernel 编译时间）与稳态测量严格分开。

---

## 10. 未核验事实与风险清单（集中汇总）

| 项目 | 状态 | 影响与补验方式 |
|---|---|---|
| 所有 CANN/HCCL/Graph/Ascend C 调用在真实 NPU 上的行为与性能 | 未实测（本研究环境为 macOS） | 在 #25 目标机器上跑纯 Rust FFI 冒烟原型（`dlopen` → `aclInit` → 分配/拷贝/Event → 一个 ACLNN 算子 → `aclmdlRI` 捕获重放 → 2 rank HCCL AllReduce） |
| DeepSeek-V4.1-Flash 在 Ascend A2/A3 上的精度格式、最小卡数/EP 配置、性能 | 未核验模型指南正文（raw 下载超时；只核实了 v0.35.0rc1 release notes 的 Release Scope 表为 950DT、以及新增 A2/A3 部署调优指导的文字说明） | 结合 #13（模型 artifact）与 #25，读取 <https://github.com/vllm-project/vllm-ascend/blob/v0.35.0rc1/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md>（或锁定正式版同名文档）并实机验证 |
| MindIE LLM 是否支持 DeepSeek-V4.1-Flash | 未找到官方支持证据；且官方 3.1.0 起冻结新模型支持 | 若目标模型确为 V4.1-Flash，按高概率不支持做准备；在目标机用官方 MindIE 3.1.0 镜像冒烟加载，结果送 #23/#24 决策 |
| MindIE 3.1.0 的 CANN 9.0.1 与宿主机 HDK 26.2.RC1（vLLM 稳定行驱动）是否被官方兼容表同时覆盖 | 未核对 9.0.1 对应 release notes 的 HDK 列全文 | 查 CANN 9.0.1 / 9.1.0 release-notes 的 HDK 兼容表；若 HDK 冲突，需为 MindIE 对照单独协调驱动版本（会影响同机对照，需在 #25 解决） |
| `HcclRootInfo` 官方 typedef/精确大小、`<hccl/hccl_types.h>` 与 `<hccl/hccl_comm.h>` 原文、`HcclCommInitAll`/`HcclGetRankSize`/`HcclGetRankId` 签名 | `hccl_types.h`/`hccl_comm.h` 原文未取到（GitCode 分支 `include` 目录仅 `hccl.h`/`hccl_mc2.h` 直接列出，子目录包含路径未展开拉取）；4108 字节来自 vllm-ascend ctypes | 在锁定 CANN 容器内找到实际 `hccl` 头文件目录后用 bindgen 生成绑定并加 size 断言，勿手写 4108 |
| `aclCreateTensor` 官方头文件确切文件名/路径 | 函数指针 typedef 来自 vllm-ascend `op_api_common.h`；`cann-sys` 证实符号存在但位于非 `libascendcl` 库 | 在目标容器 `$ASCEND_HOME_PATH/include`（含 nnopbase/opbase 子目录）grep `aclCreateTensor` 定位头文件后用 bindgen |
| `aclrtMallocAsync`/`aclrtFreeAsync` 流序分配 C 原型 | 未在本次下载头文件中 grep 到（`acl_rt_allocator.h` 确认的是 `aclrtAllocator*` 自定义分配器描述接口） | 非首发必需（可用 `aclrtMalloc` 预分配池 + VMM 替代）；需要时在容器内 grep `aclrtMallocAsync` 确认 |
| Ascend C 直接 launch 路径中 `aclrtFuncHandle` 的获取 API（binary 加载/函数句柄查询） | `aclrtLaunchKernel` 签名已核实，但加载 `.so`/binary 获取 handle 的具体 C 函数未核对 | 首发优先走 ACLNN vendor 算子包路径绕开；需要直调时查 `acl_rt.h` 中 `aclrtBinary*`/`aclrtGet*Func*` 相关声明 |
| AISBench `synthetic_config.py` 的 `Output` 段精确键名、`default_perf` 输出 JSON 的具体键名与分位数集合 | 只读取了官方文档中 `Input` 片段与产物目录结构；完整文件未拉取 | 在锁定 AISBench 版本镜像/安装目录中读 `datasets/synthetic/synthetic_config.py` 原文并先跑一个小规模 perf 样例确认字段 |
| CANN 9.2.5 是否在 vllm-ascend `v0.30.0.post2` 官方兼容矩阵内 | 只确认 CANN 官方有 9.2.5 release-notes（HDK 同为 26.2.RC1），未核对 vllm-ascend 矩阵是否列入 | 默认遵守 vllm-ascend 矩阵用 CANN 9.2.1；若环境只能装 9.2.5，先在 #25 跑兼容性验证再写入支持矩阵 |
| vllm-ascend `worker/npu_worker.py`、`worker/model_runner_v1.py`、`worker/v2/model_runner.py` 内部逐行实现 | 这几个文件 raw 下载多次超时未取到原文；插件边界结论基于 `platform.py`、`setup.py`、`compilation/acl_graph.py`、CMake 与 `csrc` 源码 | 不影响插件边界与 FFI 路线结论；若 #24 需对照 KV cache tensor 布局/显存 profiling 具体代码，可在网络良好时按 `v0.30.0.post2` tag 补读 |
| `vllm-ascend` tag `v0.30.0.post2` 的 Git commit SHA | 拉到了 tag 的 git tree SHA `ac653d274ba5da1a05d2b3989177e7ae3cf96865`，未单独取 commit SHA（网络 API 超时）；链接使用不可变发布 tag 名 | tag 由官方 release 发布且分支受控；如担心 tag 移动可在后续引用时补 commit SHA |

---

## 11. 来源清单（全部为官方或一手来源，另标明社区项）

### vLLM / vLLM Ascend 官方源码与文档
- vllm-ascend `setup.py` @ `v0.30.0.post2`（entry points、CMake/pybind11 构建、`build_aclnn.sh` 调用、SOC_VERSION 示例）：<https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/setup.py>
- vllm-ascend `pyproject.toml` @ `v0.30.0.post2`（torch/torch_npu/triton-ascend/cmake 构建依赖固定）：<https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/pyproject.toml>
- vllm-ascend `CMakeLists.txt` @ `v0.30.0.post2`（`ascendc.cmake` 路径、`ascendc_library`、链接库清单、rpath、CANN API 编译期探测、SOC_VERSION 条件编译）：<https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/CMakeLists.txt>
- vllm-ascend `vllm_ascend/__init__.py` @ `v0.30.0.post2`（plugin 注册函数与全局 patch）：<https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/vllm_ascend/__init__.py>
- vllm-ascend `vllm_ascend/platform.py` @ `v0.30.0.post2`（`NPUPlatform` 钩子与环境变量）：<https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/vllm_ascend/platform.py>
- vllm-ascend `vllm_ascend/patch/platform/patch_use_v2_model_runner.py` @ `v0.30.0.post2`（MRV2 由 `VLLM_USE_V2_MODEL_RUNNER` 控制的 monkey-patch）：<https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/vllm_ascend/patch/platform/patch_use_v2_model_runner.py>
- vllm-ascend `vllm_ascend/compilation/acl_graph.py` @ `v0.30.0.post2`（`ACLGraphWrapper`、`torch.npu.NPUGraph`、按 BatchDescriptor 缓存、输入地址校验、207008/Stream 资源错误识别）：<https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/vllm_ascend/compilation/acl_graph.py>
- vllm-ascend `vllm_ascend/worker/v2/aclgraph_utils.py` @ `v0.30.0.post2`（MRV2 图管理 `ModelAclGraphManager`、继承上游 `ModelCudaGraphManager`）：<https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/vllm_ascend/worker/v2/aclgraph_utils.py>
- vllm-ascend `csrc/camem_allocator.cpp` @ `v0.30.0.post2`（VMM 分配/释放序列、回调线程 context 处理）：<https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/csrc/camem_allocator.cpp>
- vllm-ascend `csrc/aclnn_torch_adapter/op_api_common.h` @ `v0.30.0.post2`（不透明 aclTensor/aclOpExecutor typedef、aclCreateTensor 签名、ACLNN 两阶段宏、`libcust_opapi.so`/`libopapi_transformer.so`/`libopapi.so` dlopen 顺序、`aclGetRecentErrMsg`）：<https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/csrc/aclnn_torch_adapter/op_api_common.h>
- vllm-ascend `csrc/kernels/bgmv_shrink.cpp` @ `v0.30.0.post2`（Ascend C `__aicore__`/`TPipe`/`__gm__` 编程模型实例）：<https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/csrc/kernels/bgmv_shrink.cpp>
- vllm-ascend HCCL ctypes 封装 `pyhccl_wrapper.py` 与 `pyhccl.py` @ `v0.30.0.post2`（`libhccl.so` dlopen、HCCL 函数签名与 dtype/redop 枚举、world_size=1 短路、非 HCCL group 断言）：<https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/vllm_ascend/distributed/device_communicators/pyhccl_wrapper.py> 、<https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/vllm_ascend/distributed/device_communicators/pyhccl.py>
- vllm-ascend `ops/register_custom_ops.py` @ `v0.30.0.post2`（`direct_register_custom_op` + `forward_context` + EP group 通信）：<https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post2/vllm_ascend/ops/register_custom_ops.py>
- vllm-ascend `v0.35.0rc1` Release Notes（2026-12-22，DeepSeek-V4.1-Flash scope、CANN 9.3.0 日期戳构建与依赖、ACLNN 符号冲突改名、torch.compile model compilation 废弃、static kernel 说明）：<https://github.com/vllm-project/vllm-ascend/releases/tag/v0.35.0rc1>
- vLLM Ascend 官方 Versioning Policy（版本一一对应与维护策略）：<https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html>
- vLLM Ascend 官方 Graph Mode Guide（ACLGraph = `torch.npu.NPUGraph` + Npugraph_ex、Breakable ACLGraph、DeepSeek V4/V4.1 Flash 默认路径、207008 流资源缓解、静态 kernel 编译耗时与缓存）：<https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/graph_mode.html>
- vLLM Ascend 官方《Using AISBench》（安装、模型 dict 参数、`--summarizer default_perf --mode perf`、精度数据集与产物目录）：<https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/evaluation/using_ais_bench.html>
- vLLM Ascend 文档中 AISBench synthetic 负载示例（`synthetic_config.py` 的 `StringConfig.Input` uniform 参数）：<https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/dynamic_chunk_pipeline_parallel.html>

### CANN 官方开源仓头文件与发布说明（GitCode `cann/*`）
- CANN `runtime` 分支 `9.2.0` commit `07aea78d7394acf904ef9f893c4f8b395cc00eb8` 头文件目录：
  - `acl_rt.h`（全部 `aclrt*` / `aclmdlRI*` / `aclInit`/`Finalize` / `aclGetRecentErrMsg` / Stream·Event·memcpy flag 与枚举、销毁同步约束注释）：<https://gitcode.com/cann/runtime/blob/07aea78d7394acf904ef9f893c4f8b395cc00eb8/include/external/acl/acl_rt.h>
  - `acl_base_rt.h`（`aclrtStream`/`aclrtEvent`/`aclrtContext` typedef、`aclDataType` 枚举含 `ACL_BF16=27`）：<https://gitcode.com/cann/runtime/blob/07aea78d7394acf904ef9f893c4f8b395cc00eb8/include/external/acl/acl_base_rt.h>
  - `acl_rt_api.h`（C++ inline 重载与模板包装）：<https://gitcode.com/cann/runtime/blob/07aea78d7394acf904ef9f893c4f8b395cc00eb8/include/external/acl/acl_rt_api.h>
  - `acl_rt_allocator.h`（`aclrtAllocator*` 自定义分配器描述符 C 接口）：<https://gitcode.com/cann/runtime/blob/07aea78d7394acf904ef9f893c4f8b395cc00eb8/include/external/acl/acl_rt_allocator.h>
- CANN `hccl` 分支 `9.2.0` commit `c1ff07355d1e5f0bb7211c059be40fb2f110ac0c` `include/hccl.h`（`extern "C"` 集合通信函数原型、包含 `hccl_types.h`/`hccl_comm.h`）：<https://gitcode.com/cann/hccl/blob/c1ff07355d1e5f0bb7211c059be40fb2f110ac0c/include/hccl.h>
- CANN 9.2.1 版本说明书（HDK `26.2.RC1` 配套与 HDK 兼容矩阵、`cann-bisheng-compiler`/`cann-hccl` 组件表、legacy `rt*` 与 `aclrtGetVersion` 废弃删除计划、Ascend C `_sync`/v1~v4/`asc_get_block_*` 废弃）：<https://gitcode.com/cann/release-management/blob/master/9.2.1/release-notes.md>
- CANN 9.2.5 版本说明书（HDK `26.2.RC1`；与 9.3.0 状态区分）：<https://gitcode.com/cann/release-management/blob/master/9.2.5/release-notes.md>
- CANN 9.3.0 版本说明书（检索时标题标注“开发中”，配套驱动 `26.3.0`）：<https://gitcode.com/cann/release-management/blob/master/9.3.0/release-notes.md>
- CANN `runtime` PR !5655（`ACL_EVENT_EXTERNAL` 自 CANN 9.3.0 起废弃，建议 `aclrtRecordEventWithFlag`）：<https://gitcode.com/cann/runtime/pull/5655>
- CANN `runtime` issue #1426（修正 `aclrtDestroyEvent` 未完成任务销毁说明）：<https://gitcode.com/cann/runtime/issues/1426>

### MindIE LLM / AISBench 官方来源（部分经既有研究分支核实，链接保留）
- MindIE LLM `v3.1.0` 分支简介（冻结声明原文）：<https://gitcode.com/Ascend/MindIE-LLM/blob/v3.1.0/docs/zh/user_guide/user_manual/introduction.md>
- MindIE LLM 镜像 tag 说明（最新 3.1.0，之后不再发布）：<https://gitcode.com/Ascend/MindIE-LLM/blob/master/docker/support_tag.md>
- MindIE LLM 版本说明与配套（CANN 9.0.0/9.0.1/9.1.0、维护周期、特性互斥、日落说明）：<https://gitcode.com/Ascend/MindIE-LLM/blob/master/docs/zh/release_notes.md>
- MindIE LLM 服务参数配置（`openAiSupport` 默认 `"vllm"`、`ScheduleConfig` 默认值、`httpsEnabled` 默认 true）：<https://gitcode.com/Ascend/MindIE-LLM/blob/master/docs/zh/user_guide/user_manual/service_parameter_configuration.md>
- MindIE LLM 服务 API（`/v1/chat/completions`、`/v1/completions` 等）：<https://gitcode.com/Ascend/MindIE-LLM/blob/master/docs/zh/user_guide/user_manual/service_APIs_usage_guidance.md>
- MindIE LLM Prefix Cache 与 SplitFuse 特性约束：<https://gitcode.com/Ascend/MindIE-LLM/blob/master/docs/zh/user_guide/feature/prefix_cache.md> 、<https://gitcode.com/Ascend/MindIE-LLM/blob/master/docs/zh/user_guide/feature/split_fuse.md>
- MindIE LLM 模型支持列表：<https://gitcode.com/Ascend/MindIE-LLM/blob/master/docs/zh/user_guide/model_support_list.md>
- MindIE LLM 快速入门（AISBench 集成、TTFT/TPOT/吞吐指标）与性能调优：<https://gitcode.com/Ascend/MindIE-LLM/blob/master/docs/zh/user_guide/quick_start/quick_start.md> 、<https://gitcode.com/Ascend/MindIE-LLM/blob/master/docs/zh/user_guide/user_manual/performance_tuning.md>
- AISBench Benchmark 官方仓与运行模式文档：<https://github.com/AISBench/benchmark> 、<https://ais-bench-benchmark.readthedocs.io/en/latest/base_tutorials/all_params/mode.html>

### Rust 社区 FFI 生态（非官方，仅作模式与风险证据）
- crates.io `cann-sys 0.1.3` / `cann 0.1.3`（含 `build.rs` 的 SDK 路径探测、ELF dynsym 符号归属探测、`-rpath-link`/`--allow-shlib-undefined`/`--no-as-needed` 处理、`ge_shim.cc` C++ 桥；crate 包内原文核对，累计下载约 274/208 次，0.1.3 发布于 2026-08-27）：<https://crates.io/crates/cann-sys/0.1.3> 、<https://crates.io/crates/cann/0.1.3> 、仓库 <https://github.com/cann-rs/cann-rs>
- crates.io `ruda-driver-cann 0.3.4`（`libloading` 运行时 dlopen、构建无需 SDK、`attach`/`open_exclusive` 生命周期区分；crate 包内原文核对，2026-12-20 发布，下载约 2299 次）：<https://crates.io/crates/ruda-driver-cann/0.3.4> 、仓库 <https://github.com/shuqi2077/RUDA>
- crates.io `velta-cann 0.1.0` / `burn-cann 0.1.0`（dlopen runtime + ACLNN + AclGraph 封装的早期第三方尝试，下载量个位数）：<https://crates.io/crates/velta-cann/0.1.0> 、<https://crates.io/crates/burn-cann/0.1.0>
- mistral.rs 官方仓库（加速器支持列表为 CUDA/Metal/MKL/Accelerate，无 Ascend/CANN）：<https://github.com/EricLBuehler/mistral.rs>

### Zealot 仓库内部交叉参考（未合并分支报告，供 #23/#24 衔接）
- `research/vllm-ascend-baseline`：<https://github.com/0xnicholas/Zealot/blob/research/vllm-ascend-baseline/research/vllm-ascend-baseline.md>（版本对应矩阵、维护窗口、官方版本检查纪律）
- `research/ascend-qwen-support`：<https://github.com/0xnicholas/Zealot/blob/research/ascend-qwen-support/research/ascend-qwen-support.md>（Atlas A2 64GB HCCS 规格、910A 不支持、910B/910C/310P 区分）
- `research/mindie-native-route`：<https://github.com/0xnicholas/Zealot/blob/research/mindie-native-route/research/mindie-native-route.md>（MindIE LLM 冻结、Motor 定位、镜像许可/账号获取、默认参数与互斥、AISBench 集成；调查日期 2026-11-25）
- `research/deepinfer-reusability`：<https://github.com/0xnicholas/Zealot/blob/research/deepinfer-reusability/research/deepinfer-reusability.md>（DeepSeek-V4.1-Flash 离线参考、950DT 专属 FlashMLA/DeepEP UBMEM/URMA、ACL IPC 与 `aclrtHostRegisterV2` 实践；调查日期 2026-11-22）
