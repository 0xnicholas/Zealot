# 调研 Rust 与 CUDA 原生运行时及算子的集成方案

- 票据：[Zealot #16](https://github.com/0xnicholas/Zealot/issues/16)（`wayfinder:research`）
- 地图：[Zealot #12](https://github.com/0xnicholas/Zealot/issues/12)
- 分支：`research/rust-cuda-integration`
- 调查日期：2026-12-24（所有 crates.io 查询、GitHub tag/commit、官方文档抓取均在该日完成）
- 调查方法：只使用一手资料——NVIDIA / Dao-AILab / Rust 官方文档、官方仓库固定 commit 的源码、crates.io 下载的 `.crate` 包及其 `.cargo_vcs_info.json`。凡第三方项目未提供的内容，标注 `[未核实]` 或 `[待实测]`。
- 实测声明：**本次调查环境为 macOS 开发机，无 CUDA GPU，未执行任何 GPU kernel、NCCL 通信或延迟跑分。** 文中所有性能开销结论均来自官方文档的定性/定量表述或源码执行路径分析；绝对数值必须在 #25 的参考环境中按 #17 的方法实测。
- 证据标记：`[官方]` 官方文档；`[源码]` 固定 commit 的官方源码；`[推断]` 由已核实事实推出的设计判断；`[待实测]` 必须在参考环境验证的事项。

## 0. 决策摘要

一句话回答票据问题：**Zealot 不需要用纯 Rust 重写算子，也不应让 Engine Core 接触 CUDA 句柄；首版应由 Rust 的 CUDA 设备后端统一持有 Driver Context、非阻塞 Stream、Event 与设备内存所有权，以 `cudarc` 0.19.10 的 Driver API 层作为运行时主干，GEMM 优先 cuBLAS/cuBLASLt，复杂 C++ 算子（FlashAttention、cuDNN Graph API 或自研 kernel）通过窄 `extern "C"` C ABI shim 接入，decode 热路径按形状桶用 stream capture 固化成 CUDA Graph。**

1. **Engine Core 与 CUDA 边界必须硬隔离。** 地图明确 Rust 承担 Serving、Engine Core、调度、KV Cache、运行时和资源管理，CUDA C++ 与原生库通过明确边界接入，且要求先完成单 CUDA 设备端到端推理、单机多卡 TP 延后评估。因此 Engine Core 只依赖设备后端的 Rust 抽象（设备 ordinal、异步提交句柄、事件/完成令牌、字节/张量描述、集合通信抽象 trait）；`CUstream`、`CUevent`、`CUgraphExec`、`cublasHandle_t`、`ncclComm_t` 全部留在 CUDA 设备后端 crate 内部。[推断，依据地图 #12]
2. **Driver API 优先于 Runtime API 作为 Rust 侧的显式控制层，但要允许 Runtime 编译的原生库共存。** Driver API 给 Rust 显式控制 Context、Module/PTX/cubin 加载、VMM（仅 Driver 暴露）和显式 module 卸载；Runtime API 的便利在于隐式初始化与隐式 primary context，代价是多插件共享 `cudaDeviceReset` 风险。两者可互操作：Driver 设置 current context 后 Runtime 直接使用它，`CUdeviceptr` 与 `void*` 可直接互转，因此 cuBLAS/cuDNN/NCCL 等基于 Runtime 的库可在 Rust 管理的 primary context 上工作。[官方](https://docs.nvidia.com/cuda/cuda-driver-api/driver-vs-runtime-api.html)、[官方](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html#3-3-4-interoperability-between-runtime-and-driver-apis)
3. **Rust 宿主运行时底座：推荐 `cudarc = 0.19.10`（精确 `=` 锁版本）的 `driver` + `nvrtc` + `cublas`/`cublaslt` 层；跟踪而不立即押注 NVIDIA 官方 `cuda-core` 0.5.1。** `cudarc` 覆盖 Driver、cublas、cublaslt、cudnn、nccl、nvrtc、graph，默认 `dynamic-loading` 不要求构建期存在 CUDA 库；NVIDIA 官方 `cuda-bindings`/`cuda-core`/`cuda-async` 0.5.1（2026-12-08 发布）拥有更严谨的跨流分配租约（allocation lease）与资源退休设计，但官方 README 明确自述 *"early-stage research project. Expect bugs, incomplete features, and API breakage"*，构建强制 CUDA 13.0+ 头文件，`cuda-core` 本身不含 Graph/cuBLAS/cuDNN/NCCL（Graph 在 `cuda-async` 的 future/`DeviceOp` 模型里）。[官方 README](https://github.com/NVIDIA/cuda-rust/blob/6ed08d4379ed09760b57d6fae22f8001bd772443/README.md#L28-L35)、[源码 `cuda-core/src/lib.rs`](https://github.com/NVIDIA/cuda-rust/blob/6ed08d4379ed09760b57d6fae22f8001bd772443/cuda-core/src/lib.rs#L10-L40)。`cust` 0.3.2（2022-02 发布）陈旧且 `graph` 模块未公开，**不推荐**作为底座。
4. **裸 `bindgen` + `libloading` 手写 Driver FFI 可行但不划算作为首版主干；适合作为 cuBLAS/cuDNN/NCCL 中 `cudarc` 未覆盖 API 的补充。** 自己维护 `CUresult` 枚举、Context current 绑定、函数符号版本（`_v2` 后缀）、结构体大小/ABI 的成本高；只有在外部 crate 无法满足 ABI 或所有权契约时才自研薄绑定，并把绑定收窄在单个 `-sys` crate 内。
5. **CUDA C++ 接入方式：窄 C ABI shim + CMake/`cc` 编译是通用解；`cxx` 与裸 `bindgen` 都不适合直接暴露 `at::Tensor` 或复杂模板。** Rust Nomicon 明确 Rust 不能直接调用 C++ 库，应通过 C interface；C++ 异常一旦进入非 `unwind` ABI 的 Rust 帧即为**未定义行为**，所以每个 C++ `extern "C"` 入口必须用 `try { ... } catch (...)` 兜住并返回整数状态码与线程局部错误字符串。[Rust Nomicon FFI](https://doc.rust-lang.org/nomicon/ffi.html#ffi-and-unwinding)。纯 `nvcc` 编译出的 cubin/fatbin/PTX 还可完全绕开 C++ host shim，交给 Rust 侧 `cuModuleLoadData` + `cuLaunchKernel`。
6. **PTX 路线：生产首发用离线 `nvcc` 生成目标架构 cubin（必要时附 PTX 兜底），开发期/长尾融合算子可用 NVRTC JIT，但 `cudarc` 的 `nvrtc::compile_ptx` 只取 PTX，会多一次驱动 PTX→SASS JIT。** Rust 宿主代码不能用 `asm!` 执行 PTX（NVPTX 不是 Rust 宿主 `asm!` 支持的架构）；PTX 必须经 `cuModuleLoadData`/`cuModuleLoadDataEx` 由驱动加载。JIT 结果有磁盘缓存（默认 `~/.nv/ComputeCache`，默认上限 1 GiB），Lazy Loading 与 Lazy Function Finalization 自 CUDA 12.3/11.x 起默认开启，会把加载开销推迟到首次 launch，因此启动预热和显存预算必须专门处理。[官方 JIT 缓存](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#5-2-2-jit-compilation)、[官方 Lazy Loading](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html)
7. **cuBLAS / cuBLASLt：首版主力 GEMM，走 cuBLASLt 显式 workspace + 预查 heuristic 缓存；不要用共享 handle 的多流 `cublasSetStream` 热路径。** 官方文档说明 `cublasLtMatmulAlgoGetHeuristic()` 查询在 CPU 上可能花 *"tens of microseconds"*，应查一次后复用；`cublasSetStream()` 会把用户 workspace 重置回默认池；官方建议 Hopper（sm90+）用户 workspace 为 32 MiB、其他为 4 MiB。`cudarc` 的 `cublaslt::safe::Matmul` 只实现了 `f32`/`f16`/`bf16`，FP8 块缩放（128 元素 1D / 128×128 2D 缩放，Compute Capability 9.0 支持）必须走 `result`/`sys` 或自研 C shim 并严格按官方 scale factor 布局摆放。[cuBLAS 文档](https://docs.nvidia.com/cuda/cublas/index.html)、[源码 `cublaslt/safe.rs`](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/cublaslt/safe.rs#L432-L455)
8. **cuDNN：若使用，只走 cuDNN Graph API（推荐经自研 C shim 调 `libcudnn_graph`），不要依赖 `cudarc` 的 legacy 卷积/激活 safe 封装。** cuDNN 官方当前后端版本为 **9.29.0**；cuDNN 9.0 已废弃 `cudnnConvolutionForward`、`cudnnActivationForward`、多数 pooling/reduction 等 legacy API，而 `cudarc` 0.19.10 的 `cudnn::safe::ConvForward` 等正是这些 legacy API，且默认 feature 是 `cudnn-09021`（对应 9.21 头文件绑定），与文档注释里的 9.12 字样还互相漂移。另外 cuDNN 的 `libcudnn_graph.so` 在运行期用 `dlopen` 加载 engine/heuristics 子库，部署时必须整套子库同版本可发现。[官方 API overview](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/overview.html)、[官方支持矩阵](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/support-matrix.html)
9. **FlashAttention：固定 FA2 `v2.8.3.post2`（commit `49774b31…`）作参考，复用其 kernel 层并自写无 PyTorch 依赖的 C ABI shim；不能直接把官方 wheel 的 C++ 接口当 C ABI 库链接。** 官方 `flash_api.cpp` 全是 `at::Tensor`、`torch::empty`、`at::cuda::getCurrentCUDAStream()`、pybind11 注册，且参数结构体 `Flash_fwd_params` 所在 `flash.h` 包含 `<ATen/cuda/CUDAGeneratorImpl.h>` 和 `at::PhiloxCudaState` 成员；kernel launch 前还按 host heuristic 决定 `num_splits` 并分配 `softmax_lse_accum`/`out_accum`。**关键阻塞约束：官方 FA2 分页 KV 要求 `page_block_size % 256 == 0`**（`kcache.size(1)` 物理页 token 容量为 256 的倍数），这与常见的 16-token KV block 设计不兼容，必须在 #21/#22 联合决定物理超页映射、gather 后走连续 KV 路径，或改用其他分页 attention（如 cuDNN Graph SDPA 的 page table 描述符或自研分页 kernel）。[源码 `flash_api.cpp`](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/flash_api.cpp#L580-L585)。FA3（`hopper/`）仍是 Hopper H100/H800 的 beta 且同样耦合 PyTorch；FA4（`fa4-v4.0.0.beta45`）已转向 CuTeDSL（Python DSL，如 `from flash_attn.cute import flash_attn_func`），不适合作为纯 Rust 首发的直接 C ABI 依赖。[FA4 README](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/README.md#flashattention-4-cutedsl)
10. **NCCL 与 CUDA Graph：NCCL 留接口但延后默认依赖；CUDA Graph 进首发 decode 热路径但限定为按形状桶重放。**
    - NCCL：crates.io 上 `nccl` 5.4.0 **是配置文件解析器而非 NVIDIA NCCL 绑定**（已下载包核实 `description = "Minimal configuration file format and library."`）；NVIDIA NCCL 仓内的 `contrib/nccl4rust` README 明确自述 *"prototype. It is not part of NCCL's supported Rust API"*。首版若仅做单卡，NCCL 放在非默认 Cargo feature `nccl` 后；未来 TP 接入优先自研针对固定 `nccl.h`（推荐固定 NCCL 2.32.7-1）的窄 bindgen + 流序封装。`cudarc` 的 `Comm::drop` 直接 `comm_abort(...).expect(...)`（析构里 panic 风险）且 `nccl-02030` 把 `ncclConfig_t` 映射到 2.28 布局，需要绕开或修补。[源码 `nccl/safe.rs`](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/nccl/safe.rs#L56-L63)、[nccl4rust README](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/contrib/nccl4rust/README.md#L1-L12)
    - CUDA Graph：官方文档确认收益来自把每次 kernel 的 host 驱动准备开销在实例化时一次性付掉，回放时以极小开销重复 launch。限制是地址、shape、grid 维度和拓扑固化，且 `cudaStreamLegacy`（stream 0）不可捕获、捕获期间禁止流同步/查询与 legacy stream 操作。`cudarc` 有 `begin_capture`/`end_capture`/`launch`/`upload` 和 `cu_graph_exec` 裸句柄导出，但没有安全的 `update` 方法，也不在闭包 panic 时自动收尾 `end_capture`（NVIDIA `cuda-async` 有专门的 panic-safe `capture_on` 和禁止捕获期分配的 `GraphNode` 设计，值得借鉴）。[官方 Graph 指南](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)、[源码 `cudarc` graph.rs](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/graph.rs#L22-L110)

### 推荐首版集成架构（`[推断]`）

```text
Engine Core / 调度器 / KV Cache 逻辑管理（纯 Rust，无 CUDA 类型）
        │  设备后端 trait：alloc / copy_async / launch_fused / gemm / attention / event / graph_exec
        ▼
CUDA 设备后端 crate（zealot-cuda，唯一依赖 CUDA 的 crate；NCCL 为可选 feature）
        ├─ Context：cuInit + cuDevicePrimaryCtxRetain，每线程 cuCtxSetCurrent（显式非阻塞 CUstream）
        ├─ 内存：预分配 KV/权重池（cuMemAlloc 或自管 mempool，releaseThreshold=UINT64_MAX）
        │        临时张量用流序池（cuMemAllocAsync）或固定环形 arena + Event/lease 保活
        ├─ 纯 Rust 路径：cuModuleLoadData(cubin/PTX) + cuLaunchKernel、cuMemcpyAsync、Event record/wait
        ├─ cuBLAS / cuBLASLt：优先自研极薄 C shim（每流 handle/workspace 缓存 + heuristic 缓存）
        │                    或用 cudarc `cublas`/`cublaslt` result 层（注意流与 workspace 绑定）
        ├─ 原生 kernel / FA2 / cuDNN Graph API：native/ C++ `extern "C"` 窄 shim
        │     入参只有：显式 CUstream、裸指针+u64 尺寸、固定宽度标量、预分配 workspace
        │     内部 try/catch(...) 转返回码 + 线程局部错误串；返回前不做隐式同步
        └─ Graph 管理：decode shape bucket → panic-safe stream capture → GraphExec 句柄
                       固定输入/页表指针（device 内存原地更新内容）→ launch（或定期 ExecUpdate）
```

---

## 1. 固定候选版本与版本联动约束

### 1.1 候选库与工具链固定表（均在 2026-12-24 通过 crates.io / GitHub 官方 API 核实存在）

下表给出的是**精确 pin 写法**，不是范围依赖。所有 Rust 依赖都建议提交 `Cargo.lock` 并在 CI/发布构建使用 `--locked`。

| 组件 | 固定版本 / commit | 固定方式 | 许可证 | 构建/运行要求与核实备注 |
| --- | --- | --- | --- | --- |
| `cudarc` | **0.19.10**，commit `ec1cac71dab29498240704a9e4a264fbbec19495`（tag `v0.19.10`） | `cudarc = { version = "=0.19.10", default-features = false, features = [...] }` | MIT OR Apache-2.0 | Rust edition 2021；支持 CUDA 11.4–12.9、13.0–13.4（**无 `cuda-12070`**，feature 列表见 [`build.rs`](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/build.rs#L5-L30)）；`.cargo_vcs_info.json` 与 tag commit 一致 |
| NVIDIA `cuda-bindings` | **0.5.1**，commit `6ed08d4379ed09760b57d6fae22f8001bd772443` | `cuda-bindings = "=0.5.1"` | Apache-2.0 | `rust-version = "1.89"`；构建期**强制 CUDA ≥ 13.0**（`MIN_CUDA_VERSION` 检查）；运行期 `libloading` 动态加载 `libcuda` 与 `libcurand`（[`build.rs` L271](https://github.com/NVIDIA/cuda-rust/blob/6ed08d4379ed09760b57d6fae22f8001bd772443/cuda-bindings/build.rs#L265-L275)、[`lib.rs`](https://github.com/NVIDIA/cuda-rust/blob/6ed08d4379ed09760b57d6fae22f8001bd772443/cuda-bindings/src/lib.rs#L7-L10)） |
| NVIDIA `cuda-core` | **0.5.1**，同上 commit `6ed08d4379…` | `cuda-core = "=0.5.1"` | Apache-2.0 | `rust-version = "1.89"`；内部以 `=0.5.1` 精确依赖 `cuda-bindings`；含 VMM、VMM multicast、peer、VMM lease，但 `lib.rs` 模块列表无 graph/cublas/cudnn/nccl |
| NVIDIA `cuda-async` | **0.5.1**，同上 commit `6ed08d4379…` | `cuda-async = "=0.5.1"` | Apache-2.0 | 精确依赖 `cuda-bindings =0.5.1`、`cuda-core =0.5.1`；外部依赖含 `futures 0.3`、`dashmap 6`、`once_cell 1.19`、`anyhow 1`；`cuda_graph` 模块在 `src/cuda_graph.rs`（[`README.md` L71](https://github.com/NVIDIA/cuda-rust/blob/6ed08d4379ed09760b57d6fae22f8001bd772443/README.md#L71)） |
| `cust`（仅作对照，不推荐） | **0.3.2**（2022-02-16 发布），`cust_raw` 解析到 `0.11.3`（2021-12-05） | 不引入；若对照用 `cust = "=0.3.2"` | MIT/Apache-2.0（见 crate） | [crates.io `cust` 0.3.2 版本记录](https://crates.io/api/v1/crates/cust/0.3.2)；无 cuBLAS/cuDNN/NCCL 封装，`src/lib.rs` 中 `mod graph;` 非 `pub`（`// WIP`）。Rust-CUDA 项目 README 声明项目正在 reboot、早期开发阶段：[Rust-GPU/rust-cuda](https://github.com/Rust-GPU/rust-cuda) |
| 陈旧/同名陷阱 crate | `cuda-driver-sys` 0.3.0（2020）、`cuda-sys` 0.2.0（2018）、`cublas-sys` 0.1.0（2016）、`cudnn-sys` 0.0.3（2016） | **全部禁用** | — | 版本停留在 CUDA 7/8/9 或 2020 年头文件，缺 `cuMemAllocAsync`、新图 API、FP8 属性等 |
| `nccl`（crates.io 同名陷阱） | 5.4.0（2024-03-21） | **禁用** | MIT | 经 `.crate` 源码核实是配置文件解析库（依赖 `indexmap`/`fnv`），**不是 NVIDIA NCCL**；切勿 `cargo add nccl` |
| `nccl-sys` / `nccl`（NVIDIA 仓内 `nccl4rust`） | 随 NCCL **v2.32.7-1**，commit `351f33fd087e0c4d0cfb99f1c61dc13da7996c28` | 未发布到 crates.io（查询 404）；若试用须 git `rev` 固定且自担原型风险 | Apache-2.0 | README 明示 prototype、非官方支持 Rust API；要求匹配 NCCL 2.32 头文件与运行时、`bindgen = "=0.71.1"`、libclang ≥19（libclang 18 会把完整 public C++ struct 生成成 1 字节不透明类型）；其 safe 初始化强制 blocking 配置并拒绝非阻塞配置（[`README.md` L75-L86](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/contrib/nccl4rust/README.md#L75-L86)） |
| `bindgen` | **0.73.2**（当前最新非 yanked 稳定版）或自研绑定预生成 | build-dependency 精确 `=0.73.2`；推荐 CI 预生成后提交生成代码 | BSD-3-Clause | 避免每台构建机 libclang 版本漂移导致 FFI layout 漂移；若只绑纯 C 头文件（`cuda.h`、`cublas_v2.h`、`cublasLt.h`、`cudnn.h`、`nccl.h` 公共 C 部分）可在受控镜像中生成并做 `size_of`/`align_of` 断言 |
| `cc` | **1.15.0** | build-dependency `cc = "=1.15.0"` | MIT OR Apache-2.0 | `.cuda(true)` 会调用 `nvcc` 并隐式打开 C++，**默认 `.cudart` 为 `static`**，可用 `.cudart("shared")` 或 `"none"` 覆盖（[`cc` L1309-L1328](https://docs.rs/cc/1.15.0/src/cc/lib.rs.html#1309)） |
| `cmake` | **0.1.58** | build-dependency `cmake = "=0.1.58"` | MIT OR Apache-2.0 | 适合需要 CUTLASS 模板编译、`CUDA` language、device linking（RDC）的 FA/CUTLASS 构建 |
| `cxx` | **1.0.206** | 按需精确 `=1.0.206` | MIT OR Apache-2.0 | 仅用于接口干净的 C++ 类封装；FA 的 `at::Tensor`/pybind 层不建议直接走 `cxx` |
| 构建期链接库（Linux） | `libcuda.so.1`（驱动提供，无需 devel 包）、`libcudart.so` / `libcudart_static.a`、`libcublas.so` / `libcublasLt.so`、`libcudnn*.so`、`libnccl.so`（dev symlink）/`libnccl.so.2` | — | NVIDIA EULA / CUDA Toolkit EULA（注意再分发条款） | 静态链接前必须核对各库 EULA 和符号冲突；Driver 库本身不能静态链接（`cudarc` 文档表也标 Driver static ❌，[源码 `lib.rs`](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/lib.rs#L3-L16)） |

### 1.2 CUDA Toolkit、驱动、cuDNN、NCCL、FlashAttention 版本固定组合

**官方当前版本锚点（2026-12-24 抓取）：**

- CUDA Toolkit 最新文档为 **13.5 Update 1**（`libcudart` 13.5.76、NVCC 13.5.79、cuBLAS **13.11.0.59**）；CUDA 13.x 驱动分支：13.0→R580、13.1→R590、13.2→R595、13.3→R610、13.4→R615、13.5→R620；Linux 下自 CUDA 13.4 起 Toolkit 不再捆绑驱动。来源：[CUDA Release Notes 表 1–3](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)。
- CUDA 次版本兼容（Minor Version Compatibility）通用下限：**CUDA 13.x 要求 Linux 驱动 ≥ 580；CUDA 12.x 要求驱动 ≥ 525**（表内上界 `<580` 指 12.x 家族内次版本兼容区间，更新驱动上由 CUDA 二进制向后兼容支持）。官方同时强调三类 caveats：新特性可能需要同分支更新的驱动、PTX JIT 与驱动编译器支持、工具链静态组件限制。来源：[CUDA Compatibility Minor Version Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。
- cuDNN 最新后端 **9.29.0**：
  - `cuDNN 9.29.0 for CUDA 12.x` 支持 CUDA 12.0–12.9，Linux 驱动 **≥ 525.60.13**；支持 CC 7.5/8.0/8.6/8.9/9.0/10.0/10.3/12.0/12.1（其中 CC 10.x/12.x 条目有脚注：Requires CUDA ≥ 12.8、Linux 驱动 ≥ 570.26、Windows 驱动 ≥ 570.65）；**动态链接支持所有列出的 CUDA 12.x（脚注 1 明确包括晚于该 cuDNN 发布的未来 12.x），静态链接仅对应 CUDA 12.9（脚注 2）**。
  - `cuDNN 9.29.0 for CUDA 13.x` 支持 CUDA 13.0–13.5，但 Linux 驱动栏写 **≥ 615.71.09**（高于通用 CUDA 13.x 次版本兼容下限 580！），**静态链接仅对应 CUDA 13.5**。推荐调优配置也是 cuDNN 9.29.0 + CUDA 13.5。
  - 来源：[cuDNN Support Matrix 及脚注](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/support-matrix.html)。**结论：库级驱动下限必须逐项核对，不能只套 CUDA 通用兼容表。**
- cuDNN Frontend（C++ header-only 封装）：最新非预发布 tag 为 **`v1.35.1`**（commit `9fcfa0e86cff618778fcfb9eb0e96b541dcf2cef`；列表里每天发布的 `v1.36.0.dev*` 都是 prerelease 滚动 tag，不应 pin 浮动分支）。官方 CMake 目标为 `add_library(cudnn_frontend INTERFACE)` 并要求 `cxx_std_17`，提供 header-only C++ API 与 Python API 两条路线；CMake 还有 `CUDNN_FRONTEND_SKIP_JSON_LIB` 选项用于去掉 `nlohmann/json.hpp` 依赖。来源：[`CMakeLists.txt`](https://github.com/NVIDIA/cudnn-frontend/blob/9fcfa0e86cff618778fcfb9eb0e96b541dcf2cef/CMakeLists.txt)、[`README.md`](https://github.com/NVIDIA/cudnn-frontend/blob/9fcfa0e86cff618778fcfb9eb0e96b541dcf2cef/README.md)。
- NCCL 最新 GitHub tag：**`v2.32.7-1`**（commit `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`）；`src/nccl.h.in` 定义 `NCCL_UNIQUE_ID_BYTES = 128`、`NCCL_API_MAGIC = 0xcafebeef`，公共配置结构为 `ncclConfig_v23100`（含 `size`、`magic`、`version` 三字段及 `blocking` 等 22 个配置字段）。来源：[`src/nccl.h.in`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/nccl.h.in#L25-L45)、[`nccl.h.in` L104-L150](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/nccl.h.in#L104-L150)。
- FlashAttention：
  - **FA2 推荐 pin `v2.8.3.post2`**，commit **`49774b31c8d1172a5b28f72e9aed0f322bf4ccba`**（2026-10-13 发布）。官方 Release Note 明确写 *"Maintenance release of FlashAttention 2 on top of v2.8.3.post1. **No kernel feature changes.**"*，内容是 backport 安全修复（`torch.load(weights_only=True)` CVE-2026-31253、安全 tarfile 解压 CVE-2026-62239）、FA2 backward `dq_accum` int32 溢出修复，以及 setup.py 在 CUDA 13 torch 下请求 cu13 预编译 wheel。因此它与 `v2.8.3`（commit `060c9188beec3a8b62b33a3bfa6d5d2d44975fab`）kernel 源码相同，但包含维护修复。来源：[Release `v2.8.3.post2`](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3.post2)。
  - FA2 `v2.8.3.post2` 固定的 CUTLASS gitlink 子模块为 commit **`dc4817921edda44a549197ff3a9dcf5df0636e7b`**，其 `include/cutlass/version.h` 为 **CUTLASS 4.0.0**（`CUTLASS_MAJOR 4, MINOR 0, PATCH 0`），`csrc/composable_kernel` 子模块为 `e8709c24f403173ad21a2da907d1347957e324fb`。仓库 `.gitmodules` 指向 `https://github.com/NVIDIA/cutlass.git`；**若使用 `git` 拉 FA 源码必须 `git submodule update --init csrc/cutlass`，若用 tarball 下载则 GitHub 自动 tarball 不含子模块内容，setup.py 会直接报错**（[`setup.py` L151-L161](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/setup.py#L145-L162)）。推荐把固定 commit 的 FA + CUTLASS 源码 vendor 到内部 artifact 仓并记录 sha256，避免构建机访问 GitHub。
  - FA3 位于 `hopper/` 子目录：官方 README 标为 Hopper（H100/H800）beta，FP16/BF16 前反向、FP8 前向，要求 CUDA ≥ 12.3（推荐 12.8）；代码检查与构建使用 `arch=compute_90a,code=sm_90a` 及设备链接（`nvcc -dlink`）规则。来源：[FA README](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/README.md#flashattention-3-beta-release)、[`hopper/setup.py`](hopper/setup.py#L489-L492)。
  - FA4：tag `fa4-v4.0.0.beta45`（commit `928cdea0aaa96ea99a366109cc64d4207a69b84d`，2026-12-23 发布的 pre-release），README 写明 **FlashAttention-4 (CuTeDSL)**，面向 Hopper/Blackwell，安装 `pip install flash-attn-4`，Python 侧 `from flash_attn.cute import flash_attn_func`。它是 CuTe DSL 编译/JIT 路线，没有独立稳定 C ABI。

**给 #23 / #25 的两套候选参考环境组合（本票不代替 #23 冻结支持矩阵）：**

| 组合 | 内容 | 适用判断 |
| --- | --- | --- |
| **组合 A：CUDA 12.9 兼容优先（更稳的首发候选）** | CUDA Toolkit **12.9 GA**（原生分支驱动 ≥ 575.51.03；12.9 Update 1 ≥ 575.57.08）+ `cudarc = =0.19.10`（feature `cuda-12090`）+ cuDNN 9.29.0 for CUDA 12.x（动态链接）+ NCCL 2.32.7-1 + FA2 `v2.8.3.post2` + CUTLASS `4.0.0`（子模块 pin） | FA2 `setup.py` 在 nvcc ≥12.8 时开启 `sm_80/sm_90/sm_100/sm_120` gencode；cuDNN 12.x 包驱动下限低、12.x 次版本动态兼容范围宽；缺点是**不能用 `cuda-bindings` 0.5.1**（它强制 CUDA ≥13.0） |
| **组合 B：CUDA 13.4 交集（可同时评估 NVIDIA 官方 Rust runtime）** | CUDA Toolkit **13.4**（cudarc 支持的最高 feature `cuda-13040`）+ `cudarc = =0.19.10` **或** `cuda-bindings/cuda-core/cuda-async = =0.5.1` + cuDNN 9.29.0 for CUDA 13.x（驱动 ≥615.71.09）+ NCCL 2.32.7-1 + FA2 `v2.8.3.post2`（cu13 支持已入 setup.py） | 是 `cudarc` 0.19.10 与 NVIDIA `cuda-bindings` 0.5.1 支持窗口（13.0–13.4）的上端交集；**不要选最新 CUDA 13.5**，因为 `cudarc` 0.19.10 最高只到 `cuda-13040`，且 cuDNN 静态链接只对 13.5 这一项组合开放（若静态链 cuDNN 反而要 CUDA 13.5 + 自研 cuDNN 绑定） |

目标 GPU 型号（Hopper H100/H800/H20 还是 Blackwell B200/GB200 等）必须由 #23 明确。FA2 源码 `mha_fwd` 在运行时检查 `is_sm8x_min`（`FlashAttention only supports Ampere GPUs or newer`），dtype 仅 `torch::kFloat16` / `torch::kBFloat16`，head size ≤256 且为 8 的倍数（[`flash_api.cpp` L370-L395](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/flash_api.cpp#L370-L395)）。若目标模型使用 FP8 权重或特殊 KV dtype（模型 artifact 与精度仍待 #13 核实），FA2 官方 FP16/BF16 输入检查就不能直接满足，需要转换布局或选其他 kernel。

---

## 2. Rust 调 CUDA Driver API 与 Runtime API 的方案比较

### 2.1 五种接入方式横向对比

| 方案 | 代表与版本 | 覆盖面 | 异步 Stream/Event 与内存所有权 | FFI 安全与错误 | 构建/部署 | 开销与适用定位 |
| --- | --- | --- | --- | --- | --- | --- |
| **A. `cudarc` Driver-first safe/result 层（推荐主干）** | `cudarc = 0.19.10` | Driver 完整；NVRTC；可选 cuBLAS/cuBLASLt/cuDNN/NCCL/cuSPARSE/cuSOLVER/curand/nvtx；**Runtime 模块只有 `result` 和 `sys` 两级（无 safe 层）**，见 [`runtime/mod.rs`](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/runtime/mod.rs#L1-L6) | `Arc<CudaContext>`（默认 retain primary context）绑定到每个 Stream/Event/Slice；`CudaSlice` Drop 用流序 free 或 stream sync 后 free；多流时可选自动 Event 追踪 | safe 层检查 Context 一致性并返回 `Result<T, DriverError>`；但自定义 kernel launch 是 `unsafe fn`，Drop 错误写入单个 `AtomicU32` 而非立即返回 | `default-features = false` + 显式 `cuda-12090`/`cuda-13040` + `driver` + `nvrtc`；默认 `dynamic-loading` 用 `libloading` 在运行时 `dlopen`，构建机可不装 CUDA Toolkit | safe 层薄，主要额外开销来自 Context 绑定、自动 Event 追踪、Drop 内同步；可控地关闭自动 Event 追踪后接近裸 Driver 调用 |
| **B. NVIDIA 官方 `cuda-bindings` + `cuda-core` + `cuda-async` 0.5.1（重点跟踪/局部借鉴）** | `0.5.1`，commit `6ed08d43…` | Driver + cuRAND（`cuda-bindings` 仅生成这两类符号）；`cuda-core` 有 Context/Stream/Event/Module/VMM/Peer/launch；`cuda-async` 有 future 提交与 `CudaGraph` | **所有权设计最严谨**：`Stream`/`Event`/`Module`/`Function` 都保留实际 `Context` 并按 Context handle（非 device ordinal）做兼容检查；safe 提交为 buffer 独立获取访问租约（lease），冲突跨流访问返回 `CUDA_ERROR_NOT_READY`，析构退休资源而不在丢弃线程等待 GPU，无法确认完成则保留资源不释放（[`cuda-core/README.md` L11-L26](https://github.com/NVIDIA/cuda-rust/blob/6ed08d4379ed09760b57d6fae22f8001bd772443/cuda-core/README.md#L11-L26)） | `thiserror`/`DriverError`；`libloading` 加载失败与主版本过旧有专门 `DynLoadError`；非 `unwind` shim 内不 panic（`dyn_load.rs` 注释明确说明） | 构建期**必须有 CUDA ≥13.0** 工具包和 libclang/bindgen 生成头文件绑定；运行期 `OnceLock` 缓存 `libloading` 库句柄与整个函数表（只 dlopen/dlsym 一次），且 `libcuda` 版本检查只拒绝**主版本**低于编译版本的情况，符合次版本兼容规则（[`dyn_load.rs` L137-L158](https://github.com/NVIDIA/cuda-rust/blob/6ed08d4379ed09760b57d6fae22f8001bd772443/cuda-bindings/src/dyn_load.rs#L137-L158)） | 官方自述 early-stage research；`cuda-async` 的 future/reactor/`DeviceOp` 模型引入 `dashmap`、后台 reactor/调度与闭包抽象，适合其 Tile/SIMT 生态；若只做低开销 Engine 调度，直接 `cuda-core` 比 `cuda-async` 更贴近控制面 |
| **C. `cust` 0.3.2（不推荐）** | `cust 0.3.2` + `cust_raw 0.11.3`（2021–2022） | Driver API 旧子集 + NVRTC + nvtx；无 cuBLAS/cuBLASLt/cuDNN/NCCL；`graph` 模块私有（`// WIP mod graph;`） | RAII 设计概念清晰（`DeviceBuffer`、`Stream`、`Event`、`Context`），但基于旧 `cust_raw` 头文件，缺现代流序分配与图 API | `CudaError` 包装，但维护停滞 | 构建依赖 `find_cuda_helper 0.2` 查找本机 CUDA 开发库；Rust-GPU 项目当前重心是重启 GPU kernel 编译器生态而非维护 `cust` | 不建议引入生产路径；只可参考其 RAII 命名 |
| **D. 自写 `bindgen` + `libloading`（或直接用 `libloading` 手写 `extern "C"` fn 类型）** | `bindgen = 0.73.2`、`libloading 0.8`（`cuda-bindings` 亦用 `libloading 0.8`） | 只绑自己需要的几十个 Driver 符号；可精确控制版本后缀与字段 cfg | 完全自己定：裸 `*mut c_void`/`u64` handle 不自带所有权，必须在外层 Rust wrapper 里实现 `Arc` 引用计数、Context current 绑定与 Event 生命周期 | 最大风险点是手写 ABI 漂移、缺 `_v2` 符号、把可空指针参数写成 Rust `&mut T`（传 null 即 UB）。好处是类型与错误完全可控 | `libloading` 可显式 `Library::new("libcuda.so.1")`，部署不依赖 `libcuda.so` 链接 symlink，也避开 Cargo feature 统一冲突；缺点是自己维护符号缺失降级逻辑 | 运行时开销与方案 A 裸层一致（间接函数指针调用 + 驱动开销）；适合作为 NCCL/cuDNN 等单一库的窄绑定补充 |
| **E. 直接 Rust 链接 Runtime API（`cuda-runtime` sys crate / cudarc `runtime`）** | `cudarc` `runtime` feature（`result` + `sys`） | `cudaMallocAsync`、`cudaStream*`、`cudaEvent*`、`cudaGraph*`、cudart 内建 kernel 加载 | 使用隐式 primary context（`cudaSetDevice` 等触发）；跨线程线程上下文由 Runtime 隐式管理 | `cudarc` 无 safe runtime 层，仍需自包 RAII；且若原生 `.so` 各自静态链了 `cudart_static`，不同模块默认流标志可能不同 | 需要链接或 dlopen `libcudart`；静态 `cudart_static` 链接进可执行文件是常见做法（懒加载文档指出 `cudart` 通常静态链接） | Runtime 与 Driver 在驱动底层最终走同一驱动路径；官方说明 Runtime 在驱动之上实现，大多数应用不碰 Driver API 也能全性能，但 Driver 控制粒度更高（VMM 只在 Driver 暴露） |

来源补充：
- `cudarc` 三层架构（`safe`/`result`/`sys`）与组合说明：[源码 `src/lib.rs` L96-L135](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/lib.rs#L96-L135)。
- Driver API 对象、Context current 栈、`cuInit` 要求、模块显式加载及 Driver/Runtime 混用规则：[CUDA Programming Guide §3.3 Driver API](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html)。
- 官方对 Driver vs Runtime 的总结（隐式 primary context 引用计数、共享进程内 `cudaDeviceReset` 对其他用户造成破坏、Runtime 与 Driver 共享 Context 的重要性）：[Driver API Reference — Driver vs Runtime API](https://docs.nvidia.com/cuda/cuda-driver-api/driver-vs-runtime-api.html)。

### 2.2 Stream / Event：具体语义与陷阱

1. **优先显式非阻塞 Stream，绝不在热路径用 stream 0（legacy default stream）。**
   - Legacy default stream 会与同一 `CUcontext` 中除 `CU_STREAM_NON_BLOCKING` 流之外的所有阻塞流隐式同步；流编译宏 `CUDA_API_PER_THREAD_DEFAULT_STREAM` 或 nvcc `--default-stream per-thread` 是按编译单元生效的——C++ shim 的编译宏与 Rust 侧传 null `CUstream`（=0）可能解释不一致。Rust 传 `0` 永远是 legacy stream。来源：[Runtime API Stream synchronization behavior](https://docs.nvidia.com/cuda/cuda-runtime-api/stream-sync-behavior.html)。
   - `cudarc` 的 `CudaContext::default_stream()` 返回 null pointer stream（`0x0`），而 `default_stream` 与 legacy 流的隐式同步在图捕获和跨流 overlap 中都是隐患；建议统一用 `ctx.new_stream()`（非阻塞 flag 创建）并在后端暴露不透明 `CudaStreamHandle` 包装。`cudarc` 提供 `wrap_borrowed_stream()` 用于包装外部库借出的流（[`core.rs` 文档注释 L647-L658](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/core.rs#L643-L658)）。`owned` 为 false 时 Drop 不销毁流；Drop owned stream 时先 `bind_to_thread` 再销毁（[`core.rs` L664-L677](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/core.rs#L664-L677)），CUDA 流销毁语义下已入队工作由驱动完成清理。
2. **每线程 Context current 绑定是硬约束。**
   - Driver API 规定：一个 host 线程同一时刻只有一个 current device context；未 current 有效 context 时，多数 Driver 函数返回 `CUDA_ERROR_INVALID_CONTEXT`；`cuCtxSetCurrent` 绑定当前 context（[`CUDA_CTX` 文档](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__CTX.html)、[Programming Guide §3.3.1](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html#3-3-1-context)）。
   - Rust `tokio::spawn` / 多线程 worker 会把任务迁移到不同 OS 线程，因此**所有进入 `unsafe sys` / C shim 的线程入口都必须先保证 `cuCtxSetCurrent(ctx)` 已在当前线程调用过**。`cudarc` 的 safe 方法（如 `CudaEvent::record`、`begin_capture`、`CudaGraph::launch`）内部都调 `self.ctx.bind_to_thread()`；但 `cudarc::driver::sys::*` 裸函数和自写 C shim 不做这件事。为减少每次 `cuCtxGetCurrent`/`cuCtxSetCurrent` 的 host 开销，可用线程局部缓存（`thread_local!` 记录上次绑定的 `CUcontext` 指针，匹配则跳过），但多 Context 交错时仍需严格正确性验证。
   - Context 归属：建议每设备 retain 一次 **primary context**（`cuDevicePrimaryCtxRetain`）并用 `Arc` 共享，这样外部库（cuBLAS/cuDNN/NCCL、C++ 扩展）默认使用的也是同一 primary context；销毁时 `cudarc` 对 `is_primary` 调 `cuDevicePrimaryCtxRelease`、对非主 context 调 `cuCtxDestroy_v2`（[`core.rs` L31-L58、L74-L93](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/core.rs#L48-L93)）。**禁止在进程内调 `cuDevicePrimaryCtxReset` 或 `cudaDeviceReset`**，否则外部库和其他模块持有的资源全部失效（官方 driver-vs-runtime 文档专门警告此点）。
3. **Event 用法分两类，不要混用 flags：**
   - 依赖/流间同步：`cuEventCreate(CU_EVENT_DISABLE_TIMING)`（配合 `cuEventRecord` + `cuStreamWaitEvent`）性能最佳；官方文档明确写 `CU_EVENT_DISABLE_TIMING` 且未指定 `CU_EVENT_BLOCKING_SYNC` 时与 `cuStreamWaitEvent()`、`cuEventQuery()` 配合性能最佳。[Driver API Event 文档](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EVENT.html)。`cudarc` 的 `new_event(None)` 默认就是 `CU_EVENT_DISABLE_TIMING`（[`core.rs` L551-L558](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/core.rs#L551-L558)）。
   - 性能计时：必须显式传 `CU_EVENT_DEFAULT`（不带 `DISABLE_TIMING`），否则 `cuEventElapsedTime` 无效。`cudarc` 的 `elapsed_ms(&self, end)` 内部会调 `synchronize()` 等待两个事件完成——它适合基准测试而不适合热路径非阻塞查询。
   - `cudarc` 查询注意：`CudaEvent::is_complete()` 对任何错误（含早期异步 kernel 失败返回的错误码）都返回 `false`，容易把“出错”误判成“还在跑”；**后端应使用 `try_is_complete()`**，它只对 `CUDA_ERROR_NOT_READY` 返回 `Ok(false)`，其他错误返回 `Err`（[`core.rs` L614-L643](src/driver/safe/core.rs#L614-L643)）。
   - `cudarc` safe `CudaEvent::record` 要求 Event 与 Stream 属于同一 `CudaContext`，否则返回 `CUDA_ERROR_INVALID_CONTEXT`（[`core.rs` L587-L596](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/core.rs#L587-L596)）；多 GPU P2P/跨上下文同步需求应放到驱动级 IPC Event 或明确的跨上下文接口，不强行走该 safe 方法。

### 2.3 设备内存所有权：四种来源与跨流生命周期

| 分配方式 | 流语义与开销 | 适合对象 | 所有权与释放风险 |
| --- | --- | --- | --- |
| `cuMemAlloc` / `cuMemFree`（Driver 同步分配） | `cudaMalloc`/`cudaFree` 会导致跨所有执行中 CUDA stream 的 GPU 级同步（官方流序分配指南原话） | 启动期一次性权重区、KV Cache 物理页大池、长期常驻 workspace | 性能热点里**禁止**每次分配/释放；若在 Drop 隐式同步则影响尾延迟，但在预分配池模型里基本只在启动/关闭调用 |
| `cuMemAllocAsync` / `cuMemFreeAsync`（Driver 流序分配） | 不阻塞 host，分配/释放与指定 stream 的工作流序关联；默认内存池可跨流按事件依赖或机会策略复用 | 激活临时张量、短生命周期中间 buffer | **跨流访问 UB 风险**：官方规定其他 stream 访问必须先等待分配点、释放必须发生在所有使用完成之后；`cudaFree` 释放流序分配的内存时驱动**假定访问已完成、不做任何额外同步**。另外默认 `cudaMemPoolAttrReleaseThreshold` 会在 stream/event/device synchronize 时把超过阈值的物理内存释放回 OS，导致容量水位波动与下次分配成本（[官方 Stream-Ordered Memory Allocation](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html)） |
| VMM API（`cuMemCreate` / `cuMemMap` / `cuMemSetAccess` / `cuMemUnmap` / `cuMemRelease`，仅 Driver 暴露） | 虚拟地址与物理句柄分离，可按设备分配粒度（`cuMemGetAllocationGranularity`）映射物理页 | 物理块不连续的 KV Cache、按需扩缩容、P2P 映射 | 句柄生命周期与映射地址生命周期分离管理；若 PagedAttention kernel 已支持块表间接寻址，**首版不需要每步 remap 虚拟页**，预分配物理页块 + 块表更新更简单（`[推断]`；VMM 仅 Driver 暴露见 [Programming Guide §3.3](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html)） |
| 外部/原生库自管内存（cuBLAS 默认 workspace、cuDNN engine 内部分配、NCCL 内部 buffer） | 各库隐式缓存或 `cudaMallocAsync` | 首次调用或特定 kernel 内部临时区 | 黑盒显存占用与懒加载模块显存叠加，容易在启动即“占满全部显存”策略下触发 OOM。Lazy Loading 官方文档专门警告：启动时把 VRAM 全部分光会导致后续模块/内核加载分配失败，应预留余量或先预热加载 kernel（[Lazy Loading §4.9.5.2](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html#large-memory-allocations)） |

**`cudarc` 的内存所有权实际行为（读源码核实，避免想当然）：**

- `CudaSlice<T>` 内部持有 `stream: Arc<CudaStream>`（从而间接持有 `Arc<CudaContext>`）、设备地址、len 以及可选 `read`/`write` 两个 `CudaEvent`；`unsafe impl<T> Send` 和 `Sync`。其 Drop 逻辑为（[`core.rs` L843-L875](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/core.rs#L843-L875)）：
  1. 若 `ctx.is_managing_stream_synchronization()`（同时满足 `num_streams > 0` 和 event_tracking 开启）为真，先让分配流 `wait` read/write 事件；
  2. 若设备支持内存池（`has_async_alloc`）则 `free_async(ptr, stream)`；否则 `stream.synchronize()` 再 `free_sync(ptr)`。
- **自动 Event 追踪默认开启但只在多流模式生效，且可用 `unsafe disable_event_tracking()` 关掉**（[`core.rs` L464-L497](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/core.rs#L464-L497)）。`DevicePtr`/`DevicePtrMut` 的 `device_ptr()` 会安排当前操作流等待先前的写事件，并在返回的 `SyncOnDrop` guard Drop 时往目标流记录 Event（[`core.rs` L1199-L1215、L1234-L1248](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/core.rs#L1199-L1248)）。这避免了 Rust 借用期结束后异步 GPU 仍在访问内存被释放的问题，但每次 kernel 调用都伴随 Event record/wait 的 host 开销，且测试里做 Graph capture 时 `cudarc` 自己也调用 `unsafe { ctx.disable_event_tracking() }`（[`graph.rs` 测试 L135-L137](src/driver/safe/graph.rs#L135-L137)）。
- **自写 C shim / 裸 `sys` launch 绕过了上述 `device_ptr` guard：** 一旦把 `CUdeviceptr` 传给 C 函数，`&CudaSlice` 的借用检查只能保证函数返回前 slice 没被 Rust drop，**不能保证异步 kernel 在 GPU 上执行完之前 slice 不被调度器回收复用**。设备后端必须自己做生命周期保活，二选一：
  - **流内 arena / 环形临时缓冲池（推荐热路径）：** 预分配固定大小的激活 arena（不随单次请求释放），由流内先后顺序保证复用安全，跨流交接通过 Event 连接；零逐调用分配。
  - **RAII 分配租约（借鉴 `cuda-core`）：** 每个物理分配块记录最后使用者（stream 列表或完成 Event 列表）与读写状态，提交时原子检查冲突（跨流冲突可要求先插 Event wait），释放时把底层物理块放入“待 GPU 完成”退役队列，由后台收割线程或下一次调度 tick 在非阻塞 `cuEventQuery == CUDA_SUCCESS` 后放回空闲池，**不在 Drop 线程调用阻塞 `synchronize()`**。

### 2.4 FFI 安全边界细则（跨所有原生方案通用）

1. **只跨 C ABI，不跨 Rust/C++ ABI：** 所有外部函数声明放 `unsafe extern "C" { ... }`（Rust 2024 edition 要求 `unsafe extern`），回调函数指针用 `extern "C" fn(...)` 或 `Option<unsafe extern "C" fn(...)>` 表达可空函数指针（Rust Nomicon 指出 `&T`/`Box<T>`/裸函数指针非空，可空函数指针必须用 `Option<extern "C" fn(...)>` 的 niche optimization；同样 C 端可能返回 null 的对象句柄参数在 Rust 侧应使用原始指针 `*mut c_void` 或专用 `#[repr(transparent)]` 包装类型并在 wrapper 检查 null）。来源：[Rust Nomicon — The "nullable pointer optimization"](https://doc.rust-lang.org/nomicon/ffi.html#the-nullable-pointer-optimization)。
2. **结构体布局只用 `#[repr(C)]` 与定宽整数：** 尺寸、索引传 `i64`/`u64`/`i32` 明确类型，不用 Rust `usize`/`isize` 跨平台假设（64 位 Linux 虽同为 8 字节，但结构体字段宽度必须与 C 头文件完全一致）。结构体数组或参数缓冲在 C 侧用 `_Static_assert(sizeof(...) == ..., ...)` 和 `_Static_assert(offsetof(...) == ..., ...)` 双重校验 Rust 侧 `size_of`/`offset_of` 常量（可在 build.rs 或运行时启动自检中比对）。
3. **opaque 句柄类型：** 参考 Rust Nomicon 推荐的不透明 struct 模式（`#[repr(C)] struct Foo { _data: (), _marker: PhantomData<(*mut u8, PhantomPinned)> }`），避免使用空 enum 作 FFI 类型（编译器把空 enum 当作不可存在类型，引用它是 UB）。[Rust Nomicon — Representing opaque structs](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs)。
4. **kernel 参数打包对齐：**
   - `cuLaunchKernel` 支持 `kernelParams`（指向每个参数地址的指针数组）或 `CU_LAUNCH_PARAM_BUFFER_POINTER`（单块连续参数 buffer，必须按设备侧类型对齐填充）。
   - 官方文档专门警告：结构体对齐等于最大成员对齐，含 `float4`（16 字节对齐）或内建向量类型时设备与主机 padding 可能不同；若 host 编译器用 `-mno-align-double` 之类的非默认对齐选项，`double`/`long long` 对齐也会与设备端 8 字节不一致（默认 host 与设备一致）。来源：[Programming Guide §3.3.3 Kernel Execution](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html#3-3-3-kernel-execution)。
   - **工程建议：** 参数少（<16 个字段）时优先 `kernelParams` 指针数组（每个元素单独是一个标量或指针变量，让驱动按签名逐个拷贝）；若自研 kernel 参数是大 struct（如分页 attention 参数表），在 C++ 侧提供 `zealot_pack_params` 辅助函数填充 `unsigned char buffer[]` 或使用 `__alignof__` 计算偏移，Rust 侧只分配字节 buffer 并传 `CU_LAUNCH_PARAM_BUFFER_POINTER`/`SIZE`/`END` 三元组。
5. **异常与 panic 双向隔离：**
   - Rust Nomicon 明确：外国异常进入 `extern "C"`（非 `C-unwind`）Rust 帧会导致**未定义行为**；而 Rust `panic` 遇到不允许 unwind 的 `extern "C"` 边界会安全 abort 进程（[`ffi.html` — FFI and unwinding](https://doc.rust-lang.org/nomicon/ffi.html#ffi-and-unwinding)）。**不要把 `extern "C-unwind"` 当作接入第三方 C++ 库的省事方案**——Nomicon 同时指出 `catch_unwind` 与外国异常交互是 UB、`panic` 与 C++ `try/catch` 交互也是 UB。
   - 因此 C++ shim 每个入口的标准形态必须是：
     - C++ 侧：`extern "C" int zealot_foo(..., char* err_buf, size_t err_len)` 内部 `try { ... } catch (const std::exception& e) { ... } catch (...) { ... }`，错误详情写入调用方提供的固定长度栈/预分配 buffer（或线程局部 `thread_local std::string` 配一个 `zealot_last_error_message()` 只读指针接口，下次同线程调用前有效）。
     - Rust 回调被 C/C++ 调用时（如 host node callback、allocator 回调）：`extern "C" fn` 内部包 `std::panic::catch_unwind(AssertUnwindSafe(...))`，失败时记录日志并返回错误码，绝不 panic 出去。
     - 错误缓冲复制避免每次分配：使用固定 2–4 KiB 线程局部栈 buffer，零堆分配开销。

### 2.5 错误传播与恢复策略

| 层 | 原始错误类型/查询方式 | 同步与异步边界 | 设备后端封装建议 |
| --- | --- | --- | --- |
| Driver API | `CUresult`（`CUDA_SUCCESS = 0`）；`cuGetErrorString`、`cuGetErrorName` | Driver 文档几乎每个函数都有 Note：*"this function may also return error codes from previous, asynchronous launches"*（如 `cuCtxGetCurrent`、`cuEventCreate`） | 每次 API 返回非 0 即转为带 `code`/`name`/`message`/`operation` 的 `CudaError`；注意返回值既可能来自本调用也可能是之前异步 launch 的错误，定位具体出错 kernel 需 `compute-sanitizer` 或调试用 `CUDA_LAUNCH_BLOCKING=1` |
| Runtime API | `cudaError_t`、`cudaGetLastError()`、`cudaGetLastErrorString` | `cudaGetLastError` 返回并**清除**线程上一次错误；漏掉一次错误会导致后续错误归因错位 | 若 C shim 内混用 Runtime 调用，统一在每个入口结束时调一次 `cudaGetLastError()` 检查残留错误，不要裸 Rust 侧和 C 侧各自乱调 `cudaGetLastError` |
| cuBLAS / cuBLASLt | `cublasStatus_t` | `cublasGemm*` 通常返回 `CUBLAS_STATUS_SUCCESS` 仅表示已提交；部分内部分配错误可能延后暴露 | 错误码映射到 `BackendErrorKind`（`InvalidArgument`/`Workspace`/`OutOfMemory`/`Internal`/`Async`）；不要在错误后无脑继续复用同一 handle |
| cuDNN | `cudnnStatus_t` + `cudnnGetLastErrorString()` / `cudnnGetErrorString(status)` | cuDNN 9 拆分为多个子库，错误码新增 `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`、`CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH`、`CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH`、`*_CUDA_GRAPH_MISMATCH` | 错误消息里同时附带 status 枚举名与 `cudnnGetLastErrorString()`；遇到 `SUBLIBRARY_*` 视为部署/版本不匹配致命配置错误，直接拒绝启动而非降级乱跑 |
| NCCL | `ncclResult_t`（`ncclSuccess`、`ncclInProgress`、`ncclInvalidArgument`、`ncclInvalidUsage` 等）+ `ncclCommGetAsyncError(comm, &async_err)` | 官方把 NCCL 错误分为可忽略返回型、致命 communicator 型等；非阻塞模式下 `ncclCommInit*` 或 launch setup 可能返回 `ncclInProgress` 需轮询 | `ncclInvalidUsage`（动态条件导致、NCCL 调用未生效）官方说明 group 状态不变、可继续或 abort；其他致命通信错误应 `ncclCommAbort` 并把设备后端标记为不可服务，让 Engine 层做请求失败/重启策略，不在卡死 communicator 上重试（[`communicators.rst` 错误章节](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/userguide/source/usage/communicators.rst)） |

**`cudarc` 错误处理的三个具体源码级注意点：**

- `Drop` 无法返回 `Result`，`cudarc` 把 Drop 中的错误通过 `record_err` 存到 `CudaContext.error_state: AtomicU32`，之后由 `ctx.check_err()` 取出并清零（`swap(0, Relaxed)`）。[`core.rs` L502-L518](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/core.rs#L502-L518)。但 `record_err` 用的是 `error_state.store(err.0 as u32, Relaxed)`，**后一个析构错误会覆盖前一个未读取的错误**；Device 后端应在定期调度 tick 主动调用 `check_err()`，重要资源释放避免依赖 `record_err`。
- `CudaSlice<T>` 实现了 `Clone` trait，内部直接 `self.try_clone().unwrap()`（[`core.rs` L916-L919](src/driver/safe/core.rs#L916-L919)）：显存不足时会**在普通 `clone()` 中 panic**。后端代码一律用 `try_clone()` 并走 `Result` 错误路径。
- `cudarc` `nccl::safe::Comm` 的 Drop 调 `comm_abort(...).expect("Error when aborting Comm.")`，`Group` 的 Drop 调 `group_end().unwrap()`（[`nccl/safe.rs` L56-L62、L478-L484](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/nccl/safe.rs#L56-L62)）：**析构中 unwrap/expect 在已有 panic unwind 时会触发二次 panic 导致进程 abort**，且正常 Drop 直接 abort communicator（源码里甚至留有 `TODO: Should we instead do finalize then destroy?` 注释）而非正常 `ncclCommFinalize`/`ncclCommDestroy`。这也是 NCCL 不直接裸用 cudarc safe `Comm` 的原因之一。

---

## 3. CUDA C++ 原生算子接入方案

### 3.1 三种桥接机制比较

| 桥接方式 | 构建工具与固定版本 | 内存/Stream 表达 | FFI 安全与异常 | 编译与部署成本 | 适用场景与开销 |
| --- | --- | --- | --- | --- | --- |
| **A. 窄 `extern "C"` C ABI shim（推荐主力）** | `cc = 1.15.0`（`.cuda(true)`，注意默认 `.cudart("static")`）或 `cmake = 0.1.58`（`project(... LANGUAGES CXX CUDA)`） | 入参显式传 `cudaStream_t`（或 Driver 侧直接传 `CUstream`）+ `void*`/定宽整数；不在 C ABI 结构体里放 `std::vector`/`std::string`/`at::Tensor` | C++ 内部自由用 RAII、CUTLASS 模板、`std::unique_ptr`；每个入口 `try/catch(...)` 后返回 `int32_t` 状态码。Rust 侧 `unsafe extern "C"` 只包一层极薄函数 | `cc` 编译 `.cu` 后产出 `lib*.a` 静态链入 Rust 最终二进制（注意 `cc` 默认 static cudart）；`cmake` 可构建 `.a` 或 `.so`。需要确保 `-fPIC`（Rust 默认 PIE/动态链接对象可能要求 PIC）并链接 C++ 标准库 | 每次调用仅一次 C 函数调用 + 参数封送（纳秒级 CPU 函数调用本身远小于 kernel launch 的驱动准备工作），无任何 Python/GIL/dyn Tensor 开销 |
| **B. `cxx` 桥（`cxx = 1.0.206`）** | `cxx-build` + `cc` 编译 C++ | 支持 `rust::Slice`/`CxxString`/`UniquePtr` 等映射；Stream 仍需自己定义 `unsafe impl ExternType` 或裸句柄 `usize` 传递 | `cxx` 自动把 C++ 异常捕获转成 `Result<T, cxx::Exception>`，安全性好；但要求 C++ 侧类型满足桥接规则，不支持模板直接暴露，仍需 wrapper 类 | `cxx` 生成 C++ 代码编译进静态库；生成的符号依赖 `cxx` 运行时静态库，对跨 crate 接口版本敏感（同一 workspace 只能存在一个 `cxx` 版本，`links = "cxxbridge1"` 强制唯一版本） | 适合干净的 C++ 类 API（例如不带 torch 类型的某个自研 planner）；对 `Flash_fwd_params`/CUTLASS 模板/`at::Tensor` 直接暴露不现实 |
| **C. `bindgen` 直接绑 C++ 头文件** | `bindgen = 0.73.2` | 只擅长纯 C 函数和 POD `#[repr(C)]` struct；C++ namespace 重载会生成带 `_1` 等后缀符号名 | C++ mangled 符号对编译器/ABI flag 敏感；模板类（`cutlass::TensorRef`、cuDNN frontend `Graph` 类、`std::vector` 成员）无法可靠映射 | 若用 `bindgen` 对 `extern "C"` 标注的纯 C wrapper 头文件生成绑定则完全没问题 | **正确姿势是：手写 C++ C-ABI 头文件 → `bindgen` 生成 Rust 声明（或手写几十行 Rust 声明）**，而不是让 `bindgen` 硬啃模板 C++ 头 |

关键概念澄清（`[源码/官方]`）：

- **Rust 不能直接用 CUDA Runtime 的 `<<<grid, block, stream>>>` 语法启动 Rust 或 C++ 里的模板 kernel。** `<<<>>>` 是 CUDA C++ 编译器（nvcc/clang CUDA）的语法糖；若希望纯 Rust 提交工作而不走 C++ host 函数，就必须把 kernel 编译成 cubin/PTX/fatbin，由 Rust 通过 Driver API `cuModuleLoadData` + `cuLaunchKernel` 加载和启动。若保留 C++ host 启动 wrapper（里面用 `kernel<<<..., stream>>>(...)`），这个 wrapper 必须编译为 C ABI 函数并由 Rust FFI 调用。
- **凡是调第三方 kernel wrapper，必须传显式 `cudaStream_t`。** FlashAttention 官方 `mha_fwd`/`mha_varlen_fwd` 内部直接写死 `auto stream = at::cuda::getCurrentCUDAStream().stream()`（[`flash_api.cpp` L498、L738、L1454](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/flash_api.cpp#L498)）。如果 Rust 的 Engine 在自己的非默认 stream 上捕获 CUDA Graph，而 shim 内部去取 PyTorch 的 current stream（通常是 legacy stream 0），要么流不匹配，要么**直接在捕获期报 `cudaErrorStreamCaptureUnsupported` / 隐式同步失败**。自写 shim 必须把 Rust 传入的 `CUstream` 原样传给 `run_mha_fwd` 等底层启动函数。
- **cuBLAS 等库内部用 Runtime stream 类型 `cudaStream_t` 还是 Driver `CUstream` 可以互通：** `CUstream` 与 `cudaStream_t` 在 CUDA 中是同一不透明句柄指针类型（官方明确 Driver 与 Runtime 互操作，且 `CUdeviceptr` 与 `void*` 可互转）；C++ shim 里只需 `reinterpret_cast<cudaStream_t>(stream_handle)`。

### 3.2 编译、链接与可复现部署细节

1. **`cc` vs `cmake` 的选择：**
   - `cc = 1.15.0`：源码 `Build::cuda(true)` 会调用 `NVCC`（环境变量 `NVCC` 可指定路径，默认 PATH 中的 `nvcc`），并把 host 编译器以 `-ccbin` 传给 nvcc，同时把非 nvcc 专有 flag 放到 `-Xcompiler` 后传递。调用 `.cuda(true)` 后默认 `cudart = Some("static")`，如希望动态 `libcudart.so` 应显式 `.cudart("shared")`，纯 Driver/无 runtime host wrapper 可用 `.cudart("none")`（[`cc` 源码 L1300-L1332](https://docs.rs/cc/1.15.0/src/cc/lib.rs.html#1300)）。
   - **CUTLASS / FA 这类大量跨 `.cu` 模板实例与设备侧链接的库，优先 `cmake` crate + CMake `CUDA` language（或用 CMake ExternalProject 后把静态库路径 `cargo:rustc-link-search`/`rustc-link-lib` 交给 Cargo）。** FA 官方 hopper `setup.py` 里专门生成了 `devlink_rule`（`nvcc $in -o $out $cuda_dlink_post_cflags`，设备链接规则，[`hopper/setup.py` L223-L226](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/hopper/setup.py#L223-L226)）。CMake 的 `CUDA_RESOLVE_DEVICE_SYMBOLS` / separable compilation 或显式 `enable_language(CUDA)` 处理 device linking 比在 `cc` build script 里手工拼 `-dlink` 参数更可靠。
   - Cargo `links` 冲突：自研 `zealot-native-sys` crate 声明唯一 `links = "zealot_cuda_native"`，所有 C/C++ 编译与 `cargo:rustc-link-lib`/`rustc-link-search` 输出集中在这一个 crate 的 `build.rs`，避免多个 crate 重复链入不同版本的同一个静态库（Cargo 规定同一 `links` 值的包在一个依赖图中只能有一个）。
2. **架构（`-gencode`）与胖二进制策略：**
   - FA2 `setup.py` 对非 `native` 构建固定追加 `-gencode arch=compute_80,code=sm_80`，nvcc ≥11.8 时追加 `compute_90/sm_90`，nvcc ≥12.8 时追加 `compute_100/sm_100` 与 `compute_120/sm_120`（[`setup.py` L178-L191](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/setup.py#L178-L191)）。
   - Zealot 首发只锁定一套参考硬件，**离线编译只生成目标精确 SASS（如 `arch=compute_90,code=sm_90`）+ 可选同版本 PTX（`code=compute_90`）即可**，不要无脑编 `80;90;100;120` 全架构——FA README 明确警告编译极慢（官方文档给过 64 核机器开 ninja 约 3–5 分钟、无 ninja 串行长达 2 小时的量级描述，且内存低于 96 GB 时过多并行 `nvcc` 任务会耗尽 RAM，需用 `MAX_JOBS` 限制并发；[FA README Installation](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/README.md#installation-and-features)）。把目标架构写死在构建配置（如环境变量 `ZEALOT_CUDA_ARCH=90` 映射 `-gencode arch=compute_90,code=sm_90`），比依赖 `nvcc` 自动探测 host 架构（交叉编译容器里可能探测不到 GPU）更可靠。
   - Hopper 特定指令使用 `sm_90a`（FA3 代码使用 `arch=compute_90a,code=sm_90a`，见 [`hopper/setup.py` L489-L492](hopper/setup.py#L489-L492)）；`a` 后缀的 cubin 针对特定架构族特性，跨代兼容性受限，因此应编译精确 `sm_XX`/`sm_XXa` SASS 并提供 PTX 兼容兜底。
3. **C++ 标准库 ABI 与 Runtime 链接：**
   - 纯 C ABI 不传 `std::string`/`std::vector`/`std::unique_ptr` 给 Rust，就消除了 GCC `_GLIBCXX_USE_CXX11_ABI=0/1` 对跨边界类型布局的影响（FA `setup.py` 有专门的 `FORCE_CXX11_ABI` hack 同步 PyTorch 的 ABI 宏，正说明 PyTorch C++ 扩展受该宏约束；Zealot 不传 C++ STL 类型则无需为 FFI 对齐此宏，但仍要保证静态库最终链接的 `libstdc++.so` 版本足够新，能解析库内使用的 `GLIBCXX_3.4.xx` 符号）。
   - 静态 `.a` 链入 Rust 二进制时，最终链接器需要 `-lstdc++`（或 clang libc++）。`cc`/`cmake` 构建后检查最终可执行文件的动态依赖（`ldd ./target/release/...`）：理想结果是只依赖 `libcuda.so.1`（若 Driver-only）以及可选的 `libcudart.so`、`libcublasLt.so`、`libnccl.so.2` 等，**不意外出现两个不同 `libcudart` 或缺失的 `libstdc++.so.6`**。
   - 多个共享库若各自静态链接 `cudart_static`，每个模块会有独立的 Runtime 内部状态/错误标志/默认流行为；而 CUDA 官方 lazy loading 文档指出 lazy loading 的 Runtime 版本要求取决于静态链接的 `cudart` 版本（必须是编译时 ≥11.7 的 cudart，且驱动 ≥515，[Lazy Loading §4.9.3.1](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html#cuda-runtime-version-requirement)）。因此原生 C++ 算子 shim 尽量**不依赖 cudart 的高层状态**（显式收 `cudaStream_t` 参数做 kernel launch 时只需轻量 runtime；若希望彻底避免 cudart 依赖，可用 nvcc `-cubin` 离线编译 `.cu` 成 cubin，Rust 用 Driver 加载并 `cuLaunchKernel`）。

### 3.3 C++ shim 的内存、Stream 与错误契约模板（设计建议，`[推断]`）

建议每个 C ABI 入口遵循固定约定，使 Engine 侧能够审计：

```c
// native/include/zealot_cuda.h （纯 C 头，供 bindgen 或直接 Rust extern 声明）
typedef struct {
    uint64_t ptr;            // 设备地址（Driver CUdeviceptr / void* 互转）
    uint64_t len_bytes;      // 显式字节长度，避免 C++ 侧猜测元素类型
} zealot_dev_buf_t;

// 返回值：0 = 成功，非 0 = 错误码（负数自定义 shim 错误码；正数可直接用 CUresult/cudaError_t 原值，字段区分来源）
int32_t zealot_fa2_fwd(
    void* stream_handle,             // 非空非 legacy 的显式 cudaStream_t/CUstream
    zealot_dev_buf_t q, zealot_dev_buf_t k, zealot_dev_buf_t v,
    zealot_dev_buf_t out, zealot_dev_buf_t softmax_lse,
    zealot_dev_buf_t workspace,      // 预分配 split-KV accum 等 scratch，不在内部 malloc
    int64_t batch, int64_t seqlen_q, int64_t max_seqlen_k,
    int64_t num_heads, int64_t num_heads_k, int64_t head_dim,
    double softmax_scale, int32_t causal, int32_t num_splits
);

// 若需要 host 可读错误文本，单独提供非热路径查询函数：
const char* zealot_cuda_last_error(void); // 返回线程局部静态字符串指针，下次同线程错误覆盖
```

- **不在 C shim 内调用 `malloc`/`new` 分配设备显存、不调 `cudaMalloc`/`cudaFree`、不调 `cudaDeviceSynchronize`/`cudaStreamSynchronize`。** workspace 与输出 buffer 全部由 Rust 设备后端预分配/池化并传入。
- 标量参数（如 `alpha`/`beta`/`softmax_scale`）若 kernel 编译为 host 值参数就直接按值传；若 cuBLAS 使用 `CUBLAS_POINTER_MODE_DEVICE`，指向的 scale 内存必须活到 kernel 执行完成（cuBLAS 官方明确：device pointer 模式的 `alpha`/`beta` 在 kernel 完成前不能被修改；host 指针模式则调用返回后即可释放栈上参数，[cuBLAS 文档指针模式章节](https://docs.nvidia.com/cuda/cublas/index.html)）。
- 每个入口尾部不做隐式同步；异步错误通过后续 `cuEventQuery`/`cuStreamSynchronize`/`cuCtxGetLastError` 在 Device 后端统一收口。

---

## 4. PTX / cubin / NVRTC / Rust 原生 kernel 生成方案比较

### 4.1 四种产生设备代码路径

| 路径 | 编译时机与工具 | 加载方式（Rust 侧） | 跨架构兼容性 | 启动/首算开销与缓存 | 适用定位 |
| --- | --- | --- | --- | --- | --- |
| **A. 离线 nvcc → cubin（SASS）或 fatbin（推荐生产主力）** | 构建期 `nvcc -cubin -arch=sm_90 kernel.cu`（单 cubin）或生成含多架构 cubin+PTX 的 `.fatbin`；`include_bytes!` 嵌入二进制 | Driver `cuModuleLoadData` / `cuModuleLoadDataEx`（或 CUDA 12+ 的 `cuLibraryLoadData` 配合 kernel handle） | **SASS 与计算能力精确匹配**：为 `sm_90` 编译的 cubin 不能在未来新架构 GPU 上直接运行（官方 Driver API 指南明确：二进制代码是架构专属的，与未来架构不兼容，而 PTX 在加载时由驱动编译到目标二进制） | 目标架构有原生 SASS 时**无需驱动 PTX JIT**，启动加载最快；嵌入字节数组随 Rust 二进制分发，无需部署 `nvcc` | 首发固定参考 GPU 下的自研融合 kernel（RMSNorm/RoPE/SiLU-mul/量化/decode 采样辅助） |
| **B. 离线 nvcc → PTX 文本 + Driver 加载 JIT** | 构建期 `nvcc -ptx -arch=compute_90 kernel.cu`（指定虚拟架构 `compute_XY`） | `cuModuleLoadDataEx` 配合 `CU_JIT_ERROR_LOG_BUFFER`、`CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES`、`CU_JIT_INFO_LOG_BUFFER` 等选项捕获详细 JIT 日志（官方示例即用 3–6 个 JIT options 做错误日志与链接） | **PTX 前向兼容**：为 `compute_90` 编译的 PTX 可由更新驱动在新一代兼容架构上 JIT 成对应 SASS（来源：[Programming Guide §3.3.2 Module](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html#3-3-2-module)） | 首次模块加载需驱动内 PTX→SASS 编译（`ptxas` 等价工作），有磁盘 JIT 缓存；进程内不同 Context 各自加载模块 | 需要覆盖未来未冻结 GPU 型号时的兜底；建议与 cubin 打包在 fatbin 中或随包附带 `.ptx` |
| **C. 运行期 NVRTC 编译 CUDA C++ 源码 → PTX** | 运行时 `libnvrtc.so` 把 C++ 源码字符串编译成 PTX（NVRTC 自身不依赖其他 CUDA Toolkit 库或头文件，可在无 GPU 系统上运行） | 输出 PTX/cubin（NVRTC 文档说明 PTX/cubin 可由 `cuModuleLoadData(Ex)` 加载，或用 nvJitLink/`cuLinkAddData` 链接多个模块） | 由编译时 `--gpu-architecture` 选项决定（如 `compute_90`） | 省去外部 `nvcc` 子进程 spawn、临时磁盘 I/O 与部署 nvcc 的要求（NVRTC 官方 Introduction 列出的 NVRTC 优势）；但仍有 C++ 前端编译开销，生产需缓存编译结果 | 构建机无 nvcc 的纯二进制分发场景、JIT 特化常数 kernel；建议进程内缓存 `(source_hash, arch, opts) -> Ptx/bytes`，首次预热完成 |
| **D. 手写 PTX 或 Rust 原生 codegen（NVIDIA `cuda-oxide` / `cutile-rs`）** | 手写 `.ptx` 汇编文本；或 NVIDIA `cuda-oxide`（Rust→PTX，AOT，自定义 rustc codegen backend + 固定 toolchain）/ `cutile-rs`（Rust→Tile IR→cubin，首次 launch JIT） | Driver `cuModuleLoadData`（Rust codegen 产物也是 PTX/cubin/对象 artifact） | 取决于 PTX `.version` 与 `.target` | `cutile-rs` 首次 launch 需要 Tile IR→cubin JIT（NVIDIA README 表明确：Tile 编译时机为 JIT at first launch，SIMT `cuda-oxide` 为 Ahead of time Rust→PTX） | 前沿评估项，不进首发关键路径。NVIDIA 官方 README 要求 `cuda-oxide` 用 pinned stable Rust（README 表列 `1.99.1` 及 `rustc-dev`/`llvm-tools`）管理工具链，并明示整个 CUDA Rust 项目处于 early-stage research 阶段（[NVIDIA/cuda-rust README](https://github.com/NVIDIA/cuda-rust/blob/6ed08d4379ed09760b57d6fae22f8001bd772443/README.md#L28-L47)） |

补充事实：
- **不要在宿主 Rust 代码里用 `core::arch::asm!` 写 PTX。** 核对 Rust Reference `inline-assembly` 官方页面全文无 `nvptx`（其架构寄存器类针对 CPU 目标架构定义，[Rust Reference Inline Assembly](https://doc.rust-lang.org/reference/inline-assembly.html)）。PTX 是设备侧虚拟指令集文本，必须在 host 通过 `cuModuleLoadData*` 交给 CUDA 驱动编译加载。
- **`cudarc` 的 NVRTC safe 封装只取 PTX：** `nvrtc::safe::compile_ptx_with_opts` 返回 `Ptx`，源码 `result::get_ptx` 调的是 `nvrtcGetPTXSize` + `nvrtcGetPTX`（包内源码 [`nvrtc/result.rs` L114-L123 与 `nvrtc/safe.rs` L162](https://docs.rs/cudarc/0.19.10/src/cudarc/nvrtc/safe.rs.html)），没有调用 `nvrtcGetCUBIN`。也就是说用 `cudarc` NVRTC 得到的 PTX 再 `load_module` 还会经过一次驱动 PTX→SASS JIT。若不想承担驱动 JIT，可调用 `cudarc::nvrtc::result`/`sys` 里的 `nvrtcGetCUBIN` 拿 cubin（`CompileOptions::arch` 支持设为 `"sm_90"` 形式的 CUBIN 目标；官方 NVRTC 文档说明 cubin 生成选项），或离线 nvcc 直接出 cubin。
- **NVRTC 头文件与 PCH：** NVRTC 编译带 `#include <cuda_fp16.h>` 等头文件的代码时需要 `--include-path` 指向 Toolkit include；CUDA 12.8+ 支持 NVRTC PCH，CUDA 13.3+ 文档新增 Bundled Headers 特性（见 [NVRTC User Guide §3 Compilation](https://docs.nvidia.com/cuda/nvrtc/index.html)）。若用 NVRTC 编译自包含、不依赖 CUTLASS 大模板的简单融合 kernel 最省事；CUTLASS 模板 JIT 编译耗时高且 include 依赖复杂，首发建议 CUTLASS 类算子全部离线编译。

### 4.2 PTX/cubin 模块生命周期、链接与 JIT 缓存

1. **模块属于 Context，不属于设备全局：**
   - 官方 Driver API 文档说明每个 Context 有自己的地址空间，`CUmodule`/`CUfunction` 在 Context 内有效；同一进程两个不同非 primary Context 之间不能直接混用同一个 `CUfunction` 句柄（跨 Context 访问地址会出错）。
   - Zealot 既然统一每设备使用一个共享 primary context（§2.2），所有 `CudaModule`/`CUfunction` 挂在一个模块缓存 `HashMap<KernelKey, Arc<CudaModule>>` 上由设备后端单线程/互斥锁初始化一次即可。`cudarc` 的 `CudaModule`/`CudaFunction` 也实现了 `Send`/`Sync` 并在内部保留 Context 引用。
2. **模块与 kernel 句柄分离及 Lazy Loading 默认行为：**
   - CUDA 12.3 起 Lazy Loading 在**所有平台默认启用**（Linux 12.2 起默认），环境变量 `CUDA_MODULE_LOADING=LAZY|EAGER` 控制；`cuModuleLoad()`/`cuModuleLoadData` 本身**不保证模块立即加载到设备显存**，调 `cuModuleGetFunction()`（或 Runtime `cudaFuncGetAttributes`）才促使对应模块/function 被加载到显存（Lazy Function Finalization 默认开启，`CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION` 控制）。来源：[Lazy Loading 指南](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html) 与 [环境变量 §5.2.4](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#5-2-4-module-loading)。
   - **工程后果：**
     - 必须在服务开始接收请求前（`init`/`warmup` 阶段）遍历所有要用的 kernel 执行 `cuModuleLoadData` + `cuModuleGetFunction`（`cuKernelGetFunction` 同理），并做一次小规模 dummy launch 预热或 `cuGraphUpload` 预热，否则首请求 TTFT 会混入模块加载和 kernel finalization 时间。官方 Lazy Loading 指南也专门建议基准测量前至少做一次 warmup 并 preload 被测 kernel（[§4.9.5.3 Impact on Performance Measurements](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html#impact-on-performance-measurements)）。
     - 跨 kernel 并发同步（若有 cooperative/跨块自旋同步 kernel）在 lazy loading 下若首次并发启动被模块加载串行化，官方指出存在死锁风险；建议并发 kernel 预先 `cuModuleGetFunction` 预加载或必要时对该模块禁用 lazy（§4.9.5.1）。
     - 先预热加载 kernel 再做大块 KV 池预留，避免 Lazy Loading 推迟模块显存分配导致 KV 池吃满显存后模块加载失败（§4.9.5.2）。
3. **磁盘 JIT 缓存：** 默认开启（`CUDA_CACHE_DISABLE=0`），Linux 默认路径 `~/.nv/ComputeCache`，桌面/服务器默认 `CUDA_CACHE_MAXSIZE = 1073741824`（1 GiB，最大可设 4 GiB）。容器无 home 写权限或只读根文件系统时，必须显式设置可写的 `CUDA_CACHE_PATH` 或预生成目标 SASS cubin，否则每次冷启动都会重新 JIT PTX。测试 PTX 兜底可用 `CUDA_FORCE_PTX_JIT=1`，验证 cubin 完备性（确认目标架构 cubin 存在、不需要隐式 PTX JIT）可用 `CUDA_DISABLE_PTX_JIT=1`（官方环境变量文档明确推荐这两个开关用于验证前向兼容或 CUBIN 覆盖情况，[环境变量 §5.2.2](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#5-2-2-jit-compilation)）。
4. **NVRTC 链接形态：** 若动态加载 NVRTC，只需运行期有 `libnvrtc.so.<major>`（及同目录 NVRTC builtins 依赖）；若静态链 `nvrtc_static`，NVRTC 官方链接示例明确要求同时链接 `-lnvrtc_static -lnvrtc-builtins_static -lnvptxcompiler_static -lcuda -lpthread`（Linux 下），漏掉 builtins 或 nvptxcompiler 是常见链接失败原因。[NVRTC 文档链接示例](https://docs.nvidia.com/cuda/nvrtc/index.html)。

---

## 5. cuBLAS / cuBLASLt 与 cuDNN 集成

### 5.1 cuBLAS / cuBLASLt

**版本与绑定：**
- cuBLAS 随 CUDA Toolkit 发布（当前 CUDA 13.5 Update 1 中的 cuBLAS 为 13.11.0.59，[Release Notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)）；cuBLASLt 随 cuBLAS 库提供，是专注 GEMM 的轻量 API，支持布局、输入类型、compute type、epilogue 融合和算法启发式/可编程选择，找到配置后可重复用于不同输入（类似 cuFFT plan 复用，[cuBLAS 文档 Introduction](https://docs.nvidia.com/cuda/cublas/index.html)）。
- Rust 绑定选择：
  - **推荐：自研窄 C++ C-ABI shim 直接调 `cublasLtMatmul` + `cublasLtMatmulAlgoGetHeuristic`（或用 `cudarc::cublaslt::result`/`sys` 纯 Rust 调用）。** 这样不经过任何 C++ 对象跨 FFI，workspace 与 algo cache 完全由 Rust 管理，而且纯 C 头 `cublasLt.h`/`cublas_v2.h` 可以直接 `bindgen` 或手写 extern，零 C++ 异常风险。
  - `cudarc` 提供 `cublas::safe`（`CudaBlas`、`Gemm` trait）、`cublaslt::safe`（`CudaBlasLT`、`Matmul` trait）以及对应 `result`/`sys` 层，并支持 `dynamic-loading` 下 `dlopen` cuBLAS/cuBLASLt（lib.rs 支持表：cuBLAS/cuBLASLt 的 dynamic load / dynamic link / static link 三种方式均为 ✅）。

**Stream / Event 与线程安全（官方硬约束）：**
- cuBLAS 是线程安全的（可从多线程用同一 handle 调用），**但官方明确不建议多线程共享同一 cuBLAS handle**：改 handle 配置会影响其他线程后续调用；当不同流并发调用共用一个 handle 时，workspace 可能被交叉写入导致非确定性结果。官方给出的确定性方案为：
  1. 给每个使用的 stream 用 `cublasSetWorkspace()` 指定独立 workspace；或
  2. 每个 stream 一个独立 cuBLAS handle；或
  3. 用 `cublasLtMatmul()` 并在调用中传用户自有 workspace；或
  4. 调试环境变量 `CUBLAS_WORKSPACE_CONFIG=:16:8`（可能限制性能）或 `:4096:8`（显存占用约增加 24 MiB）保证确定性。
- **`cublasSetStream()` 会重置用户 workspace 回默认 workspace 池！** 官方示例建议每次换 stream 时先调 `cublasSetStream()`，但同页注释专门警告这一点（[cuBLAS 文档 §2.1.3 Thread Safety 与多流说明](https://docs.nvidia.com/cuda/cublas/index.html)）。所以在多流或流频繁切换场景里，若每次调用前 `cublasSetStream` 再 `cublasSetWorkspace`，会多两次 host 调用；最优是**每设备少量固定 compute stream + 每流缓存一个 `cublasLtHandle_t` 和用户 workspace，配置一次后不再改**。
- 来源：`cudarc` 的 `CudaBlas` 也是绑定单一 `Arc<CudaStream>` 的模型：`new(stream)` 创建 handle 后立即 `set_stream`，换流方法 `set_stream(&mut self, ...)` 被标为 `unsafe fn`（注释说明会把多个并发 kernel 调度到同一内存导致竞争）。[源码 `cublas/safe/mod.rs` L30-L62](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/cublas/safe/mod.rs#L30-L62)。

**内存布局、workspace、算法与精度：**
- **列主序 vs 行主序：** cuBLAS 原生按 Fortran 列主序 + 1-based 索引；C/C++/Rust 行主序矩阵 `A(M×K)` 转置技巧：把行主序矩阵视为列主序的转置，交换 `op(A)`/`op(B)` 和 `m`/`n` 参数即可用 `CUBLAS_OP_T`/`N` 组合算出行主序 `C = A @ B`。每次写死一套映射函数并用已知小矩阵单元测试验证（尤其 `transa`/`transb`/`lda`/`ldb`/`ldc` 的组合），不要把 `lda` 理解错。
- **workspace：** 官方推荐 Hopper 及更新（sm90+）用户 workspace 为 **32 MiB**，其他为 **4 MiB**；提供用户 workspace 可避免内部额外分配、保证可复现结果并提升性能（[cuBLAS workspace 章节](https://docs.nvidia.com/cuda/cublas/index.html)）。`cudarc` 的 `cublaslt::safe::Workspace::new` 也是按设备 compute capability major ≥9 分配 32 MiB（33,554,432 字节）、否则 4 MiB（4,194,304 字节）（[源码 `cublaslt/safe.rs` L57-L75](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/cublaslt/safe.rs#L57-L75)）。建议在设备后端按 stream 数 × 32 MiB（或工作负载实测上限）一次性预分配，纳入显存容量预算。
- **算法选择与开销：** `cublasLtMatmul` 描述符/plan 与形状配置准备后可重复用于不同数据指针（仅要求同形状/layout/type 约束下指针参数传入 `matmul` 调用）。官方文档明确指出在 host CPU 上调用 `cublasLtMatmulAlgoGetHeuristic()` 的开销 *"could take tens of microseconds"*，推荐**查一次后复用结果**；cuBLASLt 内部另有线程安全的 heuristics cache（LRU 策略，默认容量 **8192** 条、每条最多约 1024 字节，可用环境变量 `CUBLASLT_HEURISTICS_CACHE_CAPACITY` 或 `cublasLtHeuristicsCacheSetCapacity()` 调整）。([cuBLAS heuristics cache 文档](https://docs.nvidia.com/cuda/cublas/index.html))
  - 工程建议：在 `init` 预热阶段按 `(M,N,K,dtype,trans,epilogue,workspace_size)` 键预查并缓存 `cublasLtMatmulAlgo_t`，避免首次运行或每次动态 shape 在关键路径做数十微秒级查询。对动态 batch 做**离散 M 桶**（如 batch token 数 bucket 化），既能命中 algo 缓存又有利于 CUDA Graph 复用。
- **FP8 / 块缩放与 `cudarc` 覆盖缺口：**
  - cuBLASLt 官方支持 outer vector scaling 以及 16/32/128 元素 1D block scaling、128×128 2D block scaling；官方表格列出 **128 元素 1D 与 128×128 2D block scaling 支持 Compute Capability 9.0（Hopper）**，数据类型 `CUDA_R_8F_E4M3`/`CUDA_R_8F_E5M2`，scale 为 tensor 维度（FP32 scale 等组合见官方表）；32 元素及其他 UE8M0/MX 格式缩放是面向 CC 10.0+ 的模式。块缩放因子在内存中**不是普通平坦连续数组**，官方 §3.1.4.4.2 专门定义了 tiled layout（如 128×4 tile 排列）。([cuBLAS 块缩放章节](https://docs.nvidia.com/cuda/cublas/index.html))
  - `cudarc` 0.19.10 的 `cublaslt::safe` 中 `Matmul<T>` 只实现了 `f32`、`half::f16`、`half::bf16`（[源码 `cublaslt/safe.rs` L432-L455](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/cublaslt/safe.rs#L432-L455)），没有 FP8 块缩放的高层 safe 封装。若 #13 确认目标模型使用 FP8 权重/激活，应在 C++ shim 或 `cublaslt::sys` 层自行设置 `cublasLtMatmulDesc_t` 的 scale mode / scale pointer 属性及对应布局，并在初始化时校验 `cublasLtMatmul` 返回状态与数值精度。

### 5.2 cuDNN

**现状与核心判断：**
- cuDNN 官方最新后端为 **9.29.0**，前端开源库为 **cuDNN Frontend v1.35.1**（header-only C++17 INTERFACE 库 + Python 接口）。前端 README 明确其提供 **SDPA / Flash Attention**、分组 GEMM/MoE、融合 norm+activation 等能力，面向 Hopper/Blackwell 与 FP16/BF16/FP8/MXFP8，并提及有针对 DSv4 等模型的 DSA/CSA kernel 代码路径（[cudnn-frontend README](https://github.com/NVIDIA/cudnn-frontend/blob/9fcfa0e86cff618778fcfb9eb0e96b541dcf2cef/README.md#L5-L45)）——注意 README 列出的 DSv4 DSA 是 Python/CuTe DSL 代码目录，不等于 C++ 可直接调用，需要进一步核实（标注 `[未核实]`）。
- **cuDNN 9 库结构变化影响部署：** cuDNN 9 把库拆为 `cudnn_graph`（Graph API + backend descriptor + 负责加载引擎库）、`cudnn_ops`（legacy tensor utility/softmax 等）、`cudnn_cnn`（legacy 卷积）、`cudnn_adv`（RNN/MHA 等 legacy）以及内部的 `cudnn_engines_precompiled.so`、`cudnn_heuristic.so`、`cudnn_engines_runtime_compiled.so`。**官方推荐通过 graph API 调用**；`cudnn_graph` 内部通过 **`dlopen`** 加载 engine 与 heuristics 库（[cuDNN API Overview](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/overview.html)）。因此只把主 `libcudnn.so` 拷进运行时目录不够，整套 `libcudnn_graph.so.9`、`libcudnn_engines_*.so.9`、`libcudnn_heuristic.so.9`（以及若用到 legacy 的 `libcudnn_ops/cnn/adv.so.9`）必须同版本齐全且可被动态链接器找到。
- **为什么不用 `cudarc` 的 cuDNN safe API 做首发主路径：**
  1. 官方 cuDNN 9.0 API Changes 列出大量 legacy API 已被废弃（deprecated）：`cudnnConvolutionForward`、`cudnnConvolutionBiasActivationForward`、`cudnnActivationForward`、`cudnnAddTensor`、`cudnnPoolingForward`、`cudnnReduceTensor`、`cudnnBatchNormalization*`、`cudnnMultiHeadAttn*` 等，同时部分 v8 RNN API 在 9.0 被移除并给出替代函数（[cuDNN API Overview — API Changes for cuDNN 9.0.0](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/overview.html#added-deprecated-and-removed-apis)）。
  2. `cudarc` 的 `cudnn::safe` 高层模块只覆盖 activation、conv（`create_conv2d`/`create_convnd`）、core descriptor、pooling、reduce、softmax 这些 legacy 域——例如 `ConvForward::pick_algorithm` 调 legacy 卷积算法接口，对应源码 [`cudnn/safe/conv.rs` L104-L240](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/cudnn/safe/conv.rs#L104-L240)，**没有封装 cuDNN Graph API 的 backend descriptor/operation graph/execution plan**。
  3. 版本特征名漂移：`cudarc` Cargo `default`/`cudnn` feature 映射是 `cudnn = ["cudnn-09021"]`（`Cargo.toml`），`build.rs` 支持的最高 cuDNN feature 是 9.21（`cudnn-09021`），但 `src/lib.rs` 顶部文档注释还写着 “CUDNN versions supported: 9.12.0”（[源码 `src/lib.rs` L24-L28](src/lib.rs#L24-L28) vs [`build.rs` L45-L50](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/build.rs#L45-L50)）。这说明 cudarc cuDNN 文档注释滞后于代码，且其 cuDNN 支持重点不在 Graph API。
  - `cudarc` 的 `cudnn::sys` / `result` 仍可用于直接调 `cudnnBackend*` Graph C API（因为 backend descriptor API 是 C 函数 `cudnnBackendCreateDescriptor`/`SetAttribute`/`Finalize`/`GetAttribute`），但 Graph 构建的字符串属性名/枚举/张量 UID 配置繁琐，**用一个小型 C++ shim 封装 cuDNN Graph API 或前端 `v1.35.1` 的 C++ 类（`cudnn_frontend` INTERFACE 头文件库）更易写、异常可用 `try/catch` 干净兜住**，Rust 侧只看到编译好的 plan 句柄和 `execute(handle, ptrs, workspace, stream)` 纯 C 调用。

**cuDNN 的使用方式、Stream/Event、内存、错误、构建与 Graph：**
- **Stream 绑定：** `cudnnCreate(&handle)` 后用 `cudnnSetStream(handle, stream)` 绑定到目标 stream；`cudarc::cudnn::safe::Cudnn::new(stream)` 也是创建 handle 时绑定 `Arc<CudaStream>`（[源码 `cudnn/safe/core.rs` L12-L30](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/cudnn/safe/core.rs#L12-L30)）。与 cuBLAS 同理：建议每个执行 stream 一个 cuDNN handle（或执行前切 stream 并确保无并发共享冲突），且执行 stream 不得是 legacy stream（见 CUDA Graph 捕获禁令）。
- **Execution Plan 缓存与 workspace：**
  - Graph API 流程：构造 `operationgraph` → `cudnnBackendFinalize` → engine heuristic 查询 → 选 engine/engineconfig → 创建 `ExecutionPlan`（指定 workspace size）→ 在目标 stream 上 `cudnnBackendExecute`。
  - Plan 绑定的是形状/布局/数据类型与 workspace 大小；执行时传入的变体指针通过 variant pack 绑定。动态 batch 场景按形状桶缓存 `ExecutionPlan`（或持久化序列化 engine config/plan 到磁盘缓存，官方 release notes 提到 execution plan 反序列化对 cluster capacity/GPU 架构不匹配有专门错误，因此缓存 key 必须含 GPU 型号/SM 数量/驱动与 cuDNN 版本）。
  - cuDNN SDPA Graph 支持分页 KV page table 属性：`CUDNN_ATTR_OPERATION_SDPA_FWD_PAGE_TABLE_KDESC`、`..._V_DESC`、`SEQ_LEN_QDESC`、`SEQ_LEN_KVDESC` 在 **cuDNN 9.15.0** 加入 API Changes；SDPA subgraph 相关属性在 9.21.0 加入（[cuDNN API Overview 变更记录](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/overview.html)）。这说明若 #13/#21 确认模型走 cuDNN SDPA 分页路径，可参考 cuDNN 9.29 的 page table 描述符机制而无需把物理 KV block 硬凑成 FA2 的 256-token 页；但具体 page table 布局/块大小约束需在参考硬件上按官方 SDPA 文档逐项验证（标注 `[待实测]`）。
- **cuDNN 与 CUDA Graph 的两条路线：**
  1. **Stream capture 普通 cuDNN execute：** 把 plan 执行与普通 kernel 一起录进流捕获。要求执行前 plan 已 finalize、workspace 预分配、device 指针固定；cuDNN 内部 runtime-compiled engine（NVRTC 编译 kernel）若首次执行触发 JIT 编译则不可捕获，因此必须先非捕获预热执行一次再 capture（`[推断]`，依据 CUDA 捕获期禁止隐式同步/JIT 编译副作用与官方捕获通则）。
  2. **cuDNN 原生 CUDA Graph 支持：** 官方 API Changes 记录 **9.5.0** 新增 `cudnnBackendPopulateCudaGraph()`、`cudnnBackendUpdateCudaGraph()`，以及状态码 `CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH`、`CUDNN_STATUS_NOT_SUPPORTED_CUDA_GRAPH_NATIVE_API` 和 behavior note `CUDNN_BEHAVIOR_NOTE_SUPPORTS_CUDA_GRAPH_NATIVE_API`（[cuDNN API Overview 9.5.0 变更](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/overview.html)）。带原生支持 note 的 plan 可直接 populate/update graph，用于动态指针更新的开销更低；是否对每个具体 SDPA/GEMM plan 生效需按 `CUDNN_BEHAVIOR_NOTE` 查询。
- **构建/链接选择：** cuDNN C backend 头文件（`cudnn.h`/`cudnn_backend.h`）是 C ABI，可直接 `bindgen` 或用 C++ shim。cuDNN Frontend C++ 库是 header-only INTERFACE target（`cxx_std_17`，依赖 `cudnn.h` backend 头；不需要 nlohmann JSON 时可用 `CUDNN_FRONTEND_SKIP_JSON_LIB` 选项，CMake 行见 [`CMakeLists.txt`](https://github.com/NVIDIA/cudnn-frontend/blob/9fcfa0e86cff618778fcfb9eb0e96b541dcf2cef/CMakeLists.txt)），适合放进我们的 C++ shim CMake target 里编译后静态归档，对外只暴露 `extern "C"`。链接动态 `libcudnn_graph.so.9` 时还要确认所有 `libcudnn_*` 子库来自同一个 9.29.0 包，否则触发 `CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH`。

---

## 6. FlashAttention 集成方案

### 6.1 官方产物的真实形态（避免被“FlashAttention 有 C++ API”误导）

核对 FA2 `v2.8.3.post2` 固定 commit 源码后：

1. **官方没有独立免 PyTorch 的 C++ 推理库分发。**
   - 官方构建入口是 `setup.py` 的 PyTorch `CUDAExtension(name="flash_attn_2_cuda", ...)`（[`setup.py` L228-L235](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/setup.py#L228-L235)），Git 树中**没有任何 `CMakeLists.txt`**（通过 GitHub git tree API 递归检查全部 972 个条目，`CMakeLists` 路径数为 0）。
   - `csrc/flash_attn/flash_api.cpp` 顶部包含 `<torch/python.h>`、`<torch/nn/functional.h>`、`<c10/cuda/CUDAGuard.h>`、`<ATen/cuda/CUDAGeneratorImpl.h>`，导出函数签名全是 `mha_fwd(at::Tensor &q, ...)`、`mha_varlen_fwd(at::Tensor &q, ...)`、`mha_fwd_kvcache(at::Tensor &q, ...)`，并通过 `PYBIND11_MODULE` / `m.def("fwd_kvcache", ...)` 注册为 Python 扩展（[`flash_api.cpp` L1-L25、L351-L366、L1480-L1485](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/flash_api.cpp#L1480-L1485)）。
   - 因此**不能在纯 Rust 二进制里直接链接 `pip install flash-attn` 编出来的 `.so` 并期待只调 `mha_fwd`**：那要求进程初始化 CPython/PyTorch、处理 Python GIL 与 `pybind11` 对象转换、链接 `libtorch`/`libc10`/`libtorch_cuda` 及匹配 `_GLIBCXX_USE_CXX11_ABI`、并接受 `at::cuda::getCurrentCUDAStream()` 的流上下文劫持。只有在对照基准工具里本来就有 Python/PyTorch 进程时才有意义；对 Rust 原生 Engine 属于严重的部署与开销负担。
2. **底层 kernel 层可以用裸指针和显式 `cudaStream_t` 驱动，但参数结构体仍带 ATen 痕迹。**
   - `flash_api.cpp` 的 C++ 内部入口是 `void run_mha_fwd(Flash_fwd_params &params, cudaStream_t stream, bool force_split_kernel=false)`（[`flash_api.cpp` L243](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/flash_api.cpp#L243)），其底层模板分发函数 `run_mha_fwd_hdim32/64/96/128/192/256` 在 `csrc/flash_attn/src/flash_fwd_launch_template.h` 中定义（行 L173/L181/L201/L225/L260/L277，[源码](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/src/flash_fwd_launch_template.h#L164-L180)）。它们只依赖 `Flash_fwd_params` 里的裸指针/stride/尺寸字段与 `cudaStream_t`，最终用 `kernel<<<grid, block, smem, stream>>>` 启动 kernel。
   - 但 `csrc/flash_attn/src/flash.h` 第 12 行 `#include <ATen/cuda/CUDAGeneratorImpl.h>`，第 122 行 `Qkv_params`（或继承它的 `Flash_fwd_params` 参数成员）含 `at::PhiloxCudaState philox_args;`（[源码 `flash.h`](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/src/flash.h#L10-L25)、[L122](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/src/flash.h#L115-L125)）。由于推理 `dropout_p = 0`，shim 若不编译/链接 ATen，可在 vendored 副本中把 Philox 字段替换为纯 CUDA 结构或调整 include，并将本 fork 的改动以最小 patch 形式维护（BSD-3-Clause 允许修改与再分发，但需保留版权许可声明，见 [FA LICENSE](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/LICENSE)）。
   - 如果走**不暴露 `Flash_fwd_params` 给 Rust**的路线，C++ shim 内部 include `flash.h`/launch header 组装参数并调用底层 dispatch，Rust 只传十几个原始地址和整数，就可以彻底避免跨语言 ABI 对齐 `Flash_fwd_params` 结构体的问题——这是比用 `bindgen` 直接镜像 `Flash_fwd_params` 安全得多的做法（结构体在版本升级时字段顺序会变，跨 FFI 镜像维护成本高）。

### 6.2 三种接入路线对比

| 路线 | 做法 | 依赖与构建 | Stream/异步/Graph | 内存所有权 | 性能与适用性 |
| --- | --- | --- | --- | --- | --- |
| **路线 1（推荐）：离线 AOT 编译 vendored FA2 kernel 子集 + 自写 C ABI shim** | pin FA `v2.8.3.post2`（`49774b31…`）+ CUTLASS `dc481792…`（4.0.0）；裁剪只编译推理所需前向实例（FP16/BF16、head dim 所需几档、causal/splitkv 开关，用官方注释里的 `-DFLASHATTENTION_DISABLE_BACKWARD`、`-DFLASHATTENTION_DISABLE_DROPOUT` 等宏减少编译单元）；写无 torch 依赖的 C++ launcher（参数填入 `Flash_fwd_params`，显式接收 `cudaStream_t` 和预分配 `softmax_lse`/`out_accum`） | CMake `cmake = 0.1.58`（CUDA language、device linking、`POSITION_INDEPENDENT_CODE ON`）或 nvcc 手工多 TU 编译；只链 `libcuda`/必要 `libcudart`，不链 libtorch、不依赖 Python | shim 所有 kernel 都在传入的 stream 上启动；shim 内把 `softmax_lse`/`out_accum` 改为调用方传入的预分配 workspace 指针（官方 `set_params_splitkv` 当前在 num_splits>1 时用 `torch::empty` 创建并借 `at::Tensor` 局部变量保活，见 [`flash_api.cpp` L302-L330](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/flash_api.cpp#L302-L330)——capture 期内 `torch::empty` 走 caching allocator 可能触发不可捕获分配/同步，必须外置预分配） | Rust 持有 Q/K/V/out/页表/seqlens 与 workspace 所有权；kernel 异步执行期间 buffer 通过流序 arena 或 Event 租约保活 | 无 Python/GIL/ATen dispatch，单次调用开销就是一个薄 C 函数 + `cuLaunchKernel`/`<<<>>>`；编译时间随裁剪的 dtype/head_dim/instantiation 数量显著下降（官方 README 指出保留 softmax backward 模板很耗时，源码注释亦有 `-DFLASHATTENTION_DISABLE_BACKWARD` 开关） |
| **路线 2：用 CUDA C++ 包装/编译为独立 `.so` 并保留部分 ATen 类型（头文件依赖，不跑 Python）** | 链接 `libtorch`/`libc10`/`libtorch_cuda`（仍装 LibTorch 发行包）但自己写 `extern "C"` C++ 函数接收裸指针构造 `at::from_blob` 再调官方 `mha_fwd` | 需要固定 LibTorch C++ 发行版、torch headers、与 PyTorch `_GLIBCXX_USE_CXX11_ABI` 对齐 | 仍需注意官方函数内部 `at::cuda::getCurrentCUDAStream()`（可用 `c10::cuda::CUDAStreamGuard` 设置当前流解决）；`torch::empty` 分配走 PyTorch caching allocator，其 CUDA Graph 内存池语义需另配 `c10::cuda::CUDACachingAllocator` capture begin/end | PyTorch caching allocator 管理临时 tensor 生命周期 | **不推荐**：为了一个 attention kernel 引入整套 LibTorch C++ 运行库（数百 MB 级库体积）和 ABI 约束，偏离地图“Rust 为引擎主体”目标；只作短期对照 |
| **路线 3：纯 Rust PTX/cubin 或自研分页 attention kernel / cuDNN Graph SDPA** | 自研或抽取兼容块布局的分页 attention kernel 编为 cubin 由 Driver 加载；或 cuDNN 9.29 Graph SDPA + C++ plan shim | 完全自主可控或依赖 cuDNN 动态库 | 完全服从设备后端流与 Graph 管理 | 完全服从 KV 页块表布局 | 当中小 batch decode 受 Paged KV 页大小约束、或模型 MLA/sparse 结构不被标准 FA2 覆盖时往往更实际；需独立做正确性与性能对齐（#21 任务） |

### 6.3 FlashAttention 关键语义约束与开销事实

1. **分页 KV block size 必须是 256 的倍数（最重要风险）：**
   - `mha_varlen_fwd` 源码第 582–583 行：`const int page_block_size = !paged_KV ? 1 : k.size(1); TORCH_CHECK(!paged_KV || page_block_size % 256 == 0, "Paged KV cache block size must be divisible by 256");`（[`flash_api.cpp` L582-L583](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/flash_api.cpp#L582-L583)）；`mha_fwd_kvcache` 第 1263–1264 行有同样检查（[`L1263-L1264`](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/flash_api.cpp#L1263-L1264)）。README 的 `flash_attn_with_kvcache` docstring 同样写明 `page_block_size must be a multiple of 256`。
   - 含义：官方 FA2 的 `block_table` 分页路径下，每个页表项指向的物理块跨度（`k.size(1)`，token 维长度）必须是 256 的倍数（kernel tile `kBlockN` 对齐要求所致）。
   - 与 Zealot 调度的关系（`[推断]`）：地图只要求 vLLM 级资源管理能力，并不要求 KV block 大小与 vLLM 默认 16 token 兼容。但由于 kernel 按 `seqlen / page_block_size` 索引 `block_table`，当物理页 `page_block_size = 256` 时，同一物理页内的 256 个 token 必须在序列维度上连续属于同一请求；若底层分配器以 16-token 小块做跨请求碎片拼装或 prefix 共享，则无法直接把这样的 256-token 物理块交给 FA2 原生 `block_table`。因此真实可选路径只有三类：
     1. **KV 物理页直接采用 256（或 256 的倍数）token 粒度：** FA2 原生 `block_table` 零改动接入，代价是短尾请求的尾部页碎片增大（最坏每请求浪费接近一页 256 token 的 KV 空间）；
     2. **16-token 细粒度物理块分配 + attention 前 gather：** 调度层保留小页 KV/prefix 共享，推理时用独立 gather/copy kernel 把当前批的 K/V 按 `cu_seqlens_k` 重排成连续布局，再调 FA2 非分页 varlen 路径（额外消耗一次 KV 读取+写入带宽和临时连续缓冲显存，decode 小批量开销需实测）；
     3. **不走 FA2 原生页表：** 改用支持细粒度页表的自研分页 attention kernel 或 cuDNN Graph SDPA page table 路径。
     不要假设“逻辑块 16、物理超页 256”的映射在不改页表语义的情况下免费成立；具体选择留待 #21/#22 依据序列分布与 prefix cache 命中率决策。
2. **其他 shape/dtype 约束（`[源码]`）：**
   - 仅 FP16/BF16（`torch::kFloat16`/`torch::kBFloat16` 检查，`flash_api.cpp` L373）；head_size ≤ 256 且为 8 的倍数（L393-L394），并统一按 `head_size_rounded = round_multiple(head_size, head_size <= 128 ? 32 : 64)` 补齐（[`flash_api.cpp` L647](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/flash_api.cpp#L647-L647)）；若编译时打开 `FLASHATTENTION_DISABLE_UNEVEN_K` 宏，则额外强制 `d == d_rounded`（headdim 须为 32 的倍数，[`L153-L155`](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/flash_api.cpp#L153-L155)，官方 `setup.py` 默认将该宏注释掉）；`num_heads % num_heads_k == 0`（GQA/MQA 整除）；最后一维 stride 必须为 1（`q.stride(-1) == 1` 等 contiguous-last 要求，L380-L382）。
   - paged KV 与 `leftpad_k` 不能同时使用（[`flash_api.cpp` L710](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/flash_api.cpp#L710-L710) `TORCH_CHECK(!paged_KV, ...)`）。
3. **decode 拆块（split-KV）与 Graph 的关系（对性能与 Graph 捕获都很关键）：**
   - `mha_fwd` 默认传 `num_splits = 0` 触发 host 侧 `num_splits_heuristic(...)` 计算（[`flash_api.cpp` L263-L317、L476](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/flash_api.cpp#L302-L325)）；而 `mha_fwd_kvcache` 公开参数包含显式 `int num_splits`（L1222、L1443）——**自写 shim 应暴露并传入显式固定 `num_splits` 参数，不在每次调用里跑 host heuristic**。
   - kernel grid 维度直接取决于 `params.b`、`params.h`、`num_m_block`、`params.num_splits`：非 split 时 `dim3 grid(num_m_block, params.b, params.h)`；split 时 `dim3 grid(num_m_block, params.num_splits > 1 ? params.num_splits : params.b, params.num_splits > 1 ? params.b * params.h : params.h)`；`num_splits > 1` 时还会启动第二个 combine kernel，grid 为 `(params.b * params.h * params.seqlen_q + kBlockM - 1) / kBlockM`（[`flash_fwd_launch_template.h` L64-L66、L107-L143](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/src/flash_fwd_launch_template.h#L104-L145)）。
   - **后果：** CUDA Graph 一旦捕获，gridDim 就被烘焙进 graph 节点。`batch`（或 padded batch 槽数）和 `num_splits` 必须按桶固定；变化的 `seqlen` 若通过 device 内存里的 `cu_seqlens_k`/`cache_seqlens` 指针读取（kernel 内部读显存序列长度），则只要 `max_seqlen_k`（上限桶大小）不变、grid 按 `max_seqlen_k` 上界分块，就能用同一 Graph 处理不同实际序列长度——FA 的分页 `seqused_k`/`cu_seqlens_k` 指针正是在 kernel 里读的参数（[`flash_api.cpp` L588-L599、L683-L692](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/csrc/flash_attn/flash_api.cpp#L588-L599)）。但具体 kernel 是否对超出当前实际 `seqlen_k` 的 block 提前返回、是否要求 `seqlen_k` host 字段与指针一致，必须读对应 `flash_fwd_kernel.h` 并在参考 GPU 上验证 `[待实测]`。
   - 另一个捕获注意点：`flash_fwd_launch_template.h` 在启动模板实例时检查 `is_sm8x` / shared memory 大小并调用 `C10_CUDA_CHECK(cudaFuncSetAttribute(...))`（L84、L124）。自写 shim 应把 `cudaFuncSetAttribute(MaxDynamicSharedMemorySize)` 提到**初始化阶段只做一次**，避免热路径每次调用重复设置属性，也避免 Graph capture 时产生额外 Runtime 状态调用。
4. **`--use_fast_math` 与无损解码门禁冲突风险：**
   - FA `setup.py` 官方 `nvcc_flags` 默认包含 **`"--use_fast_math"`**（[`setup.py` L199-L209](https://github.com/Dao-AILab/flash-attention/blob/49774b31c8d1172a5b28f72e9aed0f322bf4ccba/setup.py#L199-L209)）。`--use_fast_math` 会开启 fast math 近似（影响除法、softmax 指数等数值精度）。
   - 地图要求无损解码、正确性与模型质量独立门禁、不得牺牲采样语义。vLLM/官方 FA wheel 也是用这个 setup.py 编译的，若 Zealot 以 vLLM 输出为无损参考，保留 `--use_fast_math` 可能反而更贴近 vLLM 数值行为；若 Zealot 改为精确 math，浮点舍入差异也可能改变个别 token 的 argmax。**结论：不要在报告里武断决定去掉或保留 `--use_fast_math`；把它列为必须显式冻结并做无损解码验证（固定权重/采样参数/seed 下与参考引擎对比）的编译开关 `[待实测]`。**
5. **FA3 与 FA4 的取舍：**
   - **FA3（`hopper/`）**：Hopper H100/H800 专属 beta，要求 H100/H800 + CUDA ≥12.3（推荐 12.8），支持 FP16/BF16 前反向与 FP8 前向；`setup.py` 也是 `torch` 扩展构建且用 `sm_90a` + `dlink` 规则。只有当目标硬件确认是 Hopper H100/H800、且 FA2 在某 head dim（例如大 head dim 或 MLA 场景）成为硬瓶颈时，才值得以路线 1 的方式单独抽取 `hopper/` kernel 层评估；官方 README 自己定位为 *"beta release for testing / benchmarking before we integrate that with the rest of the repo"*，首发稳定性风险高于 FA2。
   - **FA4（`fa4-v4.0.0.beta45`）**：CuTeDSL Python 实现，安装包 `flash-attn-4`，接口是 Python `flash_attn_func`，尚未形成独立于 Python/CuTeDSL 运行时的稳定 C++ host 库。首发直接 FFI 不可行；若未来 FA4 kernel 可离线 AOT 导出 cubin/静态库且有稳定 C/C++ launcher，再作为升级候选评估。

---

## 7. NCCL（多卡集合通信）集成方案

### 7.1 在 Zealot 地图中的位置与候选绑定方案

地图明确顺序是“先完成单 CUDA 设备端到端推理与高性能 Serving”，“单机单卡路径稳定后，再评估单机多卡 TP”。因此本票的建议是：**NCCL 相关代码放入独立的可选 crate/feature（如 `zealot-cuda` 的 `nccl` feature，默认关闭），在设备后端 trait 中预留集合通信能力查询与通信算子接口，但不让首版单卡构建链入或启动时加载 `libnccl.so.2`。** 这也避免单卡容器被迫安装 NCCL 及驱动通信库。

三种技术路线对比：

| 路线 | 固定版本 | 优点 | 风险/缺点 | 结论 |
| --- | --- | --- | --- | --- |
| **A. 自写 `bindgen`（纯 C 头 `nccl.h`）+ 薄 C shim / `libloading` 加载 `libnccl.so.2`（推荐未来 TP 路线）** | NCCL **2.32.7-1**（commit `351f33fd…`） | NCCL host API 本身是标准 C ABI（`ncclComm_t` 是指针 typedef、`ncclResult_t` 是枚举、`ncclUniqueId` 是 128 字节 char 数组结构），`bindgen` 很可靠；只绑定用到的 ~20 个函数；可显式 `libloading::Library::new("libnccl.so.2")` 精确命中 SONAME | `ncclConfig_t` 是带 `size`/`magic`/`version` 的版本化结构体，宏 `NCCL_CONFIG_INITIALIZER` 含 `INT_MIN`/NULL 哨兵，bindgen 不能直接生成 Rust const（需手写 `Default` 构造函数并在 C 或测试中 `assert_eq!(size_of)`） | 最干净、可控、无上游 wrapper bug 风险；官方 `nccl4rust` 的 `nccl-sys` 实现可作风控参考（它的测试就断言 `size_of::<ncclConfig_t>() == 120`、magic/sentinel 值） |
| **B. `cudarc` 的 `nccl` feature（快速原型可用，生产需绕坑）** | `cudarc = 0.19.10` 的 `nccl` feature（默认映射 `nccl-02030`） | 与 `CudaStream`/`DevicePtr` 类型直接集成；封装了 send/recv/broadcast/allReduce/reduceScatter/allGather 与 `Group` RAII | 详见 §7.2 的源码级问题：析构 panic、`ncclConfig_v22800` 类型别名滞后于 NCCL 2.32 头、dynamic-loading 库名列表缺 `libnccl.so.2`、最高 feature 只标到 NCCL 2.30 | 若只做快速 NCCL 原型可以临时用其 `result` 层（`comm_init_rank`、`all_reduce` 等薄 Result 函数）而**不用它的 safe `Comm`/`Group` Drop**；正式 TP 仍推荐路线 A |
| **C. NVIDIA 仓内 `contrib/nccl4rust`（`nccl-sys` / `nccl`）** | 仓内版本随 NCCL 2.32.7-1（`Cargo.toml` 里 `publish.workspace = true`，但 crates.io 上 `nccl-sys` 查询为 404） | 官方仓内源码，bindgen 处理了 C++ 模式头文件（`nccl_device.h`）、宏哨兵与 ABI size 测试；包含 host 封装与 CUDA-Oxide device 层 | README 开宗明义：*"This contribution is a prototype. It is not part of NCCL's supported Rust API and does not inherit NCCL core's release-quality guarantees."* 其 host safe collective 接受裸设备指针且为 `unsafe fn`（安全契约要求 buffer 活到 stream 完成）；safe init 强制 `blocking=true` 并拒绝非阻塞 config；构建要求 libclang ≥19（libclang 18 有 1 字节 opaque struct bug）、bindgen 固定 `=0.71.1`、CMake/C++17 与 CUDA Toolkit ≥12.2（Hopper）/≥12.8（Blackwell） | 不直接作为外部依赖引入；但它是极佳的一手实现参考（特别是配置 struct 初始化与 ABI size 测试写法）。引用：[README L1-L12](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/contrib/nccl4rust/README.md#L1-L12)、[README L34-L85](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/contrib/nccl4rust/README.md#L34-L85) |

**特别排雷：crates.io 上的 `nccl = 5.4.0`（`zphixon/nccl`）不是集合通信库，而是 key-value 配置文本解析器**（其 Cargo.toml `description = "Minimal configuration file format and library."`，src/lib.rs 是 `parse_config`）。依赖名审核时不能只看 crate 名称。

### 7.2 `cudarc` NCCL 层的源码级问题（均已逐行核实）

1. **`Comm::drop` 直接 abort 并在失败时 panic：** [`src/nccl/safe.rs` L56-L62](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/nccl/safe.rs#L56-L62) 写着 `result::comm_abort(self.comm).expect("Error when aborting Comm.")` 和 `TODO: Should we instead do finalize then destory?`；正常释放 communicator 应先考虑 `ncclCommFinalize`（刷新通信）再 `ncclCommDestroy`，异常路径才 `ncclCommAbort`（`nccl.h.in` L304-L319）。在析构里 `.expect()` 一旦 NCCL 返回错误就会 panic。
2. **`Group` Drop 同样 `unwrap()`：** [`src/nccl/safe.rs` L478-L484](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/nccl/safe.rs#L478-L484) 的 `Group::drop` 调 `group_end().unwrap()`，且 `Comm::group(&self)` 本身也 `.unwrap()`（L488-L490）。group 中若先有一次 NCCL 调用失败，`group_end` 很可能再返回错误，导致 unwind 路径二次 panic → abort。
3. **配置结构体版本别名滞后：** `src/nccl/sys/mod.rs` L17–22 把 `nccl-02030` 下的 `pub type ncclConfig_t = ncclConfig_v22800;`（2.28 结构体布局），而 NCCL 2.32.7-1 官方头文件定义的是 `ncclConfig_v23100`（`size_t size; unsigned int magic; unsigned int version;` 后接 22 个配置字段，`NCCL_CONFIG_INITIALIZER` 填 `sizeof(ncclConfig_t)`、`NCCL_API_MAGIC` 和 `NCCL_VERSION_CODE`）。[cudarc sys L17-L22](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/nccl/sys/mod.rs#L17-L22) vs [NCCL 2.32 `nccl.h.in` L61、L104-L150](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/nccl.h.in#L104-L150)。若链接 NCCL 2.32 却传旧版 config struct，字段数与 version 字段值不一致；最简单的规避是首发不用 `comm_init_rank_config`，改用无 config struct 的 `ncclCommInitRank`（避免 ABI struct 协商问题），或用路线 A 按目标 `nccl.h` 生成绑定。
4. **dynamic-loading 找不到 runtime-only 镜像里的 `libnccl.so.2`：** `cudarc` NCCL sys 的 `culib()` 调 `crate::get_lib_name_candidates("nccl")`（[sys/mod.rs L1375-L1387](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/nccl/sys/mod.rs#L1375-L1387)）。而 `get_lib_name_candidates` 生成的带后缀候选为 `.so.{CUDA_MAJOR}`（如 `.so.13`、`.so.12`）以及 `.so.12/.11/.10/.9/.1`——**没有 `.so.2`**（NCCL 2.x 的真实 SONAME 是 `libnccl.so.2`）！列表见 [`src/lib.rs` L218-L241](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/lib.rs#L218-L241)。因此只装 NCCL runtime 包（通常只有 `libnccl.so.2`）而没装带 `libnccl.so` 开发 symlink 的 devel 包时，cudarc dynamic-loading 会 panic（`panic_no_lib_found`）。规避：显式装 devel 包、创建软链接，或用自己的 `dlopen("libnccl.so.2")`。（Driver 的 `culib()` 反而没问题，因为通用列表末尾恰好有 `.so.1`，`libcuda.so.1` 能命中。）
5. **`Comm` 自动是 `!Send`/`!Sync`：** `Comm` 内含裸指针 `comm: sys::ncclComm_t` 且未 `unsafe impl Send/Sync`，在 Rust 类型系统里不能跨线程移动/共享（NCCL 官方也建议同一 communicator 同一时刻只由一个线程操作，见下节）。

### 7.3 NCCL 的 Stream/Event、线程、内存、FFI 与错误规则（官方文档一手依据）

1. **Stream 关联与异步语义：**
   - 每个 NCCL 调用通过最后一个参数关联一个 `cudaStream_t`；调用返回时表示操作已**入队到该 stream**（或返回错误），集合操作在 GPU 上异步执行，用 `cudaStreamSynchronize` 或 CUDA event 查状态。[官方 NCCL Stream semantics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/streams.html)。
   - **同一 `ncclGroupStart`/`ncclGroupEnd` 内混用多条 stream 会引入全局同步栅栏**（所有流的流依赖被对齐到 NCCL kernel 启动前，并在 NCCL kernel 完成后阻塞所有流）——单卡/多流引擎若不想要全局屏障，不应把不同流的无关 NCCL 调用随意放进同一 group（官方 Streams 文档 "Mixing Multiple Streams within the same ncclGroupStart/End() group"）。
2. **Group 语义（`groups.rst`，一手源文件）：**
   - 三大用途：单线程管理多 GPU 防死锁、聚合多个通信调用降低 launch 开销、合并 P2P 收发。单线程循环多卡直接调 `ncclAllReduce` 可能卡在第一张卡等其它 rank 到达；放进 group 后 NCCL 把整组视作对多设备的一次调用。
   - **在 group 内部，`ncclAllReduce` 等流调用可能尚未真正入队到 stream 就返回了！** 官方明确警告：`cudaStreamSynchronize` 只能在 `ncclGroupEnd` 返回之后调用，不能在 group 内调用。同理也不要在 group 内做设备/流同步或查询。
   - 初始化调用（不同设备的 `ncclCommInitRank` 用于单线程多卡建组）可以用 group 包裹，但官方写明：*"Initialization calls for different devices can be grouped ... cannot be aggregated into a communication kernel or mixed with communication calls in the same group."* 即**初始化不能与通信调用混进同一个 group 聚合**。
   - 来源：[`docs/userguide/source/usage/groups.rst`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/userguide/source/usage/groups.rst) 与官方页面 [Group calls](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html)。
3. **线程安全与非阻塞 `blocking` 配置（`threadsafety.rst`）：**
   - 官方原话：*"NCCL primitives are generally not thread-safe; however, they are reentrant."* 不允许用多个线程对同一个 communicator 并行下发 NCCL 操作；也不允许在同设备不同线程对独立 communicator 并行下发操作；若子 communicator 通过 `splitShare` 共享父资源，父子也不能并行下发。只要保证同一时刻只有一个线程操作某 communicator（group 内更是只能单线程下发整组），就安全。
   - 非阻塞模式通过 `ncclConfig_t config = NCCL_CONFIG_INITIALIZER; config.blocking = 0;` 开启（注意字段名是 `blocking`，设 `0` 为非阻塞，设 `1` 为阻塞，默认 `NCCL_CONFIG_UNDEF_INT = INT_MIN` 表示库默认）。非阻塞 init/launch 后用 `ncclCommGetAsyncError(comm, &state)` 轮询直到 `state != ncclInProgress`。即使 host 端调用处于非阻塞模式，集合通信在 GPU stream 上依然是异步的——“blocking config”控制的是 NCCL host API 是否阻塞等待内部 setup/launch 完成，不是把集合通信改成同步 memcpy。[`threadsafety.rst`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/userguide/source/usage/threadsafety.rst)、[`nccl.h.in` L104-L150](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/nccl.h.in#L104-L150)。
4. **Communicator 初始化与所有权：**
   - `ncclUniqueId` 固定 128 字节（`NCCL_UNIQUE_ID_BYTES 128`）。先由一个 rank 调 `ncclGetUniqueId` 生成，然后通过带外通道（TCP/文件/Engine 进程间启动协议）在调 `ncclCommInitRank` 前分发给所有 rank（`nccl.h.in` 注释明确说明）。rank 0 用 `ncclGetUniqueId` 后分发是 Zealot 多进程/多实例启动器（Worker/Coordinator）的职责，不属于 CUDA 驱动 API。
   - `ncclCommInitRank` **会与其他 rank 隐式同步**：官方头注释要求 *"it must be called by different threads/processes or use ncclGroupStart/ncclGroupEnd"*（[`nccl.h.in` L286-L293](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/nccl.h.in#L286-L293)）。因此 Rust 侧不要用单个线程顺序循环给多张卡调 `ncclCommInitRank` 而不包 group，也不要在持有 Engine 全局锁时调用（会卡住所有请求调度）。
   - 生命周期三函数区分：`ncclCommFinalize`（刷新已下发通信）、`ncclCommDestroy`（本地释放 communicator 其余资源）、`ncclCommAbort`（立即中止，用于错误或卡死恢复）。Drop 里首选不阻塞/记录错误的清理，正常停机由显式 `shutdown()` 方法走 finalize/destroy 流程，析构不 panic。
   - 版本自检：启动时调 `ncclGetVersion(&mut runtime_ver)` 与编译绑定的 `NCCL_VERSION_CODE` 比较。宏 `NCCL_VERSION(X,Y,Z)` 在 NCCL > 2.8 时为 `(X)*10000 + (Y)*100 + (Z)`（[`nccl.h.in` L26](src/nccl.h.in#L26-L26)）。运行时库与头文件大/中版本不一致时拒绝创建 communicator。
5. **内存与 FFI：**
   - NCCL collective/P2P 接收裸 `void*` 发送/接收 buffer，官方要求有效且大小足够的 CUDA 可访问内存；异步执行期间 buffer 必须活到 stream 完成——与自研 kernel 一样需要 Rust Event 租约保活。对 in-place 操作（如 all_reduce in-place）必须保证收发指针别名符合 NCCL 约定，不能给 Rust 造出两个冲突的 `&mut`/`&` 引用。
   - 缓冲注册（`ncclCommRegister(comm, buff, size, &handle)` / `ncclCommDeregister(comm, handle)`，[`nccl.h.in` L408-L413](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/nccl.h.in#L408-L413)）或 `ncclMemAlloc` 可让通信绕过内部中转 buffer；**注册句柄与底层设备分配生命周期绑定，注销前不能释放/复用这块显存**。注册哪些 KV/激活 buffer 与 KV Cache 块复用策略紧密相关（频繁注册/注销大 buffer 会增加开销），应在初始化 KV 池时一次注册长期池块。用户缓冲注册的收益与限制见官方 [`bufferreg.rst`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/userguide/source/usage/bufferreg.rst)。
6. **NCCL 与 CUDA Graph（极易踩的集群级死锁）：**
   - 自 NCCL 2.9 起支持用 CUDA Graph 捕获 NCCL 操作（collective、P2P、group 都支持），最低要求 CUDA 11.3。
   - **官方强烈推荐每个进程一张 GPU（one GPU per process）**：官方警告单进程管理多 GPU 做 Graph capture 可能导致死锁——单线程应用里 `cudaGraphLaunch` 可能阻塞，导致无法在其他 GPU 上启动对应 graph。
   - **捕获和回放是否具有 Graph 属性是“集合（collective）属性”**：必须在参与该操作的所有 rank 上保持一致；回放含 NCCL 节点的 graph 也是对这些 rank 的 collective 操作，各 rank 必须使用同一 collective capture 派生出的 graph。混合回放捕获与非捕获 NCCL 操作（尤其同一线程 launch 涉及多个 communicator 的 graph）也可能死锁，可配置 `NCCL_GRAPH_MIXING_SUPPORT`。
   - 若关闭 NCCL 捕获时通信 kernel 的流序序列化（`graphStreamOrdering`），则**不支持**同时开启 graph mixing（communicator `graphUsageMode = 2`）——必须保持 `graphUsageMode` 为 0 或 1。
   - 来源：[NCCL 官方 Using NCCL with CUDA Graphs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html)、[`cudagraph.rst`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/userguide/source/usage/cudagraph.rst)。
   - **对 Zealot 的设计含义（`[推断]`）：** 未来若做 TP，Worker 进程模型优先采用 **1 process per GPU**（而不是 Rust 单进程内多线程管 8 张卡做 NCCL+Graph），既符合 NCCL Graph 官方最可靠经验，也与 Engine Core + 多 Worker 的执行架构自然契合。

---

## 8. CUDA Graph 集成方案

### 8.1 Driver 与 Runtime 图 API 的关系、构建与回放

- CUDA Graph 把“图的定义”与“图的执行”分离为三个阶段：**定义/创建（definition/creation）→ 实例化（instantiation）→ 执行（execution）**。实例化时对图模板做快照、校验并完成大部分启动准备工作，生成可执行图 `CUgraphExec`（Runtime 为 `cudaGraphExec_t`）；之后可重复 launch 任意次数而不再重复实例化。来源：[CUDA Programming Guide §4.2 Building and Running Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#building-and-running-graphs)。
- **创建方式两种：**
  - **显式 Graph API**：`cuGraphCreate`/`cudaGraphCreate` + `cudaGraphAddNode` 等添加节点。官方推荐新的多态 `cudaGraphAddNode()`（填 `.type` 字段与节点参数联合体的形式），并注明旧的非多态逐类型 `cudaGraphAddXxxNode()` 未来将弃用。显式 API 适合手写极精简的固定节点拓扑（例如参数缓冲偏移固定、直接改 `kernelParams` 指向的内存而无需重新 capture），但要手工维护节点边依赖，代码量大。
  - **Stream Capture（首版推荐）**：`cuStreamBeginCapture` / `cudaStreamBeginCapture` 把已有 stream 提交逻辑原样录制成图，对原生 C++ 库（cuBLASLt、FA kernel、自研 kernel）几乎零改造成本，只要它们都往被捕获的 stream 提交工作、不在内部做同步即可。Runtime 与 Driver 捕获接口记录的是同一套 CUDA 驱动图结构，Rust 侧可以捕获一个含 C++ shim kernel launch 的 stream，再用 `CUgraphExec` 在 Rust 侧回放——这是 Rust Engine 管控制面、C++ 库提供 kernel 的最佳结合点。

### 8.2 Stream Capture 官方禁令与边界条件（逐条对应 Zealot 风险）

以下均出自官方 [CUDA Programming Guide §4.2.2.1.2 Stream Capture](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#stream-capture)：

1. **`cudaStreamLegacy`（NULL stream / handle 0）不能被捕获。** 可以被捕获的是普通非阻塞流和 `cudaStreamPerThread`（Driver 侧 `CU_STREAM_PER_THREAD`）。Zealot 捕获必须用显式创建的 compute stream。
2. **跨流依赖必须 fork 出去、最终 rejoin 回 origin stream：**
   - 只能用 `cudaEventRecord` + `cudaStreamWaitEvent` 表达跨流依赖，且被 wait 的事件必须是在**同一个 capture graph** 中录制的（captured event）。被捕获流等待一个非捕获事件时，除非给事件指定 `cudaEventWaitExternal` flag，否则非法。
   - `cuStreamEndCapture` 必须在**调用 BeginCapture 的同一个 origin stream** 上调用；所有因事件依赖进入捕获的旁支流都必须先 rejoin 回 origin stream，否则整个 capture 失败。
   - 跨流 join 回 origin 后再调 `end_capture`，这也与 `cudarc` 的 `end_capture` 在 `self`（origin stream）上执行契合。
3. **捕获期间禁止的操作：**
   - 对正在捕获的流或 captured event 做同步（`cuStreamSynchronize`/`cuEventSynchronize`）或执行状态查询（`cuStreamQuery`/`cuEventQuery`）非法；当某 context 内有流在捕获时，对该 context/device 做同步或状态查询（如 `cuCtxSynchronize`）也非法。
   - 当同 context 有非 `cudaStreamNonBlocking` 流在捕获时，任何对 legacy stream 的使用都非法；同步版 `cudaMemcpy`（内部入队到 legacy stream 并等待）也非法。
   - 部分异步入队 API 当前也不支持捕获，例如 `cudaStreamAttachMemAsync()`。普通页锁定 host↔device 的 `cudaMemcpyAsync` 用 pinned host buffer 可以在显式非阻塞流上捕获（注意 host 源/目的地址在 graph 节点中也固定，见 §8.3）。
4. **捕获失效（Invalidation）：** 捕获中执行非法操作会使关联 capture graph **invalidated**；此后在捕获结束 `cuStreamEndCapture` 之前，对正在捕获的流和 captured event 的任何使用都返回错误；最终 `cuStreamEndCapture` 会把流移出捕获模式，但返回错误值和 NULL graph。
5. **捕获状态模式（Capture Mode）：**
   - `CU_STREAM_CAPTURE_MODE_GLOBAL`（Runtime `cudaStreamCaptureModeGlobal`）：最严格，阻止未参与捕获的线程在该 context 里做危险同步操作；多线程引擎后台还有 Serving/拷贝线程时更安全。
   - `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`：只约束当前线程（`cudarc` 测试里使用的模式）；要求保证捕获线程之外没有其他线程碰同 context 的 legacy stream/同步。
   - `CU_STREAM_CAPTURE_MODE_RELAXED`：最宽松（NVIDIA `cuda-async` 的 `capture_on` 用的就是 `CU_STREAM_CAPTURE_MODE_RELAXED`，见 [`cuda_graph.rs` L172](https://github.com/NVIDIA/cuda-rust/blob/6ed08d4379ed09760b57d6fae22f8001bd772443/cuda-async/src/cuda_graph.rs#L164-L195)）。Zealot 首发建议默认 `ThreadLocal` 或 `Relaxed` 并在专用 GPU 执行线程上做 capture（专用线程避免 tokio 多线程环境其他任务意外插入同步调用），若 Engine 允许其他线程同时操作同一 context 则用 `Global`（`[推断]`）。
6. **异常/Panic 安全（源码对比）：**
   - `cudarc` 把 `begin_capture` 和 `end_capture` 暴露为两个独立方法（[`graph.rs` L46-L77](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/graph.rs#L46-L77)），如果中间 Rust 闭包 panic，stream 会留在 capture 状态，后续普通 kernel 提交全部变成“录制而不执行”。
   - NVIDIA `cuda-async` 的 `capture_on` 明确处理这个风险：先用 `begin_capture`，再执行闭包 `record`，然后**无论 record 是否 panic/返回 Err 都调用 `end_capture`**（panic 通过 `catch_unwind` 接住清理后再 resume，或同等 guard 机制），确保返回前 stream 一定退出 capture 模式（[`cuda_graph.rs` L155-L200 及 L231-L235 注释](https://github.com/NVIDIA/cuda-rust/blob/6ed08d4379ed09760b57d6fae22f8001bd772443/cuda-async/src/cuda_graph.rs#L155-L200)）。
   - **Zealot 自研封装必须提供闭包式 `capture_with_guard(stream, || -> Result<T>)`（内部 `catch_unwind` + Drop guard 兜底调用 `cuStreamEndCapture` 丢弃半成品 graph），不允许上层调度代码直接分开调 `begin_capture`/`end_capture`。** `[推断]`

### 8.3 线程安全、实例复用、更新与内存固定

1. **线程安全（官方硬规则）：**
   - 官方文档 **Graph objects thread safety** 原话：`CUgraph`（以及 `cudaGraph_t`）对象内部不做同步，不能被多线程并发访问，**包括看起来只读的 API 如 `cudaGraphClone()` 和 `cudaGraphInstantiate()`**；同一 graph 对象的所有 API 调用必须由用户外部串行化（[Driver API — Graphs Thread Safety](https://docs.nvidia.com/cuda/cuda-driver-api/graphs-thread-safety.html)）。
   - 可执行图 `CUgraphExec` 的并发回放：官方 Programming Guide 在示例里明确注释：*“This is how CUDA graphs: cloned graph … if multiple CPU threads need to launch the same graph concurrently, each with its own independent graphExec”*（即通过 `cudaGraphClone` 为并发执行线程各自实例化独立 `graphExec`，见 [§4.2.2.1.3 Example](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#putting-it-all-together)）。因此 Zealot 应在**单一 GPU 执行线程/互斥锁下**对每个 shape bucket 持有唯一 `GraphExecHandle`；`cudarc` 的 `CudaGraph` 因内部含裸指针且未 `unsafe impl Send/Sync`，自然不可跨线程共享（与文档注释 “This object is NOT thread safe” 一致，[`graph.rs` L14-L26](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/graph.rs#L14-L26)）。
2. **固化的东西（为什么 decode 容易、Prefill 难）：**
   - 烘焙进 graph 的内容：kernel `CUfunction`、gridDim/blockDim/sharedMemBytes、参数值（含所有裸指针地址）、拓扑与依赖、memcpy 源/目的地址。CUDA 文档对 Graph Update 的限制也印证这些内核/地址属性在拓扑更新时受限（kernel 所属 context 不可变；memcpy 只能改 1D、设备/context 不可变、内存类型与传输方向不可变）。
   - 推理特征：Prefill token 数随请求动态变化且只执行一次，形状高度多样，Graph capture + 实例化成本摊销不回来；**decode 每一步 layer 数固定、权重指针固定、KV 池地址固定，只有 batch/seq_len/页表内容随步变化，最适合 Graph**。因此首发建议 **只对 decode（或小批量固定桶 prefill）做 Graph**，按 padded batch size 分桶（例如 1, 2, 4, 8, 16, 32, 64… 或按最大并发数离散桶）。
   - 动态序列长度怎么进 Graph（`[推断]`）：把所有 graph 内 kernel 的参数指针指向**固定的持久化 device 输入缓冲槽**（例如 `device_seqlens` 指针、`device_block_table` 指针、`device_positions` 指针固定不变）；每一步 launch 前先把新值异步拷入这些固定 device buffer（或用极小的 fill/copy kernel 入图之前更新），kernel 在设备端读取实际 seqlen。但 gridDim（如 `num_m_block`、`num_splits`）在 capture 时已按桶上界固定，kernel 必须按固定 grid 启动并在内部按实际 seqlen 做 early-exit/masking。FA2 `flash_fwd_launch_template.h` 的 `num_m_block` 和 `num_splits` 都是 host 传入的 grid 维度，因此 FA2 桶内 `max_seqlen_q`/`num_splits` 需按桶冻结（参见 §6.3 第 3 点）。
   - **主机输入 memcpy 节点注意：** 图里的 H2D `cudaMemcpyAsync` 节点也烘焙 host 指针地址；如果 Rust 每次在栈上新分配 host 数组再 graph launch，栈地址内容一变，Graph 读的 host 地址若是 capture 时的旧栈帧地址就会读错数据！正确做法是准备一块**长期存活的 pinned host buffer** 用于 graph 输入参数暂存，或用 `cudaGraphExecMemcpyNodeSetParams` 更新节点参数。官方 Programming Guide 示例注释也专门提醒：修改 host 输入后每次重放前要同步，防止上一次 graph 的 H2D copy 未完成就覆写（[§4.2.2.1.3 Graph API 示例注释](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#putting-it-all-together)）。
3. **实例化、预上传（Upload）与更新（Update）：**
   - **预上传 `cuGraphUpload`：** `cudarc` 提供 `CudaGraph::upload(&self)`，调 `cuGraphUpload` 预先把图资源上传到设备，使**第一次 `launch()` 不承担 graph 初始化设置开销**（[`graph.rs` L95-L106](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/graph.rs#L95-L106)）。建议每个新实例化的 decode Graph 在投入使用前调用 `upload` 并做一次 dummy `launch` 预热。
   - **更新开销机制：** 当拓扑不变、只改节点参数时，官方提供：
     - 整图更新 `cuGraphExecUpdate` / `cudaGraphExecUpdate`：要求新旧 `cudaGraph_t` 拓扑相同、依赖指定顺序一致、sink 节点顺序一致；调用方需按相同顺序重放 API 调用以让配对确定性匹配。若 update 返回非 `cudaGraphExecUpdateSuccess`，官方推荐流程是销毁旧 `graphExec`、重新实例化新 graph 后再 launch（见 [§4.2.3.1 Whole Graph Update](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#whole-graph-update) 伪代码）。
     - 单节点更新 `cuGraphExecKernelNodeSetParams` / `cuGraphExecMemcpyNodeSetParams` / `cuGraphExecMemsetNodeSetParams` 等：如果只有少量节点参数需要改（如几个 kernel 指针参数或 memcpy 地址），单节点更新跳过了未改节点的拓扑检查与比对，开销更低（官方 [§4.2.3.2 Individual Node Update](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#individual-node-update)）。
     - 节点启用/禁用 `cudaGraphNodeSetEnabled`：可实例化包含 superset 功能的图，通过开关节点定制每次 launch（如开启/关闭可选 norm 分支），保持节点参数不变。
   - **`cudarc` 支持度：** `cudarc` 的 safe `CudaGraph` 只封装了 `begin_capture`/`end_capture`（内含 `cuGraphInstantiate`）/`launch`/`upload`/`cu_graph`/`cu_graph_exec`，**没有 safe 的 `update` 或 `kernel_node_set_params` 方法**，但可以从 `cu_graph_exec()` 拿到 raw `CUgraphExec` 后在设备后端自己的 `unsafe` 小模块里调 `sys::cuGraphExecUpdate` / `sys::cuGraphExecKernelNodeSetParams`（注意 `sys` 中函数名需按绑定版本核对，如 `cuGraphExecUpdate` 参数签名随 CUDA 版本是 `CUgraphExecUpdateParams` 与否需查对应 `cuda` feature 的 `sys` 定义——CUDA 12+ Driver API 为 `cuGraphExecUpdate(hGraphExec, hGraph, &resultInfo, flags)` 形态，使用前先 `grep` 生成后的 `sys` 签名，标 `[待实测]`）。若封装麻烦，也可直接在 C++ shim 里提供 `zealot_graph_exec_update()` 薄函数。
   - **不在 Graph capture 期间分配流序内存：** NVIDIA `cuda-async` 源码在 `cuda_graph.rs` L478–495 专门用注释解释 `GraphNode` 为什么**禁止在捕获作用域内做 `cuMemAllocAsync`/`cuMemFreeAsync`**：
     - *Address instability*：捕获时分配的虚拟地址不稳定，后续节点烘焙的是捕获时的指针，重放时用户拿到的新地址与 graph 内烘焙的地址不一致就是 UB；
     - 在捕获里 alloc/free 会导致每次重放都执行捕获时记录的地址释放/分配动作，地址可能被第二次释放（[`cuda-async/src/cuda_graph.rs` L478-L500](https://github.com/NVIDIA/cuda-rust/blob/6ed08d4379ed09760b57d6fae22f8001bd772443/cuda-async/src/cuda_graph.rs#L478-L500)）。
     - 因此 Zealot 规则：**Graph capture 作用域内只允许使用预分配固定地址的 buffer（KV 池、权重、持久化激活 arena），临时输出也要预先分配到固定槽位，不在 capture 闭包里 `alloc_async`/`CudaSlice` 临时分配。** `cudarc` `end_capture` flags 测试里出现过 `CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH`（[`graph.rs` L150-L158](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/graph.rs#L150-L158)），该 flag 只适用于专门的图内内存节点生命周期管理，**绝不能开在不希望每次回放被自动释放的常驻 KV/权重指针上**。
4. **cuDNN 与 NCCL 节点入图：** cuDNN 非原生 plan 通过普通 stream capture 入图（先预热 finalize/JIT），原生支持 plan 可用 `cudnnBackendPopulateCudaGraph`/`cudnnBackendUpdateCudaGraph`（§5.2）；NCCL 入图后回放是跨 rank collective，必须与通信 rank 严格同步设计（§7.3 第 6 点），单卡首发不涉及 NCCL 入图，未来 TP 时再开专项票评估。

---

## 9. 性能开销模型与可复现验证方案（无本地 GPU 实测版）

### 9.1 各层开销来源分解（区分已核实事实与待测项）

**绝不把 FFI 函数调用本身等同于推理开销大头。** 官方资料与源码路径显示，host 侧每次提交的 CPU 成本来自多个叠加项，FFI 边界只是其中最小的一项：

| 开销项 | 来源与量级线索（有官方依据的标数值，其余标待测） | 影响场景 | 消除/压缩手段 |
| --- | --- | --- | --- |
| 纯 Rust→C ABI 调用 + 参数封送 | 一次间接或直接 native 函数调用（CPU 指令级开销） | 所有 C shim 路径 | 薄 C ABI、少参数（打成一个 `#[repr(C)]` 参数 struct 指针传一次） |
| `cudarc` `bind_to_thread()` / `cuCtxSetCurrent` | `cudarc` safe 层几乎每次调用都先 `ctx.bind_to_thread()`（查当前线程 context 或 set current） | 每 kernel 每 tensor 调用都触发时累加 | 后端专用 GPU 执行线程 + `thread_local` 缓存已绑定 `CUcontext`；批量提交一次绑定多次 launch |
| Driver kernel launch 准备 | 官方 Graph 指南明确：每向 stream 放一个 kernel，host 驱动都要做一系列执行准备操作；短 kernel 时这笔开销可占端到端执行时间显著比例 | decode 每步几十层 × 每层数到几十个 kernel（launch-bound 典型成因） | CUDA Graph 一次实例化、反复 `cuGraphLaunch`（官方确认大幅降低 CPU launch cost） |
| 动态内存分配/释放 | `cuMemAlloc`/`cudaMalloc`/`cudaFree` 引起跨流同步（官方流序分配指南原话）；PyTorch `torch::empty` 在 `mha_fwd`/`set_params_splitkv` 内分配 `out`、`softmax_lse`、`softmax_lse_accum` | 未池化的激活/FA 中间 buffer | 预分配权重/KV 池、固定激活 arena、预分配 FA workspace、禁用热路径 `alloc` |
| 自动 Event 追踪与跨流 wait | `cudarc` `DevicePtr::device_ptr` + `SyncOnDrop` 每次调用做 event record / stream wait；`CudaSlice` Drop 等待 read/write event | 多流开启 tracking 时的每次算子调用 | 设备后端统一管 stream 拓扑：热路径单主流 + 显式少数 fork/join Event，关闭 `cudarc` 自动 event tracking 并自管同步 |
| cuBLASLt heuristic 查询与句柄/workspace 设置 | 官方：CPU 查询 `cublasLtMatmulAlgoGetHeuristic()` *"tens of microseconds"*；每次 `cublasSetStream` 重置 workspace | 动态 M 每次重查 algo、跨流共享 handle 反复 set stream | 启动预热期按形状桶预查缓存 algo；每流固定 handle + 固定 workspace；优先 `cublasLtMatmul` 直接传 workspace |
| PTX JIT / Lazy Loading / Lazy Function Finalization | 驱动 PTX→SASS JIT 编译；Lazy Loading 把加载推迟到 `cuModuleGetFunction`/首次 launch，LFF 在首次 launch 完成 finalization | 冷启动、新 shape 首次触发新 kernel、无 JIT 磁盘缓存或只读 home 目录容器 | 离线编译目标 `sm_XX` SASS cubin；启动 warmup 预加载所有 kernel + dummy run；配置可写 `CUDA_CACHE_PATH` 并预热镜像层 |
| Python / GIL / pybind / `at::Tensor` 构造 | 官方 FA C++ 接口每次调用做 `TORCH_CHECK`、维度向量构造、`torch::empty`、`at::cuda::getCurrentCUDAStream()`、`c10::cuda::CUDAGuard` | 直接链接 `flash_attn_2_cuda.so` 或走 LibTorch C++ wrapper | 自写无 torch 的 C ABI shim，直接把裸参数填入 `Flash_fwd_params` |
| CUDA Graph 实例化与更新 | 实例化一次性付掉整个工作流的准备与图优化开销；整图 `cudaGraphExecUpdate` 需拓扑比对，`cudaGraphExecKernelNodeSetParams` 只比修改节点更便宜 | 形状频繁变化导致缓存 miss 或每步重建 graph 时收益反噬 | decode batch 离散桶 + 固定地址 device 输入参数槽；优先槽内原地更新或少量节点参数更新，拓扑变时才重建 |
| 跨流 group 全局同步（NCCL 特有） | NCCL 官方：同一 group 内多条 stream 会互相等齐形成全局同步点 | 把不同流无关通信塞进一个 group | 通信严格绑定对应计算流、控制 group 边界 |

### 9.2 参考环境上的开销测量与正确性门禁计划（衔接 #17 / #25 / #26）

以下测量只能在 #25 准备的 CUDA 参考环境上执行，本机未执行：

1. **Host 提交耗时（CPU enqueue latency）：** 用单调时钟 `clock_gettime(CLOCK_MONOTONIC_RAW)`（Rust `Instant`）围绕“单次 submit 函数返回”计时，统计 P50/P95/P99。对比：
   - 纯 `cudarc` `sys`/`result` `cuLaunchKernel`（预绑定 Context 缓存）
   - 自写 C shim launch（同 kernel、同参数）
   - cuBLASLt 直接 `cublasLtMatmul`（algo 预缓存）vs 每次查 heuristic
   - 单独 kernel 逐 launch vs CUDA Graph `cuGraphLaunch`
   - 注意：**Host 提交计时阶段严禁开 `CUDA_LAUNCH_BLOCKING=1`**，否则 CUDA API 强制同步完成（官方环境变量文档明确说这会禁用异步执行、使从 CPU 看运行变慢，仅用于调试错误定位）。
2. **GPU 设备执行时间与模型级指标分离：**
   - 用 `cuEventElapsedTime` 测 GPU 时间时，计时 Event 必须用 `CU_EVENT_DEFAULT`（不能带 `CU_EVENT_DISABLE_TIMING`）；测连续一批 decode step 吞吐时，用首尾一对 Event 包住 N 步以减少逐 kernel Event 扰动，再与引擎级 TTFT/TPOT/ITL/Goodput 指标交叉核对（与 #17 方法一致）。
   - Lazy loading / PTX JIT / cuBLASLt heuristic 预热必须列入固定测试协议：测量前明确记录是“冷启动首请求”还是“预热后稳态”，二者分开报告（地图硬指标 TTFT 200→153ms 尤其受预热策略影响，需 #23 明确 TTFT 测量时引擎是否已完成 warm-up）。
3. **调试与错误定位三件套（写入开发手册）：**
   - `CUDA_LAUNCH_BLOCKING=1`：把异步 kernel 错误拉到具体触发 API 处暴露（仅调试使用）。
   - `compute-sanitizer --tool memcheck`（及 `racecheck` 针对自研 CUDA C++ kernel 的共享内存竞争）：验证自写 C ABI shim 指针偏移与 buffer 大小无越界。
   - `CUDA_DISABLE_PTX_JIT=1`：验证 fatbin 中包含目标架构原生 cubin，防止线上静默走慢速 PTX JIT；需要验证 PTX 兜底前向兼容时再用 `CUDA_FORCE_PTX_JIT=1`（[官方环境变量 §5.2.2](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#5-2-2-jit-compilation)）。
4. **FFI 与 ABI 自动化测试（CI 无需 GPU 可跑大部分）：**
   - Rust/C 两侧 `size_of`/`align_of`/`offset_of` 静态断言测试（NCCL `ncclConfig_t`、`ncclUniqueId` 128 字节、FA 参数 shim 自有 struct）；参考 `nccl4rust` `nccl-sys/src/lib.rs` 中现成的 `size_of`/`align_of` 单元测试写法（[`lib.rs` L36-L72](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/contrib/nccl4rust/crates/nccl-sys/src/lib.rs#L36-L72)）。
   - 在 C shim 注入故障返回码的单元测试，验证 Rust wrapper 的 Drop **永不 panic**、错误缓冲长度截断安全、Group/Graph capture guard 在 panic 路径也正确调用 `end_capture`/`group_end` 恢复流状态。
5. **无损解码门禁（地图硬要求）：** 固定模型权重、精度、采样参数与随机种子，对比：
   - cuBLASLt 自研 GEMM 路径 vs 参考路径的 logits 差异与采样 token 序列一致性；
   - 开启/关闭 `--use_fast_math`（若自编译 FA）、不同 `num_splits`（split-KV 改变浮点归约顺序）下输出差异——注意 **FA2 split-KV 的 `num_splits` 改变归约分组，在 bitwise/统计质量门禁里应与基线策略保持一致并记录**（`[推断]`，标注需 #21/#23 确定无损判定容差与规则）。

---

## 10. 构建部署与 Cargo 工程清单

### 10.1 Cargo feature 统一（feature unification）陷阱——必读源码证据

- `cudarc` 的版本和链接选择 feature 是**普通 Cargo features，而 Cargo features 在一个 workspace 内是并集（unification）而非互斥枚举**：
  - `build.rs` 里 `detect_version_from_feature()` 从高到低遍历 `SUPPORTED_CUDA_VERSIONS`（13.4→…→11.4），遇到第一个 `cfg!(feature = "...")` 为真的就返回，**没有检查同时启用了多个 CUDA 版本 feature 并报错**（[`build.rs` L5-L82](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/build.rs#L5-L82)）。例如 Zealot 某 crate 启了 `cuda-12080`，某个第三方依赖间接启了 `cuda-13040`，最终整个二进制静默按 **13.4** 绑定编译。
  - 相反，链接方式 feature 是互斥检查的：`dynamic-linking`/`static-linking`/`dynamic-loading` 之间开启两个以上会在 build.rs 直接 `panic!`；且若没开 `cuda-version-from-build-system` 也没开任何 `cuda-XXXXX` feature，build.rs 会直接 `panic!`（[`build.rs` L84-L125](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/build.rs#L84-L125)）。
- **工程规则（`[推断]`）：**
  1. 在根 `Cargo.toml` `[workspace.dependencies]` 统一写 `cudarc = { version = "=0.19.10", default-features = false }`，**只允许 `zealot-cuda` 一个 crate 依赖 `cudarc`**，显式指定唯一 `cuda-12090`（或 `cuda-13040`）+ `std` + `driver` + `nvrtc` + 需要的 `cublas`/`cublaslt` feature。
  2. 显式加 `dynamic-loading`（或明确选 `dynamic-linking`，二选一）。注意 `cudarc` 的 `fallback-dynamic-loading` 是 default feature 之一，若用 `default-features = false` 就必须显式写出你要的 linking feature，否则 build.rs 会 panic。
  3. 不启用 `cuda-version-from-build-system` 和 `cudnn-version-from-build-system`/`nccl-version-from-build-system` 这类由本机 nvcc 自动决定版本的 feature（可复现构建不能因构建机装不同 Toolkit 而悄悄改变绑定版本）；如需由环境显式指定，用 `CUDARC_CUDA_VERSION=12090` 并在 CI 校验它等于预期值。
  4. CI 增加一道检查：`cargo tree -i cudarc -e features` 断言只存在一个版本且 feature 集合精确符合预期。

### 10.2 构建容器 vs 运行容器

| 项目 | 构建阶段（`nvidia/cuda:<ver>-devel-ubuntu24.04` 类镜像 + Rust toolchain） | 运行阶段（`nvidia/cuda:<ver>-runtime-ubuntu24.04` 或精简 runtime 镜像 + NVIDIA Container Toolkit） |
| --- | --- | --- |
| 必需内容 | `nvcc`（编译 `.cu` 必需；FA README 强调只有 `devel` 类镜像含 `nvcc`）、`cuda.h`/`cublasLt.h`/`nccl.h` 头文件、CMake、支持该 CUDA 版本的 GCC（对照 cuDNN OS/GCC 支持矩阵，如 Ubuntu 24.04 x86_64 GCC 13.2.0、glibc 2.39）、`libclang`（若运行 bindgen；nccl4rust 要求 ≥19）、unversioned 链接 symlink（`libnccl.so`、`libcublas.so` 等） | GPU 驱动内核模块与 `libcuda.so.1`（由宿主机 + nvidia-container-toolkit 注入，不在容器里装 toolkit 驱动——CUDA 13.4 起 Linux Toolkit 已不捆绑驱动）；运行期动态库：`libcudart.so.*`（若用）、`libcublasLt.so.*`/`libcublas.so.*`、`libcudnn_*.so.9` 全套（若用）、`libnccl.so.2`（仅 TP 构建需要）、`libnvrtc.so.*`（仅 NVRTC JIT 路径需要） |
| 链接与加载 | Rust 静态链 C shim `.a` 与自研 kernel `.o`；若采用 `cudarc` 默认 `dynamic-loading`，构建期甚至可以没有 CUDA 库（build.rs 只在显式 `cuda-XXXX` feature 下编绑定），但 C++ 原生 shim 仍要头文件与 nvcc | 若 Rust 二进制有 `DT_NEEDED`（`dynamic-linking` 或链了 `libcudart`/cuBLAS），动态链接器通过标准缓存、`LD_LIBRARY_PATH` 或可执行文件 `RUNPATH`（`$ORIGIN` 相对路径，避免部署目录变动）找到 `.so`；若用 `cudarc` `dynamic-loading`，运行期靠 `libloading` 搜索候选名（NCCL `.so.2` 陷阱见 §7.2 第 4 点） |
| 环境变量冻结 | `CUDA_HOME`/`NVCC` 指向固定 Toolkit；`LIBCLANG_PATH` 固定 | 建议显式记录：`CUDA_VISIBLE_DEVICES`（注意 ordinal 按可见列表重排，编号顺序受 `CUDA_DEVICE_ORDER` 影响——默认 `FASTEST_FIRST` 可能不同于 `nvidia-smi` 默认顺序；多卡/NCCL 场景建议固定 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，官方文档：[§5.2.1 设备枚举](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#5-2-1-device-enumeration-and-properties)）、`CUDA_MODULE_LOADING`（保持 `LAZY` 但预热，或明确 `EAGER`）、`CUDA_CACHE_PATH`（若允许 JIT）、`CUDNN_LOGLEVEL_DB`（仅排障开启，注意开关日志本身有开销） |

### 10.3 链接策略选型建议

- **Driver API 层：** `libcuda.so.1` 由驱动提供，不可静态链接（`cudarc` lib.rs 表 Driver static ❌）。`cudarc` 用 `dynamic-loading`（运行时 dlopen `libcuda.so.1`，编译期无 `libcuda` 依赖）非常适合 Rust 服务二进制。`cudarc` 的 dlopen 符号在第一次调用时通过每个函数自己的 `static OnceLock<_F>` 解析并缓存（之后每次只是 `OnceLock::get` + 间接函数指针调用），只有符号找不到时才 panic（生成代码在 crate 内 `driver/sys/mod.rs`，可在线查看打包源码 [docs.rs `cudarc` driver/sys](https://docs.rs/cudarc/0.19.10/src/cudarc/driver/sys/mod.rs.html)）。**注意：运行时加载某个 CUDA 新版本才加的函数前，不要假设旧驱动有该符号**——首次调它 dlopen 会 panic！避免直接调超出参考驱动版本的新符号，或自己在后端启动时统一预检所有必需符号（启动期 `OnceLock` 预解析一次，缺符号在启动阶段就报错退出，而不是跑到半路第一个请求触发 panic）。`[推断]`
- **cuBLAS / cuBLASLt：** 动态链接或 `dynamic-loading` 均可；动态库文件较大且各 CUDA 大版本 ABI 不同，容器内随 Toolkit 固定版本最稳。若追求与 `cudarc` 一致的“编译期零 Toolkit 库、运行期 dlopen”部署，用 `cudarc` 的 `cublas`/`cublaslt` feature 或自写 `libloading` 加载 `libcublasLt.so`（SONAME 随 CUDA 大版本变化，需在启动探测阶段确定）。
- **cuDNN：** 官方支持矩阵明确**动态链接支持所有列出的同大版本 CUDA 工具包组合**，静态链接只对应单个特定 CUDA 版本（9.29.0 对 CUDA 12.x 静态仅 12.9、对 CUDA 13.x 静态仅 13.5）。加上 `cudnn_graph` 运行期还要 `dlopen` engine 子库，**选动态链接 + 整套 cuDNN `.so.9` 随镜像固定部署**最简单可靠。
- **NCCL：** NCCL 2.x 共享库 SONAME 为 `libnccl.so.2`。用自写绑定（`#[link(name = "nccl")]` 需 devel symlink 在构建期存在；或运行期 `libloading` 直接开 `"libnccl.so.2"` 避免 devel symlink 要求）。集合通信库通常依赖网络传输插件（IB/RoCE 插件等由部署环境或 NCCL 自带内部传输层处理），不在 `build.rs` 静态链 NCCL 以便运行时匹配宿主机网络栈插件。NCCL 版本选择固定 2.32.7-1 后仍需 #25 在目标单机多卡硬件上跑 `nccl-tests` 验证传输配置（本票未实测网络）。

---

## 11. 后续票据衔接、遗留风险与验收清单

### 11.1 对相邻 Wayfinder 票据的直接输入

- **给 #20（Crate 边界、Engine Core/Worker 与 Device Backend 接口）：**
  - 建议 `zealot-engine`（纯 Rust、无 CUDA 依赖）→ `zealot-device` trait crate（定义设备抽象、异步完成令牌/Event 句柄、DeviceBuffer/ByteView 所有权、执行计划句柄）→ `zealot-cuda`（唯一 CUDA crate，内部包含 `runtime`（Context/Stream/Event/Alloc 池）、`module`（cubin/PTX 加载缓存）、`blas`（cuBLASLt plan/workspace cache）、`native`（C shim 调用的 unsafe 收敛层）、`graph`（按 shape bucket 的 GraphExec 缓存）子模块；`nccl` 为 feature-gated 子模块）。
  - Device Backend trait 不要退化成“只支持同步执行的最低公共接口”（GLOSSARY 明确 Avoid）：接口必须原生支持异步提交到指定执行上下文、Event 依赖/完成查询、固定地址缓冲与图捕获重放，使 Engine Core 不阻塞 host 线程即可排队下一步。
- **给 #13 / #21（模型 artifact 核验、模型执行路径与原生算子复用）：**
  - 必须先核实目标模型实际架构参数（MLA / 标准 GQA/MQA、head dim、KV dtype、权重精度、量化缩放块大小、上下文长度），再决定：
    1. 权重/激活是 BF16/FP16 还是 FP8 块缩放（决定 cuBLASLt FP8 块缩放 shim 还是 BF16 GEMM 即可）；
    2. KV Cache 物理块大小与分页策略——若采用标准 GQA attention，FA2 官方分页要求 `page_block_size % 256 == 0` 是硬约束；若采用 MLA（压缩 KV latent）则官方 FA2 `block_table` 语义不一定匹配 MLA 的吸收/投影结构，需要专门 MLA kernel（官方 FA2 不是 MLA 专用实现）。在 #13 结果出来前，不要把 FA2 默认当作所有注意力层的即插即用解。
  - 选定 FA2 路线时按 §6 路线 1 准备 vendor 源码、最小去 ATen patch、C ABI launcher 与编译宏裁剪清单，并尽早做 `--use_fast_math` 与 split-KV `num_splits` 对无损解码影响的实验。
- **给 #22（调度、KV Cache 与连续批处理）：**
  - KV 物理块分配器若选 256-token 粒度页需评估短请求碎片；若坚持 16-token 粒度页，要么自研分页 attention 使用 16-token 块表，要么预留 gather 到连续缓冲的带宽与时间开销，不要在方案里默认“FA2 直接支持任意页大小”。
  - CUDA Graph decode 桶与抢占/连续批处理交互：Graph 回放要求 padded batch 槽位映射（`cache_batch_idx`）稳定或按固定 device 张量更新；当请求中途加入/退出时通过填充空槽或切换到匹配 batch 桶的 graph 处理，映射关系写进 KV 逻辑块管理契约。
- **给 #23 / #25（支持矩阵与 CUDA 参考环境）：**
  - 按 §1.2 组合 A（CUDA 12.9 GA + cudarc）或组合 B（CUDA 13.4 交集，驱动满足 cuDNN 13.x 包要求 ≥615.71.09）择一冻结，并记录精确 GPU SKU、驱动版本、`nvcc --version`、cuDNN 包完整版本、NCCL 版本、FA/CUTLASS commit。
  - 在参考机上执行 §11.2 的最低验证矩阵后再拍板是否引入 NVIDIA `cuda-core` 0.5.x 替换/补充 `cudarc`。

### 11.2 进入原型阶段前的最低验证矩阵（`[待实测]`，本票未执行）

| 验证项 | 方法 | 通过标准 |
| --- | --- | --- |
| Driver/Runtime 混用与 Context 绑定 | 在 tokio 多 worker 线程池（工作线程会迁移）下交替提交 `cuLaunchKernel`、cuBLASLt、C shim kernel，跑 10k 步后随机 `cuEventQuery` 与结果校验 | 无 `CUDA_ERROR_INVALID_CONTEXT`、无数值错位、无 `CudaSlice` 提前复用；多线程线程切换时 Context current 100% 正确 |
| 内存生命周期与异步 UAF | 开 `compute-sanitizer --tool memcheck` 跑连续批处理与取消请求混合场景（含请求取消后立即回收 KV 块、Graph 切换桶） | 0 memcheck 错误；取消路径对还在使用 KV 块的 in-flight kernel 先做 Event 依赖或延后退块，不立刻复用 |
| FA2 shim 正确性与约束覆盖 | 对目标模型 head dim、FP16/BF16、causal、GQA 比、连续 varlen（gather 后）与分页路径做参考 softmax(QKᵀ)V 对拍（FP32 参考）；记录 `page_block_size` 与最大 head dim 检查 | 误差在 #23 数值容差内；不出现 paged block size / head_dim / GQA 整除断言失败 |
| cuBLASLt FP8 块缩放（若模型需要） | 按官方 tiled scale layout 构造随机张量对拍高精度反量化 GEMM | 数值误差在 FP8 精度合理范围内，`cublasLtMatmul` 无 INVALID_VALUE/NOT_SUPPORTED |
| cuDNN Graph API（若选用） | 在 C++ shim 中构建最小目标子图（SDPA 或 Norm），检查 engine 子库全部可加载、非捕获预热后再捕获 | `cudnnBackendExecute` 成功；若失败，日志含明确 `cudnnStatus_t` 与 `cudnnGetLastErrorString`，子库版本一致 |
| CUDA Graph 捕获恢复与重放 | 故意在 capture 闭包里返回 `Err` 和 `panic` 测试 guard；随后继续在同一 stream 正常提交 kernel 并检查其确实执行 | panic guard 后 stream 退出 capture 状态，后续 kernel 真正执行而非被继续录制；Graph 桶缓存不串用输入指针 |
| Graph 参数原地更新 | 固定地址 device 输入参数 buffer 更新 batch/seq 元数据后连续 launch 同一 graphExec，对比 eager stream 结果 | 100 个 decode step 输出与 eager 基线在无损容差内一致 |
| NCCL（仅多卡阶段） | 1 process per GPU + `ncclCommInitRank`（group 包裹或每 rank 独立线程）+ `nccl-tests` 基线对拍自写绑定 all_reduce；非阻塞 `blocking=0` 轮询 `ncclCommGetAsyncError` | 与 `nccl-tests` 数值一致；启动自检 `ncclGetVersion` 匹配头文件版本；无单线程多卡 capture 死锁 |

### 11.3 主要遗留风险与未决项汇总

1. **模型 artifact 与精度未定（#13）：** DeepSeek-V4.1-Flash 是否存在可核验 artifact、具体注意力结构（是否 MLA/稀疏注意力）、量化格式尚未在本票范围内核实；FA2/cuBLASLt 的最终算子映射必须在 #13 后由 #21 细化。
2. **KV 块粒度与 FA2 页大小冲突：** 官方 FA2 页表物理页 token 长度需 256 的倍数；若调度层期望细粒度 16-token KV 块与 prefix cache 复用，两者不能无成本直接等同。本票给出三条替代路径（KV 块取 256 倍数、gather 连续化后调非分页 FA2、用支持更细 page table 的 kernel/cuDNN SDPA），选择留待 #21/#22。
3. **FlashAttention C++ 源码的去 ATen 改造量未实测编译：** 本票只核对了源码依赖（`flash.h` 的 `at::PhiloxCudaState` 字段和 `flash_api.cpp` 的 `torch::empty`/`at::cuda::getCurrentCUDAStream`），未在 CUDA 机器上实际编写并编译该无 ATen C++ shim。需要一次小规模原型验证编译宏裁剪后模板实例与设备链接能否独立成 `.a`。这是本票对实施排期最重要的未验证工程假设 `[待实测]`。
4. **参考环境精确版本未定（#23/#25）：** 本票给出 12.9 与 13.4 两套候选组合及其驱动/cuDNN 下限约束，不替 #23 冻结。尤其是若 vLLM 性能基线容器固定在 CUDA 12.8/12.9，选择 CUDA 13.x 构建 Zealot 时需确保“性能基线与 Zealot 在同一硬件、同一负载下可复现比较”（GLOSSARY 的性能基线定义并不要求双方 Toolkit 小版本号绝对相同，但硬件、模型权重、精度、输入分布与并发必须一致，且 #25 需记录各自精确驱动/CUDA 版本）。
5. **NVIDIA 官方 `cuda-bindings`/`cuda-core` 演进风险：** 0.5.1 发布于 2026-12-08（调研前两周），官方明确预警 API 破坏；建议设一道观察窗口（在 #25 环境上做一个小型 `cuda-core` 直接 launch + 分配租约的对照 demo），首版主干仍以维护时间更长的 `cudarc` Driver 层为稳，或反之在 demo 后决策——决策依据应是 #20 接口原型成本而非库作者光环。

---

## 附录：主要一手来源索引（全部于 2026-12-24 核验可访问）

### NVIDIA 官方文档

- CUDA Toolkit Release Notes（组件版本、驱动分支、次版本兼容最低驱动表）：<https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html>
- CUDA Compatibility / Minor Version Compatibility / Forward Compatibility：<https://docs.nvidia.com/deploy/cuda-compatibility/index.html>、<https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html>
- CUDA Programming Guide：
  - Driver API（Context、Module、Kernel 参数对齐、Runtime 互操作）：<https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html>
  - CUDA Graphs（创建、Stream capture 跨流依赖、Prohibited operations、失效、Update、条件节点）：<https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html>
  - Stream-Ordered Memory Allocation（流序分配/释放语义、mempool release threshold、reuse policy）：<https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html>
  - Lazy Loading（默认开启版本、运行时/驱动要求、预热与显存/并发注意事项）：<https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html>
  - Environment Variables（`CUDA_VISIBLE_DEVICES`、`CUDA_DEVICE_ORDER`、JIT 缓存、`CUDA_LAUNCH_BLOCKING`、`CUDA_MODULE_LOADING`、LFF）：<https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html>
- Driver API Reference（Driver vs Runtime、Stream sync、Event、Context、Graph thread safety）：<https://docs.nvidia.com/cuda/cuda-driver-api/driver-vs-runtime-api.html>、<https://docs.nvidia.com/cuda/cuda-runtime-api/stream-sync-behavior.html>、<https://docs.nvidia.com/cuda/cuda-driver-api/graphs-thread-safety.html>
- NVRTC User Guide（NVRTC 独立性、PTX/cubin 输出、NVRTC 静态链接依赖）：<https://docs.nvidia.com/cuda/nvrtc/index.html>
- cuBLAS API Reference（Thread Safety、workspace、`cublasSetStream` 重置 workspace、指针模式、cuBLASLt heuristics cache 数十微秒说明、FP8 块缩放与 tiled layout）：<https://docs.nvidia.com/cuda/cublas/index.html>
- cuDNN 9 Backend：Release Notes（当前 9.29.0）：<https://docs.nvidia.com/deeplearning/cudnn/backend/latest/release-notes.html>；API Overview（子库划分、`cudnn_graph` dlopen 子库、Graph API 推荐、9.0 deprecated legacy 清单、9.5/9.15/9.21 新 API）：<https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/overview.html>；Support Matrix（9.29.0 驱动下限、动态/静态链接 CUDA 版本脚注）：<https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/support-matrix.html>
- NCCL User Guide 与固定 commit RST：
  - Stream 语义：<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/streams.html>
  - Group Calls：<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html>
  - Thread Safety：<https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/userguide/source/usage/threadsafety.rst>
  - CUDA Graphs：<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html>
  - Communicator 生命周期与错误恢复：<https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/userguide/source/usage/communicators.rst>

### Rust 官方文档与固定 commit 源码

- Rust Nomicon — FFI（`extern "C"` 声明、opaque struct、`#[repr(C)]`、nullable pointer niche、FFI unwinding 规则）：<https://doc.rust-lang.org/nomicon/ffi.html>
- Rust Reference — Inline Assembly（核实不含 NVPTX 目标寄存器类）：<https://doc.rust-lang.org/reference/inline-assembly.html>
- `chelsea0x3b/cudarc` @ `ec1cac71dab29498240704a9e4a264fbbec19495`（tag `v0.19.10`）：<https://github.com/chelsea0x3b/cudarc/tree/ec1cac71dab29498240704a9e4a264fbbec19495>
- `NVIDIA/cuda-rust` @ `6ed08d4379ed09760b57d6fae22f8001bd772443`（`cuda-bindings`/`cuda-core`/`cuda-async` 0.5.1，tag `cutile-rs/v0.5.1` 同 commit）：<https://github.com/NVIDIA/cuda-rust/tree/6ed08d4379ed09760b57d6fae22f8001bd772443>
- `Dao-AILab/flash-attention`：
  - FA2 `v2.8.3.post2` @ `49774b31c8d1172a5b28f72e9aed0f322bf4ccba`：<https://github.com/Dao-AILab/flash-attention/tree/49774b31c8d1172a5b28f72e9aed0f322bf4ccba>，Release Note <https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3.post2>
  - 其 CUTLASS 子模块 @ `dc4817921edda44a549197ff3a9dcf5df0636e7b`（CUTLASS 4.0.0）：<https://github.com/NVIDIA/cutlass/tree/dc4817921edda44a549197ff3a9dcf5df0636e7b>
  - FA4 pre-release `fa4-v4.0.0.beta45` @ `928cdea0aaa96ea99a366109cc64d4207a69b84d`：<https://github.com/Dao-AILab/flash-attention/tree/928cdea0aaa96ea99a366109cc64d4207a69b84d>
- `NVIDIA/nccl` v2.32.7-1 @ `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`（含 `contrib/nccl4rust`）：<https://github.com/NVIDIA/nccl/tree/351f33fd087e0c4d0cfb99f1c61dc13da7996c28>
- `NVIDIA/cudnn-frontend` `v1.35.1` @ `9fcfa0e86cff618778fcfb9eb0e96b541dcf2cef`：<https://github.com/NVIDIA/cudnn-frontend/tree/9fcfa0e86cff618778fcfb9eb0e96b541dcf2cef>
- 固定版本文档与源码页（版本均已通过 crates.io 官方 API 核实存在）：<https://docs.rs/cudarc/0.19.10>、<https://docs.rs/cuda-bindings/0.5.1>、<https://docs.rs/cuda-core/0.5.1>、<https://docs.rs/cuda-async/0.5.1>、<https://docs.rs/cust/0.3.2>、<https://docs.rs/bindgen/0.73.2>、<https://docs.rs/cc/1.15.0>、<https://docs.rs/cmake/0.1.58>、<https://docs.rs/cxx/1.0.206>
