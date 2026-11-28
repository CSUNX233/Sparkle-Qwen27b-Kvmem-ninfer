# EXL3 (SCP / QTIP) + KVMem 引擎集成架构与社区协作任务书（RFC）

- **状态**：架构规划与社区协作任务单（RFC，**尚未合入代码**；当前生产引擎仍为 `v1.2.0` `f9a6b29c…`）
- **目标范围**：在保留 **NInfer + KVMem 分层长上下文 + GDN FP32 + MTP3 + CUDA Graph + Windows 单 `exe` 分发** 的前提下，将 [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) 的 **EXL3 (`mul1` QTIP Trellis + YAQA + SCP)** 算子与权重体系原生接入 NInfer，同步拉升 **12GB 与 16GB 消费级显卡**的质量与上下文上限。
- **边界说明**：本文中的 EXL3 KLD/PPL 引用自上游公开评测，显存账本基于真实 safetensors 张量头与 `rk4v4` 页池实测系数核算，吞吐区间基于硬件显存带宽（Roofline）与现有 MTP3 接受率推演，**不代表已完成本机实模验收**。合入前须通过第 4 节全部独立门禁与端到端基准。

---

## 1. 立项背景：为什么要做“EXL3 + KVMem”合体？

### 1.1 量化精度代差（上游实测对照）

在 [`turboderp/Qwen3.8-27B-exl3`](https://huggingface.co/turboderp/Qwen3.8-27B-exl3) 的最新的 **`SCP_`（Self-Calibrated Precision + Fractional-K + YAQA 双侧 Hessian 舍入）** 系列中，256 维 QTIP 网格编码（Trellis）配合按层 KLD 敏感度分配，在低比特区间展现出显著优于传统标量/块量化（GGUF K-Quant / I-Quant / NVFP4）的保真度。

上游自生成长轨迹评测（118,259 input + 228,608 output tokens，BF16 基线 PPL `1.30736`）：

| 量化方案 | 纯主干+输出头 `\|W_q\|`（不含词表与视觉塔） | Mean KLD（越低越好） | Perplexity（越低越好） | 定位对照 |
|---|---:|---:|---:|---|
| GGUF-UD3.1 `IQ2_XS` | ~6.7 GiB | 0.1505 | 1.5342 | 极限压缩参考 |
| GGUF-UD3.1 `Q2_K_XL` | ~8.7 GiB | 0.0737 | 1.4149 | 3-bit 下界参考 |
| **EXL3 `SCP_3.00bpw` (H4)** | **~9.15 GiB** | **0.0291** | **1.3502** | **12GB 档目标底座** |
| GGUF-UD3.1 `IQ4_XS` | ~12.4 GiB | 0.0138 | 1.3242 | 4-bit GGUF 强基线 |
| KQuant `Q4` | ~13.3 GiB | 0.0201 | 1.3347 | 常规 4-bit |
| KQuant `Q5` | ~16.8 GiB | 0.0117 | 1.3231 | 常规 5-bit |
| Unsloth `NVFP4` | ~17.8 GiB | 0.0116 | 1.3238 | Blackwell FP4 参考 |
| **EXL3 `SCP_4.00bpw` (H5)** | **~12.13 GiB** | **0.0077** | **1.3158** | **16GB 档目标底座（超 Q5）** |
| EXL3 `SCP_5.00bpw` (H6) | ~15.1 GiB | 0.0022 | 1.3096 | 逼近官方 FP8 (`0.0026`) |

### 1.2 为什么不能直接弃用 NInfer 切到 ExLlamaV3？

直接读取 `turboderp/Qwen3.8-27B-exl3` 各分支 safetensors 头部得到的**完整物理体积拆解**如下：

| 分支 | `text_layers` (主干 64 层) | `lm_head` | `embed_tokens` (BF16) | `visual` (6bpw) | `mtp` | 原始磁盘总计 |
|---|---:|---:|---:|---:|---:|---:|
| `SCP_2.00bpw` | 5.726 GiB | 0.445 GiB (H3) | 2.368 GiB | 0.531 GiB | 0.099 GiB (2b) | 9.168 GiB |
| `SCP_2.20bpw` | 6.291 GiB | 0.445 GiB (H3) | 2.368 GiB | 0.531 GiB | 0.099 GiB (2b) | 9.734 GiB |
| **`SCP_3.00bpw`** | **8.558 GiB** | **0.593 GiB (H4)** | **2.368 GiB** | **0.531 GiB** | **0.198 GiB (4b)** | **12.247 GiB** |
| **`SCP_4.00bpw`** | **11.389 GiB** | **0.741 GiB (H5)** | **2.368 GiB** | **0.531 GiB** | **0.198 GiB (4b)** | **15.227 GiB** |

如果放弃本项目的 **NInfer + KVMem** 直接改用 ExLlamaV3（TabbyAPI），在 12GB–16GB 显卡上会撞上两堵硬墙：

1. **ExLlamaV3 无推理期稀疏 KVMem 检索**：其 `CPUPageCache` / `DiskPageCache` 仅用于跨轮前缀命中恢复（替代重复 prefill），活跃序列的完整上下文必须同时驻留 GPU 显存。即使 Qwen3.8-27B 为 3:1 混合架构（仅 16 层 `full_attention`、48 层 Gated DeltaNet），256K（262,144 tokens）的 4-bit KV 仍需硬占 **4.50 GiB VRAM**——**12GB 显卡物理无解，16GB 显卡也无法在装入 `SCP_4.00bpw` 的同时开启 256K**。
2. **未量化词表浪费 2.37 GiB 显存**：上游 EXL3 权重中 `embed_tokens` 默认存为 BF16（`2.368 GiB`）。而在 NInfer 中，词表仅做前向行查表，采用 `grouped_mse` 量化为 `Q4`（`0.63 GiB`）或 `Q5`（`0.78 GiB`）即可立省 **1.59 ~ 1.74 GiB VRAM**，把宝贵显存全部让位给主干权重与 KVMem 热页池。
3. **保留已验证的 Agent 工程基线**：本仓库已沉淀 `OverlapPredecessor` 完整查询门控补前邻页、C2.1 滚动长锚点回迁、GDN FP32 防漂移、畸形 `<tool_call>` 拦截、MTP3 + 64MiB CUDA Graph 紧预算及 Windows 单二进制免 Python 部署。

---

## 2. 期望达到的目标水平（12GB 与 16GB 同步受益）

由于 `SCP_2.20bpw`、`SCP_3.00bpw` 与 `SCP_4.00bpw` 共享完全相同的码本（`codebook = mul1`）与码率集合（整数 `K = 2..6` 及半整数 `h1..h3`），**仅需维护同一份 `ninfer-serve.exe` 内核实现**，即可同步解锁 12GB 与 16GB 两档目标：

| 维度 | 现行 v1.2.0 基线 (12GB) | 现行 16GB 社区常见配置 | **集成后 12GB 期望目标** | **集成后 16GB 期望目标** |
|---|---|---|---|---|
| **代表硬件** | RTX 5070 Ti Laptop 12GB | RTX 5060 Ti 16GB | RTX 5070 Ti Laptop 12GB | RTX 5060 Ti 16GB (448 GB/s) |
| **文本+MTP 权重来源** | GSQ-RCO `IQ3_XXS` + MTP | UD3.1 `Q3_K_XL` (+MTP) | **`SCP_3.00bpw` + NInfer `Q4` 词表** | **`SCP_4.00bpw` + NInfer `Q5` 词表** *(或流式词表)* |
| **转换后 `.ninfer` 体积** | `10.055 GiB` | `~12.24 GiB` | **`~9.98 GiB`** *(比现行还小 ~75 MiB)* | **`~13.11 GiB`** *(流式词表仅 `12.33 GiB`)* |
| **权重保真度 (KLD)** | 弱于 `Q2_K_XL` (`>0.074`) | 介于 `0.02`–`0.05` 区间 | **`~0.0291`** *(误差腰斩以上)* | **`~0.0077`（超越 GGUF `Q5` 的 `0.0117`）** |
| **逻辑最大上下文** | 262,144 (256K) | 262,144 (256K) | **262,144 (256K)** | **262,144 (256K)** |
| **GPU 常驻 `DeviceKV` (`rk4v4`)** | 36,864（进阶 39,168） | 36,864 ~ 49,152 | **36,864（进阶 39,168）** | **`81,920 ~ 98,304`** *(流式词表可达 `131K+`)* |
| **检索窗口 `RetrieveTokens`** | 3,840（进阶 6,144） | 3,840 ~ 6,144 | **3,840（进阶 6,144）** | **`16,384 ~ 24,576`** *(前 ~100K 免冷页检索)* |
| **GDN / 推测解码 / Graph** | GDN FP32 + MTP3 + Graph | GDN FP32 + MTP3 + Graph | **GDN FP32 + MTP3 (4b) + Graph** | **GDN FP32 + MTP3 (4b) + Graph** |
| **预期 Decode 吞吐** | 55–76 tok/s (672 GB/s) | ~45–65 tok/s | **~55–75+ tok/s** | **~55–75 tok/s** *(MTP3 并行验证下；纯 T=1 约 28 tok/s)* |
| **双路分支 (`kvmem-dual-lane`)** | 12GB 双路受限于模型体积 | 未专项定标 | 可选 **`SCP_2.20bpw` (`~7.47 GiB`)**，省出 ~2.6 GiB 冲击双路 Graph | 可选 **`SCP_3.00bpw` (`~9.98 GiB`)** 跑高规格双路并发 |

---

## 3. 共享前置契约（Task 0 — 开工前接口冻结）

为保证各任务包可以**零冲突并行开发**（无论是群内开发者认领还是交给 Coding Agent 独立执行），所有模块统一遵守以下底层契约：

1. **开源许可合规**：
   - `turboderp-org/exllamav3` 采用 **MIT License**（`Copyright (c) 2025 Turboderp`），与本仓库 **Apache-2.0** 完全兼容。移植代码保留原作者版权头，并在根目录 `NOTICE` 与 `licenses/` 中登记完整 MIT 许可文本（参见 [UPSTREAM_DOWNSTREAM.md](UPSTREAM_DOWNSTREAM.md)）。
2. **`Weight` 与格式枚举契约**（对齐 [`engine/src/core/weight.h`](../engine/src/core/weight.h)）：
   - 在 `QType` 中新增 EXL3 `mul1` 码率枚举（整数 `EXL3_MUL1_K2`..`EXL3_MUL1_K6` 及半整数 `EXL3_MUL1_H1`..`EXL3_MUL1_H3`，即 1.5/2.5/3.5 bpw；或统一 `EXL3_MUL1` 配合 `group` 字段存 `bits * 2`）。
   - 新增 `QuantLayout::Exl3Trellis`，直接复用 `Weight` 现有三指针槽位，**不破坏现有 `Weight` 核心结构体兼容性**：
     - `w.qdata` → `trellis` 平面（`uint16_t`，形状 `[k/16, n/16, 16*K]`，半整数为 `16*floor(K)+8`）
     - `w.qhigh` → `suh` 输入缩放/翻转向量（`fp16`，长度 `k`，转换阶段已从 `su` 解包完毕）
     - `w.scales` → `svh` 输出缩放/翻转向量（`fp16`，长度 `n`，转换阶段已从 `sv` 解包完毕）
3. **旋转隔离契约**（对齐 [`execution/rotation.h`](../engine/src/models/qwen3_5/execution/rotation.h)）：
   - NInfer 现有的 `p.hadamard_signs` 为 **1024 维块**旋转；EXL3 自带 **128 维块** `had_r_128` + `suh/svh`。**所有 EXL3 权重绑定时 `p.hadamard_signs` 必须保持为空（`nullptr`）**，128 维旋转统一封装在 EXL3 线性算子内部。
4. **激活张量精度与排布契约**（对齐 [`include/ninfer/ops/linear.h`](../engine/include/ninfer/ops/linear.h)）：
   - 算子外部输入 `x` 为连续 16 字节对齐 `BF16` `[K, T]`（内存字节序等价于 PyTorch/EXL3 的 row-major `[T, K]`，**无需转置激活**），外部输出 `out` 为 `BF16` `[N, T]`。
   - `BF16 <-> FP16` 转换必须融合在输入 `had_r_128` 与输出 `svh` epilogue 中完成，禁止引入额外的独立全矩阵类型转换读写。

---

## 4. 解耦并行任务单（可独立认领 / 可直接交由 Agent 执行）

```text
[Task 0: 冻结上述第 3 节枚举与三平面约定]
     ├──▶ Task 1: EXL3 纯 CUDA 算子库剥离与 BF16 融合 (独立 CTest 闭环，不碰模型/格式)
     ├──▶ Task 2: .ninfer v3 格式注册与 Python 转换器 (独立读写测试闭环，不碰 CUDA)
     ├──▶ Task 3: ops::linear / linear_add 路由接驳  (按 op-development.md 契约闭环)
     └──▶ Task 4: Qwen3.5 非融合退化与 12G/16G 预设  (模型层绑定与配置脚本闭环)
                    │
                    ▼
          Task 5: 12GB + 16GB 实模合龙、CUDA Graph 与 KVMem 长文回归
```

---

### Task 1：EXL3 纯 CUDA 内核库剥离、`BF16` 融合与 Graph 适配

- **适合认领者**：熟悉 CUDA C++ / Tensor Core MMA / CUDA Graph 的开发者，或配备本地 CUDA 13 + sm120a 环境的 Coding Agent。
- **职责边界**：**仅限新增独立算子静态库与单算子测试**；严禁修改 `models/`、`kvmem/`、`artifact/`。
- **涉及路径**：
  - 新增目录：`engine/src/ops/exl3_kernels/`
  - 构建挂载：[`engine/src/ops/CMakeLists.txt`](../engine/src/ops/CMakeLists.txt)（参考 `ninfer_nvfp4_non_rdc` 独立建立静态库 `ninfer_exl3`）
  - 新增测试：`engine/tests/ops/test_exl3_kernels.cpp`
- **实现要求**：
  1. **剥离 PyTorch/ATen**：从 `exllamav3/exllamav3_ext/quant/` 迁移核心 `.cuh`/`.cu`（`exl3_gemv_kernel.cuh`、`exl3_gemm_kernel.cuh`、`exl3_dq.cuh`、`hadamard_inner.cuh`、`reconstruct.cuh`、`bits_k.cuh`、`codebook.cuh`），删除全部 `ATen`/`c10` 依赖，改为裸指针 + `cudaStream_t` C++ 接口。
  2. **裁剪模板防编译爆炸**：仅实例化 `mul1` (`cb=2`) 下整数 **`K = 2, 3, 4, 5, 6`** 与半整数 **`h1, h2, h3`**。
     - **关键避坑**：`exl3_gemv` 仅支持 **2、3、4 bpw**（`m <= 8`）；而 `SCP_3.00bpw` / `SCP_4.00bpw` 中部分敏感层及 `H5 lm_head` 为 **5 bpw / 6 bpw**，因此**必须同步保留 `exl3_gemm` 的 `K = 5, 6` 小 `M` 路径**，不得只移 `gemv`。
  3. **显存零冗余（照顾 12GB 12MiB 极限余量）**：保留每卡 ~4 MiB 的 `locks` 数组，**移除 `exl3_devctx` 静态分配的 16 MiB `ws`**，所有临时空间（`A_had` 及 `reconstruct` 缓冲）统一由调用方从 NInfer `WorkspaceArena` 传入。
  4. **`BF16 <-> FP16` 零读写融合**：
     - 输入端改写 `had_hf_r_128_inner`：直接读取 `__nv_bfloat16* x` → 寄存器转 `float` 乘 `suh` 并执行 128 维 FWHT → 写出 `half* A_had`；
     - 输出端 epilogue：将 `FP32` 累加值乘 `svh` 后直接转为 `__nv_bfloat16` 写回 `out`（支持 `beta = 0` 覆盖与 `beta = 1` 残差累加两种模式，一次服务 `linear` 与 `linear_add`）。
  5. **Prefill 与 CUDA Graph 保底策略**：
     - `T <= 8`（覆盖单路 decode `T=1` 与 MTP3 验证 `T=4`）走 `exl3_gemv` / 小 tile `exl3_gemm`；
     - `T > 8`（含日常 `--prefill-chunk 128`）第一阶段优先提供 **`reconstruct`（分片上限 `MAX_RECONSTRUCT_SLICE_N`，控制临时显存 ≤ 64 MiB）+ `cublasGemmEx`** 稳健路径，后续再择优对比原生大 tile `exl3_gemm`；
     - 提供显式 `exl3_warmup_shape(...)` 提前固定核函数选择，禁止在 `cudaStreamCaptureStatusActive` 期间触发 autotune。若 Windows WDDM 下 `cudaLaunchCooperativeKernel` 进 `DecodeGraph` 受限，拆分为“普通 launch `had_r_128` + 普通 launch `gemv/gemm`（基于 `locks` 屏障）”。
- **独立验收判据**：
  - 按 [BUILD.md](BUILD.md) 与 [tests/README.md](../engine/tests/README.md) 构建 `ninfer_tests`；
  - 使用从 `SCP_4.00bpw` 导出的真实单层二进制夹具（覆盖 `K=3, 4, 5, 6`）在 `T = 1, 4, 16, 128` 下与 Python `exllamav3` 参考输出比对通过，且连续 100 次 `cudaGraphLaunch` 数值逐位稳定、无显存泄漏。

---

### Task 2：`.ninfer` v3 Artifact 格式扩展与 Python 转换器直导

- **适合认领者**：熟悉 Python、`safetensors` 与 C++ 序列化层的开发者或 Coding Agent（**无需 GPU 即可开发与单测**）。
- **职责边界**：**仅限 `artifact/`、`core/weight*` 与 `tools/convert/`**；严禁触碰 CUDA 内核代码。
- **涉及路径**：
  - C++ 侧：[`engine/src/core/weight.h`](../engine/src/core/weight.h)、`engine/src/core/weight_view.cpp`、`engine/src/artifact/formats.*`、`engine/src/artifact/layouts.*`、`engine/src/artifact/views.*`
  - Python 侧：`engine/tools/artifact/formats.py`、`engine/tools/artifact/layouts.py`、新增 `engine/tools/convert/exl3_import.py`、`engine/tools/convert/__main__.py`
  - 测试侧：`engine/tests/artifact/`、`engine/tests/convert/`
- **实现要求**：
  1. 在 Python 与 C++ 两侧同步注册第 3 节冻结的 `QType` 与 `QuantLayout::Exl3Trellis`，完善维度合法性校验（`k % 16 == 0`、`n % 128 == 0`、三平面字节精确对齐）。
  2. 实现 `exl3_import.py`（结构对齐 [`official_recipes.py`](../engine/tools/convert/official_recipes.py) 与 [weight-conversion.md](../engine/docs/weight-conversion.md)）：
     - 直接读取 `turboderp/Qwen3.8-27B-exl3` 对应分支的 `trellis`、`su`/`suh`、`sv`/`svh`（若源为 `int16` 打包的 `su`/`sv`，在转换阶段解包为标准 `fp16` `suh`/`svh` 写入 `.ninfer`）；
     - **词表省显存混编**：将 `embed_tokens.weight` 使用 NInfer 内置 `grouped_mse` 编码为 `Q4`（`q4_g64_fp16`，对应 `12gb` 预设）或 `Q5`（`q5_g64_fp16`，对应 `16gb` 预设），主干 64 层、`text/output_head` 与 `mtp` 保持原装 EXL3 编码，可选视觉塔沿用现有 `vision` 组件流程（见 [MODELS.md](MODELS.md)）。
  3. 提供两条内置 recipe 名称：
     - `qwen3_8_27b_exl3_12gb`（面向 `SCP_3.00bpw`，目标产物 `~9.98 GiB`）
     - `qwen3_8_27b_exl3_16gb`（面向 `SCP_4.00bpw`，目标产物 `~13.11 GiB`）
- **独立验收判据**：
  - 通过 Python writer → C++ `ninfer_artifact_materialization_test` 跨语言读写一致性测试；
  - 在 CPU 环境下成功将真实 `SCP_3.00bpw` / `SCP_4.00bpw` 打包为 `.ninfer` v3，校验张量目录、proposal 头与 jinja 模板完整。

---

### Task 3：`ops::linear` 与 `ops::linear_add` 算子语义接驳

- **适合认领者**：熟悉 C++ 算子分发与本仓库 Op 规范的开发者或 Agent。
- **职责边界**：严格遵循 [`op-development.md`](../engine/docs/maintainer/op-development.md) 与 [`include/ninfer/ops/linear.h`](../engine/include/ninfer/ops/linear.h) 契约；仅负责将 `ops::linear` / `ops::linear_add` 路由至 Task 1 接口，不侵入模型调度层。
- **涉及路径**：
  - 新增目录：`engine/src/ops/linear/exl3/`
  - 路由挂载：`engine/src/ops/linear/`、`engine/src/ops/linear_add/`
  - 资格测试：`engine/tests/ops/`（对齐 `ops/op_tester.h` 与 `ops/quantized_weight.h`）
- **实现要求**：
  1. 实现精确的 `workspace_bytes(...)` 申报函数：覆盖 `A_had`（`T * K * sizeof(half)`）及 `T > 8` 时的分片 `reconstruct` 缓冲上限，确保运行期绝不超出 `WorkspaceArena` 预留容量。
  2. 对 `QType::EXL3_*` 分发调用 Task 1 的无残差（`linear`）与带残差（`linear_add`）入口，校验输入/输出连续性与 16 字节对齐契约。
- **独立验收判据**：
  - `ninfer_tests` 中新增的 EXL3 `linear` / `linear_add` Op 语义资格测试（多 `T` 宽度、非零 stride 拒绝、workspace 边界、FP64 参考解码对照）全部通过。

---

### Task 4：Qwen3.5/3.8 算子路由退化与 12GB/16GB 部署档位

- **适合认领者**：熟悉 `models/qwen3_5` 执行图与 PowerShell 部署脚本的维护者或 Agent。
- **职责边界**：仅修改模型绑定、图预热与外部配置预设，不改动底层算子数学逻辑。
- **涉及路径**：
  - Python 映射：`engine/tools/convert/qwen3_5.py`
  - C++ 绑定与执行：`engine/src/models/qwen3_5/execution/parameters.cpp`、[`execution/linear.h`](../engine/src/models/qwen3_5/execution/linear.h)、`ffn.cpp`、`attention.cpp`、`gdn.cpp`、`mtp.cpp`
  - 部署预设：`setup.ps1`、`start.ps1`、`scripts/`、`config/`
- **实现要求**：
  1. **非融合安全退化**：参考仓库既有 `qwen3_8_27b_q6` 的处理方式（见 [weight-conversion.md](../engine/docs/weight-conversion.md)），当投影层权重为 EXL3 时，自动走独立矩阵绑定 + `ops::linear` / `ops::linear_add` + `silu_mul`，跳过仅支持 Q4/Q5/NVFP4/FP8 的 `linear_swiglu`、`attn_input_proj`、`gdn_input_proj` 融合核（后续迭代再按需评估融合收益）。
  2. **Graph 预热接入**：在模型加载后的 warmup 流程中对所有 EXL3 层预热 `T = 1`、`T = 4`（MTP3）与 `--prefill-chunk` 宽度，确保进入 `DecodeGraph` 录制前完成核函数锁定。
  3. **双档位开箱预设**：保留现有 12GB 默认档（`36864 / 3840`），新增 16GB 大池预设档（`DeviceKV = 81920`、进阶 `98304`，`RetrieveTokens = 16384`，`KVDType = rk4v4`，GDN FP32），并在 `scripts/check-release.py` 校验下保持全部脚本语法干净。
- **独立验收判据**：
  - `models/qwen3_5` 绑定与配置单测通过，`python scripts/check-release.py` 全绿。

---

### Task 5：实模合龙、12GB/16GB 显存压测与长程 Agent 验收

- **前置条件**：Task 1–4 合入集成分支。
- **验收矩阵**（严格对齐 [QUALITY_FIDELITY_V1.1.0.md](QUALITY_FIDELITY_V1.1.0.md) 与 [BENCHMARKS.md](BENCHMARKS.md) 口径）：
  1. **短上下文保真（39 题首 token 分布）**：对比 `SCP_3.00bpw`（12GB）与 `SCP_4.00bpw`（16GB）相对 BF16 的 TV 距离及预测翻转数，确认优于现行 `IQ3_XXS` / `Q3_K_XL`。
  2. **显存水位与稳定性**：
     - 12GB 卡（`SCP_3.00bpw` + `39168/6144`）：整卡峰值不超过原日常 `11,240 MiB` 上界，无 CUDA Sysmem 回退；
     - 16GB 卡（`SCP_4.00bpw` + `81920~98304`）：整卡峰值留出安全余量，连续长生成 + MTP3 Graph 重放零 OOM。
  3. **长上下文与真实 Agent 任务**：复测 110K（12 针）、189,954-token 真实代码多轮（24/24 基线）、218K 长文及 `dsh` 压缩后带工具续接回归，全部达标后方可签发正式 Release 二进制。

---

## 5. 参与方式与认领约定

1. 认领任一 Task 前请先在 Issue / 交流群声明对应编号（**Task 1 / Task 2 / Task 3 / Task 4**），避免重复造轮子。
2. 若使用 Coding Agent（Claude Code / Codex / Antigravity 等）辅助开发，请直接将本文对应 Task 小节连同 [`AGENTS.md`](../AGENTS.md) 与 [`op-development.md`](../engine/docs/maintainer/op-development.md) 一并作为上下文喂给 Agent，并在提交 PR 时附上本机实际跑通的 `ctest` 命令输出与环境信息。
3. PR 切勿包含任何模型权重、`runtime/` 日志、私有会话或本地硬编码绝对路径，提交前务必执行 `python scripts/check-release.py` 自检通过。
