# EXL3 (SCP / QTIP) + KVMem 引擎集成架构与社区协作任务书（RFC v2）

- **状态**：架构规划与社区协作任务单（RFC v2，已合并源码复核与社区专家评审意见；**尚未合入代码**，当前生产引擎仍为 `v1.2.0` `f9a6b29c…`）
- **目标范围**：在保留 **NInfer + KVMem 分层长上下文 + GDN FP32 + MTP3 + CUDA Graph + Windows 单 `exe` 分发** 的前提下，将 [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) 的 **EXL3 (`mul1` QTIP Trellis + YAQA + SCP)** 算子与权重体系原生接入 NInfer，同步拉升 **12GB 与 16GB 消费级显卡**的质量、吞吐与上下文上限。
- **边界说明**：本文中的 EXL3 KLD/PPL 引用自上游公开评测（**仅衡量同体积下逼近原模型输出分布的压缩效率，不等同于下游任务得分**），张量占比与显存账本基于线上真实 safetensors 头部与 `rk4v4` 实测系数核算，吞吐区间基于 NVIDIA 独显硬件显存带宽（Roofline）与 MTP3 接受率推演，**不代表已完成本机实模验收**。合入前须通过第 4 节全部独立门禁、带宽测试与真实任务基准（GPQA / AIME / Coding / 长文工具闭环）。

---

## 1. 立项背景：为什么要做“EXL3 + KVMem”合体？

### 1.1 压缩效率代差（上游实测对照与指标边界）

在 [`turboderp/Qwen3.8-27B-exl3`](https://huggingface.co/turboderp/Qwen3.8-27B-exl3) 最新的 **`SCP_`（Self-Calibrated Precision + Fractional-K + YAQA 双侧 Hessian 舍入）** 系列中，256 维 QTIP 网格编码（Trellis）配合按层敏感度分配，在每 GiB 权重的分布保真效率上显著优于传统标量/块量化（GGUF K-Quant / I-Quant / NVFP4）。

上游自生成长轨迹评测（118,259 input + 228,608 output tokens，BF16 基线 PPL `1.30736`）：

| 量化方案 | 纯主干+输出头 `\|W_q\|`（不含词表与视觉塔） | Mean KLD（编码失真，越低越好） | Perplexity（越低越好） | 定位对照 |
|---|---:|---:|---:|---|
| GGUF-UD3.1 `IQ2_XS` | ~6.7 GiB | 0.1505 | 1.5342 | 极限压缩参考 |
| GGUF-UD3.1 `Q2_K_XL` | ~8.7 GiB | 0.0737 | 1.4149 | 3-bit 下界参考 |
| **EXL3 `SCP_3.00bpw` (H4)** | **~9.15 GiB** | **0.0291** | **1.3502** | **12GB 档目标底座** |
| GGUF-UD3.1 `IQ4_XS` | ~12.4 GiB | 0.0138 | 1.3242 | 4-bit GGUF 强基线 |
| KQuant `Q4` | ~13.3 GiB | 0.0201 | 1.3347 | 常规 4-bit |
| KQuant `Q5` | ~16.8 GiB | 0.0117 | 1.3231 | 常规 5-bit |
| Unsloth `NVFP4` | ~17.8 GiB | 0.0116 | 1.3238 | Blackwell FP4 参考 |
| **EXL3 `SCP_4.00bpw` (H5)** | **~12.13 GiB** | **0.0077** | **1.3158** | **16GB 档目标底座（分布保真超 Q5）** |
| EXL3 `SCP_5.00bpw` (H6) | ~15.1 GiB | 0.0022 | 1.3096 | 逼近官方 FP8 (`0.0026`) |

> **指标方法论原则**：KLD 与 PPL 仅作为**“每 GiB 权重编码效率与版本选型”**的前置依据；最终面向用户的质量结论必须以 **GPQA / AIME / SWE 代码修复及本仓库 190K/218K 真实 Agent 任务得分相对 BF16 的差值**为准。
>
> **外部 C++ 引擎同构实证（Rulith 参考）**：[`rulith-dev/rulith-inference`](https://github.com/rulith-dev/rulith-inference)（及其 MIT 开源引擎分支 [`rulith-dev/llama.cpp`](https://github.com/rulith-dev/llama.cpp)）已验证将 `turboderp` 的 EXL3 权重 bit-for-bit 装入 C++ 自有二进制容器（[`Qwen3.8-Flash-Next-Rulith-EXL3-GGUF`](https://huggingface.co/Rulith/Qwen3.8-Flash-Next-Rulith-EXL3-GGUF)，自定义类型 ID 256+）的工程可行性——在同机同评测集下，`EXL3 4.05 bpw` 相比体积更大的 `UD-Q4_K_XL`（104.3 GB vs 111.3 GB）不仅 KLD 更低（`0.022` vs `0.024`、代码子集 KLD 低至 `0.004`），带 MTP 写代码吞吐还反超约 **20%**（`70.9` vs `58.8 tok/s`）。这为本项目在 NInfer 自有容器 `.ninfer` v3 中原生承载 EXL3 提供了直接的跨生态实证（可深度复用的底层设计见第 4 节 Task 2 与第 6 节）。

### 1.2 线上 `SCP_` 真实分片体积与半整数位宽（`half_k`）实测分布

直接解析 `turboderp/Qwen3.8-27B-exl3` 线上各分支 safetensors 头部（`v1.6.6` / `v1.6.7`）得到的**完整物理体积与位宽构成**如下：

| 分支 | `text_layers` (主干 64 层) | `lm_head` | `embed_tokens` (BF16) | `visual` (6bpw) | `mtp` | 原始磁盘总计 |
|---|---:|---:|---:|---:|---:|---:|
| `SCP_2.00bpw` | 5.726 GiB | 0.445 GiB (H3) | 2.368 GiB | 0.531 GiB | 0.099 GiB (2b) | 9.168 GiB |
| `SCP_2.20bpw` | 6.291 GiB | 0.445 GiB (H3) | 2.368 GiB | 0.531 GiB | 0.099 GiB (2b) | 9.734 GiB |
| **`SCP_3.00bpw`** | **8.558 GiB** | **0.593 GiB (H4)** | **2.368 GiB** | **0.531 GiB** | **0.198 GiB (4b)** | **12.247 GiB** |
| **`SCP_4.00bpw`** | **11.389 GiB** | **0.741 GiB (H5)** | **2.368 GiB** | **0.531 GiB** | **0.198 GiB (4b)** | **15.227 GiB** |

对主干 400 个 `.trellis` 张量的位宽精确扫描显示，**半整数位宽（`2.5 bpw = h2`, `3.5 bpw = h3`）在 `SCP_` 中占比极高**（移植时若漏掉半整数处理，模型将直接报废）：

- **`SCP_3.00bpw`（半整数占 `41.0%`，164/400）**：主干 `{2.0: 5, 2.5: 64, 3.0: 224, 3.5: 100, 4.0: 7}`，`lm_head` 为 `4.0`（1 个），`mtp` 为 `4.0`（8 个），`visual` 为 `6.0`（164 个）。
- **`SCP_4.00bpw`（半整数占 `15.2%`，61/400）**：主干 `{2.5: 2, 3.0: 3, 3.5: 59, 4.0: 271, 5.0: 65}`，`lm_head` 为 `5.0`（1 个），`mtp` 为 `4.0`（8 个），`visual` 为 `6.0`（164 个）。
- **Qwen3.8-27B 分配特征**：大词表输出头 `lm_head`（4b/5b）与全局注意力 `k_proj / v_proj`（4–5b）显著加码，而耐压缩的 `q_proj` 与部分中前段 MLP 压至 `2.5b / 3.5b` 以释放体积预算。
- **混合/半整数位宽的正向加速效应（社区实测对照）**：参见配套归档的 [AMD Strix Halo 独立实测基准](EXL3_AMD_BENCHMARK_REF.md) §2.1——同为 3.00bpw 三档对比，`SCP_3.00`（5 种位宽、41% 半整数）因自校准显著提升了主干与草稿分布对齐度，投机接受率从全整数 K3 的 **`1.27` 跃升至 `1.87`**，净生成速度反超全整数版 **+13.3%**，证明混合位宽在稠密模型上不仅不是负担，反而能通过拉高 MTP 接受率反向提速。

### 1.3 为什么不直接切 ExLlamaV3，而要保留 NInfer + KVMem 护城河？

1. **KV 架构与显存硬约束**：Qwen3.8-27B 采用 3:1 混合架构（64 层中仅 **16 层 `full_attention`** 存 KV，其余 48 层为固定状态大小的 Gated DeltaNet）。在 4-bit KV（`rk4v4` / `Q4`，`18 KiB/token`）下，满 256K（262,144 tokens）KV 需占用 **4.50 GiB**（不同于传统 64 层全 GQA 模型的数十 GiB，但对 12GB–16GB 单卡依然致命）。ExLlamaV3 的 `CPUPageCache` 仅做跨轮前缀冷缓存，活跃序列须全量驻留 VRAM，导致 **12GB 卡无法跑 256K，16GB 卡无法兼顾 `SCP_4.00bpw` 与 256K**；而 NInfer **KVMem** 将活跃显存池控制在 `0.65 ~ 1.7 GiB`（冷历史存 Host RAM 按需检索回迁）。
2. **省下 1.6 GiB+ 未量化词表显存**：原装 EXL3 中 `embed_tokens` 为 BF16（`2.368 GiB`，单步仅查 1 行却白占显存）。在 NInfer 中将其用 `grouped_mse` 编码为 `Q4`（`0.63 GiB`）或 `Q5`（`0.78 GiB`），立省 **1.59 ~ 1.74 GiB VRAM** 直接补贴给主干权重或 100K 常驻热页池。
3. **保留已验证的精度与采样护栏**：实战中引擎层 bug（如 GDN FP16 累积漂移、思考闭合后惩罚串味、畸形工具外壳、Jinja 模板偏差）造成的损失往往大于量化位宽差异。保留 NInfer 已验收的 **GDN FP32、`AnswerPenaltyScope=answer`、`OverlapPredecessor`、C2.1 锚点与 Windows 单 `exe` 免 Python 分发** 是稳住下限的关键。

---

## 2. 期望达到的目标水平（12GB 与 16GB 同步受益）

由于 `SCP_2.20bpw`、`SCP_3.00bpw` 与 `SCP_4.00bpw` 均采用 `codebook = mul1` 且码率落在 `1.5..6.0 bpw`，**同一份 `ninfer-serve.exe` 二进制**即可同步服务 12GB 与 16GB 用户。

按速度公式 `Decode 吞吐 = 有效带宽 ÷ 每步读取权重字节 × 投机平均接受步数`（`embed` 仅查表不计入带宽大头；注意：**MTP 多行验证接近线性提速依赖 NVIDIA 独显充足的 Tensor Core / INT32 算力使 `T=4` 仍处于 Memory-Bound 区**，该结论不外推至弱 ALU 核显平台），两档目标如下：

| 维度 | 现行 v1.2.0 基线 (12GB) | 现行 16GB 社区常见配置 | **集成后 12GB 期望目标** | **集成后 16GB 期望目标** |
|---|---|---|---|---|
| **代表硬件与峰值带宽** | RTX 5070 Ti Laptop 12GB (672 GB/s) | RTX 5060 Ti 16GB (448 GB/s) | **RTX 5070 Ti Laptop 12GB (672 GB/s)** | **RTX 5060 Ti 16GB (448 GB/s)** |
| **文本+MTP 权重组合** | GSQ-RCO `IQ3_XXS` + MTP | UD3.1 `Q3_K_XL` (+MTP) | **`SCP_3.00bpw` + NInfer `Q4` 词表** *(可选高精 MTP)* | **`SCP_4.00bpw` + NInfer `Q5` 词表** *(可选高精 MTP / 流式词表)* |
| **`.ninfer` 制品总体积** | `10.055 GiB` | `~12.24 GiB` | **`~9.98 GiB`** *(单步读 ~9.35 GiB，比现行小 ~75 MiB)* | **`~13.11 GiB`** *(单步读 ~12.33 GiB；流式词表总重 12.33 GiB)* |
| **编码保真度参考 (KLD)** | 弱于 `Q2_K_XL` (`>0.074`) | 介于 `0.02`–`0.05` 区间 | **`~0.0291`** *(失真腰斩以上)* | **`~0.0077`（分布保真优于 GGUF `Q5` 的 `0.0117`）** |
| **逻辑最大上下文** | 262,144 (256K) | 262,144 (256K) | **262,144 (256K)** | **262,144 (256K)** |
| **GPU 常驻 `DeviceKV` (`rk4v4`)** | 36,864（进阶 39,168） | 36,864 ~ 49,152 | **36,864（进阶 39,168）** | **`81,920 ~ 98,304`** *(流式词表可达 `131K+`)* |
| **检索窗口 `RetrieveTokens`** | 3,840（进阶 6,144） | 3,840 ~ 6,144 | **3,840（进阶 6,144）** | **`16,384 ~ 24,576`** *(前 ~100K 全量驻留免冷检索)* |
| **纯 `T=1` 预期吞吐 (75%–80% 带宽)** | 未单独定标 | ~22–26 tok/s | **~48–53 tok/s** *(对应有效带宽 480–535 GB/s)* | **~26–28 tok/s** *(对应有效带宽 335–360 GB/s)* |
| **MTP3 + Graph 预期吞吐** | 55–76 tok/s | ~45–65 tok/s | **~80–110+ tok/s** *(视接受率与 KVMem 检索占比)* | **~55–75 tok/s** *(高确定性代码段可达 80+ tok/s)* |
| **双路分支 (`kvmem-dual-lane`)** | 12GB 双路受限于模型体积 | 未专项定标 | 可选 **`SCP_2.20bpw` (`~7.47 GiB`)**，省出 ~2.6 GiB 冲击双路 Graph | 可选 **`SCP_3.00bpw` (`~9.98 GiB`)** 跑高规格双路并发 |

---

## 3. 共享前置契约（Task 0 — 开工前接口冻结）

为保证各任务包可以**零冲突并行开发**（人工认领或交由 Coding Agent 独立执行），所有模块统一遵守以下底层数据契约：

1. **开源许可合规**：
   - `turboderp-org/exllamav3` 采用 **MIT License**（`Copyright (c) 2025 Turboderp`），与本仓库 **Apache-2.0** 完全兼容。移植代码须保留原版权头，并在根目录 `NOTICE` 与 `licenses/` 中登记完整 MIT 许可文本（参见 [UPSTREAM_DOWNSTREAM.md](UPSTREAM_DOWNSTREAM.md)）。
2. **半整数位宽（`half_k`）与 `k2` 编码精确规范**（对齐 `exllamav3_ext/quant/bits_k.cuh`）：
   - 对任意 `.trellis` 张量（形状 `[k/16, n/16, tile_u16]`，`dtype = int16/uint16`）：
     - `half_k = (tile_u16 % 16 != 0)`；合法的半整数张量**必须满足 `tile_u16 % 16 == 8` 且 `codebook == mul1`**；
     - 整数部分 `K_int = tile_u16 / 16`（例如 `2.5 bpw` 的 `tile_u16 = 40` → `K_int = 2, half_k = true`；`3.5 bpw` 的 `tile_u16 = 56` → `K_int = 3, half_k = true`）；支持范围严格对应源码：整数 `K_int = 1..8`（本工程裁剪实例化 `2..6`），半整数仅限 `1.5 (h1, k2=3)`、`2.5 (h2, k2=5)`、`3.5 (h3, k2=7)`。**严禁在任何字节长度或步长计算中使用 `16 * K_int` 忽略 `+8` 尾项！**
     - 统一以半比特整数 **`k2 = tile_u16 / 8`（即 `2 * K_int + half_k`）** 作为 `Weight.group` 字段的运行时派发键。
3. **`Weight` 与格式枚举契约**（对齐 [`engine/src/core/weight.h`](../engine/src/core/weight.h)）：
   - 在 `QType` 中新增 `QType::EXL3_MUL1`，新增 `QuantLayout::Exl3Trellis`，直接复用 `Weight` 现有字段：
     - `w.qdata` → `trellis` 平面（`uint16_t`，形状 `[k/16, n/16, tile_u16]`）
     - `w.qhigh` → `suh` 输入缩放/翻转向量（`fp16`，长度 `k`）
     - `w.scales` → `svh` 输出缩放/翻转向量（`fp16`，长度 `n`）
     - `w.group` → `k2`（`tile_u16 / 8`，如 `2.5b=5, 3.0b=6, 3.5b=7, 4.0b=8, 5.0b=10, 6.0b=12`）
4. **旋转隔离与 `BF16` 进出契约**（对齐 [`execution/rotation.h`](../engine/src/models/qwen3_5/execution/rotation.h) 与 [`include/ninfer/ops/linear.h`](../engine/include/ninfer/ops/linear.h)）：
   - 所有 EXL3 权重绑定时 `p.hadamard_signs` **必须置空（`nullptr`）**，避免误触发 NInfer 的 1024 维旋转；128 维 `had_r_128` 封装在 EXL3 算子内部。
   - 外部输入 `x` 为连续 16 字节对齐 `BF16` `[K, T]`（内存布局天然等价于 EXL3 的 row-major `[T, K]`），外部输出 `out` 为 `BF16` `[N, T]`；`BF16 <-> FP16` 转换须融合在输入 `had_r_128` 与输出 epilogue 内，零额外全矩阵显存往返。

---

## 4. 解耦并行任务单（可独立认领 / 可直接交由 Agent 执行）

```text
[Task 0: 冻结上述第 3 节 QType::EXL3_MUL1 / k2 / 三平面约定]
     ├──▶ Task 1: EXL3 CUDA 三级核剥离、BF16 融合与带宽门禁 (独立 CTest 闭环，不碰模型/格式)
     ├──▶ Task 2: .ninfer v3 格式、配置校验与 Overlay 转换器 (独立 CPU 单测闭环，不碰 CUDA)
     ├──▶ Task 3: ops::linear / linear_add 路由与工作区接驳 (按 op-development.md 契约闭环)
     └──▶ Task 4: Qwen3.5 非融合退化与 12G/16G 双档预设     (模型层绑定与配置脚本闭环)
                    │
                    ▼
          Task 5: 12GB + 16GB 实模合龙、MTP 步数寻优与真实任务分验收
```

---

### Task 1：EXL3 纯 CUDA 内核库剥离（含 `int8` 主力核）、`BF16` 融合与带宽门禁

- **适合认领者**：熟悉 CUDA C++ / Tensor Core MMA / `dp4a` / CUDA Graph 的开发者，或配备本地 CUDA 13 + sm120a 环境的强 Coding Agent。
- **职责边界**：**仅限新增独立算子静态库与单算子测试**；严禁修改 `models/`、`kvmem/`、`artifact/`。
- **涉及路径**：
  - 新增目录：`engine/src/ops/exl3_kernels/`
  - 构建挂载：[`engine/src/ops/CMakeLists.txt`](../engine/src/ops/CMakeLists.txt)（参考 `ninfer_nvfp4_non_rdc` 建立静态库 `ninfer_exl3`）
  - 新增测试：`engine/tests/ops/test_exl3_kernels.cpp`
- **实现要求**：
  1. **完整保留 CUDA 三级小 `M` 分派漏斗与跨代架构自动分流（严禁外部按 `T<=8` 硬绑死单一核）**：
     - **第一优先级：`exl3_gemv_int8`（`exl3_gemv_int8.cu` 融合 `dp4a` 核）** —— 这是 **Blackwell (`CC_BLACKWELL` / `sm120a`) 与 Hopper 的真正性能主力**（源码实测在 50 系直到 `K=6` 均比 FP16 核快 7%–19%，且**原生支持整数 `K=2..6` 与半整数 `h1(1.5), h2(2.5), h3(3.5)` 的 `coop` 及 `sq` 非协作变体**）。须同时保留 `Mode 2`（纯 int8 极速模式）与 **`Mode 1`（带残差误差反馈 pass，等效 15–16 bit 激活精度、KLD 与 FP16 持平）** 运行时开关（`NINFER_EXL3_INT8_MODE=1|2|0`），并**按 GPU 计算能力自动设定默认值**：Blackwell (`sm120a`) / Hopper 默认开启，而未来面向 **Ampere (`sm86`，30 系)** 编译时默认关闭（源码实测 3090 上 FP16 已吃满带宽，开启 `int8` 在 `K=2..5` 反而倒慢 6%–29%，详见 [社区对照基准](EXL3_AMD_BENCHMARK_REF.md) §5.1）。
     - **第二优先级：`exl3_gemv`（`exl3_gemv.cu` + `exl3_gemv_half_inst.cu` FP16 `m16n8k16` 核）** —— 注意其 `exl3_gemv_cfg()` 含严格的 `2<=K<=4`、`m<=8`、`k,n % 128 == 0` 及单 wave 共驻限制，不满足时返回 `false` 自动落入下一级。
     - **第三优先级：`exl3_gemm_kernel`（通用多 stage 核）+ `reconstruct` + `cublasGemmEx`** —— `exl3_gemm` 兜底所有被前两级拒绝的小/中 `M` 形状（含 `K=5, 6` fallback）；`T` 较大（如日常 `--prefill-chunk 128`）提供分片 `reconstruct`（限制单次临时显存 ≤ 64 MiB）接 `cublasGemmEx` 的稳健路径。
  2. **剥离 PyTorch 与三处全局静态状态清理（死保 12GB 余量与 Graph 捕获安全）**：
     - 移除全部 `ATen`/`c10` 依赖；仅实例化 `cb=2 (mul1)` 下 `K=2..6` 与 `h1..h3`。
     - 保留每卡 ~4 MiB 的 `locks` 屏障数组；除移除 `exl3_devctx` 静态 16 MiB `ws` 外，**必须完整重构 `exl3_gemv_int8.cu:83-91` 中的三份文件级静态对象**（详见 [社区对照基准](EXL3_AMD_BENCHMARK_REF.md) §8.4）：
       - ① `gemv_ws[MAX_DEVICES]`：改为由 `workspace_bytes(...)` 申报并从 NInfer `WorkspaceArena` 切分，严禁私自常驻显存；
       - ② `gemv_attr_set[MAX_DEVICES]`：改为引擎加载期显式初始化函数一次性设置全部目标核的 `cudaFuncSetAttribute`；
       - ③ `gemv_occ_cache[MAX_DEVICES]`：必须在 warmup 阶段对全部 `(T, K, N)` 组合预查询完毕，运行期及 `cudaStreamCaptureStatusActive` 图捕获期间严格只读（图捕获期触发 occupancy API 会直接导致 Graph 录制失败！）。
  3. **`BF16 <-> FP16` 零额外读写融合**：
     - 输入端改造 `had_hf_r_128_inner`（及 `int8` 核前置读取）：直接读 `__nv_bfloat16* x` → 寄存器 `float` 乘 `suh` + 128 维 FWHT → 写出 `half*` / 量化 `int8`；
     - 输出端 epilogue：`FP32` 累加乘 `svh` 后直接写回 `__nv_bfloat16* out`（同时支持 `beta=0` 覆盖与 `beta=1` 残差累加）。
  4. **CUDA Graph 锁定、路由审计与内置 Trace 开关**：
     - 提供 `exl3_warmup_shape(...)` 在图捕获前完成核选择与 occupancy 缓存；若 Windows WDDM 下 `cudaLaunchCooperativeKernel` 进 `DecodeGraph` 受阻，自动切至 `int8_sq` 或拆分为独立 `had_r_128` + 普通 launch。
     - **路由审计日志与 `EXL3_INT8_GEMV_TRACE=1`**：在 warmup 模式下输出每一种形状 `(N, K, k2, M) -> 命中的具体 kernel 名称`，并保留上游 `EXL3_INT8_GEMV_TRACE=1` 逐次调用 stderr 追踪开关，便于单测与联调时一眼确认每层是否命中预期 `int8` 内核。
- **独立验收判据（数值 + Graph + 带宽硬门禁）**：
  - **数值与 Graph**：使用从 `SCP_3.00bpw` / `SCP_4.00bpw` 导出的真实单层夹具（必测 `k2 = 5(2.5b), 6(3.0b), 7(3.5b), 8(4.0b), 10(5.0b)`），在 `T = 1, 4, 16, 128` 下与 Python `exllamav3` 对齐通过，且 100 次 `cudaGraphLaunch` 稳定无泄漏；
  - **带宽达标门禁（防慢路径漏网）**：单大矩阵层在 `T = 1` 时实测有效显存带宽 **必须 ≥ 显卡理论峰值带宽的 65%（目标 75%+，如 5060 Ti ≥ 291 GB/s、5070 Ti Laptop ≥ 437 GB/s）**；
  - **半整数对比基准**：同维度张量分别在 `3.0 bpw (k2=6)` 与 `3.5 bpw (h3, k2=7)` 下测 `T = 1, 4, 16, 128` 吞吐，确认 CUDA 半整数路径无异常性能塌陷。

---

### Task 2：`.ninfer` v3 格式扩展、严格元数据校验与支持 Overlay/独立 MTP 的转换器

- **适合认领者**：熟悉 Python、`safetensors` 与 C++ 序列化层的开发者或 Coding Agent（**纯 CPU 即可开发与完整单测**）。
- **职责边界**：**仅限 `artifact/`、`core/weight*` 与 `tools/convert/`**；严禁触碰 CUDA 内核代码。
- **涉及路径**：
  - C++ 侧：[`engine/src/core/weight.h`](../engine/src/core/weight.h)、`engine/src/core/weight_view.cpp`、`engine/src/artifact/formats.*`、`engine/src/artifact/layouts.*`、`engine/src/artifact/views.*`
  - Python 侧：`engine/tools/artifact/formats.py`、`engine/tools/artifact/layouts.py`、新增 `engine/tools/convert/exl3_import.py`、`engine/tools/convert/__main__.py`
  - 测试侧：`engine/tests/artifact/`、`engine/tests/convert/`
- **实现要求**：
  1. **C++/Python 双端注册**：实现 `QType::EXL3_MUL1` 与 `QuantLayout::Exl3Trellis` 校验逻辑（`k % 16 == 0`、`n % 128 == 0`、`tile_u16` 合法性及三平面字节精确对齐）。
  2. **严格 `quantization_config` 与 safetensors 完整性校验**：
     - 校验 `config.json` 中 `quant_method == "exl3"`、`codebook == "mul1"`、`version >= 1.6.6`（拒绝 `cb=0/1` 的旧 `.mcg` 码本）；
     - 校验每个 `.trellis` 配套的 `<key>.mul1` (`I32`) 常量值等于 `codebook_mul1_mult` 且不存在 `<key>.mcg`，**并在写入 `.ninfer` 时剥离掉冗余 `.mul1` 标记张量**；
     - 校验 safetensors 文件 `data_offsets` 连续且未超出文件物理末尾（拦截半截下载或陈旧 `model.safetensors.index.json`）；
     - **关于 `suh/svh` 与 `out_scales: "auto"`**：源码已核实 `out_scales: "auto"` 仅为离线编译期记录，线上 `SCP_` 分片均已 1:1 显式存好 `F16` `.suh` 与 `.svh`（部分不加幅度缩放的层其 `.svh` 已在离线生成时写为 `±1.0`）。转换器须优先直读 `F16` `.suh/.svh`，同时兼容旧版 `I16` `.su/.sv` 解包，并在转换日志中明确打印实际读取形态。
  3. **词表 `grouped_mse` 压缩 + `proposal/head` 必改防崩处理 + 独立 MTP 头 + Sidecar Overlay**：
     - 词表 `text/token_embedding` 默认采用 NInfer `grouped_mse` 量化为 `Q4`（`12gb` 预设，`~0.63 GiB`）或 `Q5`（`16gb` 预设，`~0.78 GiB`）；
     - **【必改防崩项】`--proposal` 提案头禁止对 EXL3 `output_head` 直接按行切片**：核查本仓库 [`engine/tools/convert/proposal.py`](../engine/tools/convert/proposal.py)（第 68–79 行）可见，`add_proposal()` 默认对 `text/output_head` 调用 `gather_source(source, ids)` 抽取 131,072 个高频行。由于 EXL3 `trellis` 按 `[k/16, n/16, tile_u16]` 网格分块并带 128 维 Hadamard 耦合，**EXL3 目标头无法直接按行借出子集**（与 Rulith 踩坑结论 *"an EXL3 target cannot lend its head rows"* 完全一致）。`exl3_import.py` 在启用 `--proposal` 时，必须改为从基础 BF16 `lm_head` 源（或在转换期离线将 EXL3 `lm_head` 反量化为临时浮点矩阵）执行 `gather_source`，再用 NInfer `grouped_mse` 独立编码为 `Q4`（`~0.33 GiB`）或 `Q5` 存入 `proposal/head`！
     - **独立高精 MTP 头接口**：支持 `--source mtp=<path>` 单独指定更高位宽或混合精度 MTP 源（例如用 `SCP_5.00/6.00` 的 MTP 头或社区 `@HermiHg` 式混合精度 MTP 头替换默认 4.0b MTP，甚至将敏感 `mtp.fc` 指定为 NInfer `Q8`，仅花几十 MiB 显存拉高投机接受率）；
     - **Sidecar Overlay 机制**：支持 `--overlay <zz-*.safetensors>` 按文件名顺序覆盖同名层张量，无需重下或重建 15GB 分片即可做换头/局部提权实验。
     - **纯 C++ 无 PyTorch 解包交叉参考**：编写 C++ `artifact` 测试夹具或离线 CPU 反量化校验时，除对照 Python `exllamav3` 外，亦可参考 MIT 开源的 [`rulith-dev/llama.cpp`](https://github.com/rulith-dev/llama.cpp) 中剥离了 PyTorch 的纯 C/C++ EXL3 `mul1` 元数据与解码实现。
- **独立验收判据**：
  - Python writer → C++ `ninfer_artifact_materialization_test` 跨语言往返测试全绿（含整数 `k2=8` 与半整数 `k2=5, 7` 用例）；
  - 在 CPU 下成功打包 `SCP_3.00bpw`（`~9.98 GiB`）与 `SCP_4.00bpw`（`~13.11 GiB`）完整 `.ninfer` v3 制品。

---

### Task 3：`ops::linear` 与 `ops::linear_add` 算子语义接驳

- **适合认领者**：熟悉 C++ 算子分发与本仓库 Op 规范的开发者或 Agent。
- **职责边界**：严格遵循 [`op-development.md`](../engine/docs/maintainer/op-development.md) 与 [`include/ninfer/ops/linear.h`](../engine/include/ninfer/ops/linear.h) 契约；仅负责将 `ops::linear` / `ops::linear_add` 路由至 Task 1 接口，不侵入模型调度层。
- **涉及路径**：
  - 新增目录：`engine/src/ops/linear/exl3/`
  - 路由挂载：`engine/src/ops/linear/`、`engine/src/ops/linear_add/`
  - 资格测试：`engine/tests/ops/`（对齐 `ops/op_tester.h` 与 `ops/quantized_weight.h`）
- **实现要求**：
  1. 在 `workspace_bytes(...)` 查询中精确合并 `A_had`、`exl3_gemv_int8` 瞬态缓冲及 `T > 8` 时的分片 `reconstruct` 上界，确保运行期绝不越界 `WorkspaceArena`。
  2. 对 `QType::EXL3_MUL1` 读取 `w.group`（`k2`）分发调用 Task 1 的无残差（`linear`）与带残差（`linear_add`）入口，强校验输入/输出连续性与 16 字节对齐契约。
- **独立验收判据**：
  - `ninfer_tests` 中 EXL3 `linear` / `linear_add` Op 语义资格测试（覆盖整数与半整数 `k2`、多 `T` 宽度、非零 stride 拒绝、workspace 边界、FP64 参考解码对照）全部通过。

---

### Task 4：Qwen3.5/3.8 算子路由退化与 12GB/16GB 部署档位

- **适合认领者**：熟悉 `models/qwen3_5` 执行图与 PowerShell 部署脚本的维护者或 Agent。
- **职责边界**：仅修改模型绑定、图预热与外部配置预设，不改动底层算子数学逻辑。
- **涉及路径**：
  - Python 映射：`engine/tools/convert/qwen3_5.py`
  - C++ 绑定与执行：`engine/src/models/qwen3_5/execution/parameters.cpp`、[`execution/linear.h`](../engine/src/models/qwen3_5/execution/linear.h)、`ffn.cpp`、`attention.cpp`、`gdn.cpp`、`mtp.cpp`
  - 部署预设：`setup.ps1`、`start.ps1`、`scripts/`、`config/`
- **实现要求**：
  1. **非融合安全退化**：参考既有 `qwen3_8_27b_q6` 方案（见 [weight-conversion.md](../engine/docs/weight-conversion.md)），当投影层权重为 `EXL3_MUL1` 时，自动走独立矩阵绑定 + `ops::linear` / `ops::linear_add` + `silu_mul`，跳过 `linear_swiglu`、`attn_input_proj`、`gdn_input_proj` 专用融合核，并确保 `p.hadamard_signs` 为空。
  2. **Graph 预热接入**：在模型加载 warmup 阶段对所有 EXL3 层预热 `T = 1`、`T = 1 + draft_tokens` 与 `--prefill-chunk` 宽度，在进入 `DecodeGraph` 录制前锁死核函数并输出一次路由汇总日志。
  3. **双档位开箱预设**：保留现有 12GB 默认档（`36864 / 3840`、进阶 `39168 / 6144`），新增 16GB 大池预设档（`DeviceKV = 81920`、进阶 `98304`，`RetrieveTokens = 16384`，`KVDType = rk4v4`，GDN FP32）。
- **独立验收判据**：
  - `models/qwen3_5` 绑定与配置单测通过，`python scripts/check-release.py` 全绿。

---

### Task 5：实模合龙、MTP 步数寻优与真实任务分验收

- **前置条件**：Task 1–4 合入集成分支。
- **验收矩阵**（严格对齐 [QUALITY_FIDELITY_V1.1.0.md](QUALITY_FIDELITY_V1.1.0.md) 与 [BENCHMARKS.md](BENCHMARKS.md) 口径，并补齐外部硬核任务分）：
  1. **真实任务能力基准（核心说服力指标）**：
     - 在 12GB（`SCP_3.00bpw`）与 16GB（`SCP_4.00bpw`，对比 `int8 Mode 1` vs `Mode 2`）上评测 **GPQA-Diamond / AIME / LiveCodeBench（或 SWE 修复子集）** 及仓库 39 题首 token TV，记录相对 BF16 与现行 GGUF（`IQ3_XXS` / `Q3_K_XL` / `Q4`）的真实分数差值。
  2. **MTP 投机步数（`--draft-tokens`）与混合精度 MTP 头寻优**：
     - 由于 verify 行数增加会抬升单步延迟（接受率翻倍 ≠ 净速度翻倍），实测对比 `--draft-tokens 2 / 3 / 4` 及高精 MTP 头下的接受率、单步 ms 与净 `tok/s`，定出 12GB/16GB 各自的最优默认步数。
  3. **显存水位与长程 Agent 回归**：
     - 12GB 卡（`SCP_3.00bpw` + `39168/6144`）峰值不超过 `11,240 MiB` 上界；16GB 卡（`SCP_4.00bpw` + `81920~98304`）连续长生成零 OOM；
     - 复测 110K（12 针）、189,954-token 真实代码多轮（24/24 基线）、218K 长文及 `dsh` 压缩后带工具续接回归，全部达标后签发正式 Release。

---

## 5. 二期深度演进储备（借鉴 `rulith-inference` 已验证的工程机制）

在完成上述 Task 1–5 主线合龙后，[`rulith-dev/rulith-inference`](https://github.com/rulith-dev/rulith-inference)（MIT）在实战中已经跑通并给出量化收益的以下 4 项机制，非常适合作为本仓库的二期进阶优化点：

1. **Rank-512 低秩预评分草稿头（替代 131K 行 `proposal/head`，省显存 + 提接受率）**：
   - 现状：NInfer 当前 `proposal/head` 截取 131,072 行（`Q4` 约 `330 MiB`），每步草稿仍需扫半张大词表，且冷僻词可能漏出候选集。
   - 借鉴方案：Rulith（`0.4.6` `lr512-ownhead`）用约 `135 MB` 的 **Rank-512 低秩全词表预评分头**先筛出 Top-512 候选（中英文及未拟合对话下模型真实 Top-1 命中率达 **99.9%–100%**），不仅比传统裁剪头**再省约 `200 MiB` 显存**，而且采样解码接受率与净速度提升 **+3.6% ~ +4.9%**。
2. **流式词表的同队列 Kernel Zero-Copy 读取（彻底归零 `embed_tokens` 显存且不破 Graph）**：
   - 当后续为 16GB 卡冲击定制 `SCP_4.30bpw` 或 `130K+ DeviceKV`、需将 `embed_tokens`（0.63–0.78 GiB）移入锁页系统内存（Pinned Host RAM）按行读取时，不要使用独立异步 `cudaMemcpyAsync`（易引入 `~0.3 ms` DMA 调度延迟及流尾同步竞态），而是借鉴 Rulith `0.6.7/0.6.8` 的做法：**由同一 CUDA Stream 上的轻量级 kernel 直接通过 zero-copy 指针抓取当前 token 行**，天然兼容 `DecodeGraph` 且零同步竞态。
3. **双路并发（`kvmem-dual-lane`）自适应草稿步数与等长对齐**：
   - 在多会话并发解码时，温度采样下接受率低于贪婪解码，且不等长草稿易触发多次验证 pass；借鉴其并发度自适应策略（单路 `draft=3`、双路采样自动收紧为 `draft=2` 并强制同批等长草稿），可直接反哺本仓库 `kvmem-dual-lane` 分支。
4. **面向多子 Agent 的分支点 GDN 状态检查点保留**：
   - NInfer 目前按固定间距（`--long-anchor-spacing 49152`）打长锚点；后续针对 `dsh` 多子任务共享长系统提示词或编辑最后一条用户消息重发的场景，可借鉴在 **System Prompt 末尾与最后一条 User 消息起点** 固定钉住 GDN 循环状态检查点，避免因固定步长淘汰导致重算几千 token。

---

## 6. 参与方式与认领约定

1. 认领任一 Task 前请先在 Issue / 交流群声明对应编号（**Task 1 / Task 2 / Task 3 / Task 4**），避免重复开发。
2. 若使用 Coding Agent（Claude Code / Codex / Antigravity 等）辅助开发，请将本文对应 Task 小节连同 [`AGENTS.md`](../AGENTS.md) 与 [`op-development.md`](../engine/docs/maintainer/op-development.md) 一并作为上下文输入，并在提交 PR 时附上本机实际跑通的 `ctest` 输出、路由日志与带宽测试记录。
3. PR 切勿包含任何模型权重、`runtime/` 日志、私有会话或本地硬编码绝对路径，提交前务必执行 `python scripts/check-release.py` 自检通过。
