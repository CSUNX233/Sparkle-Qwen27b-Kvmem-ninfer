# Qwen3.8-27B EXL3 在 AMD Strix Halo 上的独立实测基准（社区对照归档）

> **归档说明（仓库维护者注）**：本文由项目交流群社区贡献者独立实测并授权自由引用与转载，作为 [EXL3 + KVMem 集成架构与社区协作任务书（RFC）](EXL3_KVMEM_RFC.md) 的跨平台对照证据与算子移植避坑参考。文中原始测试环境、数据与推导均保持原貌；第 7 节关于 Qwen3.8-27B 混合注意力层数的折算差异已在对应章节附编者注说明。

- **版本**：1.1（2026-11-29，据社区 CUDA 侧反馈修订 §5）
- **硬件**：ASUS ROG Flow Z13 GZ302EA / AMD Ryzen AI Max+ 395 / Radeon 8060S (gfx1151)
- **内存**：128 GiB LPDDR5X 统一内存，理论峰值带宽 **256 GB/s**（实测可达功耗上限约 236 GB/s）
- **系统**：Ubuntu 24.04，kernel 7.0.0-44-generic
- **引擎**：kyojin（exllamav3 的 gfx1151 特化分支，ROCm）
- **目的**：为 EXL3 量化的移植工作提供 AMD 侧的独立性能与精度对照数据

---

## 1. 测试的量化档位

| 包 | 体积 | avg bits | head | 位宽分布 | 来源 |
|---|---:|---:|---:|---|---|
| `SCP_3.00bpw`（H4） | 12.25 GiB | 3.00 | 4 | 2 / 2.5 / 3 / 3.5 / 4（**41% 半整数**）| turboderp 2026-11-14 |
| `SC_3.00bpw_H4` | 12.55 GiB | 3.00 | 4 | 2 / 3 / 4 / 5（0% 半整数）| turboderp |
| 普通 `3.00bpw` | 12.87 GiB | 3.00 | 6 | 全部 K3（1 种位宽）| turboderp |
| 27B `Q8_0` GGUF | ~28 GiB | 8 | — | GGUF Q8_0 | unsloth |

**注意**：上表「体积」为 safetensors 总大小，含 embed（BF16，2.368 GiB）与视觉塔。每 token 只查 embed 的 1 行，不参与前向读取。

---

## 2. 速度实测（三场景，贪心/temp=0，ctx 128K-192K，fp16 或 8bit KV）

### 2.1 三个 3.0bpw 档位（同模型、同引擎、同配置）

| 档位 | 投机接受率 | 代码 | JSON | 中文 | **平均** |
|---|---:|---:|---:|---:|---:|
| **`SCP_3.00`** | **1.87** | 26.6 | 27.6 | 24.9 | **26.4 t/s** |
| `SC_3.00_H4` | 1.64 | 25.7 | 25.0 | 21.7 | **24.2 t/s** |
| 普通 `3.00`（全 K3） | 1.27 | 22.2 | 25.2 | 22.5 | **23.3 t/s** |

**结论**：位宽种类越多（5 种 > 4 种 > 1 种）速度反而越快，因为 SC/SCP 的自校准提升了草稿质量与接受率。**混合位宽在稠密模型上不是性能负担。**

### 2.2 与 8bit GGUF 的对照

| 项 | SCP_3.00（kyojin）| Q8_0 GGUF（llama.cpp 系）|
|---|---|---|
| 体积 | 12.25 GiB | ~28 GiB |
| 速度 | 26.4 t/s | 19.0 t/s |
| 思考量 | 更长 | 更短（约 20K+ token）|
| 创作类输出质量（人工评测）| 明显更好 | 略显保守 |

**已排除的混淆变量**：
- `reasoning_effort`：两边都正确响应（low→xhigh 时思考长度 154→41 / 160→42 字符）
- `reasoning-budget`：GGUF 侧只生成 20K+ token，未触及 32K 预算上限

---

## 3. 有效带宽（关键指标）

**定义**：`有效带宽 = 每 forward 读取字节 × (速度 ÷ 投机接受率)`

| 模型 | 每 forward | 速度 | 接受 | forward/s | **有效带宽** | 占峰值(256) |
|---|---:|---:|---:|---:|---:|---:|
| yamz 4.35（MoE 125B）| 4.81 GiB | 47.6 | ~2.0 | 23.8 | **245 GB/s** | **96%** |
| SC 2.68（MoE 125B）| 5.23 GiB | 40.0 | ~2.4 | 16.7 | **224 GB/s** | **88%** |
| 27B 普通 3.00（稠密）| 9.87 GiB | 25.7 | 1.33 | 19.3 | **212 GB/s** | **83%** |
| 27B SCP 3.00（稠密，深草稿）| 9.87 GiB | 22.9 | 1.88 | 12.2 | **150 GB/s** | 58% |

**两条可直接复用的判据：**

1. **MoE + 浅草稿可达 88-96% 峰值**；稠密模型约 80-83%。
2. **深草稿会把瓶颈从带宽转移到 ALU**：接受率从 1.33 提到 1.88，速度反而降 11%（25.7→22.9）。在 ALU 较弱的核显上，投机解码的收益会被 verify 多行的计算成本吃掉。

---

## 4. 四组位宽对照实验

| 实验 | 配置 | 体积 | 速度 | 结论 |
|---|---:|---:|---:|---|
| 基准 | SC 4.18 原版（密集 K8）| 65 GiB | 18.0 | — |
| **实验一** | 共享专家 K8→K6 | 65 GiB | **18.0** | **共享位宽无影响**（0%）|
| **实验二** | 注意力 K8→K6（混合）| 62.4 GiB | **29.0** | **注意力位宽 = +61%** |
| **实验三** | 注意力 K8→K6（纯）| 64.6 GiB | **32.6** | 混合→纯再加 +12% |
| **实验四**（overlay）| SC 2.68 + SC 4.18 注意力（K8）| 45.0 GiB | **16.2** | 反证：K8 注意力让 40 t/s 掉到 16.2 |

**四条结论：**

1. **注意力位宽是唯一决定性的变量**：K6 → 29-33 t/s，K8 → 16-18 t/s。
2. **共享专家位宽几乎无影响**（K4/K6/K8 都一样）。
3. **路由位宽影响有限**（K2.75 → K4-5 约 −18%）。
4. **混合位宽有额外损失**（实验二 vs 实验三：约 −10%），仅出现在注意力的「部分层 8bit、部分 6bit」组合上。

---

## 5. 半整数位宽（h1/h3）：ROCm 与 CUDA 情况相反

### 5.0 重要前提（据社区反馈修订）

**本节的 ROCm 结论不能外推到 CUDA。两侧的 int8 GEMV 默认状态完全相反：**

```c
// exllamav3/exllamav3_ext/quant/exl3_gemv_int8.cu:33-45
// ROCm: default OFF (0) — the HIP port (gfx1151) is opt-in until measured on more parts;
//       set EXL3_INT8_GEMV=1 or 2 explicitly to enable it.
#if defined(USE_ROCM)
    _exl3_gemv_int8_mode = e ? atoi(e) : 0;      // ROCm 默认 0（关闭）
#else
    _exl3_gemv_int8_mode = e ? atoi(e) : 2;      // CUDA 默认 2（开启，融合 dp4a int8）
#endif
```

**并且 ROCm 侧对半整数有显式排除：**

```cuda
// exl3_gemv.cu:1610   int8 路径的前置条件
if (!half_k && mul1 && exl3_gemv_int8_enabled()) { ... }
//          ^^^^^^^ 半整数直接不进 int8 路径

// exl3_gemv.cu:1402-1405  通用 GEMV 对半整数的额外限制
if (half_k) {
#if defined(USE_ROCM)
    if (K < 1 || K > 3 || cb != 2) return false;   // 只接受 K1-K3 且必须 mul1
```

**结论：在 ROCm/gfx1151 上，半整数位宽**
1. 默认不走 int8 GEMV（因为 int8 本身默认关闭）
2. 即使开启 int8，也会被 `!half_k` 排除，退回通用 GEMV

### 5.1 CUDA 侧（据社区反馈，未在本机验证）

社区反馈指出，CUDA 侧完整实例化了 `h1(1.5) / h2(2.5) / h3(3.5)` 以及 `k1..k8` 的 coop 与 sq（非协作）内核，
且 int8 GEMV 在 Blackwell（sm120a）上是默认的性能路径。作者源码注释支持这一点：

```cuda
// exl3_gemv_int8.cu:53-71（原文）
// Ampere is DRAM-bound from K = 6 up (3090: int8 -29/-22/-9/-6% at K=2/3/4/5, then
// -11..-26% on wide shapes at K=6); Ada is marginal at K=6 (4090: -0..+7%, residual mode loses)
// and keeps the conservative gate. Hopper's fp16 kernel is per-SM INT-throughput-bound at K = 6
// (H200, issue #242: +26/+57% per call, +16% e2e), and Blackwell measures the same way (5090:
// +7..+19% at K=6 across shapes, fp16 kernel at only ~65-78% of DRAM peak; K=7/8 are flat).
```

**由此得出三条对移植工作的关键判断：**

| 平台 | int8 相对 fp16 GEMV | 说明 |
|---|---|---|
| Ampere（3090）| **K=2/3/4/5 时慢 6-29%**；K=6 起宽 shape 也慢 | fp16 已 DRAM-bound，int8 无收益 |
| Ada（4090）| K=6 时 −0 ~ +7% | 边际 |
| Hopper（H200）| K=6 时**快 16%**（单次调用 +26/+57%）| fp16 受每 SM 整数吞吐限制 |
| **Blackwell（5090）** | **K=6 时快 7-19%** | **fp16 只能吃 65-78% DRAM 峰值** |

**因此「低位宽一定快」不成立，「int8 一定快」也不成立 —— 取决于架构与 K。**

### 5.2 本机（ROCm）实测

| 版本 | 半整数占比（每 token 字节）| 速度 | 接受率 |
|---|---:|---:|---:|
| SCP_3.00 | **36.0%** | **26.4 t/s** | 1.87 |
| SC_3.00_H4 | **0%** | 24.2 t/s | 1.64 |

**本机结论：半整数位宽没有可测的负面性能影响（全整数版本反而慢 8%，原因是接受率低）。**

**推理链：**

```text
关掉 int8 路径的整体代价只有 10.4%（38.2 → 34.6 t/s）
→ 通用 fp16 路径仅比 int8 慢约 9%
→ 半整数只占 11% 的每 token 字节
→ 拖累约 1%（可忽略）
```

**这与 5.1 节的 CUDA 数据互补：**
- **CUDA/Blackwell**：fp16 路径受 INT 吞吐限制，int8 有 7-19% 优势 → 半整数若能走 int8 就有价值
- **ROCm/gfx1151**：int8 默认关闭且排除半整数，但 fp16 路径效率尚可（差异仅 9%）→ 半整数代价小

### 5.3 半整数位宽的内部编号（实现要点）

```cuda
// exl3_gemv.cu:767（原文）
// k2 = 2 * K: 2 -> K1, 4 -> K2, 5 -> K2.5, 6 -> K3, 8 -> K4, 10 -> K5, 12 -> K6
```

**两套编号体系：**

| 体系 | 用途 | 对应关系 |
|---|---|---|
| `k2 = 2K` | tile 单位（源码内部）| 3 / 5 / 7 分别对应 1.5 / 2.5 / 3.5 bpw |
| `h1 / h2 / h3` | 半整数档位序号 | 第 1/2/3 个半整数 = 1.5 / 2.5 / 3.5 bpw |

**tile last-dim = `16*floor(K) + 8`（不是 `16*K`），且必须配 `mul1` 码本（cb=2）。**

---

## 6. 降低位宽的边界

| bpw | 每 forward | 速度 | 相对 8bit |
|---|---:|---:|---:|
| 8.0（Q8 GGUF）| 21.8 GB | 20.0 t/s | 基准 |
| 3.0（SCP）| 10.6 GB | 26.4 t/s | **+32%** |

**字节减少 51%，速度只提升 29%。**

**原因**：3.0bpw 时已吃到 83% 峰值带宽，接近饱和点。**在更宽的显存带宽下（N 卡 760-1800 GB/s），降位宽才是线性的。**

参考社区数据：
- RTX 5090（1.8 TB/s）6bit → 90+ t/s
- RTX 3080 20GB（760 GB/s）4bpw → 80-100 t/s（用户报告）
- 本机（256 GB/s）3bpw → 26 t/s

---

## 7. 27B 稠密模型的 KV 成本（与 KVMem 的相关性）

```text
27B（全 GQA 参考）：64 层 × 4 KV 头 × 256 维 × 2(K+V) × 2 字节 = 256 KiB/token
```

| 上下文 | fp16 | 8bit |
|---|---:|---:|
| 128K | 32.0 GiB | 16.0 GiB |
| 256K | 64.0 GiB | 32.0 GiB |
| 1M | 256 GiB | 128 GiB |

**这是 27B 在 12-16GB 显存上必须用分层/稀疏 KV 检索的根本原因** —— 全驻留不可行。

对照（供参考）：
- Flash-Next 125B（12 层 × 2 KV 头）：24 KiB/token（全 GQA 27B 的 1/10）
- DeepSeek-V4.1（MLA，仅 4 层存 KV）：4.5 KiB/token（全 GQA 27B 的 1/57）

> **编者注（Qwen3.8-27B 实际层构成修正）**：`Qwen3.8-27B` 采用 `full_attention_interval = 4` 的 3:1 混合架构（64 层中仅 **16 层**为存 KV 的全局注意力，其余 48 层为固定状态体积的 Gated DeltaNet），因此其实际 KV 体积为上表全 GQA 公式的 **1/4**：FP16 下为 **`64 KiB/token`（256K = 16.0 GiB）**，本仓库 `rk4v4`（4-bit 级）下为 **`18 KiB/token`（256K = 4.50 GiB）**。即便如此，4.50 GiB 在 12GB–16GB 单卡上仍会严重挤压高精主干权重空间，因此结论一致——必须结合 **KVMem 分层检索** 才能同时保住高码率主干与 256K 容量。

---

## 8. 工具与可复现性

### 8.1 Sidecar Overlay（用于逐层替换实验）

exllamav3 的 loader 按文件名排序加载 safetensors，后面的覆盖前面的：

```python
# exllamav3/loader/safetensors.py
new_tensor_files = sorted(glob.glob(os.path.join(directory, "*.safetensors")))
# 注释原文："deterministic: a later file overrides (zz-ablit-* overlays)"
```

**命名优先级**：`model-*` < `mtp-*` < `zz-*`

**实测效率**：

| 实验 | 重建分片 | Overlay |
|---|---|---|
| 替换注意力张量（960 个，2.58 GiB）| 62 GiB / 20 分钟 | **2.58 GiB / 2 分钟** |
| 替换 lm_head | 6.45 GiB / 12 分钟 | 455 MB / 1 分钟 |

启动日志会打印 `!! Replaced N tensors from <dir>`。

### 8.2 测速脚本

三场景（代码 400 tok / JSON 250 tok / 中文散文 300 tok），客户端流式计 token，避免轮询服务端指标。

### 8.3 重要：生成期间不要轮询缓存统计

kyojin 的 `/metrics` 会调用 `get_cache_stats()` 遍历 page table，源码注释指出存在「worker 线程在遍历中修改页表」的竞争。实测触发过 10,054 字符的重复死循环输出。**生成期间只查 `/health`。**

---

### 8.4 int8 GEMV 的静态显存池（移植时最易漏的坑）

**如果移植 int8 GEMV 路径，注意它在 CUDA 文件作用域内自建了三份静态对象：**

```cpp
// exllamav3/exllamav3_ext/quant/exl3_gemv_int8.cu:83-91
struct GemvInt8Workspace
{
    int* ws = nullptr;
    size_t ws_ints = 0;
};

static GemvInt8Workspace gemv_ws[MAX_DEVICES];                        // ① int8 专用激活 workspace
static std::set<void*> gemv_attr_set[MAX_DEVICES];                    // ② 已设置属性的指针记录
static std::map<std::pair<void*, size_t>, int> gemv_occ_cache[MAX_DEVICES];  // ③ 占用率查询缓存
```

**对移植工作的三个影响：**

| 静态对象 | 风险 |
|---|---|
| ① `gemv_ws` | **独立的第三份激活缓冲**（除 `A_had` 与 `exl3_devctx` 的 ws 之外），在 12GB 卡上属于隐藏显存开销 |
| ② `gemv_attr_set` | 记录对哪些指针调用过 `cudaFuncSetAttribute`，生命周期不受控 |
| ③ `gemv_occ_cache` | 按 `(指针, 大小)` 缓存 occupancy 查询结果 —— **若在 `cudaStreamCaptureStatusActive` 期间触发查询会导致 Graph 捕获失败** |

**建议的移植做法：**

1. `gemv_ws` 改为由 `workspace_bytes(...)` 申报、由调用方传入，并在 warmup 阶段一次性分配（避免运行期分配进 Graph 捕获）。
2. `gemv_attr_set` 改为显式初始化函数的一部分（在加载期一次性设置所有将用到的 kernel 属性）。
3. `gemv_occ_cache` 改为在 warmup 阶段对 `(T, K, N)` 组合预热完毕，运行期只读。

**另外注意：`EXL3_INT8_GEMV_TRACE=1` 可以打印每次走 int8 路径的调用（stderr 一行一次），可用于验证某个层/K/M 组合是否真的进了 int8 内核。**

---

## 9. 局限声明

1. **平台差异**：全部数据来自 AMD gfx1151（ROCm），不能直接外推到 NVIDIA。注意力位宽的 −50% 惩罚主要来自 ROCm 侧 8bit 密集层 kernel 的带宽效率（21-26 GB/s，对比 K6 的 35-36），CUDA 侧应有不同。
2. **作者侧数据**：turboderp 在 strix-halo 文档中记录了「2.05bpw 只有 25.7 t/s，而 3.05bpw 是 44.1」（K=2 的 trellis tile 效率差），同为 AMD 平台。
3. **质量评测为主观**：第 2.2 节的输出质量对比来自人工判断，非标准 benchmark。客观分数请引用上游 GPQA/AIME/KLD 数据。
4. **单次运行**：除三场景重复测试外，多数配置为单次测量，未做多次取平均与方差分析。

---

## 10. 供移植工作参考的要点

| 要点 | 依据 |
|---|---|
| 半整数位宽的 trellis 维度为 `16*floor(K)+8`，且必须配 `mul1`（cb=2）| 源码 `exl3_gemv.cu:1567-1572` |
| 稠密模型上「混合位宽」不构成性能负担 | 第 2.1 节三档对照 |
| 投机解码在稠密模型上的收益取决于 ALU 能力，不是带宽 | 第 3 节（接受 1.88 反而慢于 1.33）|
| 半整数位宽在 **ROCm** 上无显著性能损失；**CUDA 侧相反**（int8 默认开且是 Blackwell 王牌）| 第 5 节 |
| 判断 kernel 是否健康应看「有效带宽占峰值比例」，83-96% 为良好 | 第 3 节 |
| 12-16GB 显存跑 27B 必须解决 KV（无法全驻留）| 第 7 节 |

---

**许可**：本数据可自由引用与转载。
**联系方式**：通过 [RFC](EXL3_KVMEM_RFC.md) 的 Issue 或交流群。

---

## 附：数据来源对照（便于核对）

本文所有数字来自同一台机器的连续实测，原始记录共 51 章：

| 本文小节 | 原始章节 | 实验方式 |
|---|---|---|
| 2.1 三个 3.0bpw 档位 | §49 | 三个包顺序加载，同一 bench 脚本（代码/JSON/中文）|
| 2.2 与 Q8 GGUF 对照 | §51 | 两服务端并行，同提示、同 effort |
| 3 有效带宽 | §43 / §50 | 由每 forward 字节与实测速度反算 |
| 4 四组位宽对照 | §24 / §43 / §48 | 实验一/二/三为「重建分片」，实验四为「overlay」|
| 4 实验四（overlay）| §48 | 960 个注意力张量 → `zz-attn-k8.safetensors` |
| 5 半整数结论 | §47 / §49 | 分数/整数包对照 + int8 开关对照 |
| 6 降低位宽边界 | §49 / §50 | 27B Q8 vs 3bpw；社区对照数据 |
| 7 KV 成本 | §44 | 由 config.json 的层数/KV头数/head_dim 计算 |
| 8.1 Overlay 机制 | §47 | 源码 `loader/safetensors.py:440-466` |
| 8.3 轮询风险 | §7 / §45 | 源码 `cache.py` 注释 + 实测触发 |

**源码引用位置**（exllamav3，用于核对）：

| 内容 | 位置 |
|---|---|
| int8 GEMV 的 ROCm/CUDA 默认值差异 | `quant/exl3_gemv_int8.cu:33-45` |
| 各架构 int8 vs fp16 实测（Ampere/Ada/Hopper/Blackwell）| `quant/exl3_gemv_int8.cu:53-71` |
| int8 静态 workspace 池（`gemv_ws` / `gemv_attr_set` / `gemv_occ_cache`）| `quant/exl3_gemv_int8.cu:83-91` |
| 半整数被排除出 int8 路径 | `quant/exl3_gemv.cu:1610` |
| 通用 GEMV 的半整数门（ROCm: K1-K3 且 cb=2）| `quant/exl3_gemv.cu:1402-1405` |
| 半整数编号 `k2 = 2K` | `quant/exl3_gemv.cu:767` |

- **测量方式**：三场景（代码/JSON/中文），客户端流式计 token
- **测试时间**：2026-11-27 至 11-29
- **GPU 功耗状态**：默认 `auto`（未锁频；锁频 2900 MHz 时 SC 2.68 为 40 t/s，未锁时为 32-33 t/s）
