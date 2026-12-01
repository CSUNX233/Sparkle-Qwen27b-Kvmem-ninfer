# EXL3 + KVMem Task 5（16GB 档位）实模验收记录（2026-12-01）

本文记录 [EXL3_KVMEM_RFC.md](EXL3_KVMEM_RFC.md) Task 5 中已完成的首阶段（**16GB / 16GB-extended 档位**，`Qwen3.8-27B EXL3 SCP_4.00bpw`）实模工程测量、MTP 步数与预填充块长寻优、长上下文 Host-KV 跨池召回及质量保真对照。脱敏汇总数据保存在 [`benchmarks/evidence/exl3-task5-16gb/verification.json`](../benchmarks/evidence/exl3-task5-16gb/verification.json)。

## 1. 测试环境与口径

| 项目 | 实际配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 3080 20GB（Ampere `sm_86`，68 SM，760 GB/s 峰值带宽） |
| 系统 | Windows x64（WDDM） |
| 模型 | `Qwen3.8-27B EXL3 SCP_4.00bpw`（`mul1`，`text+mtp`，`q6_g64_fp16` embedding，13.3 GiB 载荷：522 个 EXL3 对象涵盖 `k2=5,6,7,8,10` + 96 FP32 + 312 BF16） |
| 16GB 生产档 | `MaxContext=262144`，`DeviceKV=81920`，`Sink=12288`，`Recent=51200`，`Retrieve=16384`，`HostKV=7168 MiB`，`rk4v4`，GDN FP32，`OverlapPredecessor=true` |
| 16GB 进阶档 | `DeviceKV=98304`，`Sink=16384`，`Recent=63488`，`Retrieve=16384`，`HostKV=7168 MiB`，`rk4v4`，GDN FP32，`PrefillChunk=256` |

## 2. `NINFER_EXL3_INT8_MODE` 与 MTP 投机步数寻优

### 2.1 官方 `benchmarks/run.py --mode short`（写作 768 tok × 2 + 代码 1024 tok × 2，`temp=0, seed=1234, reasoning=none, chunk=128`）

| 配置 | `int8_mode` | `draft` | 写作均速 (tok/s) | 代码均速 (tok/s) | 汇总解码 (tok/s) | 写作/代码接受率 | 整卡峰值 (MiB) |
|---|---:|---:|---:|---:|---:|---|---:|
| `mode1_mtp_off` | 1 | 0 | 37.61 | 37.51 | 37.59 | — | 15,319 |
| `mode1_mtp2` | 1 | 2 | 60.73 | 70.84 | 66.19 (+76.1%) | 62.3% / 80.1% | 15,743 |
| `mode0_mtp3` | 0 | 3 | 64.10 | 84.47 | 74.43 | 49.5% / 75.4% | 15,745 |
| **`mode1_mtp3`（推荐默认）** | **1** | **3** | **64.08** | **84.47** | **74.41 (+97.9%)** | **49.5% / 75.6%** | **15,743** |
| `mode2_mtp3` | 2 | 3 | 64.53 | 84.53 | 74.70 | 49.8% / 75.1% | 15,743 |
| `mode1_mtp4` | 1 | 4 | 62.98 | **86.66** | 74.72 | 40.9% / 64.7% | 15,743 |
| `mode1_mtp5` | 1 | 5 | 61.10 | 85.95 | 73.28 | 34.1% / 55.2% | 15,743 |

关键工程发现：
- **MTP 最优默认步数确认为 `draft=3`**：写作达到峰值（`64.08 tok/s`），代码达 `84.47 tok/s`，相对无 MTP 提速 **+97.9%**；`draft=4` 虽在代码上略高 `+2.6%`（`86.66 tok/s`），但写作略降 `-1.7%`；`draft=5` 写作与代码双双回落。
- **MTP3 下三档 `int8_mode` 逐字一致**：`prose-0`（3,902 字符）与 `code-0`（4,714 字符）在 `mode=0 / 1 / 2` 下 **100% 逐字符相同**。
- **EXL3 CUDA Graph 实际占用 `104.0 MiB`**：因非融合投影增加节点数，超过旧版 `start.ps1` 硬编码的 `64 MiB` 告警线。现已在 `start.ps1` 新增可选配置 `CudaGraphAllowanceMiB`（默认仍为 `64` 兼容旧 GGUF；EXL3 16GB 示例设为 `128`，12GB 示例设为 `112`），消除启动告警。

### 2.2 纯 `M=1`（关闭 MTP）下 `int8_mode 0 / 1 / 2` 实测（RTX 3080 `sm_86`）

| `NINFER_EXL3_INT8_MODE` | 核路径 | 解码速率 (tok/s) | 相对 `mode=0` |
|---|---|---:|---:|
| `0`（禁用） | FP16 Tensor Core coop | 32.02 | 基准 |
| **`1`（残差 INT8，推荐）** | `exl3_gemv_int8_sq_*_res` | **38.24** | **+19.4%** |
| `2`（纯 INT8 dp4a） | `exl3_gemv_int8_sq_*` | **42.38** | **+32.4%**（整模有效带宽 ≈ 564 GB/s ≈ 74.2% HBM 峰值） |

### 2.3 `--prefill-chunk` 预填充加速曲线（4,423 tokens 输入，16GB 预设 + MTP3）

| `--prefill-chunk` | 预填充速率 (tok/s) | 预填充耗时 | 相对 `128` 倍率 | 解码速率 (tok/s) | 整卡显存峰值 (MiB) |
|---:|---:|---:|---:|---:|---:|
| `128` | 423.53 | 10.44 s | 1.00× | 74.60 | 15,743 |
| `256` | 583.29 | 7.58 s | 1.38× | 73.76 | 15,765 (+22) |
| **`512`（16GB 推荐）** | **802.94** | **5.51 s** | **1.90×** | **74.52** | **15,825 (+82)** |

由于 EXL3 Tier 4 预填充每块仅重建一次 BF16 权重瓦片，将 16GB 档 `PrefillChunk` 由 `128` 提升至 `512` 仅增加 **+82 MiB** 显存，即可获得 **1.90× 预填充提速**。

## 3. 长上下文、跨池 Host-KV 召回与 Agent 工具回归

以下全部在 `16gb` 生产档（`DeviceKV=81920`, `Retrieve=16384`, `rk4v4`, GDN FP32, `MTP3`, `int8_mode=1`, `chunk=512`, `CudaGraphAllowanceMiB=128`）上运行，**服务端全程 `0` 条 WARN / `0` 条 ERROR**：

| 测试场景 | 上下文规模 | 关键结果 | 速度 / TTFT | 整卡显存峰值 |
|---|---|---|---|---:|
| `benchmarks/run.py --mode long` | `62,002` tok | 冷/暖 + 3/3 验证码精确召回 | 冷 prefill **731.3 tok/s**（84.8s）；暖 TTFT **200 ms**；召回 TTFT 643 ms / 83.2 tok/s | 15,827 MiB |
| `benchmarks/run.py --mode agent` | `62,346 → 85,256` tok（跨越 `81,920` DeviceKV 进入 Host 分页） | 连续生成 22,528 tok + `read_file` 工具调用 + 4 轮连续 **4/4** 验证码全中 | 工具调用命中 `84,873/84,925`（TTFT 969 ms）；追问 TTFT **406–459 ms** | **15,827 MiB**（零泄漏） |
| 92.5K 强制 Host 驱逐中段针 | `92,460` tok（中段针位于 ~32.4K，严格驱逐至 Host RAM） | `PREFIX=ALPHA-7731` + `MIDDLE=BETA-4412` **2/2 全中** | prefill **667.0 tok/s**；decode **81.0 tok/s** | 15,825 MiB |
| `longctx_recall_probe.py` 114K 冷/暖 | **`114,086` tok**（Zone 2 位于 `41,834` tok，严格驻留 Host RAM） | 冷 **`4/4`** + 暖（命中 `114,081/114,086`）**`4/4`** | 冷 190.8s；暖 **14.8s** | **15,825 MiB** |
| 12 针顺序召回 | `94,368` tok（> `81,920` DeviceKV） | **`12/12` 全中** | prefill **661.3 tok/s**；decode **81.3 tok/s** | 15,825 MiB |
| **`16gb-extended` 大池档** | `DeviceKV=98,304`, `chunk=256` | `short` 写作 63.23 / 代码 83.58 tok/s，`0` 告警 | 9.05s 就绪，runtime `2.14 GiB` | **16,061 MiB**（15.68 GiB） |

## 4. 质量保真与硬核任务对照

### 4.1 40 题短上下文首 token 分布保真（`temp=0, reasoning=none, --first-token-logprobs, top_logprobs=20`）

对照口径与 [QUALITY_FIDELITY_V1.1.0.md](QUALITY_FIDELITY_V1.1.0.md) 一致，以同权重 `EXL3 + BF16 KV + GDN32` 为参考基线：

| 配置 | 正确 | 相对 BF16-KV 均值 TV | 最大 TV | 预测翻转 |
|---|---:|---:|---:|---:|
| `EXL3 + BF16 KV + GDN32`（基线） | 36/40 | 0.000000 | 0.000000 | 0 |
| `EXL3 + RK4V4 + GDN32` (`int8_mode=0`) | 36/40 | 0.007380 | 0.071828 | **0** |
| `EXL3 + RK4V4 + GDN32` (`int8_mode=1`) | 36/40 | **0.007242** | 0.071836 | **0** |
| **`EXL3 + RK4V4 + GDN32 + MTP3` (`int8_mode=1`)** | **36/40** | **0.007242** | **0.071836** | **0** |

`MTP3` 与关闭 MTP 的首 token 分布完全重合到小数点后 6 位，证实投机验证零偏差。

### 4.2 15 题硬核能力验证集（`xhigh` 思考，`temp=0, seed=1234`）

| 臂 | 竞赛数学 (AIME 风格) | 研究生 STEM (GPQA 风格) | 算法编程 (Python 实跑单测) | 总计 |
|---|---:|---:|---:|---:|
| `16gb` 生产档 (`mode=1 + MTP3 + chunk=512`) | **5/5**（71.9–84.1 tok/s） | **5/5**（68.5–76.9 tok/s） | **4/5**（`lcb_3` 思考耗尽 4096 额度） | **14/15** |
| 纯 `M=1` `int8_mode=1`（残差，~37.4 tok/s） | **5/5** | **5/5** | — | **10/10** |
| 纯 `M=1` `int8_mode=2`（纯 dp4a，~41.7 tok/s） | **5/5** | **5/5** | — | **10/10** |

另验证日常生产 `xhigh` 下 `12347*891 = 11001177` 与 `read_file` 结构化工具调用 (`GPU-STATE-7392`) 均 100% 通过。

## 5. 尚未验证与发布边界

本轮验收严格聚焦单台 RTX 3080 20GB（`sm_86`）上的 `SCP_4.00bpw`（16GB / 16GB-extended 档位），以下 Task 5 剩余项仍待在对应硬件与权重上补齐后签发正式 Release：
1. **12GB 档位实测**：`SCP_3.00bpw`（`12gb` 预设 `q4_g64_fp16` embedding + `39168 / 6144`）在 12GB 显存卡上峰值 `≤ 11,240 MiB` 水位验收；
2. **Blackwell (`sm_120a`) 实测**：RTX 5060 Ti 16GB / RTX 5070 Ti Laptop 12GB 上 `int8_mode=1` vs `mode=2` 吞吐与显存复核；
3. **全量外部硬核基准与超长回归**：完整 GPQA-Diamond / AIME / LiveCodeBench 评测集、189,954-token 真实代码多轮（24/24 基线）、218K 长文及 `dsh` 压缩后带工具续接回归。
