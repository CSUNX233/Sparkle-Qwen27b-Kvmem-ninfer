# v1.3.0：EXL3 (`SCP_3.00bpw`) SM120 原生集成与 12GB 优化

本版将 [`turboderp/Qwen3.8-27B-exl3`](https://huggingface.co/turboderp/Qwen3.8-27B-exl3) 的 **EXL3 (`mul1` QTIP Trellis + 半整数位宽 `SCP_`)** 算子与 `.ninfer` v3 原生集成至 NInfer + KVMem 架构，并针对 **Windows WDDM 12GB 显卡（RTX 5070 Ti Laptop 12GB）** 补充显存与 prefill 调度优化。既有 GSQ-RCO IQ3_XXS 与 v1.2.0 修复继续保留。

## 主要变化

- **EXL3 原生 CUDA 算子与 SM120 调优**：支持 `SCP_2.20bpw`、`SCP_3.00bpw`、`SCP_4.00bpw` 等含半整数（`2.5 / 3.5 bpw`）的混合位宽 Trellis 权重，启用 `NINFER_EXL3_INT8_MODE=2` 与 MTP4 (`--draft-tokens 4`)，并附带 `exl3_12gb` / `exl3_16gb` 词表量化转换 recipe（将 BF16 `embed_tokens` 分别压缩为 `Q4` / `Q5`）。
- **12GB WDDM 显存释放（`--wddm-evictable-budget` + `--embedding-host`）**：将词表检索留在 Host 端，并在 Windows WDDM 下启用可逐出权重预算，在 RTX 5070 Ti Laptop 12GB 上可把活跃页池提升至 **`DeviceKV=49152` + `rk8v4`**（`SinkTokens=14336`、`RecentTokens=26624`、`RetrieveTokens=6144`），单机实测运行显存 `11,512–11,516 MiB`、剩余余量 `429–433 MiB`。
- **Prefill 分块优化（`--prefill-chunk 512`）**：原默认 `chunk=128` 落在 `exl3_gemm` 反量化阈值（`256`）以下。调至 `512` 后大矩阵乘法稳定走 cuBLAS BF16 Tensor Core：同模型同 `28,870`-token 提示词的 prefill 速度从 **`529.0 tok/s`（TTFT `54.6s`）提升到 `704.1 tok/s`（TTFT `41.1s`，+33.1%）**。
- **启动器预设更新（`12gb-exl3`）**：`start.ps1` 支持 `KVDType=rk8v4`、`PrefillChunk` 与 `PostThinkingSampler` 配置；[12GB EXL3 预设](../config/preset-12gb-exl3.json) 默认启用 `49152` `rk8v4`、`PrefillChunk=512`、`WddmEvictableBudget=true`、`EmbeddingHost=true`、`DraftTokens=4`、`PostThinkingSampler="temp=0.25,top_p=0.9,presence=0.4"`（保守回退可选 `36864` / `rk4v4` / `chunk 128`）。

## 实测数据与验证边界（RTX 5070 Ti Laptop 12GB）

> 以下均为本机实测数据，不代表不同显卡/驱动组合的无条件保证，也不等同于满 256K 端到端全量压力验收。

| 检查项 | 参数 / 条件 | 实测结果 |
|---|---|---|
| **Prefill A/B（`28,870` tokens）** | `chunk 128`（默认 `thresh=256`，`exl3_gemm`） | `529.0 tok/s`，TTFT `54.6s`，显存 `11,402 MiB`（`543 MiB free`） |
| **Prefill A/B（`28,870` tokens）** | `chunk 256`（cuBLAS） | `598.4 tok/s`，TTFT `48.3s`，显存 `11,468 MiB`（`477 MiB free`） |
| **Prefill A/B（`28,870` tokens）** | **`chunk 512`（cuBLAS）** | **`704.1 tok/s`（+33.1%），TTFT `41.1s`，显存 `11,514 MiB`（`431 MiB free`）** |
| **12GB E2E（含 CPU BF16 视觉）** | `DeviceKV=49152` `rk8v4`，`chunk 512`，`--vision-cpu --vision-max-merged 256` | 运行显存 `11,512–11,516 MiB`（`429–433 MiB free`）；短文本解码 **`102.6 tok/s`**；视觉测试 **`77.9 tok/s`**；dsh 端口 `3080` 就绪 |
| **目标硬件** | Windows x64 / CUDA 13 驱动 | `sm120a` 附件仅适用于 RTX 50 系；RTX 30/40 系请按 [编译说明](BUILD.md) 自建 |

## 下载与回退

- [v1.3.0 引擎附件](https://github.com/CSUNX233/Sparkle-Qwen27b-Kvmem-ninfer/releases/download/v1.3.0/ninfer-5070ti-win-x64-sm120a-v1.3.0.zip)：含 `ninfer-serve.exe`（仅引擎，不含权重、Node 或 dsh）。
- 附件 ZIP SHA-256：`08db8c7cbebf03d856b5347d18151e22f7e82aac3e0984d670e474c929cd1a5f`。
- 引擎 `ninfer-serve.exe` SHA-256：`8aed9bf81880e2e59dc27d3aa014ecb3f04eda50ec1ee0172fe80ac8f0387f0a`。
- 模型下载与 EXL3 `.ninfer` 转换命令见 [模型来源与转换](MODELS.md)。
- 若 12GB 环境存在额外桌面/独显占用导致分配紧张，可先将 `DeviceKV` 降至 `36864`（`SinkTokens=12288`、`RecentTokens=19456`、`RetrieveTokens=3840`）、`KVDType` 切回 `rk4v4` 或 `PrefillChunk=128`。
- 上一版回退见 [v1.2.0 说明](RELEASE_V1.2.0.md) 与 [v1.2.0 Release](https://github.com/CSUNX233/Sparkle-Qwen27b-Kvmem-ninfer/releases/tag/v1.2.0)。
