# v1.2.0 源码在 RTX 4070 Ti（sm89/Ada）上的干净全量构建与实测

> 社区贡献：非 50 系（sm89 / Ada Lovelace）的完整构建记录与长上下文实测。
> 硬件：RTX 4070 Ti 12GB。构建性质：**干净全量构建**（1030/1030 编译单元全部新建，非增量复用）。

## 1. 结论先行

- v1.2.0 源码可在 sm89 上完成干净全量构建，无需改引擎源码，只动工具链配置。
- 长上下文 decode 掉速问题实测基本解决：57.5K 上下文 decode 37~56 tok/s（对比官方 v0.1.5 sm89 预编译包的 17.5 tok/s，约 2~3 倍），已接近本卡短上下文基线（IQ2_S 约 43 tok/s）。
- 当前瓶颈转为 prefill：57.5K token 首次灌入约 7 分钟（见 §5）。

## 2. 构建环境

| 组件 | 版本 |
|---|---|
| GPU | RTX 4070 Ti 12GB（sm_89） |
| CUDA Toolkit | 13.5 |
| MSVC | VS2026 BuildTools v144（14.51.36231） |
| Windows SDK | 10.0.26100 |
| CMake | 3.31.10（**不能用 4.x**，见 §3） |
| Ninja | 1.13.2 |
| vcpkg | 自定义 triplet `x64-windows-sm89` |

CMake 配置：

```powershell
cmake -S engine -B runtime/build -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_TOOLCHAIN_FILE="$vcpkgRoot/scripts/buildsystems/vcpkg.cmake" `
  -DCMAKE_CUDA_ARCHITECTURES=89 `
  -DVCPKG_MANIFEST_MODE=OFF `
  -DNINFER_SM120_NATIVE=OFF -DNINFER_D3D12_RESIDENCY=ON `
  -DNINFER_MEDIA_NATIVE_PNG=ON -DNINFER_NVCC_SPLIT_COMPILE=2 `
  -DNINFER_BUILD_APPS=ON
cmake --build runtime/build --target ninfer-serve -j 4
```

结果：1030/1030 编译单元全部成功，零错误，产物 `apps/ninfer-serve.exe` + FFmpeg/curl/zlib DLL 自动拷贝。

## 3. 踩坑记录（sm89 / VS2026 特有）

1. **CMake 4.x 与 VS2026 不兼容**：链接时报 LNK1104 kernel32.lib。降级到 CMake 3.31.x 解决。
2. **vcpkg 编译器检测失败**（CMAKE_MT-NOTFOUND、RC Pass 失败）：VS2026 + 新 SDK 的路径探测失效。用 chainload 工具链显式注入 `CMAKE_C_COMPILER` / `CMAKE_MT` / `CMAKE_RC_COMPILER`（含 8.3 短路径规避空格问题）+ `/LIBPATH` 链接参数。FFmpeg 的 configure 还需要通过 triplet 的 `set(ENV{INCLUDE}...)` 把 MSVC/SDK 头文件路径传进 bash 子进程。
3. **运行期缺 `nvcudart_hybrid64.dll`**（启动报 0xC0000135）：CUDA 13.5 的动态 cudart 改名了，系统里没有。解法：`cmake -DCMAKE_CUDA_RUNTIME_LIBRARY=Static` 重新 configure 后只重链（对象不用重编，几分钟），cudart 静态进 exe。另需把 `cublas64_13.dll`、`cublasLt64_13.dll` 从 `CUDA/bin/x64` 拷到 exe 同目录。
4. **tarball 无 .git** 导致 vcpkg manifest 模式解析 baseline 失败：加 `-DVCPKG_MANIFEST_MODE=OFF`（或用 git clone 而非源码包）。

## 4. 实测数据

模型：`Qwen3.8-27B-GSQ-RCO-IQ2S-abliterated.ninfer`（权重 8.93 GiB，2.8s 加载完，3.19 GiB/s）。
启动参数与官方 5070 Ti Laptop 参考一致：`--max-context 65536 --kv-dtype rk4v4 --spec mtp --draft-tokens 4 --host-kv-mib 4096 --prefill-chunk 128 --wddm-evictable-budget --gdn-state-fp16`。

启动概况：host KV pinned 4.00 GiB；KV 容量 65,536 tokens（rk4v4，runtime 2.20 GiB，页 1024/1024）；CUDA Graphs 就绪 6.4s；引擎就绪共 10.3s。

### 4.1 长上下文 decode（核心验证点）

统一口径：57.5K prompt tokens，非流式，看引擎每请求统计行。

| 请求 | prompt | output | prefill | decode | 投机接受率 |
|---|---|---|---|---|---|
| #2（首次灌入） | 57,570 | 137 | 130.5 tok/s | **56.4 tok/s** | 104/150 (69.3%) |
| #3（前缀热） | 57,565 | 256 | 731.8 tok/s | **37.4 tok/s** | 151/424 (35.6%) |
| #4（缓存被挤） | 57,564 | 133 | 188.7 tok/s | **43.8 tok/s** | 83/207 (40.1%) |

对照：同一张卡上官方 v0.1.5 sm89 预编译包，同参数 64K 上下文 decode 为 17.5 tok/s。新构建 **decode 37~56 tok/s，约 2~3 倍**，接近短上下文基线，掉速基本治好。

注：v0.1.5→v1.2.0 本身也包含多项修复，提升是"版本演进 + 本机构建"的综合结果，未做单变量隔离。

### 4.2 生成质量 sanity

短请求（中文提问）回答正确，推理链、顿号列举、a²+b²=c² 符号输出均正常；长填充文本下指令跟随正常（正确忽略 308KB 填充并执行末尾指令）。

## 5. 已知问题与后续

- **prefill 是当前瓶颈**：`--prefill-chunk 128`（沿用 5070 参考参数）下首次灌入 57.5K 需 TTFT 7m21s；前缀缓存热时 731.8 tok/s，缓存被挤后回落 188.7 tok/s（日志 host 占用 74%，为 host KV 页管理开销）。下一步：`--prefill-chunk 1024/2048` + `--fast-prefill-kernel` + `--prefill-cublas` 组合再测。
- 12GB 卡上 64K 上下文 + 4GB host KV pinned 显存吃满，无法再并发大请求，属预期。

## 6. 复现要点（TL;DR）

1. CUDA 13.x + VS2022/2026 x64 工具链 + CMake 3.31 + Ninja + vcpkg。
2. CUDA 架构改 `89`；vcpkg 用 manifest OFF 或 git checkout。
3. VS2026/新 SDK 需 chainload 工具链注入 cl/mt/rc 路径（本文档 §3.2）。
4. CUDA 13.5 动态 cudart 名字变了，直接静态链接最省事（§3.3）。
5. 编译约 1030 个单元，-j 4 单卡机约 1.5~2 小时，全程零错误。
