# AI-MAX-395-Qwen3.8 — Qwen3.8-27B Q8 本地推理部署工程

AMD Ryzen AI Max+ 395（Strix Halo）128 GB 统一内存推理机上的 **Qwen3.8-27B-UD-Q8_K_XL 推理底座**（llama.cpp v1.2.0，原生 VLM + Thinking）。与同 router 的 [Qwen4-35B-A3B](https://github.com/zhuxiangwei/AI-MAX-395-Qwen4-35B-A3B) BF16 档按需加载其一（`--models-max 1`）。姊妹仓库：主仓 [AI-MAX-395](https://github.com/zhuxiangwei/AI-MAX-395)、[Inkling2mini](https://github.com/zhuxiangwei/AI-MAX-395-Inkling2mini)、[Mistral-5-Nano](https://github.com/zhuxiangwei/AI-MAX-395-Mistral-5-Nano)、[Muse-Glimmer-1.5-30B](https://github.com/zhuxiangwei/AI-MAX-395-Muse-Glimmer-1.5-30B)、[Hy4.1-flash](https://github.com/zhuxiangwei/AI-MAX-395-Hy4.1-flash)、[MiniMax-H3](https://github.com/zhuxiangwei/AI-MAX-395-MiniMax-H3)。

仓库内容：**部署终态、模型参数、实测性能基线、构建/安装要点与脱敏配置副本**。生产 preset 与启动脚本真源在推理机（`~/models/llamacpp/router-preset.ini`、`~/scripts/llama-router.sh`），`router-preset.ini` 含本段与 Qwen4-BF16 段；本仓库保留脱敏副本。

> 2026-12-27 已同步：`router-preset.ini`（27B + Qwen4-BF16 两段，llama.cpp **v1.2.0** / budget **65536** / `cache-ram 32768` + `cache-idle-slots 1`）与 `llama-router.sh`（BINDIR `build-hip714-1.2.0`，`LLAMA_API_KEY` 环境变量注入）均已更新为当前副本；路径占位 `/home/user`，无真实凭据。

**占位符约定**：

| 占位符 | 替换为 |
|--------|--------|
| `/home/user` | 实际部署用户的主目录（systemd **user** unit 里也可用 `%h`） |
| `LLAMA_API_KEY` | 自行生成的随机密钥（环境变量注入 `llama-router.sh`，勿硬编码入库） |

---

## 1. 部署前提

- **APU**：AMD Ryzen AI Max+ 395 w/ Radeon 8060S（**gfx1151**），16C/32T；128 GB LPDDR5X 统一内存（CPU/GPU 共享），推理可用约 124 GB
- **GTT 124 GB**，GRUB 内核参数：
  `amd_iommu=off amdgpu.gttsize=126976 processor.max_cstate=1 ttm.pages_limit=32505856 ttm.page_pool_size=32505856 amdgpu.no_system_mem_limit=1`
- **ROCm 7.14.1**（`/opt/rocm/core-7.14`）
- **互斥**：llamacpp / comfyui / strata inkling / mistral / glimmer / hy4 / qwen4 共 7 个 target 共用同一块统一内存/GTT，**同一时刻只跑一个**；切换走 `qie_ai llamacpp`，需**整机重启**（引导约 27 s）

⚠️ **`ttm.pages_limit` 必须与 `amdgpu.gttsize` 对齐**（页数 = GiB × 262144）；不一致会卡住 GTT、令 27B 无法落位。

---

## 2. Qwen3.8-27B-UD-Q8_K_XL · llama.cpp v1.2.0

### 2.1 部署终态

| 项 | 值 |
|---|---|
| 模型 id | `Qwen3.8-27B-UD-Q8_K_XL`（模型 id = preset 段名，传错报 `model_not_found`） |
| 权重 | `Qwen3.8-27B-UD-Q8_K_XL` **30 G**，Dense 27B，原生 VLM + Thinking |
| 引擎 | llama.cpp **v1.2.0**（`build-hip714-1.2.0`）+ ROCm 7.14.1 |
| 服务 / 切换 | `llama-router.service` → `llama-router.sh`（与 Qwen4-BF16 共用 router，`--models-max 1`，按需加载其一），`0.0.0.0:8080`；`qie_ai llamacpp` |
| ctx / 预算 | **262144** / `reasoning-budget 65536`（回答保底 32768；客户端 `max_tokens 98304`）；`reasoning-effort xhigh` |
| 采样 | temp 1.0 / top_p 0.95 / top_k 20 / min_p 0 / presence-penalty 0.0（Qwen 官方 thinking 值），思考开启 |
| 草稿 | MTP sidecar `mtp-Qwen3.8-27B-Q4_0.gguf` **1.3 G** + `spec-type draft-mtp` + `spec-draft-n-max 3` + `spec-draft-ngl 99` |
| KV / 缓存 | `cache-ram 32768` + `cache-idle-slots 1` + `kv-unified 0` + `slot-prompt-similarity 0.8` + `parallel 1` + `flash-attn auto`；`chat-template-kwargs {"preserve_thinking": true}` |
| 视觉 | ✅ 图片 + 视频；`mmproj-Qwen3.8-27B-BF16.gguf`（889 M，来源 `unsloth/Qwen3.8-27B-GGUF`），preset 显式 `mmproj` 行；视频抽帧依赖 PATH 中 ffmpeg 8.0.1 |
| 目录 | GGUF 全平铺在 `~/models/llamacpp/`（主权重 + MTP sidecar + mmproj）；另 `drafts/` 存 DFlash2 对比权重（Q4_K_M 1.1 G + Q8_0 2.0 G） |

关键约束与坑：

- ⚠️ **`kv-unified = 1` 会触发** `Flash Attention over K/V rows not supported, set to disabled` 警告（gfx1151 上无收益），生产固定 **0**。
- ⚠️ **`cache-ram` 不是 0**：早期“把 48 GiB 主存划作 prompt cache”被证伪后一度关到 0，但当前生产是 **`cache-ram 32768` + `cache-idle-slots 1`**：空闲 slot 的 KV 存入 Host RAM prompt cache，会话内前缀复用仍走 slot 内 KV；LCP 前缀命中率 **93–97%**，prefill 增量 token 中位 118–458，冷读（≥5k tok）占比 3.6–12.8%，零截断零 error。
- 图片默认编码约 376 tok；grounding/OCR 需显式传 `--image-min-tokens 1024`（在 router preset 白名单外，需走 CLI）。
- 各服务 enabled/active 状态不固定，由 `qie_ai` 切换；`llama-router` 在 `qie_ai llamacpp` 时才会 enabled。

### 2.2 实测性能

**大样本（8 天生产，2,376 任务，含 MTP Q4 sidecar）**：

| 指标 | 值 |
|---|---|
| 任务 / TG 中位 | 2,376 / **13.23 t/s** |
| ctx 中位 / 峰值 | 134,916 / 235,939 |
| prefill 中位 | 139.3 t/s（增量中位仅 1.2K token，固定开销占比高） |
| MTP 接受率 | **0.65** |
| TG 衰减 | 16.60 → 10.49（**−37%**，Dense 27B 带宽极限），每档衰减见下表 |

**16K 上下文分档（12-10 起全量 460 请求 / 420,399 tokens）**：加权 TG **13.88 t/s**，prompt 中位 73,638 / 最大 222,543，首 token 响应中位 3.3 s，整请求响应中位 27.8 s，内存 52.3–58.2 GB，截断 0。

| prompt 档 | 加权 TG | 首 token 中位 / 最大 |
|---|---:|---|
| 0–16K | 18.20 | 1.8 / 25 s |
| 16–32K | 16.77 | 3.3 / 77 s |
| 32–48K | 16.82 | 3.6 / 108 s |
| 48–64K | 16.42 | 2.2 / 49 s |
| 64–80K | 15.18 | 3.0 / 74 s |
| 80–96K | 14.29 | 5.1 / 92 s |
| 96–112K | 12.92 | 3.9 / 66 s |
| 112–128K | 13.04 | 3.0 / 554 s |
| 128–144K | 13.19 | 1.5 / 660 s |
| 144–160K | 12.11 | 3.2 / 48 s |
| 160–176K | 11.43 | 3.1 / 54 s |
| 176–192K | 11.92 | 27.5 / 68 s |
| 192–208K | 10.64 | 6.7 / 22 s |
| 208–224K | 11.51 | 12.6 / 30 s |

（64K 以下 15.2–18.2，96K 后 10.6–13.2；176K 起样本 4–9 条。全档 0–16K 18.20 → 192–208K 10.64，−42%。）

**单会话 19 小时 15 分钟（546 任务 / 498,289 tokens）**：ctx 峰值 224,217（262144 的 85.5%），TG 中位 14.19，ctx 中位 129,026，draft acceptance 0.67，LCP 命中 541 次、相似度中位 **0.998**，冷读（≥5k tok）11 次（2%）共 540 s prefill，truncated / graph reallocs **0 / 0**。TG 随上下文 18.35（0–20K）→ 11.90（200K+），约 −35%。

**单轮长文档（同一 213,373 字符文件，冷启动）**：实际 prompt 121,209，PP **235.1 t/s** / TTFT **515.9 s** / TG **13.1**。

**12-28 同提示词横评补充**（391 字 + 同图 1778×789，完整计时样本 68 条 / 95,979 tokens / 152.6 min）：忙时内存 **59.6 GB**（峰值 62.8）、首请求冷读填充 **394.9 t/s**（8,651 / 21.9 s）、纯解码 **17.3**（首请求）/ **12.4**（整轮加权）、MTP 接受率 66.6%；零取消零截断。

**选型定位**：视觉/控制基线；上下文内前缀复用极高（LCP 0.998），适合长多轮但吞吐较低；长文档冷读不如 Inkling、高上下文大窗口不如 Qwen4（1M）。旧 `cache-ram 0` 口径已作废；2,376 任务 / 13.23 t/s 为沿用的大样本统计，v1.2.0 升级后的完整生产基线待补。

---

## 3. 构建与升级（v1.2.0）

```bash
cd ~/llama.cpp
git reset --hard
git -c http.version=HTTP/1.1 fetch --depth=1 origin tag v1.2.0
git checkout --detach v1.2.0

export ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm
cmake -B build-hip714-1.2.0 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_RPC=OFF \
  -DGPU_TARGETS=gfx1151 \
  -DGGML_HIP_GRAPHS=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON \
  -DGGML_HIP_RCCL=OFF -DGGML_HIP_EXPORT_METRICS=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_IS_DEV=OFF
cmake --build build-hip714-1.2.0 -j16
```

- 升级流程固定：pull 主线 → checkout release tag → **切换源码后重新 cmake configure** → 独立目录编译；不要下载 tarball 覆盖工作区伪造 commit sha。
- ⚠️ 删/换构建目录前必须先重启服务（运行中进程靠 inode 存活，下一次 spawn 必败）。
- 运行时 env：`ROCBLAS_USE_HIPBLASLT=1`，`LD_LIBRARY_PATH` 含 `/opt/rocm/core-7.14/lib` 与构建 `bin/`。

---

## 4. 安装与文件清单

| 文件 | 部署位置 | 用途 |
|------|---------|------|
| `llama-router.service` | `~/.config/systemd/user/llama-router.service` | user 级服务 unit；`LimitMEMLOCK=infinity`，`Restart=on-failure` |
| `llama-router.sh` | `~/scripts/llama-router.sh` | 启动 `llama-server`（router 模式，`--models-dir ~/models/llamacpp`，`--models-max 1`）；当前生产 `BINDIR=~/llama.cpp/build-hip714-1.2.0/bin`、`APIKEY` 从环境变量 `LLAMA_API_KEY` 注入 |
| `router-preset.ini` | `~/models/llamacpp/router-preset.ini` | 2 段：本 27B 段 + `Qwen4-35B-A3B-BF16-00001-of-00003` 段（已同步为 v1.2.0 当前值，脱敏副本） |
| `rocm-wait-devices.sh` | `~/scripts/rocm-wait-devices.sh` | ExecStartPre：等待 `/dev/kfd`、`/dev/dri/renderD*` |

```bash
# 推荐：在 WSL 用 qie_ai llamacpp 切换（改自启 + 重启）；不要直接 restart 抢占
curl -s http://127.0.0.1:8080/v1/models    # 401 = 活着
```

客户端模型名 `Qwen3.8-27B-UD-Q8_K_XL`（或 `lan-llm/Qwen3.8-27B-UD-Q8_K_XL`）；切换后同 router 的 Qwen4-BF16 需换模型名，传错报 `model_not_found`。日志：`~/logs/llama/router.log`。

---

*硬件：AMD Ryzen AI Max+ 395 · 128 GB 统一内存（GTT 124G）· ROCm 7.14.1 · llama.cpp v1.2.0（build-hip714-1.2.0）· Qwen3.8-27B-UD-Q8_K_XL @ 256K + MTP Q4_0 + mmproj BF16*
