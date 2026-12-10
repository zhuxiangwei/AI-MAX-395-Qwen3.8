# AI-MAX-395-Qwen3.8 — Qwen3.8 本地推理部署工程

AMD Ryzen AI Max+ 395（Strix Halo）128 GB 统一内存推理机上的 **Qwen3.8-27B Q8 推理底座**（llama.cpp 同机还常驻 Qwen4-35B-A3B，见 §2.4；长上下文 Hy4-Flash 见姊妹仓库 [AI-MAX-395-Hy4-flash](https://github.com/zhuxiangwei/AI-MAX-395-Hy4-flash)）：

| 后端 | 引擎 | 模型 | 端口 |
|------|------|------|------|
| **Qwen3.8-27B Q8**（Dense VLM） | llama.cpp v1.1.1（`build-hip714-v1.1.1`，HIP/gfx1151） | Qwen3.8-27B-UD-Q8_K_XL（30 GB）+ MTP Q4 sidecar + mmproj BF16（889 M） | 8080 |
| **Qwen4-35B-A3B BF16**（MoE，同引擎） | llama.cpp v1.1.1 | Qwen4-35B-A3B-BF16（三分片）+ 独立 MTP + mmproj BF16 | 8080 |

仓库内容：**推理服务（systemd unit + 启动器 + 配置）、模型部署要点、实测性能基线**。视频生成线（MiniMax H3 / FastH3）见姊妹仓库 [AI-MAX-395-MiniMax-H3](https://github.com/zhuxiangwei/AI-MAX-395-MiniMax-H3)。

> 已脱敏的公开副本：密钥为占位符，路径为示例。各后端与视频线共用统一内存/GTT，**互斥**，同一时刻只跑一个；切换需重启整机才能彻底归还 GTT（切换前 GTT 48.5 GiB / 可用 20.4 GiB，重启后 GTT 1.3 GiB / 可用 121.3 GiB）。

**占位符约定**：

| 占位符 | 替换为 |
|--------|--------|
| `/home/user` | 实际部署用户的主目录（systemd **user** unit 里也可用 `%h`） |
| `LLAMA_API_KEY` 环境变量 | 自行生成的随机密钥，如 `export LLAMA_API_KEY=$(openssl rand -hex 16)` |
| `CHANGE_ME_TO_A_RANDOM_SECRET` | Strata 配置里的 `api_key`，换成随机密钥 |

---

## 1. 部署前提（推理底座）

- **APU**：AMD Ryzen AI Max+ 395 w/ Radeon 8060S（**gfx1151**），16C/32T；128 GB LPDDR5X 统一内存（CPU/GPU 共享），推理可用约 124 GB
- **GTT 124 GB**，GRUB 内核参数：
  `amd_iommu=off amdgpu.gttsize=126976 processor.max_cstate=1 ttm.pages_limit=32505856 ttm.page_pool_size=32505856 amdgpu.no_system_mem_limit=1`
- **ROCm 7.14**（`/opt/rocm/core-7.14`）

⚠️ **`ttm.pages_limit` 必须与 `amdgpu.gttsize` 对齐**（页数 = GiB × 262144）：pages_limit 与 GTT 不一致会卡住 GTT，令 27B 无法落位；上面参数已是配平值。

---

## 2. Qwen3.8-27B Q8 · llama.cpp

### 2.1 部署终态

| 项 | 值 |
|---|---|
| 模型 | `Qwen3.8-27B-UD-Q8_K_XL`（30 G）Dense 27B，原生 VLM + Thinking |
| 引擎 | llama.cpp **v1.1.1**（`build-hip714-v1.1.1`）+ ROCm 7.14 |
| 服务 | `llama-router.service` → `llama-router.sh`（router `--host 0.0.0.0` :8080，`--models-max 1`），模型参数在 `router-preset.ini`；内网 `http://192.168.x.x:8080/v1` 与公网 `https://dashenzhiyan.com/v1` 双入口 |
| MTP sidecar | `spec-type = draft-mtp` + `mtp-Qwen3.8-27B-Q4_0.gguf`（1.3 G）+ `spec-draft-n-max 3` + `spec-draft-ngl 99` |
| ctx / 预算 | **262144** / `reasoning-budget 32768`（防思考跑飞；llama.cpp 默认 -1 无限制），`reasoning-effort xhigh` |
| KV cache | `cache-ram = 0` + `cache-idle-slots = 0` + `kv-unified = 0` + `slot-prompt-similarity 0.8` + `parallel 1` + `flash-attn = auto`。**会话内前缀复用走 slot 内 KV，不依赖 cache-ram** |
| 采样 | temp 1.0 / top_p 0.95 / top_k 20 / min_p 0 / presence-penalty 0.0（官方推荐值） |
| 思考 | reasoning on / effort **xhigh** · `chat-template-kwargs {"preserve_thinking":true}` |
| 视觉 | ✅ 图片 + 视频；`mmproj-Qwen3.8-27B-BF16.gguf`（889 M，来自 `unsloth/Qwen3.8-27B-GGUF`），preset 显式 `mmproj` 行 |
| 目录 | `~/models/` 下**按引擎分目录**：GGUF 全平铺在 `~/models/llamacpp/`（主权重 + MTP sidecar + mmproj）。`models-dir` 里任何额外 GGUF 都会被注册成独立模型 |

⚠️ **`kv-unified = 1` 会触发** `Flash Attention over K/V rows not supported, set to disabled` 警告（gfx1151 上无收益），生产固定 0。

⚠️ **`cache-ram` 保持 0**：早期把 48 GiB 主存划作 prompt cache 的做法已被证伪——真正起作用的是 llama.cpp slot 内 KV 前缀复用（`slot-prompt-similarity 0.8`），不依赖 `cache-ram`。`cache-idle-slots` 在 `cache-ram=0` 时被引擎自动禁用，显式设 0 只为消日志噪音。

> ⚠️ v1.1.1 用 `--no-cache-idle-slots` CLI 显式关闭；`LD_LIBRARY_PATH` 必须含 `/opt/rocm/core-7.14/lib` 与构建 `bin/`（脚本已带）。
>
> 📝 `MTMD_VIDEO` 默认启用，视频输入（抽帧喂 mmproj）依赖 PATH 中的 ffmpeg 8.0.1；文本/图片推理不依赖。图片默认编码约 376 tok；grounding/OCR 需显式传 `--image-min-tokens 1024`（router 模式 preset 白名单外，需走 CLI）。

### 2.2 实测性能（8 天生产，2,376 任务，含 MTPQ4 sidecar）

| ctx 段 | n | prefill 中位 | TG 中位 | MTP 接受 |
|---|---:|---:|---:|---:|
| 0-32k | 100 | 293.9 | 16.60 | 0.64 |
| 32-64k | 461 | 226.7 | 15.74 | 0.65 |
| 64-96k | 466 | 175.8 | 14.46 | 0.63 |
| 96-128k | 482 | 144.7 | 13.77 | 0.65 |
| 128-160k | 526 | 122.7 | 12.80 | 0.65 |
| 160-192k | 543 | 106.4 | 11.89 | 0.67 |
| 192-224k | 480 | 93.4 | 11.34 | 0.65 |
| 224-262k | 27 | 89.7 | 10.49 | 0.61 |

**总量**：2,376 任务 · ctx 中位 **134,916** / 峰值 235,939 · prefill 中位 **139.3** t/s（增量中位仅 1.2k token，固定开销占比高）· **TG 中位 13.23** t/s · MTP 接受 **0.65**。TG 随 ctx 衰减 **−37%**（16.60→10.49，稠密物理极限）。

### 2.3 长会话稳定性（19 小时生产，546 任务）

一次连续 19 小时 15 分钟的多轮 agent 长会话（ctx 峰值 224,217，为 262144 上限的 85.5%）：

| 指标 | 值 |
|---|---|
| 任务 / 生成 token | 546 / 498,289 |
| TG 中位 | 14.19 t/s |
| ctx 中位 / 峰值 | 129,026 / 224,217 |
| draft acceptance 中位 | 0.67 |
| LCP 前缀命中 | 541 次，相似度中位 **0.998**，<0.8 为 0 |
| 冷读（≥5k tok） | 11 次（2%），合计 540 s prefill |
| truncated / graph reallocs | **0 / 0** |

TG 随上下文衰减 18.35（0–20K）→ 11.90（200K+），约 −35%，属 KV 带宽受限的正常衰减，无断崖。

### 2.4 同引擎的 Qwen4-35B-A3B（MoE 主力）

同一 `llama-router` 共用两套 preset，按需加载其一（`--models-max 1`）：

| 项 | 值 |
|---|---|
| 模型 | `Qwen4-35B-A3B-BF16`，MoE 35B 总参 / 每 token 激活 3B，512K 上下文（Q8 档已下线） |
| 权重 | 三分片（第三片含 engram 表）+ 独立 MTP 3.6 G，`load-mode none` + `lazy-mode on` + `override-tensor per_layer_token_embd=CPU` |
| ctx / 预算 | **524288（512K，本机限用）** / `reasoning-budget 262144` |
| 草稿 | `draft-mtp` + n-max 2 + 独立 MTP sidecar 3.6 G |
| 实测 | TG 28.2（0–50K）→13.8（448K），衰减 −51%；327 任务零截断；MTP 0.69–0.77 稳定 |

模型 id 严格校验：preset 段名 = `/v1/models` 返回的 `id`，27B 传 `Qwen3.8-27B-UD-Q8_K_XL`，35B 传 `Qwen4-35B-A3B-BF16`（短别名）或段名 `Qwen4-35B-A3B-BF16-00001-of-00003`，传错报 `model_not_found`。

## 3. 采样与思考模式（模型配置）

| 模型 | 官方思考模式采样 |
|------|------------------|
| Qwen3.8-27B | `temp=1.0 / top_p=0.95 / top_k=20 / min_p=0 / pp=0.0` |

- `reasoning = on` 注入 `enable_thinking`；`reasoning_effort` 仅 Qwen3.8 模板原生支持（xhigh/medium/low，默认 xhigh）；Strata 侧把 `none` 映射为 `enable_thinking=false`。
- ⚠️ **preserve 变量名陷阱**：llama.cpp 的 `--reasoning-preserve` 注入 `preserve_reasoning`，但 Qwen 模板读 **`preserve_thinking`** → 必须用 `--chat-template-kwargs {"preserve_thinking": true}`。
- **别关 `preserve_thinking`**：关掉会让 xhigh 退化成 medium 的表现且更费 token，同时破坏前缀缓存。切 effort 会改 system prompt 开头 → 整条 prefix cache 失效。27B 维持 `xhigh`。
- **模型命名**：27B 无别名，传 `Qwen3.8-27B-UD-Q8_K_XL`；35B 除段名外配有短别名 `Qwen4-35B-A3B-BF16`（返回 id 仍为段名，见 §2.4）。`/v1/models` 返回的 `id` = preset 段名，llama.cpp 侧严格校验。

---

## 4. 引擎构建（ROCm / gfx1151）

### 4.1 llama.cpp

Vulkan vs ROCm 对比（27B Dense 长上下文）：192K 总耗时 Vulkan 116 分钟 vs **ROCm 28 分钟（4.1×）**，短上下文 prefill ROCm 快 1.2-1.8× ⇒ 只维护 HIP 构建。

**升级流程（固定）：先 pull 到官方主线，再 checkout 到 release tag，最后才编译。**

```bash
cd ~/llama.cpp
git -c http.version=HTTP/1.1 pull --ff-only --depth=1
git -c http.version=HTTP/1.1 fetch --depth=1 origin tag v1.1.1
git checkout --detach v1.1.1

export ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm
cmake -B build-hip714-v1.1.1 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_RPC=OFF \
  -DGPU_TARGETS=gfx1151 \
  -DGGML_HIP_GRAPHS=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON \
  -DGGML_HIP_RCCL=OFF -DGGML_HIP_EXPORT_METRICS=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_IS_DEV=OFF
cmake --build build-hip714-v1.1.1 -j16
```

- ⚠️ **不要**下载 tarball 覆盖工作区再造本地 commit：commit sha 会与官方分叉并嵌进版本串。切换源码后**必须重新 cmake configure** 再增量编译。
- ⚠️ `LLAMA_BUILD_IS_DEV` 默认 ON → 版本串带 `-dev`；判版本看 `llama-server --version`。
- ⚠️ **删/换构建目录前必须先重启服务**（运行中进程靠 inode 存活，下一次 spawn 必败）。
- 以最新 release tag 为准，不追 main；编到版本化目录名；改 preset 前先看 release notes（`mlock=1` 与 `load-mode` 的语义变更会导致重启循环，按当前版本的 release notes 取值）。
- 运行时 env：`ROCBLAS_USE_HIPBLASLT=1`，`LD_LIBRARY_PATH` 含 `/opt/rocm/core-7.14/lib` 与构建 `bin/` 目录（启动脚本已带）。

## 5. 服务安装与文件清单

unit 为 **user** 级（装到 `~/.config/systemd/user/`），脚本装到 `~/scripts/`，preset 在 `~/models/llamacpp/`：

| 文件 | 部署位置 | 用途 |
|------|---------|------|
| `llama-router.service` / `llama-router.sh` / `router-preset.ini` | `~/.config/systemd/user/` / `~/scripts/` / `~/models/llamacpp/` | 27B Q8 + 35B BF16 后端 |
| `rocm-wait-devices.sh` | `~/scripts/` | 服务 ExecStartPre：开机后 `/dev/kfd`、`/dev/dri/renderD*` 由 udev 延迟数秒创建，user 级 systemd 不支持 device unit，显式轮询兜底 |

```bash
systemctl --user daemon-reload
systemctl --user start llama-router.service
curl -s http://127.0.0.1:8080/v1/models                  # 本机：401 = 活着
curl -s http://192.168.x.x:8080/v1/models             # 局域网：401 = 活着
curl -s https://dashenzhiyan.com/v1/models              # 公网隧道：401 = 活着
```

⚠️ 生产上 `llama-router.service` 不一定常驻 enabled/active：切换脚本 `qie_ai` 决定四个服务（llama-router / strata-hy4 / strata-inkling / comfyui）中哪个在跑，同一时刻最多一个。日志在 `~/logs/llama/router.log*`（daily 轮转，**时间戳是进程相对时间**）。

模型权重不入库（体积原因）：27B UD-Q8_K_XL 从 ModelScope / hf-mirror.com 获取，另需 mmproj（BF16）与 MTP Q4_0 草稿文件；35B 为 BF16 三分片 + mmproj BF16。

---

## 6. 已知问题

- **客户端读流断连**：WiFi + 1 Mbps 公网隧道偶发拥塞时，长任务生成中客户端读流被掐断，服务端报 `http client error: Failed to read connection` 并 `stop: cancel task`。非引擎崩溃；根治手段是给推理机插网线。19 小时长会话中发生 5 次，均落在 n_gen 3500+ 的长生成中。
- **Inkling 160K+ 冷读极慢**（Strata 侧，见姊妹仓库）：本机 convcache 磁盘缓存不可用，前缀失效后从 token 0 重读；长文档超过 130K 优先切 35B。

---

*硬件：AMD Ryzen AI Max+ 395 · 128 GB 统一内存（GTT 124G）· ROCm 7.14 · llama.cpp v1.1.1 + Qwen3.8-27B UD-Q8_K_XL（mmproj BF16）/ Qwen4-35B-A3B BF16*
