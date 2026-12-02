# AI-MAX-395-Qwen3.8 — Qwen3.8 本地推理部署工程

AMD Ryzen AI Max+ 395（Strix Halo）128 GB 统一内存推理机上的 **Qwen3.8-27B 推理底座**（长上下文后端是 Hy4-Flash SQ-128，见姊妹仓库 [AI-MAX-395-Hy4-flash](https://github.com/zhuxiangwei/AI-MAX-395-Hy4-flash)）：

| 后端 | 引擎 | 模型 | 端口 |
|------|------|------|------|
| **Qwen3.8-27B Q8**（Dense VLM） | llama.cpp v1.0.0（HIP/gfx1151） | Qwen3.8-27B-UD-Q8_K_XL（30 GB）+ MTPQ4 草稿 | 8080 |

仓库内容：**推理服务（systemd unit + 启动器 + 配置）、模型部署要点、实测性能基线**。视频生成线（MiniMax H3 / FastH3）见姊妹仓库 [AI-MAX-395-MiniMax-H3](https://github.com/zhuxiangwei/AI-MAX-395-MiniMax-H3)。

> 已脱敏的公开副本：密钥为占位符，路径为示例。各后端与视频线共用统一内存/GTT，**互斥**，同一时刻只跑一个；统一内存下切换需重启整机才能彻底归还 GTT（实测切换前 GTT 48.5 GiB / 可用 20.4 GiB，重启后 GTT 1.3 GiB / 可用 121.3 GiB）。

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
- **ROCm 7.14.1**（`/opt/rocm/core-7.14`）

⚠️ **`ttm.pages_limit` 必须与 `amdgpu.gttsize` 对齐**（页数 = GiB × 262144）：对齐前 pages_limit=112G 曾卡住 gttsize 的 8 GiB——对齐后 27B 才能落位。

---

## 2. Qwen3.8-27B Q8 · llama.cpp

### 2.1 部署终态

| 项 | 值 |
|---|---|
| 模型 | `Qwen3.8-27B-UD-Q8_K_XL`（30 G）Dense 27B，原生 VLM + Thinking |
| 引擎 | llama.cpp **v1.0.0**（`build-hip714-v1.0.0`）+ ROCm 7.14.1 |
| 服务 | `llama-router.service` → `llama-router.sh`（router :8080，`--models-max 1`），模型参数在 `router-preset.ini` |
| MTPQ4 sidecar | `spec-draft-model = draft/mtp-Qwen3.8-27B-Q4_0.gguf`（1.3 G）+ `--spec-draft-n-max 3 --spec-draft-ngl 99` |
| KV | fp16 · `--cache-ram 49152`（48 GiB **主存 prompt cache**：整段会话可 park/restore，这是 27B 不怕被抢 arena 的原因）· `kv-unified=1` · `flash-attn=auto` |
| 采样 | temp 1.0 / top_p 0.95 / top_k 20 / min_p 0 / presence-penalty 0.0（官方推荐值） |
| 思考 | reasoning on / effort **xhigh** · `chat-template-kwargs {"preserve_thinking":true}` |
| 目录 | 主模型 `model/`、mmproj `mmproj/`（**必需资产**）、draft `draft/`——`models-dir` 里任何额外 GGUF 都会被注册成独立模型 |

> ⚠️ v1.0.0 把 server 主体拆到 `bin/libllama-server-impl.so`，`llama-server` 仅约 17 KB，`LD_LIBRARY_PATH` **必须包含 `bin/`**（脚本已带）。
>
> 📝 v1.0.0 的 `MTMD_VIDEO` 默认启用（`--video-fps`），视频输入（抽帧喂 mmproj）依赖 PATH 中的 ffmpeg；文本/图片推理不依赖。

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

## 3. 采样与思考模式（模型配置）

| 模型 | 官方思考模式采样 |
|------|------------------|
| Qwen3.8-27B | `temp=1.0 / top_p=0.95 / top_k=20 / min_p=0 / pp=0.0` |

- `reasoning = on` 注入 `enable_thinking`；`reasoning_effort` 仅 Qwen3.8 模板原生支持（xhigh/medium/low，默认 xhigh）；Strata 侧把 `none` 映射为 `enable_thinking=false`。
- ⚠️ **preserve 变量名陷阱**：llama.cpp 的 `--reasoning-preserve` 注入 `preserve_reasoning`，但 Qwen 模板读 **`preserve_thinking`** → 必须用 `--chat-template-kwargs {"preserve_thinking": true}`。
- **别关 `preserve_thinking`**：关掉会让 xhigh 退化成 medium 的表现且更费 token，同时破坏前缀缓存。切 effort 会改 system prompt 开头 → 整条 prefix cache 失效。27B 主力编程任务维持 `xhigh`。
- **模型命名：无别名，传全名**。`router-preset.ini` 不配 `alias`，`/v1/models` 返回的 `id` = preset 段名。llama.cpp 侧严格校验模型名。

---

## 4. 引擎构建（ROCm / gfx1151）

### 4.1 llama.cpp

Vulkan vs ROCm 对比（27B Dense 长上下文）：192K 总耗时 Vulkan 116 分钟 vs **ROCm 28 分钟（4.1×）**，短上下文 prefill ROCm 快 1.2-1.8× ⇒ 只维护 HIP 构建。

**升级流程（固定）：先 pull 到官方主线，再 checkout 到 release tag，最后才编译。**

```bash
cd ~/llama.cpp
git -c http.version=HTTP/1.1 pull --ff-only --depth=1
git -c http.version=HTTP/1.1 fetch --depth=1 origin tag v1.0.0
git checkout --detach v1.0.0

export ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm
cmake -B build-hip714-v1.0.0 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_RPC=OFF \
  -DGPU_TARGETS=gfx1151 \
  -DGGML_HIP_GRAPHS=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON \
  -DGGML_HIP_RCCL=OFF -DGGML_HIP_EXPORT_METRICS=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_IS_DEV=OFF
cmake --build build-hip714-v1.0.0 -j16
```

- ⚠️ **不要**下载 tarball 覆盖工作区再造本地 commit：commit sha 会与官方分叉并嵌进版本串。切换源码后**必须重新 cmake configure** 再增量编译。
- ⚠️ `LLAMA_BUILD_IS_DEV` 默认 ON → 版本串带 `-dev`；判版本看 `llama-server --version`。
- ⚠️ **删/换构建目录前必须先重启服务**（运行中进程靠 inode 存活，下一次 spawn 必败）。
- 以最新 release tag 为准，不追 main；编到版本化目录名；改 preset 前先看 release notes（v0.4.1 曾把 `mlock=1` 改成 `load-mode` 导致重启循环）。
- 运行时 env：`ROCBLAS_USE_HIPBLASLT=1`，`LD_LIBRARY_PATH` 含 `/opt/rocm/core-7.14/lib` 与构建 `bin/` 目录（启动脚本已带）。

## 5. 服务安装与文件清单

unit 为 **user** 级（装到 `~/.config/systemd/user/`），脚本装到 `~/scripts/`：

| 文件 | 部署位置 | 用途 |
|------|---------|------|
| `llama-router.service` / `llama-router.sh` / `router-preset.ini` | `~/.config/systemd/user/` / `~/scripts/` / 模型目录 | 27B Q8 后端 |
| `rocm-wait-devices.sh` | `~/scripts/` | 服务 ExecStartPre：开机后 `/dev/kfd`、`/dev/dri/renderD*` 由 udev 延迟数秒创建，user 级 systemd 不支持 device unit，显式轮询兜底 |

```bash
systemctl --user daemon-reload
systemctl --user start llama-router.service
curl -s http://127.0.0.1:8080/v1/models    # 401 = 活着
```

模型权重不入库（体积原因）：27B UD-Q8_K_XL 从 ModelScope / hf-mirror.com 获取，另需 mmproj（F16）与 MTP Q4_0 草稿文件。

---

*硬件：AMD Ryzen AI Max+ 395 · 128 GB 统一内存（GTT 124G）· ROCm 7.14.1 · llama.cpp v1.0.0 + Qwen3.8-27B UD-Q8_K_XL*