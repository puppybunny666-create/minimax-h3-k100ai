# 部署与移植指南

这套文件对应当前服务器实际使用的四卡 K100 AI 运行路线。目标不是提供“在任何机器上都能运行”的承诺，而是让同构环境可以备份、切换、验收和回滚，并让不同环境有明确的兼容性检查入口。

## 1. 已验证边界

- 硬件：4 × Hygon K100 AI，64 GB/卡；去噪使用 4 卡 SP/Ulysses。
- 运行环境：Ubuntu 22.04、Python 3.10、DTK 26.04、RCCL、Triton、支持 MiniMax-H3 的 SGLang。
- 模型：`FL2VA` 与 `Ref2VA` 两套独立 BF16 checkpoint。
- 结果测量日期：2026-12-30。
- 当前补丁在已经具备 H3 K100 基础兼容层的运行环境中通过完整请求验收。
- **尚未完成从公开纯净镜像开始的 clean-room 重建。** 不同 DTK、SGLang 或驱动版本不能直接套用耗时和 MD5，也不能跳过验收。

官方模型发布说明与下载入口：

- [MiniMax H3 开源说明](https://www.minimaxi.com/news/minimax-h3-open-source)
- [ModelScope：MiniMax/MiniMax-H3](https://www.modelscope.cn/models/MiniMax/MiniMax-H3)

## 2. 准备目录

宿主机示例：

```text
/srv/h3/models/
├── FL2VA/
│   ├── model_index.json
│   ├── processor/
│   ├── tokenizer/
│   ├── text_encoder/
│   ├── transformer/
│   ├── video_vae/
│   └── audio_vae/
└── Ref2VA/
    └── ...同样的自包含组件...
```

模型应以实际发布目录为准；若下载包使用其他 VAE 目录名，先按对应 SGLang checkpoint 的配置整理，不要盲目软链接。

参考图片、参考视频必须放在容器可访问的路径中。可以把它们放在模型目录下的 `assets/`，或另外挂载素材目录。

## 3. 创建容器

在仓库目录执行：

```bash
export H3_MODEL_ROOT=/srv/h3/models
export H3_IMAGE='harbor.sourcefind.cn:5443/dcu/admin/base/custom:sglang-ubuntu22.04-dtk26.04-py3.10-20260731-MiniMax-H3'
export H3_OUTPUT_ROOT=/srv/h3/output
export H3_STATE_ROOT=/srv/h3/state
bash deploy/create_container.sh
```

如已有兼容镜像，直接把 `H3_IMAGE` 指向它。当前服务器使用的本地镜像名不是公共下载地址，因此不能作为其他机器的默认依赖。

可配置项：

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `H3_CONTAINER` | `minimax-h3` | 容器名 |
| `H3_VIS_DEV` | `0,1,2,3,4,7` | 沿用实测启动器的可见设备列表；去噪进程仍为 `--num-gpus 4` |
| `H3_PORT` | `30010` | API 端口 |
| `H3_MODEL_ROOT` | 无 | 宿主机模型根目录，创建容器时必填 |
| `H3_OUTPUT_ROOT` | `$PWD/h3-output` | 宿主机输出目录 |
| `H3_STATE_ROOT` | `$PWD/h3-state` | 原文件备份与部署状态，必须持久化 |
| `H3_HYHAL_ROOT` | `/opt/hyhal` | 宿主机 HYHAL 目录 |

`create_container.sh` 不会覆盖同名容器。若容器已存在，应先核对挂载和镜像，不要为了“重装”直接删除有状态的容器。

## 4. 检查补丁计划并启动

先 dry-run；它只列出文件计划，不写备份或目标文件：

```bash
docker exec minimax-h3 \
  python /opt/h3-k100ai/deploy/install.py apply --mode t2va --dry-run
```

启动 T2VA：

```bash
docker exec minimax-h3 \
  bash /opt/h3-k100ai/deploy/start.sh
docker exec minimax-h3 \
  bash /opt/h3-k100ai/deploy/wait_health.sh
```

启动 FL2VA：

```bash
docker exec -e H3_MODE=fl2va -e H3_RESTART=1 minimax-h3 \
  bash /opt/h3-k100ai/deploy/start.sh
docker exec minimax-h3 bash /opt/h3-k100ai/deploy/wait_health.sh
```

启动 Ref2VA：

```bash
docker exec -e H3_MODE=ref2va -e H3_RESTART=1 minimax-h3 \
  bash /opt/h3-k100ai/deploy/start.sh
docker exec minimax-h3 bash /opt/h3-k100ai/deploy/wait_health.sh
```

`start.sh` 的行为：

1. 首次执行时备份六个目标文件到持久化 `H3_STATE_DIR`；后续切换不会覆盖原始备份。
2. 所有模式应用当前 VAE 配置、USP 和 FSDP 覆盖层。
3. Ref2VA 额外应用 Query 分块、参考视觉编码四卡并行和 USP Triton 转置。
4. T2VA/FL2VA 恢复首次备份的 DiT、视觉编码和参考编码文件，并关闭 Ref2VA 专用开关。
5. 启动 `sglang serve`；默认不重复重启健康服务，只有 `H3_RESTART=1` 才重启。

模型冷启动通常需要数分钟，不包含在下文 API 推理耗时中。

## 5. 固定请求验收

验收脚本在 **Docker 宿主机**运行，需要 Python 3 和 `docker` 命令。它提交固定请求、等待完成、复制视频、计算 MD5/SHA256，并解析各阶段耗时。

### T2VA 冒烟

```bash
python deploy/tests/verify.py \
  --mode t2va \
  --prompt 'A calm ocean beach at sunset, gentle waves rolling in, warm golden light, cinematic slow motion' \
  --aspect 16:9 --short-edge 768 --duration 5 --steps 15 --seed 42
```

### FL2VA

```bash
python deploy/tests/verify.py \
  --mode fl2va \
  --image /models/MiniMax-H3/assets/minimax-h3.png \
  --prompt 'The subject comes alive with natural motion, cinematic lighting, smooth camera work' \
  --aspect 16:9 --short-edge 768 --duration 5 --steps 15 --seed 42
```

### Ref2VA

```bash
python deploy/tests/verify.py \
  --mode ref2va \
  --image /models/MiniMax-H3/assets/minimax-h3.png \
  --reference-video /models/MiniMax-H3/assets/ref2va.mp4 \
  --prompt 'The subject from the image moves and acts following the style and motion of the reference video, cinematic lighting, natural motion' \
  --aspect 16:9 --short-edge 768 --steps 15 --seed 42
```

`num_inference_steps=15` 在当前请求中对应 14 次实际去噪；这是当前调度行为，不要把配置值直接当成去噪次数。

### 在新环境建立基线

1. 保存首次输出，人工检查画面、音频、时长和输入条件。
2. 保存脚本生成的 JSON，作为这个环境、这些素材和这组参数的基线。
3. 后续每次只改一个变量，再用同一请求复测。
4. 可用 `--expect-md5 <基线MD5>` 做逐字节回归；MD5 不同表示需要排查，MD5 相同只表示与该基线一致，不等于证明了所有提示词的质量。
5. 当前曾观察到同一模型进程连续执行多个请求时输出复现性差异。做严格哈希基准时，统一采用冷启动后的首次完整请求，并记录启动和请求顺序。

## 6. 回滚

停止服务并恢复首次备份：

```bash
docker exec minimax-h3 bash /opt/h3-k100ai/deploy/stop.sh
docker exec minimax-h3 python /opt/h3-k100ai/deploy/install.py rollback
```

回滚只恢复这套安装器接管的六个文件，不会删除模型、输出或其他 SGLang 修改。若镜像还包含历史补丁，回滚后的状态是“首次应用前的镜像状态”，不是上游官方纯净状态。

## 7. 同构迁移与跨版本移植

### 同构迁移：优先复用已验证镜像

对于相同 K100、DTK、驱动和 SGLang 环境，最稳妥的是迁移已验证镜像，并同时携带：

- 本仓库 `deploy/`；
- 两套模型 checkpoint；
- 参考素材；
- 首次验收 JSON 与视频。

镜像导出可能达到数十 GB，应使用校验和核对导出文件。不要把服务器 IP、私有 registry 凭据、容器内备份目录写进公开仓库。

### 跨版本移植：先比较源码，不直接覆盖

`deploy/overlays/` 是完整文件覆盖层，不是通用 diff。不同版本应先与对应上游文件比较：

- `fsdp_load.py`：FSDP-lite 与双缓冲预取；
- `usp.py`：原生等长 all-to-all、RCCL 默认算法/通道、Q/K/V 精确 Triton 转置；
- `minimax_h3_qchunk.py`：仅对长序列按 Query 分块，保留每段所属文档的完整 K/V；
- `visual_encoding_sp.py`、`reference_encoding_sp.py`：参考视频 temporal clips 分卡编码，rank 0 保留原采样顺序；
- `minimax_h3_video.py`：当前 VAE 空间压缩配置。

如果接口、模型结构或 packed 文档边界不同，应重新移植 diff，而不是设置开关强行运行。非 DTK 26.04 环境只有在完成源码审查后才可使用 `H3_ALLOW_UNTESTED=1`；这个开关不保证兼容。

## 8. 本地测试

不需要 GPU 即可验证安装器的状态机：

```bash
python deploy/tests/test_install.py
```

它使用临时目录测试 dry-run、首次备份、三种模式切换、重复应用和完整回滚，不会读取或修改本机 SGLang。
