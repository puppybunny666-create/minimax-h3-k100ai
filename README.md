# MiniMax-H3 × 4× K100 AI

面向 Hygon K100 AI 的 MiniMax-H3 四卡推理实践：包含 T2VA、FL2VA、Ref2VA 的实测性能、等价优化补丁，以及可备份、可切换、可验收、可回滚的部署脚本。

**本版以 2026-12-30 的真实源码、固定 API 请求和完整输出校验为依据。旧 README 的性能数字、部署结论和生产状态描述全部废止；历史文件只作过程归档。**

## 当前结果

统一使用 4 × K100 AI 64 GB、BF16、短边 768、`num_inference_steps=15`、`seed=42`；当前调度实际执行 14 次去噪。表中为服务端 API 推理耗时，不含数分钟的模型冷启动。

| 模式 | 实际尺寸 / 条件 | 端到端耗时 | 峰值显存/卡 |
|---|---|---:|---:|
| T2VA 16:9 | 1344×768，文本 | **254.630 s** | 60652 MB |
| T2VA 21:9 | 1536×672，文本 | **256.309 s** | 60628 MB |
| T2VA 9:16 | 768×1344，文本 | **255.483 s** | 60330 MB |
| FL2VA | 1344×768，首帧 + 文本 | **269.320 s** | 60600 MB |
| Ref2VA | 1344×768，参考图 + 参考视频/音频 | **1025.169 s** | 61186 MB |

两个关键变化：

- 固定 T2VA 16:9 请求由 **436.497 s 降至 254.630 s**，优化前后视频 MD5 相同。
- Ref2VA 由 **2079.200 s 降至 1025.169 s**，减少约 **50.7%**，最终视频与原始完整基线 MD5 相同。

21:9 与 9:16 在当前版本具有相同像素数和每卡本地序列长度，耗时均约 255～256 秒；旧版“竖屏比横版慢 2.4 倍”的结论不再适用。

完整参数、阶段耗时、输出哈希和被否决的候选见 **[当前实测结果](docs/CURRENT_RESULTS.md)**。

## 已采用的优化

| 优化 | 适用范围 | 保持不变的语义 |
|---|---|---|
| 原生 USP all-to-all，恢复 RCCL 默认算法/通道 | 普通路径与 Ref2VA | 不改变 token、模型或调度 |
| FSDP-lite 双缓冲预取 | 四卡去噪 | 不改变参数与计算结果 |
| 长序列 FlashAttention Query 分块 | Ref2VA | 每段仍读取所属文档完整 K/V；不稀疏、不滑窗 |
| 参考视频 VAE 四卡编码 | Ref2VA | 保留 clip 顺序与 rank 0 原随机采样序列 |
| USP Q/K/V 转置的 Triton 精确搬移 | 仅 Ref2VA 默认开启 | 只做布局转换，完整输出逐字节回归通过 |

没有通过减少步数、降低分辨率/时长、TeaCache 或稀疏注意力换取表中的速度。MD5 相同证明的是与对应基线一致，不代替人工质量复盘。

## 部署前先看边界

已验证组合是 **4 × K100 AI + DTK 26.04 + Ubuntu 22.04 + Python 3.10 + 支持 MiniMax-H3 的定制 SGLang**。模型使用官方发布的两套独立 BF16 checkpoint：

- `FL2VA`：T2VA、首/末帧驱动；
- `Ref2VA`：参考图片、视频或音频驱动。

模型下载与组件说明见 [MiniMax 官方开源说明](https://www.minimaxi.com/news/minimax-h3-open-source) 和 [ModelScope 模型页](https://www.modelscope.cn/models/MiniMax/MiniMax-H3)。

**当前补丁是在已经具备 H3 K100 基础兼容层的镜像中验证的；从公开纯净镜像进行全新重建尚未完成。** 本仓库提供的是当前运行覆盖层与迁移工具，不是对所有 GPU、DTK 或 SGLang 版本的兼容承诺。

## 快速开始：同构环境

详细步骤见 **[部署与移植指南](deploy/README.md)**。

```bash
git clone https://github.com/puppybunny666-create/minimax-h3-k100ai.git
cd minimax-h3-k100ai

# 该目录应包含 FL2VA/、Ref2VA/，以及需要使用的 assets/。
export H3_MODEL_ROOT=/srv/h3/models
export H3_OUTPUT_ROOT=/srv/h3/output
export H3_STATE_ROOT=/srv/h3/state

# 如使用自有兼容镜像，同时设置 H3_IMAGE。
bash deploy/create_container.sh

docker exec minimax-h3 \
  python /opt/h3-k100ai/deploy/install.py apply --mode t2va --dry-run
docker exec minimax-h3 bash /opt/h3-k100ai/deploy/start.sh
docker exec minimax-h3 bash /opt/h3-k100ai/deploy/wait_health.sh
```

健康检查：

```bash
curl http://127.0.0.1:30010/health
curl http://127.0.0.1:30010/v1/models
```

固定 T2VA 验收，在 Docker 宿主机执行：

```bash
python deploy/tests/verify.py \
  --mode t2va --aspect 16:9 --short-edge 768 \
  --duration 5 --steps 15 --seed 42
```

切换 Ref2VA：

```bash
docker exec -e H3_MODE=ref2va -e H3_RESTART=1 minimax-h3 \
  bash /opt/h3-k100ai/deploy/start.sh
docker exec minimax-h3 bash /opt/h3-k100ai/deploy/wait_health.sh
```

FL2VA 使用 `-e H3_MODE=fl2va`。模式切换会恢复或应用对应覆盖层，但不会覆盖首次保存的原始文件备份。

## 目录

```text
deploy/
├── README.md                 # 部署、切换、验收、回滚与跨版本移植
├── create_container.sh       # 创建四卡容器，不覆盖同名容器
├── install.py                # 可逆覆盖层安装器
├── start.sh / stop.sh        # 模式启动与停止
├── wait_health.sh            # 健康等待
├── overlays/                 # 当前实测的六个完整文件覆盖层
└── tests/
    ├── verify.py             # 固定请求、输出哈希与阶段耗时
    └── test_install.py       # 无 GPU 的状态机测试

docs/CURRENT_RESULTS.md       # 本轮唯一有效的性能结果说明
samples/                      # 历史样例与演示素材，不代表当前性能
patches/01～10                # 历史增量，归档，不是部署入口
```

## 移植原则

1. **同构环境**优先复用已验证镜像、模型和参考素材，再跑固定请求。
2. **跨版本环境**先比较 `deploy/overlays/` 与目标源码，移植实际 diff，不直接覆盖整文件。
3. 每次只改一个变量；同时记录 API 总耗时、各阶段耗时、峰值显存和输出哈希。
4. 新环境先建立自己的基线，不照搬本仓库耗时或 MD5。
5. 严格复现测试统一使用冷启动后的首次完整生成；同一进程连续第二次完整生成不复现的问题尚未定位。

## 回滚

```bash
docker exec minimax-h3 bash /opt/h3-k100ai/deploy/stop.sh
docker exec minimax-h3 python /opt/h3-k100ai/deploy/install.py rollback
```

这只恢复安装器接管的六个文件，不删除模型和输出，也不会清除镜像中的其他历史修改。

## 历史资料说明

旧 `docs/` 过程文档和 `patches/01～10` 保留用于追溯，其中可能包含已经失效的断言、旧性能和旧部署方式。当前使用入口只有：

- `deploy/README.md`
- `docs/CURRENT_RESULTS.md`
- `deploy/overlays/`

模型权重遵循 MiniMax H3 的原始许可；本仓库的补丁与脚本不替代模型许可。
