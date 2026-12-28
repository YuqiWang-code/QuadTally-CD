# QuadTally-CD 服务器环境与数据

## RSML-3

2026-12-27 核对。RSML-3 配有两张 NVIDIA GeForce RTX 5090，每张显存 32,607 MiB。独立 Conda 环境 `quadtallycd` 由 `cd_base` 克隆，使用 Python 3.10.21 和 PyTorch 2.14.0+cu132。训练脚本直接调用环境内的 Python，非交互 SSH 无需激活环境。

| 用途 | 路径 |
|---|---|
| 项目根目录及 Run1 原始代码 | `/home/yqwang/projects/QuadTally-CD/` |
| 新任务入口 | `/home/yqwang/projects/QuadTally-CD/current/` |
| 按提交保留的运行目录 | `/home/yqwang/projects/QuadTally-CD/releases/<提交前12位>/` |
| 输出 | `/home/yqwang/outputs/QuadTally-CD/` |
| 检查点 | `/share_datasets/yqwang/checkpoints/QuadTally-CD/` |
| IAILD 初始化 | `/share_datasets/yqwang/checkpoints/QuadTally-CD/pretrained/schanger_small_pretrain.pth` |
| Python | `/home/yqwang/miniforge3/envs/quadtallycd/bin/python` |
| 数据 | `/share_datasets/CD/` |

项目目录的 `outputs` 软链接指向独立输出目录。实验按相同相对路径保存日志与权重，例如 `v1_quadtally/Run1_A5_LEVIR_seed36_strict/LEVIR-CD-256/`。权重目录内保存 `best.pth`、`last.pth` 与单独拟合的 `a5_17.pth`。训练前通过 `nvidia-smi` 确认共享卡状态，再显式设置 `GPU`。

## 数据划分

每个数据集按 `list/train.txt`、`list/val.txt`、`list/test.txt` 读取同名的 `A/<name>`、`B/<name>`、`label/<name>`。下表统计清单项数。两期均为 RGB，标签灰度 ≥128 记作变化，适用于 CDD 的 JPEG 压缩标签。

| 目录 | 训练 | 验证 | 测试 | 归一化 |
|---|---:|---:|---:|---|
| LEVIR-CD-256 | 7,120 | 1,024 | 2,048 | SChanger 分时相训练统计 |
| SYSU-CD-256 | 12,000 | 4,000 | 4,000 | SChanger 分时相训练统计 |
| WHU-CD-256 | 5,947 | 743 | 744 | 从当前训练集按时相统计 |
| CDD-CD-256 | 10,000 | 2,998 | 3,000 | SChanger 分时相训练统计 |

LEVIR 的 `train_<来源编号>_<切片编号>.png` 共有 445 个来源，每个来源 16 片。Run1 对来源名排序后用 Python 随机种子 36 打乱，依次分成 356、44、45 对原图，分别用于主干训练、拟合下调投影、选择校准强度。验证使用原有 1,024 对切片。Run0 使用完整训练集。WHU 当前服务器清单与文献的 4,536 / 504 / 2,760 划分不同。

## 同步

本机 `.vscode/sftp.json` 使用 SSH 密钥。新机器可从 [连接模板](../.vscode/sftp.example.json) 填入本机地址与密钥路径，先用可信 SSH 连接登记主机。同步工具读取本地配置，上传源码和研究文档，下载输出目录中的文本记录。

本机提交并推送后，`upload` 从 Git 版本提取模型、脚本、测试、文档、根目录说明和连接模板，在新目录完整解包，写入 `.commit` 和 `outputs` 链接，最后切换 `current`。已发布目录保留原样。远程执行和查询默认进入当前发布目录，`download` 始终从独立输出目录读取。直接登录后使用 `cd -P /home/yqwang/projects/QuadTally-CD/current`，保存 `pwd -P` 供中断恢复。Run1 原队列继续从项目根目录调用其原始汇总程序。

```powershell
python tools/server_sync.py upload
python tools/server_sync.py check
python tools/server_sync.py exec "nvidia-smi"
python tools/server_sync.py exec "cd -P /home/yqwang/projects/QuadTally-CD/releases/b9c30ed70ab7 && bash train_scripts/v1_quadtally/Run2-B/queue.sh --status"
python tools/server_sync.py download
```

## 其他机器

安装根目录依赖，下载[官方 IAILD 权重](https://huggingface.co/Zy-Zhou/schanger/resolve/main/schanger_small_pretrain.pth)。可用 `PYTHON`、`DATA_ROOT`、`PRETRAINED`、`OUTPUT_ROOT` 和 `CKPT_ROOT` 覆盖脚本默认值。直接调用模块时使用 `--data-root`、`--pretrained`、`--output-root` 和 `--checkpoint-root`。
