# Strong V5 Dual 10 · 强基准

新赛季使用 `submissions/strong_rl_benchmark` 作为总榜 Elo 的 0 分基准。另两档为初级 `builtin:HELL` 和[中级基准](../medium_rl_benchmark/NOTES.md)。已建赛季使用各自冻结的版本。

- 原训练名为 `strong_v5_dual10`，见原始 `training_receipt.json`。公开清单将其登记为 `strong_rl_benchmark`，ONNX 权重和推理选项保持原样。
- 规则为 sports_v5，训练种子为 20261230。600.00 秒内完成 14,929,664 个环境步、8,126 个回合和 607 次 PPO 更新。
- GRU 192，使用合法动作掩码并按策略分布采样。比赛应加载整个目录以保留此设置。
- `policy.onnx` 的 SHA-256 为 `478d997ad69df6e60f033db2bed661622728cd3965d41a258bfe4f4483ad4396`。

## 公开图对照

冻结最终模型后，在两张公开图上使用同一组种子进行进程内评测。每图覆盖 16 种有序角色组合和首局换边。每个对手共 64 场 BO3，未决计入得分率分母。这组数据仅用于分档参考，不计入正式 Elo。

| 对手 | 胜 | 负 | 未决 | 得分率 |
|---|---:|---:|---:|---:|
| 初级 COM_Hell | 62 | 2 | 0 | 96.88% |
| 中级 S2 原强基准 | 55 | 3 | 6 | 85.94% |

对中级的 4 场雨龙镜像全部未决，分档只描述综合表现。

## 复跑

在项目根目录重跑训练时，请用独立输出目录。限时训练的实际步数会随硬件和负载变化。正式比赛以赛季冻结的 ONNX 文件为准。

```powershell
.venv/Scripts/python.exe submissions/strong_rl_benchmark/train.py --output results/repro_strong --name strong_v5_dual10 --seconds 600 --seed 20261230
```
