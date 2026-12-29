# S2 原正式强基准 · 中级基准

新赛季的中级基准为 `submissions/medium_rl_benchmark`。原 S2 总榜及 S2 陪练继续读取各自冻结的旧档位。新赛季的 Elo 零点见[强基准说明](../strong_rl_benchmark/NOTES.md)。

- 此模型来自 S2 正式强基准。原训练收据保留训练名 `strong_rl_benchmark`，只在公开清单中改名为 `medium_rl_benchmark`。ONNX 权重和推理选项保持原样。
- 规则为 sports_v5，训练种子为 20261229。600.01 秒内完成 4,156,512 个环境步、3,190 个回合和 338 次 PPO 更新。
- GRU 128，使用合法动作掩码，确定性选择动作。
- `policy.onnx` 的 SHA-256 为 `6bee51470d89abf9a8a9f34773ff2b339af3cf90363306a1bfe40d571fa7d47c`。

以下命令从项目根目录启动复现实验，并将结果保存到独立目录。限时训练的步数随硬件和负载变化。正式比赛以赛季冻结的 ONNX 文件为准。

```powershell
.venv/Scripts/python.exe submissions/medium_rl_benchmark/train.py --name medium_rl_benchmark --out-dir results/repro_mid/submissions --artifacts-dir results/repro_mid/artifacts --num-envs 96 --rollout-len 128 --seq-len 16 --hidden 128 --lr 0.0002 --lr-end 0.00004 --max-wall-sec 600 --total-steps 100000000 --eval-every 0 --log-every 5 --ppo-epochs 3 --snapshot-every 15 --snapshot-start-update 15 --deterministic-eval --seed 20261229
```
