# sports_v2 轻量 GRU 参考提交

这份模型用于检查训练、导出、纯 RL 审核和比赛的全流程。CPU 上实际完成 65,536 环境步、18 个 episode 和 64 次更新。独立子进程 validate 完成四角色双边共 720 次决策，0 超时、0 非法动作。竞技强度尚无正式评估。

从仓库根目录复现，选择未使用的输出目录。训练器、种子、超参数、软件版本和对手摘要都在 training_receipt.json 中。

```sh
uv run python starter_kit/train_ppo_baseline.py --cpu --arch gru --hidden 16 --seq-len 8 --num-envs 16 --rollout-len 64 --total-steps 65536 --ppo-epochs 2 --seed 407 --opponent builtin:L2 --opponent builtin:L3 --opponent selfplay --deterministic-eval --name sports_v2_reference --out-dir results/reproduction
uv run bvn-arena validate results/reproduction/sports_v2_reference --track pure_rl
```

模型 SHA-256 为 `d5b5226a88ca5e03db656eff98d48a216ca0d4b5f864804005e8c93e75edffcc`（生成于提交 `e345c5da`，Linux x86_64 + PyTorch `2.11.0+cpu`；在当前版本运行上述命令同样可生成通过纯 RL 校验的新模型，但因后续训练脚本更新了动作掩码与计时元数据，字节摘要不再与历史快照相同）。历史基线保留在其原目录。
