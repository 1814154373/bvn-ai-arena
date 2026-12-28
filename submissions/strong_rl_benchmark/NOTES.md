# Strong_RL · sports_v5 十分钟公开基准

参赛包使用相对目录 submissions/strong_rl_benchmark 加载。不可将该模型充作选手作品。低、中两档另用 builtin:VERY_HARD 与 builtin:HELL。用 challenge 可进入脚本与本模型的混合测试。基准只在两张公开图上训练，未使用决赛盲图。

## 训练记录

- GPU 为 NVIDIA GeForce RTX 5060 Laptop GPU。96 环境，全部 16 种选角，雨龙作为训练方的采样权重为其他单个角色的三倍。种子 20261228。
- 有效训练 600.01 秒，作业总耗时 611.84 秒（含初始化、导出和内部评测）。实际 4,384,800 步，356 次完整更新，3,065 个环境回合。最后不足一次更新的交互计入训练步数。
- Masked PPO，GRU 128，TBPTT 16。额外可训练线性层根据公开观察中的距离、朝向和角色初始化动作偏好。网络与导出使用同一层，未在裁判中添加外部脚本。随有效时间推进三阶段课程，覆盖脚本对手和历史策略自博弈。导出为确定性单文件 ONNX，开启动作掩码。
- 模型 SHA-256 为 914eb7f695d92edd65f3a28d1a152d3cd8bde2dbc2befbba58a56007325e6191。内核 62a2b66cbdcec160d96e815d7846c3a18293a39365a5b5676802413e84b2cf79。规则 8fa514e7c08fc11caef526be6955cdfe58a9a6ae49c4c221fd87a15077a24cb0。

## 公开图双侧 BO3

同一最终 ONNX 对每档各跑两张公开图、各一组种子、每图 16 对角色与左右镜像。使用 TournamentRunner 的进程内模式测强度，未决按零分计入分母。训练日志中的单侧快速评测另有取样方式，不能当作这里的分数。

| 对手 | 胜 | 负 | 未决 | 系列积分率 | 小局 |
|---|---:|---:|---:|---:|---:|
| builtin:VERY_HARD | 64 | 0 | 0 | 100.00% | 129 |
| builtin:HELL | 49 | 15 | 0 | 76.56% | 148 |

| 本模型角色 | 对 VERY_HARD 系列胜场 | 对 HELL 系列胜场 |
|---|---:|---:|
| ichigo | 16/16 | 11/16 |
| naruto | 16/16 | 11/16 |
| sasuke | 16/16 | 12/16 |
| uryuu | 16/16 | 15/16 |

另用独立进程裁判在两张图跑鸣人镜像对 HELL，本模型 1 胜 3 负，4 场 BO3 共 10 小局。逐局复演通过，双方最高单步耗时 0.591 ms。完整矩阵的进程内测评不作正式赛计时证据。有限样本不能保证所有角色或地图的强弱顺序。

## 本机复跑

在仓库根目录、同版锁定环境内使用新目录。有效时间停止受硬件吞吐影响，不保证逐比特复现。原始作业和测评见 results/strong10/job、results/strong10/artifacts、results/strong10/evaluation。

~~~powershell
$env:PYTHONUTF8=1
$env:OMP_NUM_THREADS=2
$env:RAYON_NUM_THREADS=6
.venv/scripts/python -m bvn_arena.training_job --log-dir results/retrain/job -- .venv/scripts/python -u submissions/strong_rl_benchmark/train.py --name strong_rl_benchmark --out-dir results/retrain/models --artifacts-dir results/retrain/artifacts --num-envs 96 --rollout-len 128 --seq-len 16 --hidden 128 --lr 0.0002 --lr-end 0.00004 --max-wall-sec 600 --total-steps 100000000 --eval-every 0 --log-every 5 --ppo-epochs 3 --snapshot-every 15 --snapshot-start-update 15 --deterministic-eval --seed 20261228
.venv/scripts/python -m bvn_arena.cli validate results/retrain/models/strong_rl_benchmark --track pure_rl
~~~
