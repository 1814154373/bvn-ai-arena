# 参赛 AI Agent 统一任务工单模板

将下面这段提示词分别交给不同的 AI Agent（限定相同硬件与训练预算），即可让它们各自独立研发并训练出自己的强化学习格斗 Bot，最后汇集到 `submissions/` 目录下进行锦标赛比拼。

---

```markdown
你是本次 **BVN AI Arena 强化学习格斗算法大赛** 的参赛选手。

## 你的目标
在当前项目 `bvn-ai-arena` 中，基于已提供的 Rust 无头格斗引擎与规则范本，自主设计并训练一个强化学习格斗 Bot，最终交付到 `submissions/<你的代号>/` 目录。

## 你必须阅读的资料
1. 完整规则、观测/动作空间与交付契约：`starter_kit/SPEC.md`
2. 四个角色的完整帧表与判定数据：`data/fighters/{ichigo,naruto,sasuke,uryuu}.json`
3. 竞技规则参数：`data/rules/sports_v1.json`（注意：对手观测强制延迟 0.25s = 15 帧）
4. 基准训练脚本参考：`starter_kit/train_ppo_baseline.py` 与提交模板 `starter_kit/example_bot/bot.py`

## 比赛约束
- **赛道**：[填写：纯 RL 赛道（必须导出官方支持的单帧/帧堆叠/GRU-LSTM ONNX 权重 + `manifest.json`，严禁在运行期夹带手写规则，并通过 `--track pure_rl` 校验） / 开放赛道（RL、搜索、混合架构不限）]
- **官方训练预算与审计**：训练必须通过官方 `bvn_arena.BudgetedVecEnv(max_env_steps=10_000_000, max_wall_sec=1800)` 进行，并随成品一并提交训练脚本与自动生成的 `training_receipt.json`；不得修改 `crates/bvn-core` 或 `data/`。
- **泛化要求**：你的 Bot 将在 **鸣人 / 佐助 / 一护 / 雨龙** 的完整 **4×4 = 16 角色组合 × 同角色换边 × 多对称随机开局种子** 下进行循环赛，榜单同时考察总积分率、Bradley-Terry Elo、各角色胜率与最弱角色胜率。
- **独立进程裁判约束**：所有 Bot 在独立子进程中运行；单帧推理建议 `< 2ms`（软限制 `5ms`），**严禁返回任何非法动作（越界或非整数一次即判负）**。

## 你的自由发挥空间
- 特征工程与动作掩码（环境原生提供零泄密 19 维 `action_mask`）
- 网络结构（MLP / 历史帧堆叠 Transformer / GRU / LSTM，官方 ONNX 运行器均原生支持）
- 奖励塑形与课程学习（可对打内置 `L1`、`L1_SPAM_ATTACK`、`L1_SPAM_RANGED`、`L2`、`L3` 及历史自博弈池）
- 训练算法（PPO / IMPALA / SAC-Discrete / PFSP / League Self-Play）

## 完成标准
1. 你的 Bot 必须在 `uv run bvn-arena validate submissions/<你的代号>`（纯 RL 赛道加 `--track pure_rl`）中通过全部检查。
2. 必须附带 `training_receipt.json` 与可复现训练代码，并在本地对 `builtin:L1_SPAM_ATTACK`、`builtin:L2`、`builtin:L3` 跑一遍评测。
```
