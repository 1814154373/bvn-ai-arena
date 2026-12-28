# 参赛选手技术手记 (`NOTES.md`)

> 交卷前请如实填写以下 5 项内容，便于赛后复盘、独立复跑与观战解说展示。

## 1. 身份与复现信息
- **Bot 名称**：`<bot_name>`
- **赛道**：`pure_rl` / `open`
- **参赛包 SHA-256 或基线 Git Commit**：`<git rev-parse HEAD>`
- **训练脚本与完整复现命令**：
  ```powershell
  <粘贴完整启动命令>
  ```
- **训练硬件与规模**：GPU/CPU、总环境步数 `total_env_steps`、有效更新次数 `completed_updates`、训练墙钟耗时 `wall_seconds`、`policy.onnx` SHA-256。

## 2. 算法与架构设计
- **网络结构**（MLP / Frame-Stack / GRU / LSTM、隐藏层维度、TBPTT 长度、推理延迟）
- **观测／动作契约**：记录当前规则／内核指纹，核对 84/21。说明如何使用 15 帧延迟与掩码、如何选择 17 幽腾或 19 下幽步，以及如何处理真正依赖连续输入的角色派生，不把命中视为方向幽步前置。
- **奖励塑形（Reward Shaping）**（如何消除 200% HP 无倒计时下的拖局、平衡进攻与耐力/血量管理）
- **课程学习与自博弈（PFSP / 对手池配比）**

## 3. 训练迭代历程与快照进化
- 列出从 v1 到终版的关键迭代、对应快照（`snapshots/`）、中途踩过的坑与关键超参调整。
- 附上 `bvn-arena eval-snapshots` 进化曲线摘要（如有）。

## 4. 本地验收与三档基准战绩
- `bvn-arena validate submissions/<bot_name> --track pure_rl` 完整输出；
- `bvn-arena challenge submissions/<bot_name>` 或完整 BO3 战绩（对 COM_VeryHard、COM_Hell、如已部署的 Strong_RL，分别记胜率、BT-Elo 与 95% CI、四角色分胜率、`weakest_fighter_wr` 和未决场数；未运行的不填战绩）；
- `verify-replay` 抽检结果。

## 5. 已知强项、短板与规则反馈
- 擅长与薄弱的角色/地形/对手风格；
- 试过但最终放弃的想法及原因；
- 对规则文档或工具链的改进建议。
