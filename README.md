# BVN AI Arena — 死神vs火影竞技机制 AI 强化学习格斗擂台

一个以《死神vs火影 竞技版》核心格斗机制为蓝本、**仿真与渲染完全分离**的高性能无头 2D 平台格斗基准与 AI Agent 竞技擂台。

- **确定性 Rust 内核（`crates/bvn-core`）**：60Hz 固定步长、Rayon 多核并行 `VecEnv`（单机 10 万+ FPS）、通过 PyO3 暴露给 Python。
- **0.25s 拟真竞技延迟**：内核原生维护 15 帧环形缓冲区，对手状态与敌方飞行道具强制延迟 **250ms（15 帧）**，己方状态 0 帧无延迟，杜绝超人 0 帧龟缩最优解。
- **竞技规则内置（`sports_v1`）**：保留血/耐/气三资源、耐力 `<30` 过载、60% 气量刻度幽步取消后摇、死神灵压爆发 vs 火影替身术、无限连红倒地保护、关闭自动回正与背击破防；已关闭变身与辅助系统。
- **初始四位对称角色**：黑崎·一护（全能）、漩涡·鸣人（机动压制）、宇智波·佐助（技巧防反 + 剑技弹波）、石田·雨龙（纯远程阵地），全部由 `data/fighters/*.json` 数据驱动。
- **独立网页观战与回放器（`viewer/`）**：打开即可拖拽加载 `.replay.json` 回放录像，实时查看 Hitbox/Hurtbox、僵直条、耐力过载闪烁、60% 幽步气量刻度与连段统计。

---

## 快速开始

### 1. 安装依赖并编译 Rust 内核

```powershell
# 同步完整环境（自动安装 PyTorch CUDA 12.8、ONNXRuntime 并编译 Rust 扩展）
uv sync

# 如修改了 Rust 内核代码需重新编译 release 扩展：
# .\scripts\build_core.ps1
```

### 2. 跑一次吞吐量压测与单局对战录像

```powershell
# 压测 64 并行格斗场的仿真 FPS
uv run bvn-arena bench --num-envs 64 --steps 2000

# 让 L3 战术 Bot 控制一护 vs 鸣人，并导出录像文件
uv run bvn-arena match --p1 builtin:L3 --p2 builtin:L3 --f1 ichigo --f2 naruto --replay results/demo.replay.json
```

### 3. 观看对局回放

直接用浏览器打开 [viewer/index.html](viewer/index.html)（或运行 `python -m http.server 8080` 后访问 `http://localhost:8080/viewer/`），点击「加载录像」选择 `results/demo.replay.json` 即可观战！

### 4. 让不同 AI Agent 自主搭建 RL Bot 并打擂台

1. 将 [starter_kit/AGENT_PROMPT_TEMPLATE.md](starter_kit/AGENT_PROMPT_TEMPLATE.md) 与 [starter_kit/SPEC.md](starter_kit/SPEC.md) 分发给不同参赛 AI Agent。
2. 每个 Agent 将成品提交到 `submissions/<bot_name>/` 并通过校验：
   ```powershell
   # 开放赛道校验（4角色 x 双边 + 延迟沙箱）
   uv run bvn-arena validate submissions/<bot_name>

   # 纯 RL 赛道严格校验（强制 ONNX 纯模型权重推理）
   uv run bvn-arena validate submissions/<bot_name> --track pure_rl
   ```
3. 一键开赛（自动全角色互换 P1/P2 循环赛 + Elo 积分榜 + 两两胜率矩阵 + 高光录像）：
   ```powershell
   uv run bvn-arena tournament --bots builtin:L2 builtin:L3 submissions/agent_a submissions/agent_b --out results/cup_01
   ```
