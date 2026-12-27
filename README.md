# BVN AI Arena — 死神vs火影竞技机制 AI 强化学习格斗擂台

一个以《死神vs火影 竞技版》核心格斗机制为蓝本、**仿真与渲染完全分离**的高性能无头 2D 平台格斗基准与 AI Agent 竞技擂台。

- **确定性 Rust 内核（`crates/bvn-core`）**：60Hz 固定步长、Rayon 多核并行 `VecEnv`（单机 10 万+ FPS）、通过 PyO3 暴露给 Python。
- **0.25s 拟真竞技延迟**：内核原生维护 15 帧环形缓冲区，对手状态与敌方飞行道具强制延迟 **250ms（15 帧）**，己方状态 0 帧无延迟，杜绝超人 0 帧龟缩最优解。
- **竞技规则内置（`sports_v2`）**：保留血/耐/气三资源、耐力 `<30` 过载、气量达到 60 点且耐力达到 25 点时可在命中或被防确认后幽步取消后摇、死神灵压爆发 vs 火影替身术、无限连红倒地保护、关闭自动回正与背击破防；已关闭变身与辅助系统。
- **初始四位对称角色**：黑崎·一护（全能）、漩涡·鸣人（机动压制）、宇智波·佐助（技巧防反 + 剑技弹波）、石田·雨龙（纯远程阵地），全部由 `data/fighters/*.json` 数据驱动。
- **独立网页观战与回放器（`viewer/`）**：打开即可拖拽加载 `.replay.json` / `.replay.json.gz` 回放录像，实时查看 Hitbox/Hurtbox、僵直条、耐力过载闪烁、幽步气量刻度（60/300）与连段统计。

---

**正式赛**采用 BO3、每小局 200% 基础 HP、无倒计时。每次决策由独立进程裁判实测，硬限 250 ms。参赛者可直接领取 [Agent 任务书](starter_kit/AGENT_PROMPT_TEMPLATE.md)，组织者按 [现役赛制与审核流程](starter_kit/SPEC.md) 复核。

## 源码、规则与历史结果

- 原始私有基线提交：`8f7073f98f8092622a77c2e749b9c42ab873d3e0`。核对报告在 [docs/机制核对.md](docs/机制核对.md)（审计原件，不等同于已实现列表）；修复实现及其证据边界见 [docs/mechanics-repair.md](docs/mechanics-repair.md)。
- 现有 `submissions/ppo_gru_baseline/policy.onnx` 与训练收据属于原始竞技机制的历史基准；规则修订不会自动使其成为重新训练好的新版本策略。旧模型保留，用新规则正式比较需统一重新训练、验证并组织新比赛。纯 RL 赛道校验会核对训练收据中的规则指纹，新规则下旧收据不能作为合规参赛依据；保留旧收据原样，不手工改写或绕过校验。
- 已有比赛和录像原样保留在本机 `results/`，固定动作录像可供回顾；规则修订后同种子/同模型重新生成的比赛不能与旧成绩混记，也不能声称等价复现旧比赛。新比赛请使用新输出目录，记录引擎提交、规则和角色配置版本，正式榜单使用同版本及同一套赛内判罚，赛外训练无统一资源上限。历史结果与模型对照使用原始基线源码。
- [源码基线和本机媒体边界](docs/源码基线.md)：Git 仓库不分发原作图集、音频、原游戏、历史录像、训练检查点、桌面 EXE 或环境缓存；本机合法持有素材可以继续用于观战。这不影响无头竞技机制和安全测试。

最新验收记录见 [云端综合验收](docs/云端验收-20261227.md)、[云端上午复验](docs/云端复验-20261227-上午.md) 与 [本机 Windows + CUDA 实机验收](docs/本机Windows验收-20261227.md)（已覆盖原生 Windows 编译/WebView2、RTX 5060 CUDA 训练、本机可选媒体及两项全矩阵独立 CLI 复演）。

新版 [轻量 GRU 参考模型](submissions/sports_v2_reference/NOTES.md) 附实际训练收据、复现命令和纯 RL 验收结果。

## 快速开始

### 1. 安装依赖并编译 Rust 内核

```powershell
# 同步依赖与项目（现有 uv.lock 锁定；Windows/Linux 使用 PyTorch CUDA 12.8 索引）
uv sync --locked

# 修改 Rust 内核后，Windows 重新编译并更新 PyO3 release 扩展：
.\scripts\build_core.ps1

# 包括机制测试、比赛公平性及本地 HTTP 安全；本地第三方视觉/声音资产不属于必要依赖。
uv run --no-sync pytest -q
# 如已安装 Node.js，额外验证真实观战 JS 动画解析（不依赖原版资产）：
node tests/test_dashboard_animation.js
```

安装环境：Python 3.11+、Rust/Cargo、uv；Windows 需 MSVC C++ 工具链及 Windows SDK。Windows x64 使用 `scripts/build_core.ps1` 与 `scripts/build_desktop.ps1`：已打开 x64 开发者命令行时沿用其环境，否则通过 `vswhere` 或标准 Visual Studio 安装目录自动发现 `vcvars64.bat`（兼容 VS 2022 与 VS 18 / 2026）。无需编辑仓库的绝对路径；桌面运行另需 WebView2 Runtime。如不需桌面界面，核心也可直接使用 maturin 重新构建（`uv run --no-sync maturin develop --release`）。

媒体可选：没有 `viewer/assets/` 时，测试会明确跳过本地图集/音效完整性项目；独立的 HTTP 安全测试仍使用自建临时数据验证有效静态文件、缺失文件与路径穿越。不得因此把未测试的素材报作通过。本文 [原始基线说明](docs/源码基线.md) 也列出未上传内容。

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
3. 一键开赛（自动全角色互换 P1/P2 循环 BO3 赛 + BT-Elo 积分榜 + 两两胜率矩阵 + 逐局压缩归档录像；内置基准支持 `builtin:L2`、`builtin:VERY_HARD`（低级基准，原版非常困难改造）、`builtin:L3`、`builtin:HELL`（中级基准，原版地狱难度改造））：
   ```powershell
   uv run bvn-arena tournament --bots builtin:VERY_HARD builtin:HELL builtin:L3 submissions/agent_a --out results/cup_01
   ```


### 5. 本地桌面与后台服务

桌面是 Rust/Wry WebView2 壳，启动同一 Python 后端，无须复制虚拟环境或预编译扩展到 GitHub：

```powershell
# 编译桌面壳（仅 Windows，需 Edge WebView2 Runtime）。
.\scripts\build_desktop.ps1
# 从项目根运行刚生成的桌面应用。
& ".\BVN AI Arena.exe"
# 或只启动后台并访问浏览器观战界面（不同时启动两个入口）。
uv run --no-sync python -m bvn_arena.dashboard_server --host 127.0.0.1 --port 8765
```

浏览器地址为 http://127.0.0.1:8765/。用 `/api/health` 检查后端存活，并通过界面生成对战回放验证当前内核；退出桌面会停止其自行启动的后台。仅在本机回环地址使用该服务，不作为对公网开放的赛事后端。新 Rust 机制代码需先重编译 Python 扩展，不能只靠源码修改或重建外壳来证明生效。
