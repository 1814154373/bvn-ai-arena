# BVN AI Arena — 死神vs火影竞技机制 AI 强化学习格斗擂台

一个以《死神vs火影 竞技版》核心格斗机制为蓝本、**仿真与渲染完全分离**的高性能无头 2D 平台格斗基准与 AI Agent 竞技擂台。

- **确定性 Rust 内核（`crates/bvn-core`）**：60Hz 固定步长、Rayon 多核并行 `VecEnv`（单机 10 万+ FPS）、通过 PyO3 暴露给 Python。
- **0.25s 拟真竞技延迟**：内核原生维护 15 帧环形缓冲区，对手状态与敌方飞行道具强制延迟 **250ms（15 帧）**，己方状态 0 帧无延迟，杜绝超人 0 帧龟缩最优解。
- **竞技规则内置（`sports_v2`）**：保留血/耐/气三资源、耐力 `<30` 过载、气量达到 60 点且耐力达到 25 点时可在命中或被防确认后幽步取消后摇、死神灵压爆发 vs 火影替身术、无限连红倒地保护、关闭自动回正与背击破防；已关闭变身与辅助系统。
- **初始四位对称角色**：黑崎·一护（全能）、漩涡·鸣人（机动压制）、宇智波·佐助（技巧防反 + 剑技弹波）、石田·雨龙（纯远程阵地），全部由 `data/fighters/*.json` 数据驱动。
- **8 张原版 BVN 竞技地图（2 公开 + 6 隐藏盲测）**：直接从原版 BVN `.swf` 提取真实地形与高台几何。**2 张固定公开训练/常驻地图**（`shumatsu_no_tani` 终结之谷、`seireitei` 瀞灵廷）位于 `data/maps/`；**6 张正式竞赛盲测隐藏地图**（`las_noches`、`konoha_mura`、`konoha_roof`、`karakura`、`uchiha_mura`、`snowfield` 1800px 超宽图）位于 `data/maps/hidden/`，且隐藏图不参与 `compute_ruleset_fingerprint()`，正式赛揭晓时不破坏纯 RL 训练收据校验。
- **三档官方基准 + 一键闯关 + 实时筛选榜单**：UI 与 `challenge` 阶梯统一精简为**低级基准 `COM_VeryHard`（`builtin:VERY_HARD`）、中级基准 `COM_Hell`（`builtin:HELL`）、高级基准 `Strong_RL`（放置于 `submissions/strong_rl_benchmark` 自动激活）**；支持固定锚点 BT-Elo、分层块 Bootstrap 95% 置信区间、统计并列分组（`T1/T2`）、实时/离线剔除或筛选任意 Bot 重算成绩（`rescore --exclude/--only` 与看板筛选标签）、4×4 角色克制热力图与 AI 战术五维画像。
- **高吞吐并发赛场 + 真人键盘实战**：支持 `--workers N` 多进程并发开赛、`checkpoint.jsonl` 断点续跑（`--resume`）、增量合赛（`--merge`）、`--replay-mode compact` 紧凑动作流录像（省 50x 体积，观战时透明展开）及看板内 **60Hz 真人键盘单挑 AI**。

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
# 压测 64 并行格斗场在 2 张公开原版图上的仿真 FPS
uv run bvn-arena bench --maps public --num-envs 64 --steps 2000

# 让中级基准 COM_Hell 控制一护 vs 鸣人在瀞灵廷对战，并导出录像文件
uv run bvn-arena match --p1 builtin:HELL --p2 builtin:VERY_HARD --f1 ichigo --f2 naruto --map seireitei --replay results/demo.replay.json
```

### 3. 观看对局回放与真人键盘挑战 AI

启动本地看板 `uv run bvn-arena dashboard` 后访问 `http://127.0.0.1:8765/`：
- 可浏览历届锦标赛总榜（含 95% CI、统计并列、实时点击剔除/筛选 Bot 重算）、4×4 角色热力图、AI 五维战术画像，并点击任意对局观看 60 FPS 逐帧回放（紧凑录像自动透明展开）；
- 在「表演赛 & 开赛」页可键盘挑战 AI。A/D 移动，S 防御，K 跳跃，S+K 下台阶，L 瞬步，P 灵爆或替身。J/U/I 可配 W 或 S。正面贴身时，左或右配合 J/U 触发投技。招式命中或被防、气 ≥60 且耐 ≥25 时，单按 L 水平幽步，W+L 幽腾，S+L 地面幽突、空中幽坠。没接触时不能幽步。雨龙空 J/U/I 起手后可按住 W/S 抬高/压低箭路；佐助按住 J 接普通剑连，松开再点触发对应窗口的派生。单挑不提供辅助或变身。
- 真人单挑使用独立的 `arena_live_v1`，双方开局 100 气，幽步耗气 60，替身回满耐力。真人输入参考 [5DPLAY 按键逻辑](https://github.com/5DPLAY-Game-Studio/BleachVsNaruto/blob/8289c07faf1941536b2a0f857823087fee854f66/CORE_KernelLogic/src/net/play5d/game/bvn/fighter/ctrler/FighterKeyCtrl.as) 和竞技版 3.8.8.6 的设置。J 投、U 投共用 Arena 的投技动作。正式 AI 赛事仍使用 `sports_v2`。
- **真人开局**：进入剧场后，先确认看得到本局场景和双方，再点「我准备好了」或按 Enter。倒数 3、2、1 后才开战；准备期不消耗任何战斗帧，也不缓存按键。缺少本地美术时会单独提示简化画面，不会自动开打。切走浏览器标签再返回须重新确认，离开剧场则结束该场；这些限制不作用于 AI 锦标赛、训练或回放。
- 更新已有 Windows 安装时，退出旧桌面窗口，同时更新项目的 `viewer/dashboard.html` 和对应的 Python 后端；如果 `.venv` 装的是旧 wheel，请在当前项目重新运行 `uv run --no-sync maturin develop --release` 后再打开。只替换桌面壳 EXE 或旧页面不会更新整个真人对战入口。
- 真人输入回归可在无私有美术的环境运行：已有项目开发环境中安装 Playwright 与 Chromium 后，执行 `python scripts/check_human_controls.py` 一次跑完全部三组，也可分别执行 `python tests/dashboard_live_ready_browser.py`（慢图及准备门）、`python tests/dashboard_keyboard_duel.py`（幽步变体与角色专属输入）、`python tests/dashboard_human_controls_e2e.py`（和桌面相同的后端进程，四人正常开局、移动、命中再幽步）。可用 `BVN_BROWSER` 指定 Chromium 路径。
- 四角色逐招验收和键位边界详见 [真人按键出招复验](docs/真人按键出招复验.md)，含 62 条角色招式、进阶派生、气耐限制和可复跑的完整矩阵。
- 也可以直接打开离线单文件回放器 [viewer/index.html](viewer/index.html) 加载完整帧 `.replay.json` / `.replay.json.gz`。

### 4. 让不同 AI Agent 自主搭建 RL Bot 并打擂台

1. 将 [starter_kit/AGENT_PROMPT_TEMPLATE.md](starter_kit/AGENT_PROMPT_TEMPLATE.md)、[starter_kit/SPEC.md](starter_kit/SPEC.md) 及多模型盲赛主办模板（[starter_kit/CONDITIONS_TEMPLATE.md](starter_kit/CONDITIONS_TEMPLATE.md)、[starter_kit/NOTES_TEMPLATE.md](starter_kit/NOTES_TEMPLATE.md)、[starter_kit/clock.py](starter_kit/clock.py)）分发给参赛 AI Agent。
2. 每个 Agent 将成品提交到 `submissions/<bot_name>/` 并通过校验与一键三档闯关：
   ```powershell
   # 1) 独立进程合规校验（覆盖 4 角色 × 双边 × 2 张公开原版图 + 250ms 延迟沙箱）
   uv run bvn-arena validate submissions/<bot_name> --track pure_rl

   # 2) 一键挑战三档官方基准（输出以 COM_VeryHard=0 锚定的 BT-Elo、95% CI 与评级结论）
   uv run bvn-arena challenge submissions/<bot_name> --track pure_rl --maps public --workers 2

   # 3) 评测训练过程快照，生成演化曲线（需配合 starter_kit/snapshots.py 定时落盘）
   uv run bvn-arena eval-snapshots results/<run>/snapshots --maps public --workers 2
   ```
3. 并发开赛、断点续跑、增量合赛与离线筛选重算：
   ```powershell
   # 并发开赛（默认公开 2 图 + 紧凑动作流录像；正式盲测可传 --maps all 或 --maps hidden）
   uv run bvn-arena tournament --bots builtin:VERY_HARD builtin:HELL submissions/agent_a --maps public --workers 2 --replay-mode compact --out results/cup_01

   # 增量加入新选手合赛（直接复用旧赛结果，不重跑已完成的对阵）
   uv run bvn-arena tournament --bots builtin:VERY_HARD builtin:HELL submissions/agent_a submissions/agent_b --maps public --workers 2 --merge results/cup_01 --out results/cup_02

   # 离线剔除某个 Bot 并锚定 COM_VeryHard=0 重算总榜与 95% CI
   uv run bvn-arena rescore results/cup_02 --exclude agent_b --anchor COM_VeryHard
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
