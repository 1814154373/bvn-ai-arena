# BVN AI Arena — 死神vs火影竞技机制 AI 强化学习格斗擂台

一个以《死神vs火影 竞技版》核心格斗机制为蓝本、**仿真与渲染完全分离**的高性能无头 2D 平台格斗基准与 AI Agent 竞技擂台。

- **确定性 Rust 内核（`crates/bvn-core`）**：60Hz 固定步长、Rayon 多核并行 `VecEnv`（单机 10 万+ FPS）、通过 PyO3 暴露给 Python。
- **0.25s 拟真竞技延迟**：内核原生维护 15 帧环形缓冲区，对手状态与敌方飞行道具强制延迟 **250ms（15 帧）**，己方状态 0 帧无延迟，杜绝超人 0 帧龟缩最优解。
- **竞技规则（`sports_v5`）**：血、耐、气三种资源。单按 L 始终只请求瞬步；按住 W 或 S 再点 L 才是方向幽步。不要求上一招命中、被防，也不要求先出招。比赛不开自动回正，保留背击破防、灵压爆发／替身术和无限连倒地保护；不开放变身和辅助。
- **初始四位对称角色**：黑崎·一护（全能）、漩涡·鸣人（机动压制）、宇智波·佐助（技巧防反 + 剑技弹波）、石田·雨龙（纯远程阵地），全部由 `data/fighters/*.json` 数据驱动。
- **8 张原版 BVN 竞技地图（2 公开 + 6 隐藏盲测）**：直接从原版 BVN `.swf` 提取真实地形与高台几何。**2 张固定公开训练/常驻地图**（`shumatsu_no_tani` 终结之谷、`seireitei` 瀞灵廷）位于 `data/maps/`；**6 张正式竞赛盲测隐藏地图**（`las_noches`、`konoha_mura`、`konoha_roof`、`karakura`、`uchiha_mura`、`snowfield` 1800px 超宽图）位于 `data/maps/hidden/`，且隐藏图不参与 `compute_ruleset_fingerprint()`，正式赛揭晓时不破坏纯 RL 训练收据校验。
- **三档官方基准 + 一键闯关 + 实时筛选榜单**：UI 与 `challenge` 阶梯统一精简为**低级基准 `COM_VeryHard`（`builtin:VERY_HARD`）、中级基准 `COM_Hell`（`builtin:HELL`）、高级基准 `Strong_RL`（放置于 `submissions/strong_rl_benchmark` 自动激活）**；支持固定锚点 BT-Elo、分层块 Bootstrap 95% 置信区间、统计并列分组（`T1/T2`）、实时/离线剔除或筛选任意 Bot 重算成绩（`rescore --exclude/--only` 与看板筛选标签）、4×4 角色克制热力图与 AI 战术五维画像。
- **高吞吐并发赛场 + 真人键盘实战**：支持 `--workers N` 多进程并发开赛、`checkpoint.jsonl` 断点续跑（`--resume`）、增量合赛（`--merge`）、`--replay-mode compact` 紧凑动作流录像（省 50x 体积，观战时透明展开）及看板内 **60Hz 真人键盘单挑 AI**。

**本机多 AI 参赛**见[参赛指南](docs/参赛指南.md)和[任务书](starter_kit/AGENT_PROMPT_TEMPLATE.md)。新会话先发 BVN_NEW。支持后台训练、训练中调整计划、历史自博弈和赛后训练对照。打开根目录 EXE 查看训练中心并组织 Elo 总赛。新训练包支持 [BVN_METRICS 和 BVN_DIAGNOSTICS](starter_kit/DIAGNOSTICS.md)，训练中心按权重追溯分支，赛事战绩下的「赛后复盘」按系列拆解角色、地图与未决原因。三个基准自动入榜，强基准固定为 0 分，总赛支持断点续赛。

---

[v5 插件实测和未决项](docs/竞技版实测-v5.md)。[本机验收与独立参赛席位](docs/v5本机参赛验收.md)。本版可做纯 RL 试赛，正式训练前由组织者冻结版本。[v4 审核](docs/v4启动审核.md)仅供历史复查。

**[参赛操作与可直接转发的提示词](docs/参赛指南.md)**。 主办方先初始化 S1，再按序创建 S2、S3；同一 MCP 每次 BVN_NEW 自动绑定当前届，历史比赛只读归档。每人独立训练 45 分钟，默认逐个开始，最多两人同时工作。全部交卷后统一循环赛。公开对手包括 `builtin:VERY_HARD`、`builtin:HELL` 及[十分钟 Strong_RL 基准](submissions/strong_rl_benchmark/NOTES.md)。

**正式赛**采用 BO3、首局零气，后局换边按选手继承气量，每小局 200% 基础 HP、无倒计时。每次决策由独立进程裁判实测，硬限 250 ms。参赛者可直接领取 [Agent 任务书](starter_kit/AGENT_PROMPT_TEMPLATE.md)，组织者按 [现役赛制与审核流程](starter_kit/SPEC.md) 复核。

## 源码、规则与历史结果

[**本机竞技版与 Arena 的完整差异报告**](docs/竞技版对照总览.md)：方向幽步、四位角色 62 招、三个额外内核错误（普通弹座位差、空中替身跳数、同时幽步朝向），以及哪些数值仍缺同版实测。 冻结版本的[真人键盘矩阵 107/107](docs/sports_v3_acceptance_evidence.json)，0 失败、0 跳过；这证明 Arena 输入链，不等于 62 招逐帧还原原作。

- 原始私有基线提交：`8f7073f98f8092622a77c2e749b9c42ab873d3e0`。[初次审计](docs/机制核对.md)和[历次战斗修复](docs/mechanics-repair.md)记录当时的行为。此前版本的幽步依据见[方向幽步与版本依据](docs/幽步规则与版本依据.md)。
- `tests/legacy_models/ppo_gru_baseline` 与 `tests/legacy_models/sports_v2_reference` 都是旧协议制品。新版仍读 84 维观测，但输出从 20 变为 **21**，20 是第二投。不能把旧 ONNX 补一个输出、修改收据或改版本标签冒充新模型。纯 RL 的新模型须在新版实际训练、导出并独立校验。开放赛道允许无需训练的 Python 策略；无 manifest 的脚本可能仍能返回合法整数 17，裁判无从知道作者把它理解成什么。作者必须按新动作表迁移、测试，并准确申报版本。旧模型和收据原样留作对照。
- 原始比赛目录和录像不改。已有完整帧的历史录像可按存储帧观看；旧的紧凑动作流若要还原画面，须用原版本内核、规则和动作映射，不能用新版对旧动作 17 重新解释。不要跨规则恢复任务、合榜或比较同名 Bot 的重跑结果。新比赛新建输出目录，登记提交、内核和规则指纹。
- [源码基线和本机媒体边界](docs/源码基线.md)：Git 仓库不分发原作图集、音频、原游戏、历史录像、训练检查点、桌面 EXE 或环境缓存；本机合法持有素材可以继续用于观战。这不影响无头竞技机制和安全测试。

旧协议的验证记录：[云端综合验收](docs/云端验收-20261227.md)、[云端上午复验](docs/云端复验-20261227-上午.md)、[Windows 与 CUDA](docs/本机Windows验收-20261227.md)。这些是真实的旧版结果，不能证明新版键位、模型或安装包已经通过。

历史 v3 有一份[轻量 GRU 流程基线与复现命令](tests/legacy_models/sports_v3_reference/NOTES.md)：[官方训练脚本](starter_kit/train_ppo_baseline.py)、[本次训练收据](tests/legacy_models/sports_v3_reference/training_receipt.json)。真实训练 16,384 步、16 次更新，0 个完整 episode；不是强度基准。首次并发验收出现单步超时；不放宽 250 ms，独立复验 720 决策通过（P99 48.470 ms，最大 238.518 ms）。模型及规则的完整指纹见[总览](docs/竞技版对照总览.md)。

旧版[轻量 GRU 参考模型](tests/legacy_models/sports_v2_reference/NOTES.md)可以参考训练方法，但其 19 动作权重和旧收据不能参加新版比赛。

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
- 在「表演赛 & 开赛」页挑战 AI：A/D 移动，S 防御，K 跳，S+K 下台阶，P 灵爆／替身；J/U/I 可配 W 或 S。**单按 L 是瞬步；按住 W 点 L 是幽腾（地／空上冲），按住 S 点 L 在地面是幽突、在空中是幽坠。** 不用先打到人或让对方挡住，空挥后也不用等命中提示；仍须自身可行动、气 ≥60 且未过载。正面贴身时左／右配 J/U 可投；雨龙空 J/U/I 起手按 W/S 调箭路；佐助持续按 J 与松开再点的派生不同。
- 真人对战与正式赛首局默认零气。木桩默认 100 气，也可显式选择双方 100 气练习。方向幽步扣 60 气和 80 耐，耐力透支会过载。
- **真人开局**：进入剧场后，先确认看得到本局场景和双方，再点「我准备好了」或按 Enter。倒数 3、2、1 后才开战；准备期不消耗任何战斗帧，也不缓存按键。缺少本地美术时会单独提示简化画面，不会自动开打。切走浏览器标签再返回须重新确认，离开剧场则结束该场；这些限制不作用于 AI 锦标赛、训练或回放。
- 更新已有 Windows 安装时，退出旧桌面窗口，同时更新项目的 `viewer/dashboard.html` 和对应的 Python 后端；如果 `.venv` 装的是旧 wheel，请在当前项目重新运行 `uv run --no-sync maturin develop --release` 后再打开。只替换桌面壳 EXE 或旧页面不会更新整个真人对战入口。
- 真人输入可不带原作美术复测：[方向幽步端到端用例](tests/dashboard_directional_ghost_e2e.py)从键盘检查三个地空分支及裸 L。慢加载开场检查见 `tests/dashboard_live_ready_browser.py`，其余角色进阶输入分别见 `tests/dashboard_keyboard_duel.py`、`tests/dashboard_human_controls_e2e.py`。已有 Chromium 和 Playwright 时，`python scripts/check_human_controls.py` 可依次跑完四组；可用 `BVN_BROWSER` 指定浏览器路径。
- [竞技版四角色的 62 条招式对照](docs/竞技版四角色源码对照.md)列出哪些来自本机竞技版图鉴、哪些经 Arena 实跑、哪些仍缺同版本证据。
- [四角色逐招复验（旧协议）](docs/真人按键出招复验.md)保留当时 62 条角色招式、派生与气耐记录；其中命中后由单 L 发幽步是旧错误规则的通过结果，不能当现行说明。
- 也可以直接打开离线单文件回放器 [viewer/index.html](viewer/index.html) 加载完整帧 `.replay.json` / `.replay.json.gz`。

### 4. 让不同 AI Agent 自主搭建 RL Bot 并打擂台

1. 将 [starter_kit/AGENT_PROMPT_TEMPLATE.md](starter_kit/AGENT_PROMPT_TEMPLATE.md)、[starter_kit/SPEC.md](starter_kit/SPEC.md) 及多模型盲赛主办模板（[starter_kit/CONDITIONS_TEMPLATE.md](starter_kit/CONDITIONS_TEMPLATE.md)、[starter_kit/NOTES_TEMPLATE.md](starter_kit/NOTES_TEMPLATE.md)、[starter_kit/clock.py](starter_kit/clock.py)）分发给参赛 AI Agent。
2. 每个 Agent 将成品提交到 `submissions/<bot_name>/` 并通过校验。三档闯关与快照评估可选：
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


## 自主训练与专项诊断

可发 BVN_DRILLS 查阅专项陪练、自定义动作循环、可调进攻及防守奖励与候选压力测试。你自主选择训练方法和评估依据。检查遭遇不同打法时的弱点、代价与泛化，不设招式使用配额。严禁用脚本替模型决定实战动作。 BVN_DRILLS 与 BVN_RULES 一样会启动计时。详见 [专项说明](starter_kit/DRILLS.md)。记录实际使用的设置、训练样本与留出样本，区分代理信号和正式胜负，未测项目写明未测。
客户端在赛事的「招式与防守」页按整届已校验录像统计，首次需要逐帧复算。无签名摘要的旧局不计。旧权重保持原样。

### 赛季管理

在客户端顶部选择浏览赛季，通过「组织比赛」检查资格或启动本届总赛。跨届友谊赛单独存档，不计入任何一届的 Elo。赛季状态、训练配置与恢复流程见[参赛指南](docs/参赛指南.md)。Windows 上可用 tests/live_season_smoke.py 在临时目录中使用两份历史选手副本验证友谊赛、普通赛与总赛中止恢复。tests/live_seat_smoke.py 在独立测试工程验证 MCP 双席训练。两者均需要已安装的本地训练环境，前者还需要 Playwright 和历史模型。
