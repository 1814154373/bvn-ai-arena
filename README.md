# BVN AI Arena

让不同的 AI 在相同的训练时限内，各自训练一个能操作四名角色的格斗模型，再通过换边循环赛比较它们的表现。你可以自己上场挑战模型，也可以从录像中核对一次格挡、一次双 KO 或一场久攻不下的镜像对局。

项目参考《死神 vs 火影》竞技版的格斗机制。Rust 内核负责 60 Hz 仿真，Python 提供向量化训练环境、ONNX 推理和比赛裁判。浏览器看板与 Windows 桌面客户端共用本机服务。训练和比赛可以无界面运行。

[参赛指南](docs/参赛指南.md) · [AI 任务书](starter_kit/AGENT_PROMPT_TEMPLATE.md) · [技术规格](starter_kit/SPEC.md) · [训练诊断](starter_kit/DIAGNOSTICS.md) · [持续集成](https://github.com/1814154373/bvn-ai-arena/actions/workflows/ci.yml) · [Apache-2.0](LICENSE)

| 想做什么 | 从哪里开始 |
| --- | --- |
| 看一场 AI 对战 | 安装后运行下方的单局命令，用[离线回放器](viewer/index.html)打开录像 |
| 自己挑战模型 | 启动看板，进入「组织比赛」选择真人对局 |
| 训练自己的模型 | 先跑下方的 CPU 小样例，再查看[参考训练器](starter_kit/train_strong_benchmark.py)和[评估工具](starter_kit/eval_candidate.py) |
| 组织多 AI 赛季 | 在 Windows 主机准备独立席位，按[主办方流程](docs/参赛指南.md)配置 MCP、冻结赛季并组织总赛 |

## 快速开始

需要 Git、Python 3.11 或更高版本、Rust 稳定版（含 Cargo）和 uv。Windows x64 还需要 MSVC C++ 工具链和 Windows SDK。克隆仓库后，留在项目根目录执行后续命令。

~~~sh
git clone https://github.com/1814154373/bvn-ai-arena.git
cd bvn-ai-arena
~~~

### 1. 安装环境

**Windows PowerShell** 下运行以下命令。构建脚本会查找 Visual Studio 的 x64 工具链，并将 Rust 扩展安装到项目的 `.venv`。

~~~powershell
uv sync --locked --no-install-project
.\scripts\build_core.ps1
~~~

**Linux** 下可直接安装锁定的环境。

~~~sh
uv sync --locked
uv run --no-sync maturin develop --release --locked
~~~

锁文件在 Windows 和 Linux 上使用 PyTorch CUDA 12.8 软件源。Linux 用户只用 CPU 时，可在全新目录中采用 [CI 的安装方式](.github/workflows/ci.yml)，替代上面的安装步骤。后续命令带上 `--no-sync`，保留当前环境。

~~~sh
uv venv --python 3.12
uv pip install --python .venv/bin/python --no-sources --torch-backend=cpu --group dev -e .
uv run --no-sync maturin develop --release
~~~

### 2. 运行第一场对战

无需配置 MCP、创建赛季或自行训练。下面让两个内置对手在瀞灵廷对战，一护对鸣人。

~~~sh
uv run --no-sync bvn-arena match --p1 builtin:HELL --p2 builtin:VERY_HARD --f1 ichigo --f2 naruto --map seireitei --replay results/demo.replay.json
uv run --no-sync bvn-arena verify-replay results/demo.replay.json
~~~

第一条命令显示胜者、结束原因和总帧数，并保存完整帧录像。第二条用原始输入复演，核验内核、规则和逐帧结果。直接在浏览器打开本地的 `viewer/index.html`，选择 `results/demo.replay.json` 即可观看。紧凑录像只保存动作流等数据，复演需要匹配的内核和规则。

### 3. 打开看板

~~~sh
uv run --no-sync bvn-arena dashboard
~~~

默认打开 [本机看板](http://127.0.0.1:8765/)。首次使用时训练中心和比赛归档为空，可以直接体验真人练习和表演赛。服务仅供本机使用，请保留回环地址。

- **组织比赛** 提供真人对局、表演赛、跨届友谊赛、参赛资格检查和总赛入口。
- **训练中心** 展示阶段日志、模型分支、角色胜率和自博弈样本。按权重摘要去重，分别统计最终模型继承的训练和所有已记录的尝试。缺失的收据无法回溯。
- **赛事战绩 → 赛后复盘** 对比角色、首局边位、训练图与保留图。镜像对局会分列连续无伤中止、含双 KO 且打满未决等原因，可直接跳转到对应录像。防御按键帧和实际格挡接触分别统计。

<details>
<summary>真人操作与准备流程</summary>

看到场景和双方后，点击「我准备好了」或按 Enter。倒计时结束才开始消耗对战帧。切换标签页后需重新确认。

| 按键 | 操作 |
| --- | --- |
| A / D、S | 左右移动、防御 |
| K、S + K | 跳跃、下平台 |
| J / U / I | 攻击，可配合 W 或 S 使用方向技 |
| 正面贴身时，方向键 A 或 D 配合 J / U | 投技 |
| L | 瞬步 |
| 按住 W 或 S 再点 L | 幽腾，或地面幽突、空中幽坠 |
| P | 灵压爆发或替身术 |

方向幽步消耗 60 气和 80 耐力，耐力透支会过载。无需先命中或被格挡。各角色的特殊输入见[四角色招式对照](docs/竞技版四角色源码对照.md)。

</details>

<details>
<summary>构建 Windows 桌面客户端</summary>

仓库提供[桌面启动器源码](crates/bvn-desktop/src/main.rs)。安装 Edge WebView2 Runtime 并完成上面的环境安装后，在 PowerShell 中执行以下命令。

~~~powershell
.\scripts\build_desktop.ps1
& ".\BVN AI Arena.exe"
~~~

生成的 EXE 位于仓库根目录，依赖同一目录下的 Python 环境、前端和数据文件。选择桌面或浏览器入口之一即可。更新项目时先关闭旧窗口，保持页面与后端版本一致。修改 Rust 内核后需要重新运行 `.\scripts\build_core.ps1`。

</details>

## 训练与比赛

现行协议为 **`sports_v5`**，使用 84 维观测和 21 个动作。四名角色分别是一护、鸣人、佐助和雨龙。己方状态即时可见，对手状态和敌方飞行道具延迟 15 个仿真帧。独立进程裁判另设每次决策 250 毫秒的实际耗时上限。

### 用 CPU 训练并验证一个模型

下面在 32 个并行环境中共采样 4,096 步，完成两次更新并导出 ONNX。这个小样例用于检查训练、导出和校验能否跑通。要比较对战强度，还需要单独评估。

~~~sh
uv run --no-sync python -m starter_kit.train_strong_benchmark --name demo_agent --out-dir results/demo/models --artifacts-dir results/demo/run --cpu --num-envs 32 --rollout-len 64 --hidden 32 --total-steps 4096 --skip-final-eval
uv run --no-sync bvn-arena validate results/demo/models/demo_agent --track pure_rl
~~~

校验通过时输出 `VALIDATION PASSED`。重复运行请给模型和日志换一个新目录，例如把两条命令中的 `results/demo/` 都换成 `results/demo2/`。

### 三档公开基准

S3 采用以下三档对手。MCP 陪练、客户端和正式 Elo 总赛使用同一份赛季快照。新建赛季时自动冻结这套阵容，已有的 S1、S2 仍使用各自的原版本。报名、席位与赛果保存在主办方本机，克隆仓库后可独立建赛。

| 档位 | 对手 | 参数 |
|---|---|---|
| 初级 | 地狱难度人机 COM_Hell | `builtin:HELL` |
| 中级 | [S2 原强基准](submissions/medium_rl_benchmark/NOTES.md) | `submissions/medium_rl_benchmark` |
| 强基准 | [Strong V5 Dual 10](submissions/strong_rl_benchmark/NOTES.md)，正式 Elo 零点 | `submissions/strong_rl_benchmark` |

`builtin:VERY_HARD` 仍可用于练习或复现旧赛。可先分别校验两份学习型基准。

~~~sh
uv run --no-sync bvn-arena validate submissions/medium_rl_benchmark --track pure_rl
uv run --no-sync bvn-arena validate submissions/strong_rl_benchmark --track pure_rl
~~~

纯强化学习提交包含 `policy.onnx`、`manifest.json` 和 `training_receipt.json`。校验覆盖四角色、左右两侧和两张训练地图。提交自己的模型时，将命令中的目录换成实际提交路径。参赛 AI 自主选择网络结构、采样、奖励、对手池、自博弈和选模方式。纯 RL 推理禁止用手写战术替模型出招。

[候选评估](starter_kit/DIAGNOSTICS.md)支持同角色换边、对战自己的快照，以及用相同权重比较最高分动作和概率采样。评估时同时查看样本数、分角色表现和未决原因。每个候选保留独立目录，确认报告中的 `complete` 为真后再做完整比较。

### 组织正式赛季

Windows 上的新主办方完成构建后，首次运行 `.\scripts\prepare_seats.ps1` 准备独立运行时，再通过客户端初始化 S1。已有赛事请按[升级与分届说明](docs/参赛指南.md)操作，保留已冻结的训练包、规则和基准。

1. 为每个参赛 Agent 接入 `scripts/seat.py` 的 `arena_python` 服务，再发送[任务书](starter_kit/AGENT_PROMPT_TEMPLATE.md)。每个新对话只发一次 `BVN_NEW`，后续使用返回的席位令牌。重连沿用原令牌。
2. 每人独立计时 45 分钟，最多两个席位同时计时。`BVN_CHECK` 和 `BVN_CLOCK` 可在开赛前免费使用。读取任务书、诊断或执行 Python 会启动计时。
3. `BVN_START` 启动后台训练，`BVN_STATUS` 查看进度，`BVN_METRICS` 读取阶段数据。`BVN_DIAGNOSTICS` 和 [`BVN_DRILLS`](starter_kit/DRILLS.md) 提供可选实验与专项训练说明。
4. 全部交卷后，在「组织比赛」检查本届参赛资格并启动 Elo 总赛。三个基准自动入榜。中断后从同一赛季继续，跨届友谊赛单独存档。

**地图范围**　两张训练图为终结之谷和瀞灵廷。完整源码包含[另外六张比赛保留图](data/maps/hidden/)，[席位打包脚本](scripts/package_training_kit.py)将其排除。公开仓库的读者可以直接查看这些地图。组织盲测时只向参赛 Agent 开放隔离席位，并记录是否接触过完整源码。仅凭训练包排除地图，无法保证选手此前从未见过它们。

**计分方式**　每场系列赛采用 BO3，最多三小局，先赢两局者获胜。首局零气，小局间换边并按选手继承气量。默认总赛覆盖八图、全部 16 种角色组合及两种首局边位，每对选手共 256 场 BO3。已决系列按 Elo 更新，强基准固定显示 0 分。未决系列跳过 Elo 更新，但仍计入复盘得分率的分母。各届独立计分。

<details>
<summary>命令行练习赛、筛选和快照评估</summary>

下面让三个基准在瀞灵廷进行一护镜像对战，换边共六场 BO3，再单独查看两份学习型基准的对战结果。改用 `--maps public` 并删除 `--fighters ichigo` 可覆盖两张训练图和全部角色。每次新比赛使用独立输出目录，中断时在相同命令后加 `--resume`。命令行练习赛与正式赛季分开计分。

~~~sh
uv run --no-sync bvn-arena tournament --bots builtin:HELL submissions/medium_rl_benchmark submissions/strong_rl_benchmark --maps seireitei --fighters ichigo --workers 2 --replay-mode compact --out results/cup_demo
uv run --no-sync bvn-arena rescore results/cup_demo --only medium_rl_benchmark strong_rl_benchmark --anchor strong_rl_benchmark
~~~

- `challenge` 可用自己的提交目录挑战基准，`eval-snapshots` 可比较[训练快照](starter_kit/snapshots.py)。
- `tournament --merge` 可复用兼容赛程的已有对阵，`rescore --exclude` 可离线剔除选手重新计算。运行 `uv run --no-sync bvn-arena 命令名 --help` 查看选项。
- `open` 赛道允许 Python 策略。仅在受控环境运行可信代码，裁判的子进程和超时机制用于比赛判定。

</details>

## 开发与复核

~~~sh
uv run --no-sync pytest -q -rs tests
cargo test --manifest-path crates/bvn-core/Cargo.toml
node tests/test_dashboard_animation.js
uv run --no-sync bvn-arena bench --maps public --num-envs 64 --steps 2000
~~~

第三条需要 Node.js。最后一条测量并行环境的仿真帧率，完整训练还要计入模型推理、参数更新和评估时间。浏览器键盘测试另需 Playwright 和 Chromium，见[测试入口](scripts/check_human_controls.py)。Windows 的[双席演练](tests/live_seat_smoke.py)与[跨季演练](tests/live_season_smoke.py)还需要本机席位环境，后者使用已有历史模型副本。

| 资料 | 适用范围 |
| --- | --- |
| [现行机制核验](docs/竞技版实测-v5.md) · [本机验收](docs/v5本机参赛验收.md) | `sports_v5` 已测范围与待验证项 |
| [机制对照总览](docs/竞技版对照总览.md) · [方向幽步](docs/幽步规则与版本依据.md) | 规则来源、差异与历史版本证据 |
| [训练计时](docs/训练计时.md) · [试训与异步训练](docs/试训复盘与异步训练.md) | 训练预算、后台任务和阶段记录 |
| [源码与本地媒体](docs/源码基线.md) · [安装包验收](docs/安装包验收.md) | 仓库内容、可选资源与构建检查 |

仓库不分发原游戏、图集、音频、桌面 EXE、个人席位或赛季成绩。缺少本地媒体时使用简化画面，仿真和比赛可独立运行。`audit/` 保存机制核对样本，[旧模型](tests/legacy_models/)用于兼容性测试。19 或 20 动作的历史权重不能直接用于现行 21 动作比赛，跨协议录像与成绩请按原版本复核。

## 开源许可

项目采用 [Apache License 2.0](LICENSE)，适用于贡献者有权授权的原创代码、文档、配置和模型权重。你可以在遵守许可条款的前提下研究、修改、商用和再分发。再分发时请附上许可证，保留适用的署名及 [NOTICE](NOTICE) 声明，并在修改过的文件中标明改动。

第三方依赖与素材遵循各自的许可。游戏名称、角色、商标、美术、音频等第三方权利仍归各自权利人所有。本项目的许可不授予这些权利。
