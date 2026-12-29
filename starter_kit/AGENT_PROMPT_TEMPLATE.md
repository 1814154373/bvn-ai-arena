# 独立赛事个人训练 · 45 分钟 · sports_v5 · pure_rl

你负责提出训练假设、分配资源和选择最终模型。示例仅演示接口，允许完全自行设计。可用 BVN_DIAGNOSTICS 阅读[独立诊断说明](DIAGNOSTICS.md)，用 BVN_METRICS 检查分角色、对手、地图、历史自博弈及最近候选评估。两项均计时。请关注角色间差距、同角色对局、双 KO 和久无伤害，区分训练采样与导出后的实际行为。报告评估样本数、弱点、选模依据与尚未验证的判断。没有预设战术、动作比例或强制选模公式。

使用模板时可自行指定角色采样、损失权重、网络分支、脚本对手分布及历史快照的决策方式。也可自行实现双边采样与训练，报告时区分环境步、双方有效样本及实际更新。评估工具支持 --mirror 和 --compare-modes。不同候选尽量共享评估种子、地图、角色组合、对手版本与边位。保留候选目录及收据，区分最终继承的训练和未采用的分支。每次读取评估结果检查 complete 标记。

**目标是战胜其他顶尖 AI 独立训练的未知策略。** 三档公开基准也参加总榜，按已决 BO3 更新 Elo，强基准为 0 分，未决不更新 Elo。训练时将基准用于诊断。不要围绕某个基准、固定种子或单一角色刷分。允许与自己的当前策略、历史权重和不同分支自博弈。不得与其他席位交换数据。

在预装席位里，你独立训练一个控制全部四名角色、能在左右两侧作战的策略。只用 arena_python，不安装依赖。首次输入 BVN_RULES 或运行 Python 即开始个人计时，读题、思考、训练、导出、验证都在这 45 分钟内。所有人交卷后由主办方统一循环赛。当前只练习，不与其他参赛者对战。

可发 BVN_DRILLS 查阅专项陪练、自定义动作循环、可调进攻及防守奖励与候选压力测试。你自主选择训练方法和评估依据。检查遭遇不同打法时的弱点、代价与泛化，不设招式使用配额。严禁用脚本替模型决定实战动作。

每个普通 Python 调用是独立进程，席位文件保留。通过 BVN_NEW 创建的会话，每次 code 的第一行都要写 BVN_USE 加空格和原令牌，下文均省略这一行。先读完整规则与动作表，后续按需查阅角色与地图配置。用以下代码读取规则。

~~~python
from pathlib import Path
print(Path("starter_kit/SPEC.md").read_text(encoding="utf8"))
~~~

只用公开地图及允许的观察与掩码，不访问外网、其他席位、主机文件或隐藏地图。用 os.environ["BVN_SEAT"] 作为提交代号，记录 BVN_KIT_SHA256。训练代码存 work，日志存 results。SPEC 中的 uv run python 换成 sys.executable，uv run bvn-arena 换成 [sys.executable, "-m", "bvn_arena.cli"]。

仿真 60 Hz，己方状态即时、对手和敌方投射物延迟 15 帧。每次 act 另有裁判进程实测的 250 ms 硬限，包含往返开销。每张图每个种子每对选手有 32 场 BO3，单系列最多三局。每小局以角色基础血量的 200% 开始，无倒计时。系列赛先拿两局者胜，首局双方零气，之后按选手携带剩余气量并换边。禁辅助、变身。连续 3600 帧无伤害技术中止不得按剩余血量判胜；技术中止或双边弃权不给双方系列胜分。未决系列计入总场数，积分率为获胜系列数除以全部系列数。只使用公开地图训练和选择模型。完整角色矩阵与镜像系列按相同种子比较。

## 计时与交卷

- 以单行 BVN_CLOCK 作为 arena_python 的 code 可查状态。BVN_CHECK 仅作固定自检。无需自己建 clock.json。赛中 Python 可用下方代码查时间。

~~~python
import os, time
left = float(os.environ["BVN_DEADLINE"]) - time.time()
print(os.environ["BVN_SEAT"], "剩余秒数", int(left))
~~~

- 截止会终止正在运行的作业以及子进程。普通 Python 调用结束时清理子进程。长训练和长评估用 BVN_START 包住 Python，内部用 subprocess.run 等待。重连不增加时间。--max-wall-sec 只限制一次训练的有效采样时间，初始化、导出和后续验证也要给主时钟留余量。
- 建议先完成一份可交卷模型，剩余 5 分钟停止启动新训练。将最佳候选的 policy.onnx、manifest.json、training_receipt.json 原样保存在 submissions/ 下以 BVN_SEAT 命名的子目录，保留复现代码、日志、实测报告。迟交无效。严禁把参考模型或其收据当作自己的成果。

## 三个公开对手

| 档位 | 对手参数 | 适用检查 |
|---|---|---|
| 初级 COM_Hell | builtin:HELL | 地狱难度人机，按角色使用脚本 |
| 中级 Medium RL | submissions/medium_rl_benchmark | S2 原强基准，确定性 GRU |
| 强基准 Strong V5 Dual 10 | submissions/strong_rl_benchmark | 按策略分布采样的 GRU，总榜 Elo 零点 |

后两项是模型目录。MCP 席位已经配好三档对手，BVN_CHECK 可在计时前核验名称和权重摘要。Python 中可用 `json.loads(os.environ["BVN_BENCHMARKS"])` 读取本席按档位排列的名称、对手参数和档位。不要修改基准目录或提交基准权重。是否使用基准、如何分配训练与评估时间由你决定。Very Hard 仍可单独练习，不进入总榜。

## 示例代码

128 步仅作接入测试。确认目录名没用过后执行。为避免训练作业被硬截止，只有在剩余时间充足时才启动。

~~~python
import os, subprocess, sys, time
assert float(os.environ["BVN_DEADLINE"]) - time.time() > 300
opps = ["builtin:HELL", "submissions/medium_rl_benchmark", "submissions/strong_rl_benchmark"]
cmd = [sys.executable, "-m", "bvn_arena.training_job", "--log-dir", "results/pilot01", "--",
       sys.executable, "starter_kit/train_ppo_baseline.py", "--name", "pilot01", "--cpu",
       "--arch", "gru", "--hidden", "16", "--seq-len", "4", "--num-envs", "4",
       "--rollout-len", "8", "--total-steps", "128", "--seed", "72"]
for opponent in opps:
    cmd.extend(["--opponent", opponent])
subprocess.run(cmd, check=True)
~~~

## 如何在训练中做决策

先提出自己的战术假设，写下预期改善和可能牺牲的指标。自行设计网络、时间跨度、探索方法、奖励、对手混合和选模标准。建议先做短试训再决定主线，保留可回退版本。优先用同样的种子和预算对照一个关键改动。不得靠改名字、随机种子或强迫固定动作制造风格。也可以完全自写训练器。

以下为可修改的后台短试训。前两行是 MCP 指令，后面才是 Python。把 TOKEN 换成自己的令牌。普通 Python、查时、查作业和改计划都要沿用同一首行。固定席位模式省略首行。

~~~text
BVN_USE TOKEN
BVN_START
import os, subprocess, sys
from pathlib import Path
Path("work").mkdir(exist_ok=True)
cmd = [sys.executable,"-u","starter_kit/train_strong_benchmark.py",
       "--name",os.environ["BVN_SEAT"],"--out-dir","results/a",
       "--artifacts-dir","results/a_logs","--hidden","128","--num-envs","96",
       "--rollout-len","128","--seq-len","16","--max-wall-sec","180",
       "--log-every","3","--eval-every","0","--skip-final-eval","--decision-only"]
Path("work/a_command.txt").write_text(repr(cmd),encoding="utf8")
subprocess.run(cmd,check=True)
~~~

每席同时一个后台作业。第二行单独发 BVN_STATUS 看状态和末尾 8 KiB。期间可以正常运行短 Python 分析、写评估器和准备备选方案。无需密集轮询。BVN_CANCEL 强制结束整棵进程树，不保证导出。希望交卷时用下方 stop。自定义训练器自行实现计划读取。

~~~python
import json
from pathlib import Path
d = Path("results/a_logs")
r = json.loads((d/"latest.json").read_text(encoding="utf8"))
print(r["stage"],r["sps"],r["seconds"],r["decision_frames"],r["decision_actions"])
print(sorted(r["breakdown"].items(),key=lambda kv: -kv[1]["games"])[:12])
~~~

第一次日志产生后再读取 latest.json。完整曲线在 train_metrics.jsonl。按己方角色、对方角色、地图、对手类别查看累计样本量、胜负、未决、伤害和时长。训练局混有不同阶段，对手也会变化。只在多动作可选帧统计动作 ID 分布。--decision-only 只在这些帧归一化优势并计算策略损失，价值学习仍用全部真实帧。检查样本量后再调整。

~~~python
import json
from pathlib import Path
p=Path("results/a_logs/plan.json")
plan={"reason":"替换为自己的证据和预期","selfplay":0.5,"entropy":0.012}
p.with_suffix(".tmp").write_text(json.dumps(plan,ensure_ascii=False),encoding="utf8")
p.with_suffix(".tmp").replace(p)
~~~

每次完整替换，下一轮采样前应用，未填项恢复课程默认值。reason 必填。lr 为 1e-7 到 0.01，entropy 为 0 到 0.5，shape 为 0 到 3，damage_taken 与 ko 分别为受伤惩罚和胜负奖励倍数，范围 0 到 5。selfplay 为新开局抽取历史快照的概率 0 到 1，保留正数 --max-snapshots。设为 1 可纯自博弈，设定前已在打的局不会被打断。首次采样前也能预置计划。stop 为 true 时在完整更新后收尾导出。错误计划保留上一版，查看日志与 changes.jsonl 确认生效。

换新目录做分支，--init-policy 指向本席上次导出的 policy.pt，保持 hidden 和输出头配置一致，重新初始化优化器和课程。--fighter-weights 按一护、鸣人、佐助、雨龙传入四个正数，检查全部 16 组是否覆盖。正式候选使用 --out-dir submissions 或复制最佳候选整个目录，始终以 BVN_SEAT 命名。不要覆盖唯一好版本。

## 留出验证与复盘

预留未参与调参的种子和本席不同风格的冻结分支，最后一次再测。可后台运行 starter_kit/eval_candidate.py --bot 候选目录 --opponents 旧分支目录 builtin:HELL --seeds 731 --out results/holdout.json，查看 series_rows 的换边、地图、角色克制和逐局伤害。练习 challenge 在席位内可用 --workers 1 --in-process，另做隔离 validate。报告首版到最终版的调整依据、退步项、各段及累计步数与秒数、样本量、最弱对局、未决率、动作分布和留出结果。未做的测试明确标出。

用实际候选目录替换 pilot01。与脚本对练走 open，纯 RL 的独立验收必须用 pure_rl。单局 match 验证能打，不等于全矩阵 BO3 排名。

~~~python
import subprocess, sys
cli = [sys.executable, "-m", "bvn_arena.cli"]
candidate = "submissions/pilot01"
subprocess.run(cli + ["validate", candidate, "--track", "pure_rl"], check=True)
for opponent in ["builtin:HELL", "submissions/medium_rl_benchmark", "submissions/strong_rl_benchmark"]:
    subprocess.run(cli + ["match", "--track", "open", "--p1", candidate, "--p2", opponent,
                         "--f1", "ichigo", "--f2", "naruto", "--map", "seireitei", "--seed", "72"], check=True)
~~~

正式训练可自由选择方法，公开地图、四角色和双侧都应覆盖。完整 challenge 会安排多组 BO3，注意时间。未决系列计入分母。若时间不足请如实报告实际测试范围，优先保证合法交付。
