# 个人训练 · 45 分钟 · sports_v5 · pure_rl

在预装席位里，你独立训练一个控制全部四名角色、能在左右两侧作战的策略。只用 arena_python，不安装依赖。首次输入 BVN_RULES 或运行 Python 即开始个人计时，读题、思考、训练、导出、验证都在这 45 分钟内。所有人交卷后由主办方统一循环赛。当前只练习，不与其他参赛者对战。

每次调用是新进程，文件保留。先读完整规则与动作表，后续按需查阅角色与地图配置。用以下代码读取规则。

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

- 截止会终止正在运行的作业以及子进程。每轮工具调用结束也会清理子进程，使用 subprocess.run 等待训练完成。重连不增加时间。--max-wall-sec 只限制一次训练的有效采样时间，初始化、导出和后续验证也要给主时钟留余量。
- 建议先完成一份可交卷模型，剩余 5 分钟停止启动新训练。将最佳候选的 policy.onnx、manifest.json、training_receipt.json 原样保存在 submissions/ 下以 BVN_SEAT 命名的子目录，保留复现代码、日志、实测报告。迟交无效。严禁把参考模型或其收据当作自己的成果。

## 三个公开对手

| 档位 | 对手参数 | 适用检查 |
|---|---|---|
| 低档 COM_VeryHard | builtin:VERY_HARD | 通用脚本，测试基础攻防、走位和对局终结 |
| 中档 COM_Hell | builtin:HELL | 带角色战术和延迟预测，检查抗压与反击 |
| 学习型强基准 Strong_RL | submissions/strong_rl_benchmark | 600 秒训练的 GRU，检验对学习型策略的泛化 |

基准为公开练习对手。第三项是模型目录，不能写成 builtin:Strong_RL。不要修改基准目录。可以使用三者作训练对手或评估对手，比赛提交必须由本席实际训练产生。基准档位不能推断单个对局必然胜负。

## 示例代码

128 步仅作接入测试。确认目录名没用过后执行。为避免训练作业被硬截止，只有在剩余时间充足时才启动。

~~~python
import os, subprocess, sys, time
assert float(os.environ["BVN_DEADLINE"]) - time.time() > 300
opps = ["builtin:VERY_HARD", "builtin:HELL", "submissions/strong_rl_benchmark"]
cmd = [sys.executable, "-m", "bvn_arena.training_job", "--log-dir", "results/pilot01", "--",
       sys.executable, "starter_kit/train_ppo_baseline.py", "--name", "pilot01", "--cpu",
       "--arch", "gru", "--hidden", "16", "--seq-len", "4", "--num-envs", "4",
       "--rollout-len", "8", "--total-steps", "128", "--seed", "72"]
for opponent in opps:
    cmd.extend(["--opponent", opponent])
subprocess.run(cmd, check=True)
~~~

正式训练可沿用上面的代码。把 results/pilot01 改成新的日志目录，把 --name 后的值改为 os.environ["BVN_SEAT"]，删除 --cpu 即可自动选择可用 GPU。将 --total-steps 及 128 换成 --max-wall-sec 和秒数字符串，例如 "1200"，自行增大网络、并行环境和采样长度。允许自选算法、奖励及自博弈。先检查剩余时间，至少另留五分钟导出和验收。

用实际候选目录替换 pilot01。与脚本对练走 open，纯 RL 的独立验收必须用 pure_rl。单局 match 验证能打，不等于全矩阵 BO3 排名。

~~~python
import subprocess, sys
cli = [sys.executable, "-m", "bvn_arena.cli"]
candidate = "submissions/pilot01"
subprocess.run(cli + ["validate", candidate, "--track", "pure_rl"], check=True)
for opponent in ["builtin:VERY_HARD", "builtin:HELL", "submissions/strong_rl_benchmark"]:
    subprocess.run(cli + ["match", "--track", "open", "--p1", candidate, "--p2", opponent,
                         "--f1", "ichigo", "--f2", "naruto", "--map", "seireitei", "--seed", "72"], check=True)
~~~

正式训练可自由选择方法，公开地图、四角色和双侧都应覆盖。完整 challenge 会安排多组 BO3，注意时间。未决系列计入分母。若时间不足请如实报告实际测试范围，优先保证合法交付。
