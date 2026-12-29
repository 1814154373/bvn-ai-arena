# 自主训练与对照评估

BVN_METRICS 在本席读取 results 下最近更新的一级子目录中的 latest.json，以及独立的 results/diagnostics.json。会话令牌规则与 BVN_RULES 相同。BVN_METRICS 和 BVN_DIAGNOSTICS 均计时。运行中的作业可继续训练。自定义训练器也可写相同格式。诊断属于选手自报，不影响正式 Elo。

## 可选实验变量

共享 GRU 默认采用共享输出层、等权角色组合、通用课程和奖励。你可以自行更改训练器、网络、奖励、课程、采样方法、对手池与选模标准，无须使用这些开关。只提交符合 pure_rl 规则的策略。训练时不得把对局内的手写动作规则带入推理。

- --fighter-weights 控制并行环境的比例。按一护、鸣人、佐助、雨龙给四个正数。小环境数或极端比例可能遗漏组合，以实际覆盖日志为准。
- --fighter-heads 给每名角色独立的策略和价值输出层，仍共享编码器和 GRU。续训保持相同结构和 hidden。
- --loss-weights 控制各角色在 PPO、熵及价值损失中的相对权重。每项从 0.00001 到 100000。--decision-only 只在有多个合法动作的帧计算策略损失，价值仍用所有有效帧。
- --snapshot-mode sample 或 argmax 决定历史快照对手如何行动。默认 sample。--deterministic-eval 决定导出模型是否取最高分动作，与快照设置相互独立。训练器内部的快速评估固定取最高分。最终候选请按实际 manifest 复测。
- --legacy-curriculum 可选用历史的角色专属位置奖励与对手池。主动尝试奖励默认关闭，可用 --attempt-bonus-start 开启。默认不会替特定角色提高权重。
- plan.json 支持 loss_weights 数组、snapshot_mode 字符串和 opponents 对象，保留 reason，每次完整替换。结构与环境比例在新分支启动时选择。训练期间可以选择不同分支、结束时机和提交版本。

opponents 可以把内置对手名映射到相对权重，每项为 0.00001 到 100000 的正数。可用 builtin:L0、builtin:L1、builtin:L1_SPAM_ATTACK、builtin:L1_SPAM_RANGED、builtin:L2、builtin:L3、builtin:VERY_HARD、builtin:HELL。设置后替换阶段脚本池，未指定 selfplay 时仅用这份池。若同时配置 drills，先抽取专项，再在剩余概率中按 selfplay 抽取快照，余下概率按 opponents 权重分配。已开局的对手保持到本局结束。新版的 stalls 和 max_gap 分别记录完成局中无伤中止次数和最长无伤帧数。

## 诊断已导出的候选

将下面的路径换成本席已有候选目录。self 会独立加载同一份模型两次，也可传自己的其他分支或公开对手。--mirror 限同角色换边，移除后覆盖所有角色配对。两个公开地图各自结算。训练和测试共用个人时钟，长评估可用 BVN_START。保留不同候选的原始报告，最近一次供客户端展示的报告写到 results/diagnostics.json。

~~~python
import subprocess, sys
subprocess.run([sys.executable, "starter_kit/eval_candidate.py", "--bot", "results/a/候选名",
                "--opponents", "self", "--mirror", "--diagnostics", "--seeds", "1"], check=True)
~~~

训练分组为 fighters、pairs、maps、opponents。rate 按完成局数计算，未决计入分母。macro 仅在四角色均有完成局时给出，gap 为最高与最低胜率之差。self_games 统计标记为 self、snap 或 current 的自博弈。top 和 share 是多合法动作帧中最高频动作编号与百分比。阶段累计数据不等同于最终模型能力。

评估按对手、角色统计系列胜场和未决，另按小局统计双 KO、无伤害中止、投射物抵消事件、最长连续无伤害帧、最长重复决策次数。加 --compare-modes 可使用相同候选权重分别按最高分和概率采样跑同一赛程。只改变被测方，包含 self 在内的对手保持原 manifest。不会改文件，也不替你选择最终推理方式。自行选定后应按交付配置复验。两轮原始结果在 comparisons 中，含 mode、deterministic，以及每个对手的系列结果。所有诊断每四场 BO3 保存一次中间结果，complete 为 false 表示尚未完成，不应用于完整排名。建议长评估走 BVN_START，BVN_STATUS 看进度，BVN_METRICS 看已完成样本。避免同时写同一文件。

逐局数据在 opponents 下的 series_rows，含地图、种子、边位、伤害和动作次数。只用于赛后分析。换边与确定性复测可能重复相同轨迹。无动作配额，不规定如何处理这些指标。可用自己的评分函数或人工比较候选，说明取舍并保留独立复测条件。
