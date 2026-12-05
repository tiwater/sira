# LIBERO-Pro 搬运失败诊断

旧策略在 12 个双物体回合中只完成 1 个。其余回合里有 7 个先后发出了两次释放命令，4 个在首次定位就停了。复核真实物体的初末位置后，7 个双释放失败全都有非目标物体向篮筐靠近至少 10 厘米。Long 0 布局 10 就是一例。要求搬运字母汤和番茄酱，最后字母汤距篮筐中心约 1.4 厘米，黄油从 20.8 厘米移到 4.8 厘米，番茄酱始终距篮筐 53.4 厘米。先前把这批失败优先归因于放置精度，证据不足。[历史逐物体记录](identity-audit/historical.json)

## 冻结后的端到端成绩

在此前未用的 swap 布局 30、31 上，使用冻结代码和在线视觉模型，双物体 Long **3/6**，单物体 Object **6/8**。分数来自本地原生仿真，全部 14 回合都初始化并实际执行了动作。

* Long 三条双物体指令各两个布局，分别得到 0/2、1/2、2/2。三个失败的轨迹不同。一次非目标番茄调味酱向篮筐靠近、随后未取得完整的新定位；一次两件目标都向篮筐靠近，但松爪后观察满 40 步仍未完成；一次连抓取前的接近动作都没有得到确认。[双物体逐回合审计](identity-audit/heldout-live-long.json)
* Object 的 8 个目标都向篮筐靠近，均未发现非目标物向篮筐靠近 10 厘米。沙拉酱和橙汁各有一个布局，松爪后已观察满 40 步，裁判仍判 0。进一步查放置几何与物体是否脱离夹爪，需要这类回合的证据；继续增加等待时间缺少依据。[单物体逐回合审计](identity-audit/heldout-live-object.json)

## 从失败提取的两个系统需求

### EvidenceScene 应让策略知道，当前能确认什么，以及何时知道

对一次搬运，策略需要跨视角保持来源物和容器的身份，并能查询目标是否随夹爪移动、松爪后是否已分离、物体是否落在容器内。每个判断应关联支持它的观测、相机、观测时间与场景版本；证据被遮挡、相互矛盾或已过时，应说明哪条关系仍未知。时效按三个时刻核查：证据何时出现、感知端何时发布、策略何时使用。只有首个时刻存在、又错过了决策窗口，才有依据追查处理或消费延迟。

旧回合出现了目标身份漂移；冻结后的 8 个 Object 回合里，6 个成功回合的最终释放回执是原生终止，另 2 个回合观察满 40 步仍未确认。现有 LIBERO 接口没有给出可独立查询的“物体已脱离夹爪”和“物体在容器内”证据。这定位了策略接口的缺口。该路径使用试验自己的感知宿主，因此这些回执不能直接定位为 EvidenceScene 后端误报或发布延迟。[当前宿主](../../benchmarks/libero_joint_grounding.py) · [冻结回合](identity-audit/heldout-live-object.json)

### SIRA 应让可重复的执行与恢复依赖明确的证据条件

大模型适合解释新指令、消解语义歧义、提出计划。对已定义的搬运技能，运行时应复用已绑定的实体，按场景版本重新验证动作前提，记录动作回执，单独核查动作效果，再决定推进、补看还是暂停。发生中断时从已知进度核对宿主和感知证据；未知物理结果保留待核对。当前代码已有动作日志和身份绑定，EvidenceScene 客户端也已有重验证及候选视点评估接口；具体缺口在于把这些能力接入同一技能的正常执行路径。例如第二件物体身份仍有效时，当前 LIBERO 策略还会调用视觉模型重新选择容器内的落点。是否可省去这次调用，取决于原落点和周围净空是否仍有新观测支持。[执行路径](../../benchmarks/libero_joint_grounding.py) · [已有感知接口](../../src/sira/evidencescene_client.py)

**验收方式。** 先固定动作轨迹，遮住原生裁判，在每个决策时刻重放当时可见的观测，分别记录关系判断的误报、漏报、未知比例与发布延迟；中间关系没有独立标注的标为未评，整题分数仅用于整题。再固定感知输出和模型版本，比较新旧执行器的完成率、重复模型调用、结果未知时的重复动作以及中断恢复。已经分析过的布局只作回归。预先留出新物体、容器或任务，冻结规则后做在线评估，再用第二个仿真平台检验迁移。公开训练图例单列披露，测试真值仅供离线评分。

两项需求的可执行故障案例、原生盲测和基线见[双项目搬运验收](../transport-acceptance/README.md)。

## 配对实验

分子是原生裁判确认完成的回合，分母包含预选面板上所有回合，包括主动停止、视觉超时。RAX 对提前停止的回合给零分，并另设正式成功率资格。这里的完成数用于评估我们的端到端水平。每一行只作行内比较。动作与身份实验的阶段指标分开记录。[原生统计和资格标记](results.json) · [按物体与任务汇总](identity-audit/summary.json)

| 仿真任务及 swap 布局 | 对照与变更 | 原生完成数 | 观察 |
| --- | --- | ---: | --- |
| Long 三条双物体指令，16–19 | 原联合定位 → 保持来源身份 → 再加入训练图例 | 0/12 → 1/12 → 4/12 | 至少一件非目标物朝篮筐靠近 10 厘米的回合从 6 降到 5，再降到 1。前两组冻结完全相同的视觉判断，图例组重新进行视觉判断。 |
| Long 同三条指令，20–23 | 固定相机 → 固定相机加腕部相机 | 3/12 → 5/12 | 未执行任何一步的回合从 3 降到 1。奶油奶酪加黄油这一指令从 1/4 到 3/4，另外两条各保持 1/4。 |
| Object 四条单物体指令，24–25 | 原联合定位 → 使用同一份训练图例 | 2/8 → 4/8 | 四类目标均未作为前述 Long 面板的搬运目标。非目标物靠近篮筐的回合从 2 降到 0，8 个目标全部向篮筐靠近至少 10 厘米。 |
| Object 同四条指令，26–27 | 松爪即结束 → 最后松爪后继续观测 | 5/8 → 7/8 | 冻结首帧与感知输出。两次新增成功分别发生在松爪后的第 1、2 个控制步；另一个失败在观察满 40 步后仍为 0。 |
| Long 同三条指令，28–29 | 同一组双视角感知，松爪即结束 → 中途测开度、最终观测 | 4/6 → 4/6 | 4 个成功布局完全相同。一个回合第二次视觉请求超时，一个回合无法重新确认第二个物体。两者都留在分母。 |

“靠近”取物体相对篮筐中心在水平面上的距离净减量，只作离线诊断。碰撞也可能使旁物移动。入筐与整题完成一律取仿真器原生判定。不同布局上的分数不拼成一个总体成功率，模型在线视觉判断也可能波动。

## 修复及其边界

1. **保留物体身份，重新观测才继续。** 原感知端在第二次取物时重新识别整幅场景，可能把另一个包装赋予同一目标名称。现在把初始身份绑定到本回合、相机、标定以及所指像素的 RGB 和实测深度。搬运一件后，余下目标必须在同一已配准视角提供新的外观和深度证据。视角变化、遮挡、时间回退或证据不一致会中止这一绑定。宿主只把当下观测的点反投影给策略。固定相机被牛奶挡住奶油奶酪时，腕部视角可以提供独立依据；只能从腕部看到的来源物先取。[身份保持实现](../../src/sira/visual_binding.py) · [感知和宿主实现](../../benchmarks/libero_joint_grounding.py)
2. **给第一次识别提供已知外观。** 采用公开 LIBERO-Object 训练示范，全部 10 个类别各取最先通过一致提取规则的 3 段。利用记录的闭爪时刻、实测末端坐标和训练相机标定，从抓取前后的真实 RGB 变化区域截取对象。类别名来自训练指令。整张图例是新增训练信息，使用的这些类别并非零样本。图例只帮助识别包装，场景坐标仍由当前图像提供。用归档的标定与原始训练文件重新生成，图像与清单逐字节一致。[训练数据来源](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_object) · [文件、许可和版本](identity-training/dataset.json) · [训练图例](identity-training/references.png)
3. **给最后一次释放留下物理演化时间。** 原宿主发送松爪指令并推进 12 个原生控制步，返回后仿真随即暂停。逐帧回放 Object 24–25，8/8 完整复现了原动作、回执及步数。在 4 个原失败中，保持已打开的夹爪和零末端位移，3 个在接下来的至多 5 步内达到原生成功。剩余 1 个经过 40 步仍失败。此项是已结束策略的干预，不改写原来 4/8 的记录。新策略在最后一次释放将观测纳入本次运行。[干预的逐回合原生回执](identity-audit/timing-replay.json)
4. **区分松爪、可见运动停止和任务完成。** 宿主每次执行一次松爪，先消耗本回合的动作授权，再下发命令；开度参照本次操作之前测得的张开宽度。中途测得张开后，策略必须重新观测剩余目标。最后一次可在零位移下保持当前控制设定，最多 40 步（20 Hz 下 2 秒），由原生终止信号或连续两个观测窗口内可见 RGB-D 与开度稳定结束。证据缺失、开度异常或超时返回未确认；策略停止，避免在未知结果上重试。试过每次松爪都等全画面静止，在 Long 26–27 得到 0/6，其中 4 个在第一个物品的释放之后超时，2 个在搬运时失去夹持。保留了该负结果。成功标记始终由评测器给出。[逐次等待的记录](identity-audit/release-each-long.json) · [最终释放的配对记录](identity-audit/release-final-long.json)
5. **修正动作审计的可变参数。** 策略会复用“已经发出释放指令的物品”列表。旧 MCP 日志保留列表引用，后续加入的物品会出现在更早的调用记录里。现在分派时对参数取快照，覆盖正常返回和回执丢失。旧回执保留原样；释放实验在新日志实现下重新原生回放，逐条核对两组相同的感知结果、路径和释放前动作，再读取裁判结果。14 对回合的非释放动作回执、公开感知与路径全部一致。84 项相关回归测试通过。[配对核验](identity-audit/release-pairs.json) · [执行代理](../../src/sira/sandbox.py) · [回归测试](../../tests/test_architecture_contracts.py)

本轮运行使用本机 RTX 4090 D 和 RAX 锁定的第一版 LIBERO-Pro。感知端只得到公开指令、现场 RGB-D、相机标定、夹爪和可选训练图例。独立离线诊断才读取仿真器物体真值；没有把真值、指定任务的物体坐标或针对布局的分支加入策略。RGB-D 连续性阈值针对该仿真传感器，尚未在其他平台验证。RoboCasa 还存在目标和承载面不可见的问题，BEHAVIOR 有导航和手臂运动中的夹持问题，HumanoidArena 有抓取和关节跟踪问题。上述根因对应的修复证据目前集中在 LIBERO。[环境版本](environment.json) · [其他平台的原生结果](README.md)

## 复现

从仓库根目录运行。设置 RAX 的已安装 LIBERO-Pro checkout、能加载 NumPy、msgpack、Pillow、OpenCV 和 h5py 的宿主解释器，以及输出根目录。在线感知需要与原实验相同的视觉模型配置。冻结回放仅使用公开 RGB 图像哈希对应的感知输出。双视角实验核对两张图像。超时的图像对应原始错误，回放也保留该错误。每组输出使用新目录。

```bash
export PYTHONPATH="$PWD/src:$PWD:$RAX_LIBERO_ROOT"
study=experiments/long-horizon-pilot
packets="$study/identity-audit/packets"

"$HOST_PYTHON" -m benchmarks.libero_identity_references --demos "$DEMO_DIR" \
  --calibration "$study/identity-training/references.json" --out "$RUN_ROOT/rebuilt-bank"
cmp "$RUN_ROOT/rebuilt-bank/references.png" "$study/identity-training/references.png"

"$HOST_PYTHON" -m benchmarks.libero_joint_grounding --out "$RUN_ROOT/old" \
  --unbound --release command --layouts 16 17 18 19
"$HOST_PYTHON" "$study/replay_identity_panel.py" --out "$RUN_ROOT/bind-only" \
  --public-packets "$packets/binding.json"
"$HOST_PYTHON" -m benchmarks.libero_joint_grounding --out "$RUN_ROOT/with-examples" \
  --identity-references "$study/identity-training" --release command --layouts 16 17 18 19
"$HOST_PYTHON" -m benchmarks.libero_joint_grounding --out "$RUN_ROOT/live-long" \
  --identity-references "$study/identity-training" --wrist-view --layouts 30 31

"$HOST_PYTHON" "$study/replay_identity_panel.py" --out "$RUN_ROOT/timing-base" \
  --public-packets "$packets/object-timing.json" --release-study --command-control --layouts 24 25
"$HOST_PYTHON" "$study/settling_diagnostic.py" --cases "$RUN_ROOT/timing-base" --out "$RUN_ROOT/timing"
for group in object long; do
  arm=--release-study
  if [ "$group" = long ]; then arm=--long-release-study; fi
  "$HOST_PYTHON" "$study/replay_identity_panel.py" --out "$RUN_ROOT/$group-base" \
    --public-packets "$packets/$group-final.json" "$arm" --command-control
  "$HOST_PYTHON" "$study/replay_identity_panel.py" --out "$RUN_ROOT/$group-final" \
    --public-packets "$packets/$group-final.json" "$arm"
done
```

数据准备时有一次宿主启动缺少 msgpack，尚未创建仿真回合。改用锁定环境的宿主解释器后重跑。上表保留已初始化回合的全部失败。训练裁剪与拼图来自上述固定版本的公开数据集，使用其 Apache-2.0 许可。[许可文本](../../LICENSE)

归档 `release-live-*` 记录冻结包的来源，`release-control-*`、`release-final-*` 是同批视觉判断的原生配对复演；它们不是额外的独立样本。

## 面板选择与各阶段冻结记录

The policy asks the perception owner for all remaining sources at reset and again after a release. The old owner labels each view independently. The LIBERO simulator owns RGB-D, calibration and measured gripper state. SIRA owns the transport sequence. The evaluator alone owns object poses and success. Completed prior episodes may be audited offline using the initial and final operator snapshots. These snapshots never enter the new perception owner or guide its pixel annotations.

Before inspecting the new layouts, freeze the evaluation panel to swap layouts 16–19 of Long 0, 1 and 7. Compare the original policy with the same movement and release code using an observation-grounded identity owner. Train visual references only from the separate public LIBERO-Object training demonstrations. Keep all failures and abstentions. Measure correct object transport separately from adjudicated success. The added training evidence is part of the treatment. The initial four development layouts and historical pilot receipts are available for diagnosis. The experiment is simulator only.

A historical zero-motion reset in Long 1 shows the second, blue package at the edge of the public wrist RGB image while the fixed camera has no unobstructed view of it. For an independent follow-up, preselect swap layouts 20–23 of all three tasks. Compare single-view and two-view owners using the same frozen training references, transport policy, action limits and simulator. The second owner may ground a visible point in either calibrated RGB-D view. It must resolve that point using depth and calibration from that same view. Prioritize a target visible only from the movable wrist before the arm changes that view. Later observations require an unchanged supporting patch from at least one registered view. No new robot action is introduced.

For a separate transfer check, use four previously untested LIBERO-Object instructions (salad dressing, BBQ sauce, chocolate pudding and orange juice) on swap layouts 24 and 25. These categories have training references in the bank built for all ten original Object tasks. None was a requested target in the Long panels. Compare the original owner and the single-view reference owner. A single-source instruction needs no second-target memory, so this also checks initial recognition without the continuity mechanism. Keep the same transport code and do not change settings after seeing results.

A final timing diagnostic uses the eight single-source Object reference episodes. Reproduce the frozen image-keyed perception and every command up through the measured open gripper, verify the original native step count and action results, then advance at most 40 additional native ticks (2 s) at zero OSC displacement with the already open setpoint. This isolates whether stopping the simulation on the last release cut off an evolving outcome. Record the score at the prefix and after observation separately. The diagnostic is an intervention after the frozen policy, outside the reported identity trials, and never retries a grasp or release.

The exact-prefix Object timing intervention changed three original unsuccessful episodes to native successes during the first additional five ticks. Freeze a host release operation before testing on fresh Object swap layouts 26 and 27 for the same four instructions. The host can dispatch one release after measured handling, then hold the already-open setpoint at zero OSC displacement while observing the fixed RGB-D view, jaw opening and native termination. A timeout remains unknown. Compare the existing policy against this operation with identical initial public perception. Also run the resulting two-view transport system on Long 0, 1 and 7 layouts 26 and 27 to exercise continuation to a second object. All new cases are kept.

On the six Long cases the global quietness gate timed out after four first releases. The other two stopped before releasing. A measured open jaw permits requesting a new observation of the next source. Global stillness does not establish containment. Freeze an intermediate-open/final-observe policy, maintaining the same observation thresholds and control commands. Reserve Long layouts 28 and 29 of all three tasks to compare this policy with the immediate-return control. Freeze the control's perception packets for both camera images before each matched replay. For the eight Object cases compare the final policy with the same existing public control packets.

After the paired comparison, freeze the final system without further parameter changes. Test it end-to-end with live perception on untouched swap layouts 30–31, all three Long instructions (six cases) and the same four Object instructions (eight cases). This panel includes network failures, abstentions and all attempts.
