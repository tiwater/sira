# 原 experiments 目录的代码去向与回收顺序

盘点基准是 SIRA 提交 `7a6e349` 的顶层 `experiments/`。它包含 25 个实验目录、2,469 个文件、462 个独立路径下的 Python 文件和 2 个 notebook。Python 文件按 Git blob 去重为 423 份内容。其中三个实验组 `trax-2.0-m1`、`goal-v2-20261122`、`goal-v3-simex-parity` 就占 371 个 Python 文件。按实验产物的用途，437 个 Python 文件归入策略、候选或基线归档，余下 25 个是评测、生成、兼容性、诊断或集成脚本。这个分类不认证历史策略的作者或生成来源。

[逐文件索引](experiments-code-index.csv)列出了全部 464 个 Python 和 notebook 路径、原 blob、建议用途、在快照 `be63fa7` 和当前工作树中找到的内容完全相同的副本。当前对照范围是 `benchmarks`、`tests`、`src`、`tools`、`examples`、`docs`、`references` 和 `experiments`。每个原路径最多列一个相同副本，多个原路径可能指向同一份内容。430 个 Python 路径找到了相同副本。其余 32 个 Python 路径和两个 notebook 仍能按原提交读取。最后一列另列部分同相对路径但内容有变化的文件，使用前应比较差异。JSON、轨迹和压缩包内嵌的模型响应不计作独立 Python 文件。

## 优先使用哪些文件

下表中的源路径均相对于原 `experiments/`。可以用 `git show 7a6e349:experiments/long-horizon-pilot/settling_diagnostic.py` 读取一个原文件，无需恢复目录。

| 原文件或实验 | 最值得保留的东西 | 建议归属和验收 |
| --- | --- | --- |
| `long-horizon-pilot/replay_identity_panel.py`、`settling_diagnostic.py` | 前者以图像哈希绑定同一份公开观测，比较重新查询身份对结果的影响。后者先核对动作、参数、回执与步数，只有此前过程匹配才继续观察释放后的变化。 | **首选，归 benchmark 诊断和 Plane 4 归因测试。** 构造两个独立开发对照：物体身份确实选错，以及身份正确但结果还未稳定。观察前缀不匹配时输出“不可比较”。若传感器数据已变而 ES 的对应关系错误，再归 Plane 2。两份原脚本在本次扫描中均未找到相同副本。固定等待步数属于旧试验条件。 |
| `deformable-towel-closed-loop/feedback-pair/rejected_second_proposal.py` 和同目录的 README、结果记录 | 保留下来的失败候选揭示了一个指标陷阱。历史模拟器记录中，同为 60 个周期，候选把误报完成从 17 降到 5，同时把验证成功从 36 降到 27、暂停从 7 增到 28。 | **归 Plane 4 的验证和候选晋升测试。** 用独立的通用样例同时统计验证成功、误报和暂停，检查“更常暂停”能否被误认为能力提升。旧源码留作实验记录。该实验只有每组一次训练。[历史报告](../benchmarks/receipts/deformable-towel-closed-loop/feedback-pair/README.md) |
| `coffee-closed-loop-20261120-run1-budget-exhausted/`、`…-run2-acceptance-blocked/` 和对应完成组 | 候选、试次和最终发布分开记账。第一组生成 6 个候选、跑了 10 次开发试验，最终预算耗尽。第二组验收失败且未发布。完成组记录了发布 v1。三组的目标、预算和条件要单独核对。 | **归 Plane 4 的生成漏斗和评测统计。** 以一次独立 workspace 为分母，分别记预算耗尽、验收拒绝和验证后冻结。三份历史结果可检验统计口径，不能当作三次受控对照，也不能从未发布候选中挑最好的一份记作成功。 |
| `transport-acceptance/check_depth.py`、`evidencescene_readout.py`、`evaluate_runs.py` | 第一份保留无效深度、相机内参和快照绑定，第二份使用公开传感记录预测，第三份由独立进程读取原生判据，检查回合是否完整。 | **分给两个所有者。** 几何和缺失观测的语义归 ES，原生目标、分母和覆盖率归 benchmark 验收。建议保留“撤去末帧应答未知”和“漏交仍计入分母”的正反例。文件中针对 LIBERO 单一包含关系的判分条件留在适配器。当前已有[预测与覆盖率测试](../tests/test_transport_acceptance.py)。 |
| `workflow-skill-pair/restart_trial.py`、`score_edits.py`、`generate_edits.py` | 重启试验把控制器进程与仍在运行的宿主分开，在登记前、发往宿主前、物理效果后、写回执后分别中断。编辑试验可把语法有效但行为有误的修复与正确修复对照。 | **归 Plane 4 运行时和修复器回归。** 复用故障时点、宿主计数器和独立断言，验证未知结果对账、重复动作和错误编辑。旧咖啡动作、图编译器和局部编辑白名单留在实验目录的历史副本。已有[进程重启测试](../tests/test_operations.py)和[意图登记测试](../tests/test_runtime.py)。 |
| `robosuite-paired-repair/` | 同一模型、同一预算、同一批开发布局，对比只给失败尾部与提供成功／失败对照片段。每条件只生成一次，两个条件在两项任务的留出布局上逐例通过情况相同。 | **归生成实验设计。** 可以复用如何配对和报告修好／弄坏的案例。当前证据不足以把“给成败对照”直接设为引擎默认行为。比较时另取开发变体和多次独立生成，旧的已检查布局只作历史评测材料。原脚本的生成产物保存在 JSON 和压缩包中。 |
| `reuse-audit/probe_aspire_policy_compatibility.py` 及同组探针 | 用脚本化宿主验证同一个公共调用在两种执行路径上的调用、返回和错误语义；历史探针也记录观察侧能力。 | **归离线兼容性测试。** 遇到工具改名、参数或回执结构变化时可用相同方法比较当前 MCP 契约与沙箱。旧 ASPIRE 依赖和宿主 SDK 留在复现实验中。[现存探针](../benchmarks/receipts/reuse-audit/probe_aspire_policy_compatibility.py) |
| `trax-2.0-m1/*/policies/`、`goal-v*/`、`ladder-simpler-long/`、`robodojo-mcp-skills/` 等策略文件 | 不同方法的基线、修复产生的中间候选、跨版本差异。名为 `skill`、`frozen`、`released` 的文件也需查当时的生成记录、契约和评测暴露情况。 | **保留为历史策略与实验收据。** 确认某个任务无关数学函数值得复用时，用独立输入输出验证，再决定是否归现有 `robo` 库。动作编排、纠错序列由 Stage 1 在新开发数据上生成。现行 EKB 准入按[生成与冻结规则](../AGENTS.md)。 |

原目录体积最大的 `robodojo-eef-correction/` 有 1,167 个文件，约 95 MB，只有 3 个独立 Python 文件。其价值主要在配套的观察、试验条件、修订候选和回执。对 `robodojo-act-tracking`、`identity-recovery` 等没有独立 Python 文件的目录，也应从原生判据、失败说明和证据类型入手。历史留出数据、原生真值和历史演示留在独立评测侧；用途或 split 不明确的材料先按历史归档处理。

## 推荐的第一项生成实验

已将搬运实验的两个独立评分对照注册到统一[回归案例索引](../tests/fixtures/benchmark-regressions/cases.json)。可从仓库根目录运行 `python tools/run_benchmark_regressions.py --case transport-verdict-coverage`，无需运行旧策略或读取旧评测场景。

先验证“归因准确后，同样的模型能否在相同预算内修好更多问题”。从上述身份与稳定时间两个失败类型出发，独立制作开发 fixture，并用可控的感知输出和独立终态判据确认各自原因。在旧版和候选版引擎之间只改变离线修复可见的诊断证据。两边固定模型、初始 EKB、工具契约、调用预算和种子，各用新的 workspace，并在另一组对象或初始姿态上重复。比较所有启动的 workspace 中有多少产出独立验收通过的冻结策略，同时报告误报、暂停、预算耗尽、已有用例退化和每次冻结所需的模型调用。新一轮生成实验尚未执行。
