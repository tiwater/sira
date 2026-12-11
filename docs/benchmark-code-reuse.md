# 从历史 benchmark 回收可复用能力

原仓库顶层 `experiments/` 的逐文件去向和优先回收项见[原 experiments 目录盘点](experiments-reuse.md)。本页讨论 benchmark 宿主和适配器。

这份清单供工程和验收人员使用。目标是让下一次 Stage 1 遇到不同物体、机器人或初始布局时，也能生成可验证的策略。清单依据 12 月 4–7 日的代表性实现、本地 Git 快照 `be63fa7` 和当前调用点。它没有穷举整个归档，也不进入模型提示。涉及旧评测的代码、轨迹、参考图和评分细节留在评测侧。开发复现使用独立构造的数据。

## 第一批回收清单

| 历史来源 | 可保留的能力 | 归属、当前状态和验收 |
| --- | --- | --- |
| RoboColiseum 的 `GenericUrdfKinematics`、`build_robot_link_capsules_world`，以及 LADDER 的夹爪坐标系校准 | 从 URDF 和当前关节读数求 FK、工具中心和整臂占据体。模型需要知道它命令的点究竟位于法兰还是指垫中心。 | **驱动提供实测关节和几何，ES 判断空间净空。** 当前 RoboColiseum 驱动已调用历史实现。LADDER 用换姿态、开合夹爪、指垫间隙和胶囊位置做回归。这部分可直接复用已有实现和测试。见[驱动](../benchmarks/drivers/robocoliseum_driver.py)和[LADDER 回归](../tests/test_m2_ladder_ra_rl_drivers.py)。 |
| RoboColiseum 的 `assess_grasp_outcome` 与 Wuji 分指关节读数 | 把下发目标、实际关节位置及其差值写进动作回执。夹爪闭到限位、关节存在跟踪残差、读取不到测量，是三个不同观察。 | **第一优先，Plane 1。** 当前 `set_gripper` 调用了旧函数，却只传标量开度。在 CPU fixture 中，右手下发和读回各有 20 个值，回执仍为 `unavailable`。将同一对向量传给已有函数得到 `closed_to_limit_empty`。缺测对照返回 `unavailable`。已登记 `sira-s64`。验收要覆盖独立的关节读回、缺测、过期和无法反映接触的运行时，再检查 Plane 3 输出。是否拿住物体仍需独立观察。见[证据解释函数](../benchmarks/robocoliseum/proprio_receipts.py)和[当前驱动](../benchmarks/drivers/robocoliseum_driver.py)。 |
| ARX 的 `tool_depth_check`、LADDER Simpler 的 `check_swept_clearance` | 用同一时刻且已标定的 RGB-D 与工具几何求相对位置。测到空隙、看到表面和缺少有效深度要可区分。 | **Plane 1 保留传感器时间、标定和单位，Plane 2 解释空间证据，Plane 3 传回证据和游标。** 历史工具里的投影和校验还在使用。已将独立合成视图的正反例纳入回归，见下节。旧单机桥接器、相机别名和场景常量留在历史实现。见[标定检查](../benchmarks/robocoliseum/tool_depth_check.py)和[空间桥接](../src/sira/evidencescene_bridge.py)。 |
| RoboColiseum 的 `solve_cup_grasp_and_rack_hang_plan`，以及旧 LADDER RoboLab 的 `_wrist_pregrasp_xy_servo` | 这些实现揭示了策略对局部表面方向、可达性、末端位姿及遮挡状态的需求。旧实现也混有按物体设定的默认尺寸、选臂和操作顺序。 | **按失败点拆分。** 特征在真实观测中可见但 ES 漏报，归 Plane 2。已有几何证据却没传到模型，归 Plane 3。模型拿到正确证据仍选错动作，归 Plane 4 的离线生成与修复。整套动作序列只作历史对照。先检查现有抓取几何、放置空间和净空契约是否足用。见[历史规划函数](../benchmarks/robocoliseum_arx_bench.py)和[当前 MCP](../src/sira/canonical_mcp_host.py)。 |
| RoboDojo 的 `settling_check.confirmed_hold` 和 `native_outcome.validated_outcome` | 前者核对超时回执的 episode、请求、时间步和测量行数，后者把控制器记录与独立原生判分对应起来。 | **拆作两个验收条件。** 命令身份和未知物理结果的对账归驱动与 Plane 4。原生分数的对应关系归 benchmark harness。可用合成回执复现“确认丢失”和“评分来自另一回合”。旧代码末尾选择的下一条动作不进入对账器。RoboDojo 继续暂停。见[现有丢确认回归](../tests/test_m2_ladder_ra_rl_drivers.py)和[历史项目状态](robodojo-esi-acceptance.md)。 |
| `paired_repair.paired_counts` 与旧 LADDER 冻结策略 | 在相同场景比较修复前后，分别数“原来失败现在通过”和“原来通过现在失败”。旧策略还可以帮助验收人员发现需要覆盖的能力类别。 | **配对统计归评测，生成改进归 Plane 4。** 核心已有 Gate 2 和修复诊断，优先补证据对照实验。旧 policy、演示和专用提示留在归档。只有具备 SIRA 生成记录、契约匹配、独立验证和冻结来源的技能，才按现有流程进入 EKB。见[配对统计](../benchmarks/paired_repair.py)、[引擎](../src/sira/evolution_engine.py)和[生成验收规则](../AGENTS.md#41-benchmark-failure-and-engine-iteration)。 |

对于旧 policy 里的向量和四元数运算，可以直接按数学输入输出判断。ARX 旧脚本里重复实现的距离、点积和旋转转换，优先核对 `robo.se3` 已导出的函数及四元数顺序。确有缺口的纯数学计算适合进入 Plane 4 沙箱库，模型从自动生成的函数签名发现它。依赖当前 URDF 的 FK 留在驱动，依赖当前场景的测量留在 ES。见[沙箱数学库](../src/sira/robo_std.py)。

## 第一条可运行的回归

`arx-calibrated-tool-evidence` 登记在[案例索引](../tests/fixtures/benchmark-regressions/cases.json)。它从历史 ARX 工具中心与深度不一致的问题提取验收条件。默认回放只用独立合成数据，覆盖 RGB 与深度快照不一致、两相机快照不一致，以及同一位置前后观测为空、仍被占据或受遮挡。观测到原位置变空只能证明局部空间发生变化，不能单独证明物体被拿住。

```sh
python tools/run_benchmark_regressions.py --case arx-calibrated-tool-evidence
```

## 怎样衡量 CaP 成功率

1. 先选一个可观察的缺口。例如 Wuji 已有测量，但策略只收到“不可用”。在独立开发 fixture 中验证信息究竟在哪一层丢失。驱动能提供读数后，继续检查模型可见的 MCP 回执和失败后的修复提示。
2. 用旧、新两个引擎或接口版本分别生成。两边从相同 EKB 快照启动独立 workspace，固定模型、预算、目标、验证器和开发种子，包含原问题和另一组对象、姿态或夹具。比较驱动改动时只改变该驱动，分别记录契约摘要。允许模型自己决定如何使用证据。
3. 主指标按独立运行计数。分子是预算内产出通过独立验证的冻结策略的 workspace 数，分母是所有启动的 workspace 数。一次运行内的多轮修复只算一次尝试。对冻结策略另报“成功回合 / 全部评测回合”，并报告修好几例、弄坏几例、用掉多少模型调用和发生多少次安全拒绝。未生成、超预算和拒绝的运行都保留。多次重复后才讨论生成成功率变化。

本次已验证组件行为。上述 A/B 需在独立开发数据上另行测量。查找仅在旧工作树里的源码，可在本地执行 `git show be63fa7:benchmarks/ladder_robolab_bench.py`。该归档保留原样。
