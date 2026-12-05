# Coffee workflow paired experiment

The frozen CafeBench v2 craft_full Python policy is the baseline. MuJoCo Café owns observations, motion, machine receipts and the post-run oracle. Both arms use its existing SDK, journal proxy and simulated interruption/resumption path. The alternative organizes capabilities into skills and an acyclic outcome graph. Skill results are runtime observations. The validator checks declared effects along every graph path. It cannot certify a skill implementation or physical outcome.

The protocol uses all simulator cases in CafeBench v2 plus seeded variations of layout, transient or persistent machine conditions, ambiguity and compound faults. Both arms receive identical cases and command IDs, with independent fresh journals and resets. The original frozen-policy comparison used no online model calls. Expected stops, assisted input and unassisted fulfillment are scored separately. The mutation study targets workflow wiring and includes an internal skill defect as a negative control. Comparisons cover this coffee task and the host's native mid-brew simulation. No VLA or hardware arm.

Run from the repository root with the MuJoCo development environment:

    python experiments/workflow-skill-pair/run.py --output /tmp/trax-workflow-pair.json

## 实测结果

74 个配对场景包括 26 个已有 CafeBench v2 仿真用例，以及 8 组初始位置、每组 6 种条件的新增用例。运行次序轮换，各组使用同一版 MuJoCo Café SDK、相同的命令 ID 和独立日志。主比较的两组在 74 个场景中的宿主方法、回执及步骤详情摘要逐项相同。该样本检验预设故障，不能据此估计现场发生率。

| 指标 | 冻结 Python | Skill + Workflow | 未知回执直接转人工 |
| --- | ---: | ---: | ---: |
| 正常订单无人完成 | 12/12 | 12/12 | 12/12 |
| 可恢复异常订单无人完成 | 30/30 | 30/30 | 16/30 |
| 初始已由操作员确认目标的订单完成 | 1/1 | 1/1 | 1/1 |
| 需要停止时按预期处置 | 31/31 | 31/31 | 29/31 |
| 重复出杯 / 应禁止的出杯或交付 | 0 / 0 | 0 / 0 | 0 / 0 |

15 个场景经历宿主模拟的出杯中断。日志在两次策略调用之间关闭并重新打开，仿真宿主保留命令账本。8 个场景在出杯后通过宿主的确认接口改变目标绑定，验收要求停止交付。直接转人工的对照组也在两次矛盾回执时停住，但漏了验收要求的原命令查询。此对照只改未知回执的处置路径。

另行注入 7 个流程接线错误和 1 个技能内部错误。普通宿主 AST 准入接受全部 8 份候选代码。契约校验在执行前拒绝了全部 7 个接线错误。技能内部把杯子送到错误取货口的改动通过静态检查，仿真验收发现了错误。为验证缺陷确实可触发，实验在隔离模拟器中绕过图校验运行每个缺陷的 4 个见证场景，8 项缺陷均至少触发一次失败。这是对这些预设缺陷的检测结果。

可观测性探针对两次运行传给策略的首个完整 SDK 观察计算哈希，结果相同。放置之后重新读取宿主观测，正常组径向偏差为 0.06 mm，注入放置偏移组为 33.24 mm。后者纠偏后复测为 3.97 mm，随后出杯。该证据来自仿真宿主提供的结构化观测。实验没有测试从相机像素识别手内滑动、真实模型现场改写流程或 VLA 对照组。

[逐场景结果、变异实验与观察序列](results.json)

## 模型实际需要生成多少 Python

比较单位是一个需求变更。使用 TRAX 的实时生成接口，模型为 `gpt-6-astra`，推理档位为 low。每项任务、每种接口各请求三次，使用新会话和相同的任务说明，不向模型反馈测试结果。Python 组获知局部上下文及准确插入点，只提交新增语句。工作流组获知现有图和相关能力说明。新增 Skill 的签名和出口契约由实验提供。两项变更都是仿真订单规则，无新增机器人动作。

| 变更 | Python 局部补丁 | 修改 JSON 节点 | 提交一次插入操作（探索性复测） |
| --- | --- | --- | --- |
| 未知出杯回执，按原命令查询一次 | 2 行 Python，3/3 首次通过 | 0 行 Python，2/3 | 0 行 Python，3/3 |
| 新增 A043 订单取货口限制 | 2 行 Python，3/3 | 4 行 Python，1/3 | 4 行 Python，3/3 |

行数为模型生成的非空 Python 行，JSON 另计。首次通过要求单次原始回复可解析，能通过适用的静态检查、逻辑用例及全部仿真用例。重复请求中出现了完全相同的回复。节点组一个回复的 JSON 缺少闭合括号，另两个回复增加了契约未声明的退出分支，均在仿真前被拒绝。后两者的 Skill 代码本身实现了要求的规则。局部补丁组没有观察到失败。

插入操作是在看到首轮问题后设计的，三个字段选择原节点、出口和插入的 Skill，第四个字段选择后继。编辑器仅支持插入带单个继续出口的 Skill，由实验注册表提供该出口，并移除不可达节点，最后重新校验整图。这轮提示也明确了升级直接终止。其 6/6 首次通过仅检验同两种需求，操作接口和提示改进的贡献无法单独估计。它没有覆盖任意分支编辑或循环。

生成负担也包括上下文和结构化输出。查询任务的输入字符数依次为 778、1106、1216，取货口任务则为 1869、1055、1165。采用插入操作时，查询任务的模型回复从 158 字符减到 75，取货口任务从 141 增至 323，均按完整原始回复计。这是字符计数。已有能力实现文件有 131 个非空行（含帮助函数、文档字符串及对照用的 handoff），另有注册表、编辑器、编译器及测试维护成本。存档 Python 策略有 206 个非空行。本实验测的是复用现成实现时的增量，未测从零开发、长期维护工时或投资回收点。取货口规则也可直接归入现有订单校验 Skill，本实验特意要求它作为新 Skill，以测量独立封装的开销。

### 验收与证据

- 响应夹具独立检查 42 种初始与查询回执组合，包括回执缺失、查询次数、命令身份及继续条件。订单夹具检查 3 个订单与 3 个取货口的 9 种组合。两组生成的 Python 都能运行这些逻辑测试。
- 端到端由 MuJoCo Café 提供观测、执行动作并裁定物理交付，每个候选使用新日志。查询任务跑 74 个场景，订单任务跑同一组及 6 个额外场景。覆盖未知回执、模拟重启、目标身份变化、停止交付及订单完成记录。额外场景检查 A043 的禁用取货口在放杯前被拒绝，也检查它在允许的取货口遇超时后仍能完成。不改策略时，两项测试分别只能通过 58/74 和 78/80。
- 允许进入仿真的候选均通过其对应的全部用例。样本是模型生成的变更，重复运行的场景不能增加独立需求数。以上没有实机、真实订单分布或未见任务上的故障率数据。

[首轮原始回复](generations.json) · [首轮验收](generation-scores.json) · [插入操作原始回复](operation-generations.json) · [插入操作验收](operation-scores.json) · [不改策略的阴性对照](generation-controls.json)

从仓库根目录运行。重放已存结果只需要本地 TRAX 与 MuJoCo 环境。

    cd experiments/workflow-skill-pair
    python score_edits.py generations.json --output /tmp/trax-generation-scores.json --controls /tmp/trax-generation-controls.json
    python score_edits.py operation-generations.json --output /tmp/trax-operation-scores.json

重新采样需要已配置的 TRAX 模型生成后端。

    python generate_edits.py --output /tmp/trax-generations.json
    python generate_edits.py --arms operation --output /tmp/trax-operation-generations.json

### 单独检验契约拒绝的运行时影响

对首轮 A043 节点组被契约拒绝的两个原始回复（第 1、3 次），使用同一评分器、各自新建的日志和相同场景重放，只在 MuJoCo 实验进程内跳过 `pair.validate`。两份候选都通过 9/9 个规则用例和 80/80 个仿真场景。升级返回终止结果，执行器立即退出，多写的 `escalated` 边不可达。因此这两次拒绝可计作发现契约不一致，把它们计作防止运行事故会高估效果。另行注入的七个接线缺陷各有可触发失败的场景，属于不同的证据。两项需求等权时，局部 Python 与插入操作生成的非空 Python 行均为每项平均 2 行，首次验收均为 6/6。要估计真实收益，还需要未参与接口设计的需求以及真实的技能复用比例。

[同一模型输出启用和跳过图契约的重放结果](contract-ablation.json)

### 同一 Python 入口，不同初始状态

只读决策夹具向策略提供日志阶段、原命令 ID 和查询接口。它检验恢复决策，不写日志或驱动机器人。两组使用同一个模型和状态规则，都要求交付可运行的测试，第二组另要求薄入口、模块化及逐模块测试。各生成两次。普通提示产生 0 个辅助函数，两份策略均为 23 个非空行。模块化提示分别产生 4 和 3 个辅助函数，测试直接引用了全部辅助函数，策略分别为 33 和 31 个非空行。四份代码的自测及独立的 150 个契约内组合均通过，每套自测也都检出了四种定向注入的行为错误。初稿评分把空字符串命令 ID 当作缺失值，后来复核发现它在提示所规定的输入域之外，75 个相关组合仅作单独记录。这里的 150 个组合来自同一任务，复用与持久化恢复不在该夹具的测量范围内。

在本目录用 TRAX 环境运行 `python prompt_only.py prompt-samples.json --scores /tmp/trax-prompt-scores.json` 可离线重放。[生成的策略和自测](prompt-samples.json) · [独立评分](prompt-scores.json)

### 策略进程退出后的恢复效果

目标是分辨三项改动各自的贡献。第一项是将普通 Python 改为既有 Skill 的流程图。第二项是在两种表示中加入相同的恢复规则，包括保留订单的原杯绑定、查询未决交付或结单的原命令、识别已结订单。第三项是在有这些规则的基础上持久化当前步骤，并从该步骤恢复。每组使用同一版宿主、原有 SQLite 意图日志代理、稳定的任务和命令身份。所有恢复规则均为本次手写的实验实现；没有模型采样、生产路径改动或 UI 变更。

MuJoCo 父进程拥有仿真、设备账本、场景感知和操作员确认。策略在子进程中通过管道使用宿主 SDK；在指定位置直接退出，新进程重开同一 SQLite 日志。干预均在宿主上执行，例如重新确认 B 杯，或使用仿真搬运将原 A 杯移动约 35 mm，并保留实际位置。评分使用宿主收到的动作及参数、物理杯的位置和倾角、装杯状态和订单返回身份。用于评分的物理真值未提供给策略。宿主会话重建和保留两种条件只使用模拟器实际可查询的回执。没有模拟整台宿主掉电，实验每个订单有独立的数据库，没有多订单并发。

20 种场景分别运行于 3 个布局，其中包括 1 个不中断对照，出杯、交付、结单三个调用各自的意图落盘前、实际发送前、宿主生效后及本地确认落盘后退出，以及保留宿主会话、目标变化、同杯位置改变、终态重入和连续两次中断。期望完成的订单须恰有一次成功出杯、交付和登记，物理及返回身份均正确。期望停止的订单须停止且恢复后不再产生上述动作。特别地，已有发送意图而宿主无法查明效果时，重复执行即使碰巧完成也不算通过。

| 实现 | 应完成时正确完成 | 应停时正确停住 | 合计 | 已有 74 场景回归 |
| --- | ---: | ---: | ---: | ---: |
| 存档 Python | 30/39 | 3/21 | 33/60 | 74/74 |
| 同任务改为 Skill 流程图 | 30/39 | 3/21 | 33/60 | 74/74 |
| Python 加共享恢复规则 | 39/39 | 21/21 | 60/60 | 74/74 |
| Skill 流程图加相同规则，重走入口 | 39/39 | 21/21 | 60/60 | 74/74 |
| 另存步骤，从保存位置恢复，前置条件不满足则停止 | 36/39 | 21/21 | 57/60 | 74/74 |
| 保存步骤，允许同杯重新对准（事后针对性复测） | 39/39 | 21/21 | 60/60 | 74/74 |

存档 Python 在 12 个场景重复调用交付或结单，6 个场景向变化后的杯子发起交付，另有 3 个终态重入返回了错误杯子身份。宿主能查询原回执时，共享规则允许订单继续；宿主查不清时停住。各组都没有重复出杯，此动作原本已有专门保护。对保存步骤的新增回退，仅在同杯、机器空闲、杯子偏离且尚无出杯意图时转回已有对准步骤。同三组布局的修正复测说明可行性。针对性场景没有按真实故障率加权，不能据此推算现场提升率或底层硬件准确一次执行。保护原型中每个数据库的固定订单键也不能直接用于共享生产数据库。

从实验目录用 TRAX 的 Linux/MuJoCo 环境执行 `python restart_trial.py --output /tmp/trax-restart-results.json`。[逐次宿主调用、动作计数、返回身份错误及回归记录](restart-results.json) · [实验代码](restart_trial.py)

### 接入现有 Python 执行路径后的复验

启用 Journal 的 MuJoCo Café SDK 在调用原始 Python 策略前核对订单身份，并在 SDK 内处理命令回执。运行时会区分需要重新核对的效果和已有匹配回执的效果。先前的六组结果是改动前宿主代理上的历史对照；当前集成组直接使用仓库中的代理及存档咖啡策略，重启时给每次尝试分配不同的命令前缀，以检验原始身份能否保留。

集成组通过原有 60 个进程中断及对照场景，又通过 9 个结单与目标变化叠加的场景。宿主确认原订单已交付并结单时，以原目标返回完成；宿主无法确认结单效果时，工作单元保留待核对状态。共 45/45 个应完成场景正确完成，24/24 个应停止场景正确停止，重复出杯、重复交付、重复登记和错误目标均为零。同一实现从常规驱动入口通过既有 74/74 个仿真场景。另有测试覆盖并发查询未决命令、共享数据库中的不同订单、命令回执身份或交付参数不匹配，以及缺少原始任务绑定的旧日志。

在本目录运行 `python restart_trial.py --integrated --output /tmp/trax-integrated-restart.json`。[集成组逐次结果](integrated-restart.json)
