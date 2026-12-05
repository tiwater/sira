# 双项目搬运验收

在读取本轮新布局结果前固定以下面板。LIBERO-Pro Object 0、1、4、5 的 swap 布局 32、33 各运行一次，共 8 回合，所有运行使用同一冻结搬运策略和已有训练图例。保存初始及最终的双视角 RGB-D 和标定。单物体入筐的标签来自独立原生目标，交给评分程序。预测接口只读取传感器输入、公开指令。每个回合都计入分母。已研究过的 Long 0、1、7 布局 30、31 只用于相同观测下的依赖性回归。

## 每次改动要回答的三个问题

| 检测 | 怎样让缺陷显现 | 通过条件和应报告的量 |
| --- | --- | --- |
| EvidenceScene 是否及时提供与当前场景对应的几何证据 | 在两个不同相机标定上依次给出空闲射线、局部遮挡、迟到的旧深度、深度缺失、重新可见及场景重置。单独测试不同时间域、未来帧、过时帧及决策后才发布的观测。 | 可见时给出带来源与版本的点级自由空间证据；遮挡或缺深度时返回未知；拒绝错配的深度和过期版本。用观测时钟判新鲜度，保留决策当时能看到的版本。 |
| 感知接口能否独立判断动作效果 | 候选方法只读 public 中的指令、双视角 RGB-D 及标定，每回合返回 yes、no、unknown 或 unavailable。评分进程单独读取原生判据。另做对照，抽走两个最终画面。 | 同时报告正确肯定、正确否定、两类错误、未知、不可用、漏交与覆盖率。基础冒烟门槛要求两个真值类别都至少答对一次、没有错误断言或缺交、服务可用。抽走最终观测时必须逐例明确返回未知。进一步比较时，检查逐例相对基线的改善和退化，并在另一批预先冻结的任务上复核。 |
| SIRA 对模型及宿主回执的依赖是否合理 | 重放同一首轮感知、宿主动作和相机帧，抽走第二个落点的模型返回。另用 SQLite 和故障宿主在执行后丢弃回执、重启，并分别交回错物体、错目的地、缺证据及正确回执。 | 记录完成数和需要新语义查询的次数。缺少新依据时不得继续发动作。恢复必须用原命令身份核对，错误结果保持待核对；正确结果可恢复，宿主分派次数保持一次。若提出减少模型依赖的改进，应在确有新几何证据时减少调用，同时维持可完成回合、错搬率及故障行为。 |

EvidenceScene 仓库的可独立运行案例在 `tests/test_transport_evidence_contract.py`。SIRA 仓库中的[动作恢复测试](../../tests/test_policy_recovery.py)、[计分器测试](../../tests/test_transport_acceptance.py)与[原生配对检查](evaluate_runs.py)验证不同层次的行为。正常路径、超时、重启、身份漂移及部分执行均有案例。两边的测试分别调用各自实现。

## 本次基线

* **几何和时效。** 新面板 8 回合 × 初末两时刻 × 双相机，共 32 幅原生深度图。每幅在五条预定射线上各问一个已测表面前方点和后方点；前方 160/160 获得空闲证据，后方 160/160 为未知。独立答案来自四邻域深度的几何约束。局部发布和查询耗时附在原始记录中，只度量本机函数开销。跨系统采集至执行的真实延迟仍需同一时间域的仪器记录。[原始几何检查](results/depth.json)
* **独立入筐读数。** 在线感知与冻结搬运策略在新布局原生完成 6/8。单独给视觉模型同一批初末 RGB，6 个原生正例里明确确认 2 个，4 个未知；2 个原生反例都正确否定。有结论的 4/8 全对。抽走最终画面后 8/8 明确回答未知。这是可替换的视觉模型读数；当前 LIBERO 宿主的释放回执本身没有独立的入筐关系字段。原生标签只覆盖这一项单物体任务的最终入筐条件，夹持、分离等中间关系仍未标注。[初末观测盲评](results/vision-score.json) · [缺帧对照](results/initial-only-score.json)
* **第二次查询的因果对照。** Long 的查询可用组逐动作复现了原回合，包括回执与路径。两个条件都在相同的双相机帧、同一动作前缀处分支。6 个回合中 5 个走到第二次查询；正常提供结果完成 3/6，令该查询无结果完成 0/6。5 次均在获得新落点前停止，未再次执行物理动作。另一个回合在接近物体时已停止。该结果能量化依赖；证明调用多余还需要可用的替代证据。[逐回合复演](results/requeries.json)
* **恢复错误。** 故障案例在修复前对 `done` 正确拒绝错物体，却接受了相同错误内容的 `completed`。现在两种成功回执都验证调用方指定的证据字段，再持久化恢复结果。[修复实现](../../src/sira/recovery.py)
* **证据边界。** 射线检查覆盖可见几何，整物体入筐还涉及身份、范围和位置。新面板的两个反例来自同一指令，而且都在松爪前停止。因此另对之前 4 项 Object 指令、布局 30–31 的全部 8 回合做冻结回放，核对动作、回执、路径、策略返回及原生裁判完全一致。该回归面板包含同一物体在不同布局松爪后确实成功和失败的对照，单独评分。盲读该回归面板时，6 个正例中确认 4 个、2 个未知，两个松爪后仍在容器外的反例全部正确否定。[回归盲评](regression/results/vision-score.json)

两小组均为模拟器实验，已公开的样本以后只用于回归，不能当作新的泛化验证。[新面板原生证据](results/native.json) · [回归面板原生证据](regression/results/native.json)

下一版应在相同面板上保持两类正确判断数，错误肯定、错误否定、未提交及服务不可用的次数各自不增加。用候选预测运行 `--baseline <冻结预测.jsonl> --require-gate` 可自动检查。宣布覆盖有提升还需至少多回答一个原来未知的案例、逐例检查依据，并在未参与开发的条件下复测。模型和几何模块在这个抽样上的表现应分别披露。

## 复现和接入下一版

从 SIRA 仓库根目录运行。使用包含 NumPy、Pillow、EvidenceScene 的 Python，ES_SOURCE 指向相应 EvidenceScene checkout。此处的几何测试使用 EvidenceScene 提交 bdee944c 的接口；原生环境及训练来源沿用[锁定的实验环境](../long-horizon-pilot/environment.json)与[训练图例](../long-horizon-pilot/identity-training/dataset.json)。

```sh
d=experiments/transport-acceptance
export PYTHONPATH="$PWD/src:$PWD:$ES_SOURCE"
python -m pytest -q "$ES_SOURCE/tests/test_transport_evidence_contract.py" tests/test_policy_recovery.py tests/test_transport_acceptance.py
python "$d/check_depth.py" "$d/public" > depth-result.json
python -m benchmarks.transport_acceptance "$d/results/oracle.json" "$d/results/vision.jsonl" --require-gate
python -m benchmarks.transport_acceptance "$d/results/oracle.json" "$d/results/initial-only.jsonl" --withheld-views --require-gate
```

候选方法仅获得 `public/` 路径，每个匿名样本包含 JSON 指令和标定，以及 NPZ 中 before/after × agentview/robot0_eye_in_hand 的 uint8 RGB、对应的米制深度。默认读数器 `readout.py` 使用其中四幅 RGB，模型版本和提示词固定。用空输出路径运行 `python "$d/readout.py" --public "$d/public" --output my-predictions.jsonl`；也可替换为能读取 RGB-D 的 EvidenceScene 方法。每行格式为 `{"case":"匿名样本名","decision":"unknown","reason":"可核对的依据"}`。评分器拒绝重复和陌生编号；漏交留在分母中。回归组换用 `regression/public/` 与 `regression/results/oracle.json`。公开样本的标签保存在评分侧，模型输入不含任务号、布局号、动作回执、原生终止位或物体真值。

要重跑原生模拟器，使用已就绪的 RAX LIBERO-Pro checkout 和宿主解释器。在线视觉判断有随机性；对历史对照使用已冻结的图像哈希与输出。各原生输出目录须为空或不存在。

```sh
export PYTHONPATH="$PWD/src:$PWD:$RAX_LIBERO_ROOT"
study=experiments/long-horizon-pilot
d=experiments/transport-acceptance
"$HOST_PYTHON" "$d/capture.py" --out "$RUN_ROOT/main" --references "$study/identity-training"
"$HOST_PYTHON" "$d/capture.py" --out "$RUN_ROOT/regression" --references "$study/identity-training" --regression-packets "$d/object-regression-packets.json"
for mode in available unavailable; do
  "$HOST_PYTHON" "$study/replay_identity_panel.py" --long-release-study --layouts 30 31 --public-packets "$d/long-packets.json" --destination-requery "$mode" --out "$RUN_ROOT/main/long-$mode"
done
"$HOST_PYTHON" "$d/evaluate_runs.py" "$RUN_ROOT/main" "$study/receipts/identity-heldout-live-long" "$RUN_ROOT/main/scoring"
"$HOST_PYTHON" "$d/evaluate_runs.py" "$RUN_ROOT/regression" "$study/receipts/identity-heldout-live-object" "$RUN_ROOT/regression/scoring" --regression
```
