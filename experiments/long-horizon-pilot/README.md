# Long-horizon simulator pilot

逐回合复核发现了目标身份漂移和松爪后过早结束仿真两类问题。修复后冻结系统，在全新布局上使用在线视觉，LIBERO-Pro Long 双物体完成 **3/6**，Object 单物体完成 **6/8**。两项均包含预选面板上的全部回合。[失败归因、配对实验和新布局验证](identity-study.md)

## 实测结论

以下分数用原生裁判确认的完成数除以这组预选回合数。LIBERO 对主动停止的回合给 0 分，并将其排除在正式 SR 的分母外。各行采用不同任务、布局或策略，请按行解读。所有执行均为仿真。

| 仿真与条件 | 已完成 / 预选回合 | 回执说明 |
| --- | ---: | --- |
| LIBERO-Pro Long，四任务，原策略 / 修订策略 / 关闭恢复 | 0/8 · 1/8 · 1/8 | 同一组未见布局。唯一成功在第 128 步完成。策略返回的停止原因曾使这个回合被误报为失败，已按原生回执更正。 |
| 双物体搬运，逐个定位 / 联合定位 | 0/4 · 2/4 | 同一控制器、相机和布局。联合定位覆盖一项开发时未见的任务。 |
| 冻结联合定位，另取 12 个布局 | 1/12 | 7 次发出两个释放命令而未完成，4 次在定位阶段停下。 |
| 冻结控制器 / 增加放置后视觉复查 | 0/6 · 1/6 | 又一组新布局。另有一回合视觉检查确认两次放置，原生裁判仍未判成功。 |
| RoboCasa365，按公开指令编译 | 0/6 | 预训练厨房，单视角、固定底盘。1 回合执行了动作，5 回合在动作前停止。 |
| RoboCasa365，冻结 LIBERO 搬运策略跨环境迁移 | 0/4 | 炉灶与水槽各两回合，3 回合执行动作。一个水槽布局因二次 reset 的图像哈希改变而中止，改为原地等待视觉返回，补测同一 seed。两次记录均保留。 |
| BEHAVIOR-1K，装书 / 整理书桌 | Q 均为 0 | 各取一个训练和一个公开测试实例，共四回合。装书分别执行了 269、130 步。整理书桌分别执行了 675、355 步，测试实例在未确认抓取后停止。 |
| BEHAVIOR-1K，同一组公开实例，按实时深度缩短步长 | 两项 Q 仍为 0 | 装书从 130 步增至 285 步，可下发 18.6 和 4.0 厘米两条较短指令，之后净空不足而停止。整理书桌在第 284 步报告手臂移动时夹爪开度发生变化。 |
| HumanoidArena DoubleDesk，按首帧选示范 / 固定首条示范 | 0/4 · 0/4 | 每组各含两个开发布局和两个正式测试布局。检索法四次都选中同一参考，均执行完 1,134 个控制步。固定参考遇到关节跟踪偏离或达到 2,000 步上限。 |
| RAX 原版交互开发流程 | 3 个开发任务各成功一次 | 各题 600 秒。原生完成用时 232、290、136 个控制步。三个任务均未在预算内提交冻结策略，无法据此与 SIRA 做正式 SR 对比。 |

编译器和执行器对内置函数的可用范围曾不一致，导致第一版在动作前抛出 NameError。已修复通用作用域检查并补入回归测试。另两种修改分别提高了指令针对性和控制反馈频率，但对应配对实验中均未增加原生完成数。图像语言模型对单个物品也会给出互相冲突的定位。联合定位在部分未见任务和布局上有收益，扩大样本后仍常在抓取到实际入筐之间失败。

DoubleDesk 原生离线轨迹显示，检索法四次都没把锤子的刚体原点抬高到第一步以上。固定参考在一个开发布局上曾抬高约 4 厘米，仍未触发入筐裁判。该诊断在策略冻结后单独读取原生轨迹，未将物体坐标提供给策略。[离线诊断](humanoid-posthoc.json)

每组机器可读汇总见 [results.json](results.json)，逐回合裁判回执和策略返回见 [receipts](receipts)。汇总中的 eligible_native_sr 与 ineligible_native_sr 对应 RAX 裁判的原生资格标记。RoboCasa 的 Gym 单独返回成功布尔值。下文记录策略冻结时间点、布局选择、传感器与动作接口。

## 如何选榜

* **先用 LIBERO-Pro Long 改进抓取和放置。** 它是本轮唯一在多个未见布局上取得原生成功的操作环境。若以 LIBERO-Pro2.0 的静态和运行时扰动榜为目标，要走该版的独立评测接口。上表使用 RAX 所依赖的第一版。[2.0 官方任务与协议](https://github.com/LIBERO-Pro-Team/LIBERO-Pro2.0)
* **RoboCasa365 是最直接的公开提交目标。** 官方已列出 Agent 类方法，榜单覆盖 50 个任务，分别报告见过厨房的单项、组合任务和未见厨房的组合任务。当前固定底盘适配器连单次物体转移都未稳定完成，正式参评还需要按官方策略观测和三类划分重跑，披露基础策略、模型许可和跨回合记忆，并提供可复现实现和论文。本试验单独启用了深度与相机标定。[RoboCasa365 榜单](https://robocasa.ai/leaderboard) · [Agentic 提交协议](https://github.com/robocasa-benchmark/leaderboard)
* **BEHAVIOR 与 HumanoidArena 适合衡量下一阶段的能力。** 截至 2026-12-05，BEHAVIOR 当季截止日期是 10 月 16 日。RAX 论文表 3 在十个公开测试实例上报告装书 / 整理书桌 Q 分 26.7 / 28.2（百分制），表 4 在 DoubleDesk 上使用最多 128 个探索回合，随后在 60 个正式测试回合上取得 56.7%。我们的 DoubleDesk 方法在运行时检索三条示范，仅用作基线。RAX 论文将示范交给探索阶段，另行执行冻结程序。[BEHAVIOR 赛季](https://behavior.stanford.edu/challenge/index.html) · [RAX 原文](https://arxiv.org/html/2610.22496v1)

## Ownership and sampling

The LIBERO-Pro backend from RAX owns reset, upright agentview and wrist images, metric depth, calibration, proprioception, bounded OSC delta actions and terminal success. The perception adapter may consume only these public observations. SIRA compiles and runs the policy. Only the evaluator sees the terminal score. No operator state, scene-object poses, reward or test-layout identifier enters the policy. Motion commands in this integration target only the simulator.

Before observing scores, select Long tasks 0, 3 and 5 to span multi-object transport, an articulated fixture and spatial placement. Develop on fresh resets, collection 0 layouts 0 and 1. Select Long task 7 as a transfer check. Compare frozen candidates on collection 2, layouts 0 and 1 per task, keeping all initializations and failures. This small panel estimates performance on these cases only. A development score, initialization failure and policy failure have distinct denominators.

For the RoboCasa365 transfer pilot, reuse the frozen tabletop policy and the same four MCP tools. The Gym wrapper supplies the instruction, a left RGB-D view, base pose and base-relative end-effector pose. The perception owner back-projects the detected pixel with the camera calibration and transforms it into the observed base frame. Only the evaluator consumes the native success flag. The PandaOmron host dispatches bounded base-frame OSC commands with the base held stationary. This measures the arm-only port. It does not measure mobile manipulation with learned navigation. Sample PickPlaceCounterToStove and PrepareCoffee on pretrain kitchens (seeds 0 and 1), then GatherTableware on seeds 2 and 3 as a transfer task. Do not use transfer outcomes to select the policy.

For HumanoidArena DoubleDesk, the G1/SONIC simulator owns joint measurements, the front camera, 50 Hz semantic40 command execution and terminal scoring. Freeze a simple demonstration retrieval baseline using the existing RoboDojo RGB descriptor, three released training recordings, their first camera frames and consumed, heading-aligned commanded references. Select once at reset and dispatch at most 25 frames per call. The policy stops on terminal state, exhausted reference or large measured joint tracking error. Compare nearest to fixed first reference on collection 0 layouts 0 and 1 and collection 1 layouts 0 and 1. Do not transfer recorded object poses or measure task success from the expert data.

For BEHAVIOR-1K, OmniGibson provides head-camera RGB-D, calibration, arm proprioception, odometry and terminal predicate progress. The host can rotate the base, approach along a depth-checked forward ray, plan the right arm in the observed base frame and command the gripper. SIRA only receives grounded targets and measured motion results. Select Boxing Books and Cleaning Up the Desk, one train and one held-out public instance per task (layout index 0 in each collection). Generate a policy for each public instruction with the same compiler prompt and no scene or scoring data; freeze before running the first instance.

For the next LIBERO panel change only the compilation interface. Compile from each public English instruction using an identical prompt, tools, model, budget and detector. Do not provide any traces, scene data, hidden evaluation or task ID to the compiler. Pair each resulting policy with v2 on previously unused collection 2 layout indices 2 and 3 for each of tasks 0, 3, 5 and 7.

Apply the same instruction compiler to RoboCasa on fresh pretrain seeds 4 and 5 for the first two tasks and 6 and 7 for GatherTableware. Recreate each episode and match its public instruction byte-for-byte before executing. Neither kitchen geometry nor scoring information is supplied at compilation time. Keep the original arm-only capability and native evaluator for this comparison.

To isolate semantic grounding, keep the four instruction-compiled policies and native host fixed. Pair the detector and an image-language perception owner on previously unused swap layouts 4 and 5. The latter receives only the current camera frame and requested label and may return one image box or abstain. It cannot invoke robot actions. Use identical native camera calibration for both paths.

A host-level control ablation keeps a cap of 90 native steps per commanded waypoint. Compare holding the computed OSC correction for five ticks to recomputing it from proprioception every tick. Freeze the instruction-conditioned policies, Grounding DINO weights, camera and tolerance. Pair on swap layouts 6 and 7 of tasks 3, 5 and 7. Record initial and final measured position errors for each waypoint. This tests a control hypothesis independently of the instruction rewrite and of the image-language grounding experiment.

For a focused perception repair, preselect a two-object transport family and freeze the procedure before evaluation. Use only fresh development resets of Long task 0 (layouts 2 and 3) for diagnosis. Evaluate Long 0 and previously unexamined Long 1 on swap layouts 8 and 9. Ground every requested source and their common container together from the live image and unmodified instruction. Explicitly request distinct points and allow abstention. Do not invent package types, poses or hidden targets. Use the same controller and vision model for all four test resets.

For the same four two-object test resets, pair the joint-target controller with independent label queries using the original source names, the same camera, vision model, depth, actuation and jaw checks. The independent path queries each source and the common destination separately. Do not attribute a change versus the earlier four-tool program solely to perception.

For a larger estimate of the two-object skill, freeze the same joint-grounding policy and prompt and use untouched swap layouts 10, 11, 12 and 13 for each of Long 0, 1 and 7. Report all 12 cases, including abstentions, and each task separately. Repeated model calls use the live provider and may vary across runs.

Cross-benchmark skill transfer uses RoboCasa PickPlaceCounterToStove and PickPlaceCounterToSink on fresh pretrain seeds 10 and 11. These are component tasks for isolating grasp and placement from navigation and compound instructions. Freeze the joint-target prompt, policy, gripper signs, tolerances and motion sequence from LIBERO. Capture only the public reset RGB and instruction, then verify its digest on a fresh reset before using the image-language owner's points. Each selected instruction requests a single transport. Give no scene state, scoring data or subsequent frames to the reset-time annotation. The evaluator still uses the native Gym success signal.

## Running and auditing the pilot

The exact upstream revisions and runtime changes are in [environment.json](environment.json). The selected swap inputs were checked directly against pinned Git or Git LFS object IDs in [asset-verification.json](asset-verification.json). The RAX preparation script's SHA256SUMS release excludes these input paths. The authors' training trajectories remain outside this repository. Their immutable IDs and command-array digests are in [the reference bank](receipts/humanoid-recorded/bank.json).

The scripts use the repository's SIRA package. Add this checkout, its src directory and the relevant prepared RAX simulator checkout to PYTHONPATH. Each RAX branch has a distinct services package. Launch each benchmark in a separate interpreter. The RAX process starts its own pinned simulator environment. Provide local paths in the environment, as in this LIBERO example.

```sh
PYTHONPATH="$PWD/src:$PWD:$RAX_LIBERO_ROOT" python -m benchmarks.libero_rgbd_pilot \
  --policy experiments/long-horizon-pilot/policy_v2.py --detector "$GROUNDING_DINO_DIR" \
  --out "$RUN_ROOT/libero-transfer-v2" --collection 2 --tasks libero_10_0 libero_10_3 libero_10_5 libero_10_7 \
  --layouts 0 1 --recovery

PYTHONPATH="$PWD/src:$PWD:$RAX_LIBERO_ROOT" python -m benchmarks.libero_joint_grounding \
  --out "$RUN_ROOT/joint-replication" --replication --unbound

python -m benchmarks.long_horizon_results experiments/long-horizon-pilot/receipts
```

The RAX comparison uses the authors' noninteractive research launcher, two allowed exploration resets per task, a ceiling of 600 wall seconds per task, two requested formal swap cases and one evaluation worker. The provider used GPT-6.2-astra with xhigh effort, external perception disabled and no demonstrations. The SIRA instruction compiler used the same model with medium effort. Per-image vision calls have separate costs. A successful interactive RAX exploration is evidence from development. A frozen RAX comparison requires the launcher to submit and evaluate a bundle.

[Published RAX experiments](https://arxiv.org/html/2610.22496v1) · [RoboCasa leaderboard submission protocols](https://github.com/robocasa-benchmark/leaderboard) · [BEHAVIOR Challenge](https://behavior.stanford.edu/challenge/index.html) · [HumanoidArena source](https://github.com/William-wAng618/HumanoidArena)

On untouched swap layouts 14 and 15 of tasks 0, 1 and 7, pair the same joint transport controller with and without a post-release check. A separate perception call compares the public before/after RGB frames. The policy may replan once only if it observes the named object still outside the container and measures open jaws. An unconfirmed outcome stops the policy. Native terminal status stops the supervisor without revealing reward. Record both visible verification and native terminal scores.

For the BEHAVIOR matched mobility comparison, rerun both public instance 301 tasks after freezing a bounded approach capability. Both policies already request a new observation after each move. Replace their exact forward request with an explicitly named "up to" request and keep everything else fixed. The host uses the same valid-depth mask, fifth percentile and 45 cm clearance as before. It may shorten the command before dispatch and refuses a displacement within the native 3 cm odometry tolerance. It records rejected-before-dispatch versus measured post-dispatch outcomes. The host issues at most one native command per request. Neither the host nor the policy retries an uncertain movement. Reuse of the public cases makes this a matched diagnosis.

With the pinned BEHAVIOR environment and licensed assets already prepared, run the original four cases and the two-case mobility comparison in separate output directories. The host Python environment supplies the detector, and RAX launches its own simulator interpreter.

```sh
export PYTHONPATH="$PWD/src:$PWD:$RAX_BEHAVIOR_ROOT"
python -m benchmarks.behavior_rgbd_pilot --policies experiments/long-horizon-pilot \
  --detector "$GROUNDING_DINO_DIR" --out "$RUN_ROOT/behavior"
python -m benchmarks.behavior_rgbd_pilot --policies experiments/long-horizon-pilot \
  --detector "$GROUNDING_DINO_DIR" --out "$RUN_ROOT/behavior-bounded" --public-only --bounded-approach
```

With the pinned HumanoidArena image, scene assets and three training recordings prepared, set the artifact root to include the results directory so the native container can write there. The reference directory should contain the three demo directories with their metadata, recorded images and command arrays.

```sh
export PYTHONPATH="$PWD/src:$PWD:$RAX_HUMANOID_ROOT"
export RAX_ARTIFACT_ROOT="$RUN_ROOT/humanoid"
CONTAINER_CLI=podman python -m benchmarks.humanoidarena_pilot \
  --out "$RAX_ARTIFACT_ROOT" --demos "$DOUBLEDESK_DEMO_DIR"
```
