# SIRA — IEEE/RSJ IROS 2027 Double-Anonymous Submission Draft

- **Target Venue:** IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS 2027, Florence, Italy; Deadline: March 1, 2027)
- **Format:** Standard IEEE RAS Two-Column Conference Layout (`ieeeconf.cls`, US Letter, 10pt body, max 8 pages **including** references)
- **Current Compiled Length:** **7 pages** including references (`iros2027.pdf`), reserving ~1 page of headroom for the office physical `LeRobot SO-101` HIL table and figure.
- **Double-Anonymous Status:** Verified zero author, email, lab, repository URL, or internal controller name (`Tiwater` / `ticos`) disclosures.

## Build & Deterministic Table Regeneration

From the repository root:

```bash
make paper-iros
```

All tables under `tables/` (`iros_rgbd_long_table.tex`, `iros_external_state_table.tex`, `iros_ablation_table.tex`) are deterministically generated from immutable JSON receipts under `experiments/` via `tools/generate_paper_artifacts.py`.

## Running on the 5090 `lerobot` Workstation (`/dev/ttyFollower`, `/dev/ttyLeader`, Cams `0` & `2`)

Because `src/sira/` and `lerobot_so101_driver.py` use 100% pure Python stdlib, no extra packages need to be installed into `conda activate lerobot`.

1. **Terminal 1 (Start LeRobot SO-101 Hardware + Dual-Camera Bridge Daemon):**
   ```bash
   conda activate lerobot
   PYTHONPATH=src python -m benchmarks.so101_lerobot_daemon \
     --robot-port /dev/ttyFollower \
     --leader-port /dev/ttyLeader \
     --overhead-index 0 \
     --wrist-index 2
   ```
2. **Terminal 2 (Preflight, Crash-Reconcile `SIGKILL` Suite & Leader-Arm HITL Suite):**
   ```bash
   conda activate lerobot
   # Step A: Check bus, E-stop, cameras & save preflight_overhead.jpg / preflight_wrist.jpg
   PYTHONPATH=src python -m benchmarks.so101_physical_bench --mode preflight

   # Step B: 20-trial real OS SIGKILL + ACK-drop crash reconciliation (+ dual-camera MP4)
   PYTHONPATH=src python -m benchmarks.so101_physical_bench \
     --mode crash-reconcile-suite --trials 20 --record-video

   # Step C: Governed Leader-Follower HITL rescue + 20-trial unaided zero-LLM replay (+ MP4)
   PYTHONPATH=src python -m benchmarks.so101_physical_bench \
     --mode hitl-distill-suite --rescue-mode leader-teleop --trials 20 --record-video
   ```
3. Copy the generated `benchmarks/receipts/so101-physical-hil/*.json` (`"evidence_source": "physical_robot"`) and `.mp4` videos back to this repo and run `make paper-iros`.
