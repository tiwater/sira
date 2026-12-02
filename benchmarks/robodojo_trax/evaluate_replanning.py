"""Run the frozen planning ablation on the pinned, prepared RoboDojo simulator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import uuid


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def score_comparison(report, reference):
    """Compare the two complete native splits to the published task aggregate."""
    if set(report["splits"]) != {"sweep_blocks", "sweep_blocks_random"}:
        raise ValueError("Both native splits are required")
    results = []
    for split in report["splits"].values():
        native = split["native"]
        rows = list(native["details"].values())
        if native["eval_time"] != 10 or sorted(row["layout_id"] for row in rows) != list(range(10)):
            raise ValueError("Incomplete or duplicated native layouts")
        for row in rows:
            if type(row["success"]) is not bool or not 0 <= row["score"] <= 1:
                raise ValueError("Malformed native case outcome")
        results.extend(rows)
    if reference["scored_cases"] != len(results):
        raise ValueError("Different case counts")
    successes = sum(row["success"] for row in results)
    score = 100 * sum(row["score"] for row in results) / len(results)
    return {"episodes": len(results), "successes": successes, "success_rate_percent": 100 * successes / len(results),
            "native_score_out_of_100": score, "esi_reported_successes": reference["successes"],
            "esi_reported_score_out_of_100": reference["score_out_of_100"],
            "score_difference": score - reference["score_out_of_100"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "checkpoint", "design", "output", "reference"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--online-pilot", type=Path, metavar="MAILBOX",
                        help="Run one standard layout with live bounded proposal selection")
    args = parser.parse_args()
    root, checkpoint, output = (p.resolve() for p in (args.root, args.checkpoint, args.output))
    if digest(checkpoint / "policy_last.ckpt") != "86de31cfa75bf54038fc71970b4b616c8562639a9ab219d9f87addec8c0c39d8":
        raise ValueError("Checkpoint differs from the baseline")
    if digest(checkpoint / "dataset_stats.pkl") != "a02665bc37c33854699760a8d9f8085e902c170df4a2131b65e7b45222e58359":
        raise ValueError("Normalization differs from the baseline")
    reference = json.loads(args.reference.read_text())
    cases = reference["layouts"]
    if sorted((c["split"], c["layout_id"]) for c in cases) != sorted(
        (split, i) for split in ("standard", "random") for i in range(10)
    ):
        raise ValueError("Expected the twenty pinned cases")
    for case in cases:
        if digest(root / case["layout_file"]) != case["sha256"]:
            raise ValueError("Layout digest mismatch")
    output.mkdir(parents=True, exist_ok=False)
    run = "trax_replan_" + uuid.uuid4().hex[:12]
    policies = root / "XPolicyLab/policy"
    deployment = policies / run
    deployment.mkdir()
    for name in ("model.py", "deploy.py", "__init__.py", "frozen_policy.py"):
        shutil.copyfile(Path(__file__).with_name(name), deployment / name)
    pilot = args.online_pilot is not None
    if pilot:
        (deployment / "model.py").rename(deployment / "tracking.py")
        shutil.copyfile(Path(__file__).with_name("online_model.py"), deployment / "model.py")
        shutil.copyfile(Path(__file__).with_name("online_deploy.py"), deployment / "deploy.py")
    else:
        shutil.copyfile(args.design, deployment / "design.json")
    cfg = (policies / "ACT/deploy.yml").read_text()
    if cfg.count("policy_name: ACT\n") != 1:
        raise ValueError("Unexpected upstream ACT configuration")
    (deployment / "deploy.yml").write_text(cfg.replace("policy_name: ACT\n", f"policy_name: {run}\n")
                                           + ("" if pilot else "\ntrax_replanning_design: design.json\n"))
    env = dict(os.environ, ROBODOJO_RUN_ID=run, EVAL_NUM="10", ACT_ACTION_DIM="14", PYTHONUNBUFFERED="1")
    env["PYTHONPATH"] = os.pathsep.join([str(root), str(root / "XPolicyLab"), env.get("PYTHONPATH", "")])
    if pilot:
        env["TRAX_REVIEW_MAILBOX"] = str(args.online_pilot.resolve())
        env["EVAL_NUM"] = "1"
    planned = 1 if pilot else 20
    report = {"source": "native simulator", "run": run, "planned": planned, "splits": {},
              "design_sha256": None if pilot else digest(args.design), "adapter_sha256": digest(deployment / "model.py"),
              "policy_sha256": digest(deployment / "frozen_policy.py")}
    tasks = ("sweep_blocks",) if pilot else ("sweep_blocks", "sweep_blocks_random")
    for task in tasks:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = str(sock.getsockname()[1])
        server_log = output / f"{task}-server.log"
        with server_log.open("w") as server_out, (output / f"{task}-client.log").open("w") as client_out:
            cmd = [sys.executable, "XPolicyLab/setup_policy_server.py", "--config_path", str(deployment / "deploy.yml"),
                   "--overrides", f"port={port}", "host=127.0.0.1", "env_cfg_type=arx_x5", "bench_name=RoboDojo",
                   f"task_name={task}", f"ckpt_dir={checkpoint}", "seed=0", "action_type=joint", "action_dim=14"]
            server = subprocess.Popen(cmd, cwd=root, env=env, stdout=server_out, stderr=subprocess.STDOUT)
            try:
                start = time.monotonic()
                while True:
                    if server.poll() is not None or time.monotonic() - start > 300:
                        raise RuntimeError(f"Check {server_log} for policy server startup failure")
                    try:
                        with socket.create_connection(("127.0.0.1", int(port)), timeout=1):
                            break
                    except OSError:
                        time.sleep(1)
                cmd = [sys.executable, "-u", "src/eval_client/main.py", "--task_name", task,
                       "--env_cfg_type", "arx_x5", "--num_envs", "1", "--enable_cameras", "--kit_args",
                       " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera",
                       "--device_id", "0", "--policy_name", run, "--port", port, "--host", "127.0.0.1",
                       "--additional_info", "replanning", "--seed", "0", "--headless"]
                client = subprocess.run(cmd, cwd=root, env=env, stdout=client_out, stderr=subprocess.STDOUT)
            finally:
                server.terminate()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
        logs = server_log.read_text(errors="replace").splitlines()
        settings = [json.loads(s.split(" ", 1)[1]) for s in logs if s.startswith("TRAX_REPLANNING ")]
        if not pilot and (not settings or any(s != {"interval": 1, "temporal_agg": False, "design_sha256": report["design_sha256"]} for s in settings)):
            raise ValueError("Missing or mismatched runtime planner identity")
        if pilot:
            log = (output / f"{task}-client.log").read_text(errors="replace")
            prefix = "TRAX_ONLINE_TRIAL "
            records = [json.loads(line.split(prefix, 1)[1]) for line in log.splitlines() if prefix in line]
            if len(records) != 1 or not records[0]["reviews"]:
                raise ValueError("Missing completed live planner trial")
            report["online_trial"] = records[0]
            report["deploy_sha256"] = digest(deployment / "deploy.py")
        path, = (root / "eval_result/RoboDojo" / task / run).glob(f"**/{run}/_result.json")
        native = json.loads(path.read_text())
        rows = list(native["details"].values())
        expected = 1 if pilot else 10
        if native["eval_time"] != expected or sorted(v["layout_id"] for v in rows) != list(range(expected)):
            raise ValueError(f"Incomplete native split; client exit code {client.returncode}")
        report["splits"][task] = {"native": native, "result_sha256": digest(path), "client_exit": client.returncode}
        if len(report["splits"]) == 2:
            report["comparison"] = score_comparison(report, reference)
        tmp = output / "comparison.tmp"
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(output / "comparison.json")


if __name__ == "__main__":
    main()
