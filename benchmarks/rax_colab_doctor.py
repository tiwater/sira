"""Run the pinned official LIBERO-PRO simulator diagnostic on an ephemeral Colab GPU."""
import json
from pathlib import Path
import subprocess
import tempfile

REVISION = "1767412c5300b9358059ae6a39740c3c28d2b8b9"


def main():
    root = Path(tempfile.mkdtemp(prefix="rax-doctor-"))
    def run(*command):
        print("Running", *command, flush=True)
        subprocess.run(command, cwd=root, check=True)

    run("git", "init", "-q")
    run("git", "fetch", "-q", "--depth=1", "https://github.com/robot-agent-exploration/rax.git", REVISION)
    run("git", "checkout", "-q", "FETCH_HEAD")
    for script in ("bootstrap_sources", "setup_host_env", "setup_libero_pro_env"):
        run("bash", "scripts/" + script + ".sh")
    python = str(root / "runtime/envs/host/bin/python")
    run(python, "scripts/setup_libero_pro_data.py")
    run(python, "scripts/libero_pro_doctor.py", "--gpu", "0", "--task", "libero_spatial_0",
        "--collection", "1", "--checks", "", "--output", str(root / "diagnostic"))
    print(json.dumps({"revision": REVISION, "kind": "simulator_diagnostic", "scored_trials": 0,
                      "diagnostic": json.loads((root / "diagnostic/doctor-report.json").read_text())}))


if __name__ == "__main__":
    main()
