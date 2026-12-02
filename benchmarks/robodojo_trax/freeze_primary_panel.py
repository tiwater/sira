"""Bind the primary comparison ledger to the upstream ESI evaluator panel format."""

import argparse
import json
import subprocess
from pathlib import Path


def freeze(ledger, source, assets, task):
    from hybrid_rollout.robodojo.collection_suite import native_limit
    from hybrid_rollout.robodojo.evaluation import (
        canonical_sha256,
        file_record,
        layout_files,
        verify_assets,
    )
    from hybrid_rollout.robodojo.regression_eval import SCHEMA, VERSION
    from hybrid_rollout.robodojo.task_eval import (
        KIND,
        selected_specs,
        validate_task_eval,
    )

    head = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    asset_head = subprocess.check_output(
        ["git", "-C", str(assets), "rev-parse", "HEAD"], text=True
    ).strip()
    if (
        head != "08b7ee46034c3d0c8a389b2b7bfc138f4d55ee4d"
        or asset_head != ledger["asset_revision"]
    ):
        raise ValueError(
            "Native or asset revision differs from the comparison contract"
        )
    rows = [row for row in ledger["layouts"] if row["task"] == task]
    selection = [[row["split"], row["layout_id"]] for row in rows]
    if selection != [[s, i] for s in ("standard", "random") for i in range(10)]:
        raise ValueError("Expected the twenty ordered primary scenarios")
    files = sorted(
        {
            p
            for directory in (
                "env",
                "env_cfg",
                "task/RoboDojo",
                "utils",
                "src/eval_client",
            )
            for p in (source / directory).rglob("*")
            if p.is_file() and p.suffix in (".py", ".yaml", ".yml")
        }
    )
    cases = []
    for spec, row in zip(selected_specs(task, selection), rows, strict=True):
        layout = layout_files(assets, spec["runtime_task"], spec["eval_seed"])[
            spec["layout_id"]
        ]
        record = file_record(assets, layout)
        if record != dict(path=row["layout_file"], sha256=row["sha256"]):
            raise ValueError("Published layout order or layout contents changed")
        cases.append(dict(spec, layout=record, native_support_trajectories=[]))
    panel = dict(
        schema=SCHEMA,
        protocol=VERSION,
        task_eval_kind=KIND,
        task=task,
        panel_id=f"trax_primary_{task}_published20",
        eval_seed=0,
        case_selection=selection,
        native_source_commit=head,
        native_source_files=[file_record(source, p) for p in files],
        native_step_limit=native_limit(source, task),
        policy_rng_seed=None,
        queue_mode="all_policy_seeds_v1",
        scope="Published ESI cases; training exposure and paper-era asset equivalence unverified",
        esi_case_manifest_sha256=ledger["case_manifest_sha256"],
        asset_revision=asset_head,
        cases=cases,
    )
    panel["panel_sha256"] = canonical_sha256(panel)
    validate_task_eval(panel)
    verify_assets(panel, assets, verify_source=False)
    return panel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ledger", "source", "assets", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("task", choices=("sweep_blocks", "pack_objects_into_box"))
    a = parser.parse_args()
    panel = freeze(json.loads(a.ledger.read_bytes()), a.source, a.assets, a.task)
    with a.output.open("x") as f:
        json.dump(panel, f, indent=2)
        f.write("\n")
