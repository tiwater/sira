import hashlib
import json

import pytest

from benchmarks.rax_comparison import ARMS, score


def panel():
    systems = {a: {"system_sha256": str(i + 1) * 64} for i, a in enumerate(ARMS)}
    for a in ARMS[:2]:
        systems[a]["skills_sha256"] = "a" * 64
    systems["rax"]["implementation"] = "author_release"
    cases = [{"id": str(i), "family": f} for i, f in enumerate(("x", "x", "y"))]
    plan = dict(evidence_source="simulator", systems=systems, cases=cases, contract_sha256="b" * 64)
    blob = json.dumps(plan).encode()
    commitment = hashlib.sha256(blob).hexdigest()
    rows = [dict(arm=a, case=c["id"], outcome="handoff" if a == "rax" and c["id"] == "0" else "success",
                 wall_s=1, cost_usd=0, manifest_sha256=commitment, contract_sha256="b" * 64,
                 system_sha256=systems[a]["system_sha256"]) for a in ARMS for c in cases]
    return blob, commitment, rows


def test_equal_family_weight_and_handoff_denominator():
    report = score(*panel())
    assert report["primary_recovery_vs_rax"]["mean_family_delta"] == .25
    assert report["systems"]["rax"]["assigned"] == 3
    assert report["systems"]["rax"]["outcomes"]["handoff"] == 1


@pytest.mark.parametrize("fault", ["omission", "duplicate", "budget", "system", "commitment", "adaptation"])
def test_reject_invalid_panel(fault):
    blob, commitment, rows = panel()
    if fault == "omission":
        rows.pop()
    elif fault == "duplicate":
        rows.append(rows[0])
    elif fault == "budget":
        rows[0]["contract_sha256"] = "c" * 64
    elif fault == "system":
        rows[0]["system_sha256"] = "d" * 64
    elif fault == "commitment":
        commitment = "0" * 64
    else:
        blob = blob.replace(b"author_release", b"local_adaptation")
        commitment = hashlib.sha256(blob).hexdigest()
    with pytest.raises(ValueError):
        score(blob, commitment, rows)
