"""Fingerprint the simulator and selection logic independently of CLI settings."""
import ast
import hashlib
import inspect
import json


def review_fingerprint(module):
    functions = ("rollout", "decode", "case_result", "development_checks", "development_probe",
                 "indexed_checks", "evidence", "parse_verdict", "review_draft")
    payload = {key: getattr(module, key) for key in ("BOUNDS", "CONTRACT", "PROBES", "DRAFT", "FAMILIES")}
    for name in functions:
        node = ast.parse(inspect.getsource(getattr(module, name))).body[0]
        # The runner always supplies the review budget explicitly for a frozen experiment.
        if name == "review_draft":
            index = [arg.arg for arg in node.args.kwonlyargs].index("max_rounds")
            node.args.kw_defaults[index] = None
        payload[name] = ast.dump(node)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
