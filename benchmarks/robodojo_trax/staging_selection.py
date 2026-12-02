"""Select a proposed staging translation using support, transport and subsequent pickup evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def by_offset(rows, key):
    grouped = {}
    for row in rows:
        offset = tuple(row[key])
        if len(offset) != 2 or not all(math.isfinite(v) for v in offset) or offset in grouped:
            raise ValueError("Invalid or duplicate staging offset")
        grouped[offset] = row
    return grouped


def select(support, transports, pickups, minimum_support):
    if not math.isfinite(minimum_support) or not 0 <= minimum_support <= 1:
        raise ValueError("Invalid minimum observed support")
    surfaces = by_offset(support, "delta")
    moves = by_offset(transports, "offset")
    grasps = by_offset(pickups, "proposed_offset_px")
    if moves.keys() != grasps.keys() or moves.keys() - surfaces.keys():
        raise ValueError("Missing transport, pickup or surface evidence for a candidate")
    admitted = []
    for offset, motion in moves.items():
        fractions = surfaces[offset]["visible_support_fraction"]
        if not fractions or not all(math.isfinite(v) and 0 <= v <= 1 for v in fractions):
            raise ValueError("Invalid observed support fractions")
        transport = motion["result"].get("end")
        pickup = grasps[offset].get("acquisition_commands")
        if min(fractions) < minimum_support or transport is None or pickup is None:
            continue
        if any(type(v) is not int or v <= 0 for v in (transport, pickup)):
            raise ValueError("Invalid accepted motion command count")
        admitted.append((transport + pickup, math.hypot(*offset), offset))
    admitted.sort()
    return dict(selected_offset=list(admitted[0][2]) if admitted else None,
                admitted=[dict(offset=list(offset), source_commands=count)
                          for count, _, offset in admitted])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("support", "transports", "pickups"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--minimum-support", type=float, required=True)
    args = parser.parse_args()
    raw = {name: getattr(args, name).read_bytes() for name in ("support", "transports", "pickups")}
    result = select(json.loads(raw["support"])["rows"], json.loads(raw["transports"]),
                    json.loads(raw["pickups"])["rows"], args.minimum_support)
    result.update(input_sha256={key: hashlib.sha256(data).hexdigest() for key, data in raw.items()},
                  minimum_support=args.minimum_support, disposition="planning preview")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
