"""Locate the demonstrated open-hand observation pose before the first grasp.

The recorded wrist poses define the approach. The native host verifies arrival
and supplies fresh head RGB. The policy can then register the remaining grasp.
"""
from .demonstration import ARMS
from .grasp_registration import first_grasp


def observation_index(plan):
    arm, close = first_grasp(plan)
    approach = [p for p in plan["waypoints"] if p["frame"] < close]
    if not approach or any(p["arms"][s]["gripper_closed"] for p in approach for s in ARMS):
        raise ValueError("Observation pose requires an open approach on both arms")
    return max(range(len(approach)), key=lambda i: approach[i]["arms"][arm]["position"][2])
