"""Evaluator-only native contact windows for a development replay.

The simulator owns actor identities, transforms and PhysX reports. This wrapper
writes them to an evaluator archive. The controller receives the ordinary
observations and sends its frozen commands through the unmodified native RPC.
"""
import json

import numpy as np


def install(first, last, prefix, pose_labels=()):
    from hybrid_rollout.robodojo.robodojo_server.gripper_contact import NativeContactMonitor
    from hybrid_rollout.robodojo.robodojo_server.session import RoboDojoSession

    observe = RoboDojoSession._observe
    close = RoboDojoSession.close

    def recorded(session, record=False):
        tick = session.step_id
        if session.evaluation_identity or session.gripper_contact_enabled:
            raise ValueError("Separate development evaluator required")
        keep_rgb = tick in (0, first-1, first, last) or (first <= tick <= last and tick % 5 == 0)
        result = observe(session, record=record and keep_rgb)
        if not record:
            return result
        if tick == 0:
            import omni.usd
            from pxr import Usd, UsdPhysics

            layout = session.env.reward_manager.func_parser.layout_manager
            stage = omni.usd.get_context().get_stage()
            subjects = {}
            for entry in layout.object_records_by_type["Rigid"].layout_records_by_env[0]:
                label = entry.get("label", "")
                if not label.startswith(prefix):
                    continue
                root = stage.GetPrimAtPath(entry["prim_path"])
                bodies = [str(prim.GetPath()) for prim in Usd.PrimRange(root)
                          if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
                if len(bodies) != 1:
                    raise ValueError(f"Expected one reported rigid actor for {label}: {bodies}")
                subjects[label] = bodies[0]
            if not subjects:
                raise ValueError("No matching rigid actors")
            monitor = NativeContactMonitor(session.env.sim.sim, {"subjects": subjects}, session.metadata["control_dt"])
            session.audit_monitor = monitor
            session.audit_subjects = subjects
            record_path = session.episode_dir/"diagnostic-contact-windows.jsonl"
            session.audit_stream = record_path.open("x", buffering=1)
        monitor = session.audit_monitor
        if tick == 0 or first-1 <= tick <= last:
            layout = session.env.reward_manager.func_parser.layout_manager
            poses = {}
            for label in dict.fromkeys([*session.audit_subjects, *pose_labels]):
                pos, quat = layout.get_instance_pose(0, label=label)
                poses[label] = np.concatenate([np.asarray(pos).ravel(), np.asarray(quat).ravel()]).tolist()
            row = dict(episode=session.episode_id, tick=tick, poses=poses, actors=session.audit_subjects)
            if first <= tick <= last:
                receipt = monitor.finish()
                row.update(reports_valid=receipt["reports_valid"], reason=receipt["reason"],
                           samples=receipt["samples"], physics_dt_s=receipt["physics_dt_s"])
            session.audit_stream.write(json.dumps(row, allow_nan=False)+"\n")
        if first <= tick+1 <= last:
            monitor.begin(tick+1)
        return result

    def cleanup(session):
        if hasattr(session, "audit_monitor"):
            session.audit_monitor.close()
            session.audit_stream.close()
        close(session)

    RoboDojoSession._observe = recorded
    RoboDojoSession.close = cleanup


if __name__ == "__main__":
    import sys
    import utils.load_file
    from hybrid_rollout.robodojo.robodojo_server.server import main

    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("prefix")
    parser.add_argument("--pose-label", action="append", default=[])
    args, native = parser.parse_known_args()
    sys.argv[1:] = native
    install(args.first, args.last, args.prefix, args.pose_label)
    main()
