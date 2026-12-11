def pick_and_place(mcp, obj, zone, table_z):
    ox, oy = obj["world_m"][0], obj["world_m"][1]
    zx, zy = zone[0], zone[1]
    mcp.set_gripper(open_ratio=1.0)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.155, steps=80)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.052, steps=80)
    mcp.set_gripper(open_ratio=0.0)
    mcp.move_ee(x=ox, y=oy, z=table_z + 0.16, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.055, steps=80)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.055, steps=80)
    mcp.set_gripper(open_ratio=1.0)
    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)
    mcp.go_home()

def run_policy(mcp, params):
    scene = mcp.get_scene_objects()
    objs = scene.get("objects") or []
    if not objs:
        return {"status": "no_objects"}
    target = objs[0]
    zone = (scene.get("zones") or {}).get("target_zone_a") or [0.38, -0.17, 1.0]
    table_z = scene.get("table_top_z_m") or 1.0
    pick_and_place(mcp, target, zone, table_z)
    return {"status": "completed", "picked": target.get("id")}
