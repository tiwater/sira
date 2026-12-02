def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return max(0, state["max_steps"] - state["steps_used"])

    def move(pos, yaw, action, steps=25, tol=0.012):
        budget = remaining()
        if budget <= 0:
            return False
        result = sdk.move_to(
            pos, yaw=yaw, gripper=action,
            max_steps=min(steps, budget), tol=tol
        )
        return result["reached"]

    def grip(action, steps=7):
        budget = remaining()
        if budget > 0:
            sdk.set_gripper(action, steps=min(steps, budget))

    def distance(a, b):
        return sqrt(sum([(a[i] - b[i]) ** 2 for i in range(3)]))

    state = sdk.get_state()
    cabinets = [n for n in state["fixtures"] if "cabinet" in n]
    bowls = [n for n in state["objects"] if "black_bowl" in n]
    plates = [n for n in state["objects"] if "plate" in n]
    if not cabinets or not bowls or not plates:
        return {"status": "failed", "reason": "Required entities unavailable"}

    cabinet_name = cabinets[0]
    cabinet = state["fixtures"][cabinet_name]
    regions = [
        n for n in state["sites"]
        if ("cabinet" in n or "drawer" in n)
        and ("top_region" in n or "top_drawer_region" in n)
    ]
    if not regions:
        return {"status": "failed", "reason": "Top drawer region unavailable"}

    region_name = regions[0]
    region = list(state["sites"][region_name])

    # Explicit selection loops avoid sandbox-forbidden lambda expressions.
    bowl_name = bowls[0]
    best_distance = distance(state["objects"][bowl_name]["pos"], region)
    for name in bowls:
        candidate_distance = distance(state["objects"][name]["pos"], region)
        if candidate_distance < best_distance:
            bowl_name = name
            best_distance = candidate_distance

    plate_name = plates[0]
    handles = [
        n for n in state["sites"]
        if "handle" in n
        and (cabinet_name in n or "cabinet" in n or "drawer" in n)
    ]
    handle_name = ""
    best_score = -1000000.0
    for name in handles:
        score = state["sites"][name][2]
        if "top" in name or "upper" in name:
            score = score + 10.0
        if score > best_score:
            best_score = score
            handle_name = name

    outward = [sin(cabinet["yaw"]), -cos(cabinet["yaw"])]
    if handle_name:
        handle = state["sites"][handle_name]
        dx = handle[0] - region[0]
        dy = handle[1] - region[1]
        length = hypot(dx, dy)
        if length > 0.04:
            outward = [dx / length, dy / length]

    yaw = atan2(outward[1], outward[0])
    original_region = list(region)
    opened = False

    for attempt in range(2):
        if remaining() < 235:
            break
        state = sdk.get_state()
        region = list(state["sites"][region_name])
        if handle_name:
            handle = list(state["sites"][handle_name])
        else:
            handle = [
                region[0] + 0.16 * outward[0],
                region[1] + 0.16 * outward[1],
                region[2] - 0.035 + attempt * 0.025,
            ]

        handle_yaw = yaw + (pi / 2.0 if attempt else 0.0)
        grip("open", 4)
        front = [
            handle[0] + 0.11 * outward[0],
            handle[1] + 0.11 * outward[1],
            handle[2] + 0.065,
        ]
        move(front, handle_yaw, "open", 22)
        front[2] = handle[2] + 0.008
        move(front, handle_yaw, "open", 16)
        target = [handle[0], handle[1], handle[2] + 0.008]
        move(target, handle_yaw, "open", 20, 0.008)

        state = sdk.get_state()
        if distance(state["eef_pos"], target) > 0.035:
            continue

        grip("close", 9)
        state = sdk.get_state()
        start = list(state["eef_pos"])
        reference_name = handle_name if handle_name else region_name
        reference = list(state["sites"][reference_name])
        before_bowl = list(state["objects"][bowl_name]["pos"])

        for extension in [0.07, 0.15, 0.23]:
            move(
                [
                    start[0] + extension * outward[0],
                    start[1] + extension * outward[1],
                    start[2],
                ],
                handle_yaw, "close", 16
            )

        state = sdk.get_state()
        current = state["sites"][reference_name]
        bowl = state["objects"][bowl_name]["pos"]
        site_shift = sum([
            (current[i] - reference[i]) * outward[i] for i in range(2)
        ])
        bowl_shift = sum([
            (bowl[i] - before_bowl[i]) * outward[i] for i in range(2)
        ])
        opened = site_shift > 0.065 or bowl_shift > 0.055

        grip("open", 5)
        eef = list(sdk.get_state()["eef_pos"])
        move(
            [
                eef[0] + 0.035 * outward[0],
                eef[1] + 0.035 * outward[1],
                eef[2] + 0.075,
            ],
            handle_yaw, "open", 15
        )
        if opened:
            break

    held = False
    offset = [0.0, 0.0, 0.0]
    for attempt in range(3):
        if remaining() < 125:
            break
        state = sdk.get_state()
        bowl = list(state["objects"][bowl_name]["pos"])
        grasp_yaw = yaw + (pi / 2.0 if attempt == 1 else 0.0)
        grip("open", 4)
        hover = [bowl[0], bowl[1], bowl[2] + 0.095]
        move(hover, grasp_yaw, "open", 24, 0.018)
        state = sdk.get_state()

        horizontal_error = hypot(
            state["eef_pos"][0] - bowl[0],
            state["eef_pos"][1] - bowl[1]
        )
        if horizontal_error > 0.045:
            continue

        bowl = list(state["objects"][bowl_name]["pos"])
        lateral = 0.0 if attempt < 2 else 0.022
        target = [
            bowl[0] + lateral * outward[0],
            bowl[1] + lateral * outward[1],
            bowl[2] + (0.012 if attempt != 1 else 0.025),
        ]
        move(target, grasp_yaw, "open", 23, 0.008)
        state = sdk.get_state()
        if distance(state["eef_pos"], target) > 0.028:
            eef = list(state["eef_pos"])
            move(
                [
                    eef[0] + 0.045 * outward[0],
                    eef[1] + 0.045 * outward[1],
                    eef[2] + 0.025,
                ],
                grasp_yaw, "open", 10
            )
            continue

        grip("close", 9)
        state = sdk.get_state()
        before = list(state["objects"][bowl_name]["pos"])
        eef = list(state["eef_pos"])
        move(
            [eef[0], eef[1], eef[2] + 0.065],
            grasp_yaw, "close", 18
        )
        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        eef = state["eef_pos"]
        if (
            bowl[2] - before[2] > 0.028
            and hypot(bowl[0] - eef[0], bowl[1] - eef[1]) < 0.085
            and state["gripper_width"] > 0.012
        ):
            held = True
            yaw = grasp_yaw
            offset = [bowl[i] - eef[i] for i in range(3)]
            break
        grip("open", 5)

    if not held:
        return {
            "status": "failed",
            "reason": "Bowl grasp not verified",
            "drawer_open_verified": opened,
        }

    state = sdk.get_state()
    eef = list(state["eef_pos"])
    bowl = state["objects"][bowl_name]["pos"]
    progress = sum([
        (bowl[i] - original_region[i]) * outward[i] for i in range(2)
    ])
    clearance = max(0.06, min(0.24, 0.29 - progress))
    move(
        [
            eef[0] + clearance * outward[0],
            eef[1] + clearance * outward[1],
            eef[2] + 0.015,
        ],
        yaw, "close", 25
    )

    state = sdk.get_state()
    eef = list(state["eef_pos"])
    bowl = state["objects"][bowl_name]["pos"]
    if distance(bowl, [eef[i] + offset[i] for i in range(3)]) > 0.045:
        return {"status": "failed", "reason": "Grasp lost during extraction"}

    plate = state["objects"][plate_name]["pos"]
    transport_z = max(eef[2], plate[2] + 0.14 - offset[2])
    move([eef[0], eef[1], transport_z], yaw, "close", 15)
    move(
        [plate[0] - offset[0], plate[1] - offset[1], transport_z],
        yaw, "close", 35
    )

    state = sdk.get_state()
    eef = state["eef_pos"]
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if distance(bowl, [eef[i] + offset[i] for i in range(3)]) > 0.045:
        return {"status": "failed", "reason": "Grasp lost in transit"}

    move(
        [
            plate[0] - offset[0],
            plate[1] - offset[1],
            plate[2] + 0.04 - offset[2],
        ],
        yaw, "close", 25, 0.009
    )

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.045
        or abs(bowl[2] - plate[2]) > 0.085
        or remaining() < 8
    ):
        return {"status": "failed", "reason": "Release pose not reached"}

    grip("open", 8)
    eef = list(sdk.get_state()["eef_pos"])
    move([eef[0], eef[1], eef[2] + 0.10], yaw, "open", 15)
    grip("open", 5)

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    placed = (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.055
        and -0.015 < bowl[2] - plate[2] < 0.075
    )
    return {
        "status": "done" if placed else "failed",
        "object": bowl_name,
        "reason": "Placement verified" if placed else "Placement not verified",
    }
