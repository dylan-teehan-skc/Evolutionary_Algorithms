import math

from src.controller.motors import hold_rates, servo, twist_toward
from src.controller import dyno, move_style
from src.body.kinematics import solve_joint_angles_toward
from src.body.limbs import limb_specs
from src.controller.planner import candidates, point, prepare_pose, supports_ok

# pure adaptive controller: observe -> choose limb and hold -> prepare -> release -> reach -> attach -> stabilise.
# (params, state, observation) -> (new state, command); the shell applies the command to pymunk.

BASE_SPEED = 0.5  # m/s torso setpoint speed at torso_speed_scale 1
TURN_SPEED = 1.0  # rad/s torso setpoint turn rate at torso_speed_scale 1
HOVER = 0.06  # m above its ledge a foot aims before stepping down
PRESS = 0.015  # m below the rest point a foot aims once over its ledge, so it loads the ledge
OVER = 0.03  # m, horizontal distance at which a rising foot counts as over its ledge
BLOCK = 3.0  # s a failed limb-hold pair is skipped
RETURN_BLOCK = 2.0  # s a limb may not go straight back to the hold it just left (stops A-B-A dithering)
RECOVER_TIME = 1.5  # s allowed to get back to the hold a failed limb came from
REPOSITION_SETTLE = 0.2  # s after a reposition setpoint arrives
TORSO_GAIN = 4.0  # 1/s, torso velocity per metre (or radian) of setpoint error


def make_world(config, route):
    body = config["body"]
    mass = body["torso"]["mass"] + 2 * sum(body[k]["mass"] for k in ("upper_arm", "forearm", "thigh", "shin"))
    return {"route": route, "specs": limb_specs(body), "foot_radius": body["foot_radius"],
            "weight": mass * -body["gravity"], "leg_length": body["thigh"]["length"] + body["shin"]["length"],
            "max_rate": body["motor_max_rate"], "checkpoints": route["checkpoints"]}


def start(obs):
    pose = obs["torso"]
    return {"phase": "stabilise", "since": obs["t"], "move": None, "from": pose, "to": pose,
            "q": list(obs["angles"]), "blocked": {}, "visits": {}, "goal": 0, "log": []}


def _goal(world, state, obs):
    cps = world["checkpoints"]
    k = state["goal"]
    while k < len(cps) - 1 and math.dist(obs["torso"][:2], cps[k][:2]) <= cps[k][2]:
        k += 1
    return k, cps[k][:2]


def _speed(state, style):
    # torso setpoint speed: the phase's own (a V3 leg drive) or the decoded climbing speed
    return state.get("speed") or BASE_SPEED * style.torso_speed_scale


def setpoint(state, t, style):
    # torso setpoint gliding from `from` to `to` at the decoded speed
    a, b = state["from"], state["to"]
    dist, turn = math.dist(a[:2], b[:2]), abs(b[2] - a[2])
    need = max(dist / _speed(state, style), turn / (TURN_SPEED * style.torso_speed_scale), 1e-9)
    f = min(1.0, (t - state["since"]) / need)
    return tuple(x + f * (y - x) for x, y in zip(a, b)), f >= 1.0


def _aim(world, state, obs, limb):
    # where the moving limb's tip should go this tick
    target = point(world, limb, state["move"]["hold"])
    if limb < 2:
        return target
    tip = obs["tips"][limb]
    # below the ledge: come up beside it to a point above; above it: step straight down onto it
    above = tip[1] >= target[1] - PRESS or (abs(tip[0] - target[0]) <= OVER and tip[1] >= target[1] - HOVER)
    return (target[0], target[1] - PRESS) if above else (target[0], target[1] + HOVER)


def _free_targets(style, world, state, obs, sp):
    # joint targets for limbs that are not supporting: the moving limb aims at its hold, others keep theirs
    q = list(state["q"])
    moving = state["move"]["limb"] if state["move"] and state["phase"] == "reach" else None
    if state["phase"] in dyno.PHASES:
        moving = dyno.moving(state)
    if moving is not None:
        spec = world["specs"][moving]
        now = (obs["angles"][2 * moving], obs["angles"][2 * moving + 1])
        # a leg drive's setpoint races ahead of the body, so a dyno's hand aims from where the torso really is
        frame = obs["torso"] if state["phase"] == "drive" else sp
        got = solve_joint_angles_toward(frame, spec, _aim(world, state, obs, moving), now)
        if got is not None:
            q[2 * moving:2 * moving + 2] = got
        if moving < 2:
            q = move_style.flag(style, world, obs, sp, world["route"]["holds"][state["move"]["hold"]], q)
    return q, moving


def _rates(style, world, state, obs, sp):
    # supports: resolved rates for one rigid torso motion toward the setpoint; free limbs: PD on joint targets
    q, moving = _free_targets(style, world, state, obs, sp)
    twist = twist_toward(obs["torso"], sp, TORSO_GAIN, _speed(state, style), TURN_SPEED * style.torso_speed_scale)
    rates, supports = [0.0] * 8, []
    for i, spec in enumerate(world["specs"]):
        a, w = obs["angles"][2 * i:2 * i + 2], obs["speeds"][2 * i:2 * i + 2]
        if obs["placed"][i] is not None and i != moving:
            rates[2 * i:2 * i + 2] = hold_rates(obs["torso"], twist, spec, a, obs["anchors"][i])
            q[2 * i:2 * i + 2] = a  # a support's free target is wherever it is now
            supports += [2 * i, 2 * i + 1]
        else:
            kp, kd = (style.arm_stiffness, style.arm_smoothing) if i < 2 else (style.leg_stiffness, style.leg_smoothing)
            rates[2 * i:2 * i + 2] = [servo(q[2 * i + k], a[k], w[k], kp, kd, world["max_rate"]) for k in (0, 1)]
    top = max([abs(rates[j]) for j in supports] + [0.0])
    if top > world["max_rate"]:  # scale supports together: clipping one joint alone would make them fight
        for j in supports:
            rates[j] *= world["max_rate"] / top
    return q, rates


def _view(world, state, obs, goal):
    return {"t": obs["t"], "pose": obs["torso"], "placed": obs["placed"], "loads": obs["loads"],
            "tips": obs["tips"], "anchors": obs["anchors"], "goal": goal, "blocked": state["blocked"],
            "visits": state["visits"], "finish": state.get("finish"),
            "after_finish": bool(state.get("after_finish_goal")), "contacts": obs.get("contacts", obs["placed"])}


def _enter(state, phase, t, pose_from, pose_to, **change):
    change.setdefault("speed", None)
    change.setdefault("released", None)
    change.setdefault("attachment_since", None)
    return dict(state, phase=phase, since=t, **{"from": pose_from, "to": pose_to}, **change)


def _arrived(state, t, here, move):
    limb, hold, left = move["limb"], move["hold"], move["from_hold"]
    visits = dict(state["visits"])
    visits[(limb, hold)] = visits.get((limb, hold), 0) + 1
    blocked = {**state["blocked"], (limb, left): t + RETURN_BLOCK} if left is not None else state["blocked"]
    return _enter(state, "stabilise", t, here, here, move=None, visits=visits, blocked=blocked)


def _missed(state, obs, t, here, move, cmd):
    # block the pair; go back for the hold the limb came from (torso back to where the move began), else settle
    limb, hold = move["limb"], move["hold"]
    blocked = {**state["blocked"], (limb, hold): t + BLOCK}
    back = move["from_hold"]
    if not move["recover"] and back is not None and back not in obs["placed"]:
        retry = dict(move, hold=back, pose=move["origin"], recover=True, dyno=False)
        if limb >= 2:
            cmd["place"].append((limb, back))
        return _enter(state, "reach", t, here, move["origin"], move=retry, blocked=blocked)
    if limb >= 2:
        cmd["release"].append(limb)  # stop standing-by on a ledge it never reached
    return _enter(state, "stabilise", t, here, here, move=None, blocked=blocked)


def control(style, world, state, obs):
    t, here = obs["t"], obs["torso"]
    goal_i, goal = _goal(world, state, obs)
    state = dict(state, goal=goal_i)
    if state.get("after_finish_goal"):
        goal = state["after_finish_goal"]
    elif state.get("finish"):
        hold = world["route"]["holds"][state["finish"]]
        goal = (hold["x"], hold["y"] - 0.6)
    cmd = {"release": [], "grip": [], "place": []}
    phase, move = state["phase"], state["move"]
    elapsed = t - state["since"]

    if state.get("after_finish_goal") and phase in ("prepare", "reach"):
        limb = move["limb"]
        live = {i for i, h in enumerate(obs["contacts"]) if h is not None and i != limb}
        adding = phase == "reach" and move["from_hold"] is None
        safe = any(i < 2 for i in live) if adding else supports_ok(live)
        if not safe:
            if phase == "reach" and limb >= 2 and obs["contacts"][limb] != move["hold"]:
                cmd["release"].append(limb)
            blocked = {**state["blocked"], (limb, move["hold"]): t + BLOCK}
            state = _enter(state, "stabilise", t, here, here, move=None, blocked=blocked)
            phase = "stabilise"
            elapsed = 0.0

    if phase == "stabilise" and elapsed >= style.settle_seconds:
        cands = candidates(world, style, _view(world, state, obs, goal))
        if state.get("finish"):
            state["finish_offered"] = state.get("finish_offered", False) or any(
                c.get("dyno") and c["hold"] == state["finish"] for c in cands
            )
        if not cands:
            state = _enter(state, "stabilise", t, here, here)
        else:
            best = cands[0]
            move = {"limb": best["limb"], "hold": best["hold"], "pose": best["pose"], "recover": False,
                    "from_hold": None if best["limb"] is None else obs["placed"][best["limb"]], "origin": here,
                    "dyno": best.get("dyno", False), "launch": best.get("launch")}
            state["log"] = state["log"] + [(round(t, 3), best["limb"], best["hold"])]
            if move["dyno"]:
                crouch = dyno.crouch_pose(world, style, _view(world, state, obs, goal), move)
                state = _enter(state, "crouch", t, here, crouch, move=move)
            elif best["limb"] is None:
                state = _enter(state, "reposition", t, here, best["pose"], move=move)
            elif obs["placed"][best["limb"]] is None:  # a free limb goes straight to its hold
                state = _enter(state, "reach", t, here, best["pose"], move=move)
                if best["limb"] >= 2:
                    cmd["place"].append((best["limb"], best["hold"]))
            else:
                prep = prepare_pose(world, style, _view(world, state, obs, goal), best)
                state = _enter(state, "prepare", t, here, prep, move=move)

    elif phase == "reposition":
        _, arrived = setpoint(state, t, style)
        if arrived and elapsed >= REPOSITION_SETTLE:
            state = _enter(state, "stabilise", t, here, here, move=None)

    elif phase == "prepare" and elapsed >= style.prepare_seconds:
        limb = move["limb"]
        light = obs["loads"][limb] <= style.release_below_load_fraction * world["weight"]
        if light or elapsed >= 2 * style.prepare_seconds:
            if not light:  # still carrying too much: give up on this move for now
                blocked = {**state["blocked"], (limb, move["hold"]): t + BLOCK}
                state = _enter(state, "stabilise", t, here, here, move=None, blocked=blocked)
            else:
                cmd["release"].append(limb)
                if limb >= 2:
                    cmd["place"].append((limb, move["hold"]))
                state = _enter(state, "reach", t, here, move["pose"])

    elif phase == "reach":
        limb, hold = move["limb"], move["hold"]
        done = (obs["placed"][limb] == hold) if limb < 2 else (obs["contacts"][limb] == hold)
        timeout = RECOVER_TIME if move["recover"] else style.reach_timeout_seconds
        if state.get("after_finish_goal") and not move["recover"]:
            _, arrived = setpoint(state, t, style)
            if arrived and state["attachment_since"] is None:
                state["attachment_since"] = t
            setup = max(math.dist(state["from"][:2], state["to"][:2]) / _speed(state, style),
                        abs(state["to"][2] - state["from"][2]) / (TURN_SPEED * style.torso_speed_scale))
            elapsed = t - state["attachment_since"] if state["attachment_since"] is not None else max(0.0, elapsed - setup)
        if done:
            state = _arrived(state, t, here, move)
        elif elapsed >= timeout:
            state = _missed(state, obs, t, here, move, cmd)
        elif limb < 2:
            cmd["grip"].append((limb, hold))

    elif phase in dyno.PHASES:
        changes, extra, outcome = dyno.step(style, state, obs)
        state = dict(state, **changes)
        for k, v in extra.items():
            cmd[k] += v
        if outcome == "drive":
            state = _enter(state, "drive", t, here, move["pose"], speed=dyno.drive_speed(style))
        elif outcome == "caught":
            state = _arrived(state, t, here, move)
        elif outcome == "missed":
            state = _missed(state, obs, t, here, move, cmd)

    sp, _ = setpoint(state, t, style)
    q, cmd["rates"] = _rates(style, world, state, obs, sp)
    # unweighting: the limb about to let go goes slack so its load (and any locked-in squeeze) moves elsewhere
    cmd["slack"] = [state["move"]["limb"]] if state["phase"] == "prepare" else []
    return dict(state, q=q), cmd
