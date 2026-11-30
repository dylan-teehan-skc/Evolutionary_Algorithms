import math
from dataclasses import replace

from src.controller.controller import control, make_world, start
from src.scoring.fitness import checkpoint_step, finish_grip, flow_score, score, supported
from src.controller.genome import decode
from src.ga.map_elites import cell
from src.ga.stages import stage_progress, staged
from src.controller.dyno import final_jump_params
from src.sim.climber import Climber

STALL_GAIN = 0.02  # m of new supported torso height that counts as progress for the stall stop


def run_episode(config, route, genes, on_frame=None):
    # shell: steps the controller in the physics world and records a compact trace; stops on a fall or blow-up
    man = Climber(config, route)
    world, style = make_world(config, route), decode(genes)
    dt, ep = config["body"]["dt"], config["episode"]
    obs = man.observe()
    state, y0, free, trace, end = start(obs), obs["torso"][1], 0.0, [], "time"
    # jump targets in order (V3+ only); the episode ends when a hand is on the top (FINISH button, or a held top hold)
    jumps = list(route.get("dynos", [])) if style.version >= 3 else []
    holds = route["holds"]
    approach = replace(style, jump_willingness=0.0) if jumps else style
    reduction = style.final_jump_foot_bonus_cut
    final_setup = replace(approach, foot_move_bonus=style.foot_move_bonus * (1 - reduction))
    final_launch = replace(style, foot_move_bonus=final_setup.foot_move_bonus)
    tuned_launch = final_jump_params(style)
    tuned_setup_launch = replace(tuned_launch, foot_move_bonus=final_launch.foot_move_bonus)
    checkpoint_times, checkpoint_since = [], None
    one_hand_ticks = 0
    drive_ended = -math.inf
    catches, closest, top_time = [], None, None
    finish_since, top_since, dyno_grips = [None, None], [None, None], [False, False]
    catch_height = above = 0.0
    top = None
    if jumps:
        top = holds.get(route.get("top")) or max(
            (hold for hold in holds.values() if hold["kind"] != "foot"), key=lambda hold: hold["y"])
    top_hold = 0.0 if top and top["kind"] == "button" else config["fitness"]["hold_seconds"]  # a button is pressed, not held
    finish_dyno = caught_by_dyno = False
    stall = ep.get("stall_seconds")  # end a climb that gains no supported height for this long (None: never)
    high, high_t = obs["torso"][1], 0.0
    # resume after the first `caught` jumps (probes and exit training start in a post-catch stance): those count as
    # caught, and the climber starts in after-catch mode aimed at the next target. Normal runs: 0.
    catches = [0.0] * route.get("caught", 0) if jumps else []
    # a catch waits here until the first checkpoint above its jump is verified (torso held still and supported up
    # there), then joins `catches` and earns its +1. A touch that rips out earns only near-miss credit, so evolution
    # has to learn to stay on. (Re-offering a lost jump was tried and dropped: a hand leaving the jump hold on purpose
    # to climb on looks the same as one that slipped, and switching the aim mid-move made climbers fall.)
    pending = None
    gates = route.get("jump_gates")

    def needed(k):  # checkpoints verified once the climber is established above jump k (0-based)
        if gates:
            return gates[k] + 1
        return sum(c[1] <= holds[jumps[k]]["y"] - 0.6 for c in route["checkpoints"]) + 1
    if catches:
        nxt = holds[jumps[len(catches)]] if len(catches) < len(jumps) else top
        state["after_finish_goal"] = (nxt["x"], nxt["y"] - 0.6)
    for _ in range(round(route["seconds"] / dt)):
        obs = man.observe()
        if not all(math.isfinite(v) for v in (*obs["torso"], *obs["torso_vel"])):
            end = "non_finite"
            break
        vx, vy, _ = obs["torso_vel"]
        trace.append({"t": obs["t"], "torso": obs["torso"][:2], "speed": math.hypot(vx, vy),
                      "placed": tuple(obs["placed"])})
        checkpoint_since = checkpoint_step(trace[-1], route["checkpoints"], config["fitness"],
                                           checkpoint_times, checkpoint_since)
        if state["phase"] == "drive":
            drive_ended = obs["t"]
        elif (obs["t"] - drive_ended > config["fitness"]["hold_seconds"]
              and (obs["contacts"][0] is None) != (obs["contacts"][1] is None)
              and not any(obs["contacts"][2:])):
            one_hand_ticks += 1
        if on_frame:
            on_frame(man, obs)
        free = free + dt if obs["placed"][0] is None and obs["placed"][1] is None else 0.0
        if supported(trace[-1]) and obs["torso"][1] > high + STALL_GAIN:
            high, high_t = obs["torso"][1], obs["t"]
        if stall and obs["t"] - high_t > stall:
            end = "stall"
            break
        if free > ep["hands_free_seconds"] or y0 - obs["torso"][1] > ep["fall_drop"]:
            end = "fall"
            if on_frame:  # video only: keep showing the fall; not part of the scored trace
                for _ in range(round(config["video"]["fall_seconds"] / dt)):
                    man.step([0.0] * 8)
                    on_frame(man, man.observe())
            break
        if not jumps:
            if len(trace) % 15 == 0 and len(checkpoint_times) == len(route["checkpoints"]):
                end = "top"
                break
        elif not pending and len(catches) < len(jumps) and not state.get("finish") and len(trace) % 15 == 0:
            target = holds[jumps[len(catches)]]
            below = gates[len(catches)] if gates else sum(c[1] <= target["y"] - 0.6 for c in route["checkpoints"])
            if len(checkpoint_times) >= below:  # climbed up to this gap: jumps allowed, aimed at its target
                state["finish"] = target["id"]
        finish = state.get("finish")
        if finish:
            move = state["move"]
            if move and move.get("dyno") and move["hold"] == finish:
                finish_dyno = True
                if state.get("released") is not None:
                    hold = holds[finish]
                    distance = max(0.0, math.dist(obs["tips"][move["limb"]], (hold["x"], hold["y"])) - hold["r"])
                    closest = distance if closest is None else min(closest, distance)
            for hand, hold_id in enumerate(obs["placed"][:2]):
                if hold_id != finish:
                    dyno_grips[hand] = False
                elif finish_since[hand] is None:
                    dyno_grips[hand] = bool(move and move.get("dyno") and move["hold"] == finish and move["limb"] == hand)
            duration = config["fitness"]["hold_seconds"]
            if finish_grip(finish_since, obs, finish, duration):
                caught_by_dyno = any(
                    dyno and start is not None and obs["t"] - start >= duration - 1e-9
                    for dyno, start in zip(dyno_grips, finish_since)
                )
                if caught_by_dyno or not route.get("finish_requires_dyno"):
                    k = len(catches)
                    pending = {"t": obs["t"], "k": k}
                    catch_height, above, closest = obs["torso"][1], 0.0, None
                    finish_since, dyno_grips = [None, None], [False, False]
                    nxt = holds[jumps[k + 1]] if k + 1 < len(jumps) else top
                    state["finish"] = None
                    state["after_finish_goal"] = (nxt["x"], nxt["y"] - 0.6)
        if pending and len(trace) % 15 == 0:
            if len(checkpoint_times) >= needed(pending["k"]):
                catches.append(pending["t"])
                pending = None
        if (catches or pending) and supported(trace[-1]):
            above = max(above, obs["torso"][1] - catch_height)
        if jumps and top["id"] not in jumps and finish_grip(top_since, obs, top["id"], top_hold):
            top_time, end = obs["t"], "top"
            if pending:  # pressing FINISH from the last jump proves that catch
                catches.append(pending["t"])
                pending = None
            break
        params = style if state.get("finish") else approach
        if reduction and len(jumps) >= 2 and len(catches) == len(jumps) - 1 and not pending:
            params = final_launch if state.get("finish") else final_setup
        if len(jumps) >= 2 and state.get("finish") == jumps[-1]:
            params = tuned_setup_launch if params is final_launch else tuned_launch
        state, cmd = control(params, world, state, obs)
        for i in cmd["release"]:
            man.release(i)
        for i, h in cmd["place"]:
            man.place_foot(i, h)
        for i, h in cmd["grip"]:
            man.grip(i, h)
        man.step(cmd["rates"], cmd["slack"])
    if pending:  # touched but never established: near-miss credit only
        closest = 0.0
    return {"trace": trace, "end": end, "seconds": route["seconds"], "work": man.work, "breaks": sum(e[2] == "break" for e in man.events),
            "events": man.events, "moves": state["log"], "checkpoint_times": checkpoint_times,
            "one_hand_seconds": one_hand_ticks * dt,
            "finish": None if not jumps else {
                "time": catches[0] if catches else None, "catches": catches, "jumps": len(jumps),
                "dyno_offered": state.get("finish_offered", False), "dyno_selected": finish_dyno,
                "caught_by_dyno": caught_by_dyno, "closest": closest, "supported_rise_after_catch": above,
                "top_time": top_time,
            }}


def evaluate(config, route, genes):
    return score(run_episode(config, route, genes), route["checkpoints"], config["fitness"])


def evaluate_flow(config, route, genes, *, fastest_finish=False):
    return flow_score(run_episode(config, route, genes), len(route["checkpoints"]), fastest_finish)


def evaluate_staged(config, route, stages, weight, genes):
    # selection score with resumed stages (src/ga/stages.py): the full climb, plus up to `weight` for how far the
    # same genome gets from each post-catch stance. `stages` are from_dict routes. Deterministic like evaluate.
    full = evaluate(config, route, genes)
    progress = [stage_progress(evaluate(config, stage, genes), stage) for stage in stages]
    return staged(full, progress, weight)


def evaluate_qd(config, route, stages, weight, genes):
    # (selection score, MAP-Elites cell) from one full climb; the score adds resumed stages when given
    run = run_episode(config, route, genes)
    full = score(run, route["checkpoints"], config["fitness"])
    if stages:
        full = staged(full, [stage_progress(evaluate(config, s, genes), s) for s in stages], weight)
    return full, cell(run)
