"""Arena boundary, NOT a physics simulator. Based on saved PYTHON-ARENA.md."""
from itertools import product

TANK_TYPES = ("cruiser", "scout", "sniper", "barrage", "heavy", "assault")
PLAYER_COUNTS = (2, 4, 6)
PHYSICS_HZ = 60
DECISION_HZ = 15
DECISION_TIMEOUT_MS = 100
PREPARATION_TICKS = 60
END_TICK = 7200
# Experimental discrete search grid, not an official restriction.
BATTLE_ACTIONS = tuple(product((-1, 0, 1), (-1, -0.5, 0, 0.5, 1), (False, True)))

def legal_actions(observation):
    """Candidates for search; continuous move/turn remain possible."""
    if len(observation["players"]) not in PLAYER_COUNTS:
        raise ValueError("unsupported player count")
    me = observation["self"]
    if not me["alive"]:
        return ()
    phase = observation["phase"]
    if phase == "preparation":
        choices = ({},)
        if me["canChangeTankType"] and me["tankTypeChangesRemaining"] > 0:
            choices += tuple({"tankType": t} for t in TANK_TYPES if t != me["tankType"])
        return choices
    if phase != "battle":
        raise ValueError("unknown phase")
    return tuple({"move": m, "turn": t, "fire": f} for m, t, f in BATTLE_ACTIONS)

def public_state(observation):
    """Preserve raw public state without fabricating missing physics."""
    required = ("tick", "time", "phase", "dt", "self", "players", "bullets",
                "map", "zone", "rules", "capacityPickup")
    missing = set(required).difference(observation)
    if missing:
        raise ValueError("missing fields: " + ", ".join(sorted(missing)))
    if len(observation["players"]) not in PLAYER_COUNTS:
        raise ValueError("unsupported player count")
    from copy import deepcopy
    return deepcopy(observation)
