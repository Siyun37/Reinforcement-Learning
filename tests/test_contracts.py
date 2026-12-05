import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from contracts import (  # noqa: E402
    ACTION_TO_DIR, DEFAULT_CONFIG, N_ACTIONS, Action, Goal, PublicView, SurvivorStatus,
    goal_position,
)
from world import DIRS  # noqa: E402


def test_action_numbering_matches_doc():
    assert N_ACTIONS == 20
    assert [a.value for a in Action] == list(range(20))
    assert Action.CROSS == 11 and Action.REMOVE == 12 and Action.DETOUR == 13
    assert Action.WAIT == 19


def test_move_actions_follow_world_dirs():
    assert [ACTION_TO_DIR[Action(3 + i)] for i in range(8)] == list(DIRS)
    assert ACTION_TO_DIR[Action.MOVE_N] == (0, -1)
    assert ACTION_TO_DIR[Action.MOVE_E] == (1, 0)


def test_survivor_status_order():
    assert [s.name for s in SurvivorStatus] == [
        "NOT_JOINED", "ACCOMPANYING", "SUPPORTED", "AWAITING_HANDOFF", "RESCUED", "DEAD"]


def test_move_prob_table():
    c = DEFAULT_CONFIG
    assert c.move_prob("light", False) == 0.9 and c.move_prob("light", True) == 1.0
    assert c.move_prob("severe", False) == 0.2 and c.move_prob("severe", True) == 0.6


def test_public_view_has_no_hidden_fields():
    names = {f.name for f in dataclasses.fields(PublicView)}
    for hidden in ("risk", "risk3_timer", "survivor_type", "support_delay"):
        assert hidden not in names


def test_goal_position():
    exits = ((4, 0), (15, 0))
    assert goal_position(Goal.EXIT1, exits) == (4, 0)
    assert goal_position(Goal.EXIT2, exits) == (15, 0)
    assert goal_position(Goal.B, exits, b_pos=(3, 3)) == (3, 3)
    assert goal_position(Goal.NONE, exits) is None


def test_cell_entry_cost():
    from contracts import cell_entry_cost
    assert cell_entry_cost(0) == 1
    assert cell_entry_cost(1) == 3
    assert cell_entry_cost(2) == 6
    assert cell_entry_cost(3) is None
    # (5,5) -> 2단계 (6,5) -> (7,5) = 1 + 5 + 1 = 7
    assert cell_entry_cost(2) + cell_entry_cost(0) == 7


def test_world_and_contracts_share_cross_costs():
    import contracts
    import world
    assert world.CROSS_TICKS == {0: 1, 1: 3, 2: 6}
    assert contracts.cell_entry_cost is world.cell_entry_cost
