from eqbench.ranking.matchup_selection import _pick_matchups


def test_stage_one_samples_whole_ladder_anchors_excluding_self():
    picks = _pick_matchups(
        rank=5,
        ladder_len=12,
        neighbour_distances=(None,),
        matchup_rates_by_distance=10,
    )

    assert len(picks) == 10
    assert 5 not in picks
    assert all(0 <= pick < 12 for pick in picks)


def test_stage_one_uses_all_opponents_when_ladder_is_small():
    picks = _pick_matchups(
        rank=2,
        ladder_len=5,
        neighbour_distances=(None,),
        matchup_rates_by_distance=10,
    )

    assert picks == [0, 1, 3, 4]


def test_neighbour_stage_keeps_exact_distance_selection():
    picks = _pick_matchups(
        rank=5,
        ladder_len=12,
        neighbour_distances=(1, 2, 3),
        matchup_rates_by_distance=(4, 2, 0),
    )

    assert picks == [3, 4, 6, 7]
