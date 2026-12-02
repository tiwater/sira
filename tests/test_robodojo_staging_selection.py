import pytest

from benchmarks.robodojo_trax.staging_selection import select


def test_requires_both_routes_and_support_in_all_views():
    points = [[6, 2], [8, 4], [3, 6]]
    surfaces = [dict(delta=p, visible_support_fraction=f) for p, f in
                zip(points, [[1., .7], [.99, 1.], [1., 1.]])]
    moves = [dict(offset=p, result=dict(end=10)) for p in points]
    picks = [dict(proposed_offset_px=p, acquisition_commands=5) for p in points[:2]]
    picks.append(dict(proposed_offset_px=points[2], candidates=[]))
    assert select(surfaces, moves, picks, .98)["selected_offset"] == [8, 4]
    assert select(surfaces, moves, picks, 1.)["selected_offset"] is None
    with pytest.raises(ValueError, match="Missing"):
        select(surfaces, moves[:-1], picks, .98)
    with pytest.raises(ValueError, match="duplicate"):
        select(surfaces * 2, moves, picks, .98)
