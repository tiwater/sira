import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
import pytest

from benchmarks.robodojo_trax import closure_path


def pose(q):
    out = np.eye(4)
    out[2, 3] = q[0]
    return out


class Guard:
    def __init__(self):
        self.checked = []

    def validate_path(self, path):
        self.checked.append(path.copy())


def compile_test_path(guard):
    return closure_path.compile_vertical_grasp(
        np.array([.12]), np.array([.04]), pose, [[-.3], [.3]], guard, np.zeros(3),
        [.12, .08, .04, .06, .09], 2, [1., .75, .4, .2, .2])


def test_closure_first_preserves_donor_timing_and_checks_bridge_join(monkeypatch):
    guard = Guard()
    monkeypatch.setattr(closure_path, "raised_bridge", lambda *args: np.array([[.121]]))
    path, bridge = compile_test_path(guard)
    assert bridge == 1
    np.testing.assert_allclose(path[:, 0], [.121, .08, .04, .06, .09], atol=1e-5)
    np.testing.assert_array_equal(path[:, 1], [1., .75, .4, .2, .2])
    np.testing.assert_array_equal(guard.checked[-1][:,0], path[:2,0])


def test_discontinuous_bridge_cannot_start_grasp(monkeypatch):
    monkeypatch.setattr(closure_path, "raised_bridge", lambda *args: np.array([[-.2]]))
    with pytest.raises(ValueError, match="bridge ends"):
        compile_test_path(Guard())


def test_grasp_screen_accounts_for_carry_commands_and_refusals():
    from benchmarks.robodojo_trax.closure_path import select_grasp_for_carry

    def approach(n):
        return np.full((n, 7), n), n - 1

    def transfer(q):
        n = int(q[0])
        if n == 1:
            raise ValueError("outside reach")
        return np.zeros(({2: 12, 3: 4}[n], 6))

    path, bridge, report = select_grasp_for_carry([1, 2, 3], approach, transfer)
    assert (len(path), bridge, report["selected_candidate"]) == (3, 2, 2)
    assert report["screening"][0]["refusal"] == "outside reach"
    with pytest.raises(ValueError, match="No grasp"):
        select_grasp_for_carry([1], approach, transfer)


def test_wide_grasp_preserves_demonstrated_partial_closure(monkeypatch):
    monkeypatch.setattr(closure_path, "raised_bridge", lambda *args: np.array([[.12]]))
    args = (np.array([.12]), np.array([.04]), pose, [[-.3], [.3]], Guard(), np.zeros(3),
            [.12, .08, .04, .06, .09], 2, [1., .85, .68, .54, .53])
    with pytest.raises(ValueError, match="closed lift"):
        closure_path.compile_vertical_grasp(*args)
    path, _ = closure_path.compile_vertical_grasp(*args, closure_threshold=.75)
    np.testing.assert_array_equal(path[:, -1], args[-1])
