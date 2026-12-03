# -*- coding: utf-8 -*-

import pytest
import numpy as np
import pycba as cba


def test_basic_il():
    """
    A basic IL check
    """
    L = [5, 5, 10]
    EI = 30 * 600e7 * np.ones(len(L)) * 1e-6
    eType = [2, 1, 1]
    R = [-1, -1, 0, 0, -1, 0, -1, 0]

    ils = cba.InfluenceLines(L, EI, R, eType)
    ils.create_ils(step=0.5)

    (x, y) = ils.get_il(15.0, "V")
    np.testing.assert_array_equal(x, np.arange(41) * 0.5)
    assert y == pytest.approx(
        [
            0.0,
            0.0018125,
            0.007,
            0.0151875,
            0.026,
            0.0390625,
            0.054,
            0.0704375,
            0.088,
            0.1063125,
            0.125,
            0.1186875,
            0.112,
            0.1045625,
            0.096,
            0.0859375,
            0.074,
            0.0598125,
            0.043,
            0.0231875,
            0.0,
            -0.02684375,
            -0.05725,
            -0.09103125,
            -0.128,
            -0.16796875,
            -0.21075,
            -0.25615625,
            -0.304,
            -0.35409375,
            0.59375,
            0.53971875,
            0.484,
            0.42678125,
            0.36825,
            0.30859375,
            0.248,
            0.18665625,
            0.12475,
            0.06246875,
            0.0,
        ]
    )

    (x, y) = ils.get_il(0, "R")
    assert y == pytest.approx(
        [
            1.0,
            0.996375,
            0.986,
            0.969625,
            0.948,
            0.921875,
            0.892,
            0.859125,
            0.824,
            0.787375,
            0.75,
            0.662625,
            0.576,
            0.490875,
            0.408,
            0.328125,
            0.252,
            0.180375,
            0.114,
            0.053625,
            0.0,
            -0.0463125,
            -0.0855,
            -0.1179375,
            -0.144,
            -0.1640625,
            -0.1785,
            -0.1876875,
            -0.192,
            -0.1918125,
            -0.1875,
            -0.1794375,
            -0.168,
            -0.1535625,
            -0.1365,
            -0.1171875,
            -0.096,
            -0.0733125,
            -0.0495,
            -0.0249375,
            0.0,
        ]
    )

    (x, y) = ils.get_il(7.5, "M")
    assert y == pytest.approx(
        [
            0.0,
            -0.0090625,
            -0.035,
            -0.0759375,
            -0.13,
            -0.1953125,
            -0.27,
            -0.3521875,
            -0.44,
            -0.5315625,
            -0.625,
            -0.3434375,
            -0.06,
            0.2271875,
            0.52,
            0.8203125,
            0.63,
            0.4509375,
            0.285,
            0.1340625,
            0.0,
            -0.11578125,
            -0.21375,
            -0.29484375,
            -0.36,
            -0.41015625,
            -0.44625,
            -0.46921875,
            -0.48,
            -0.47953125,
            -0.46875,
            -0.44859375,
            -0.42,
            -0.38390625,
            -0.34125,
            -0.29296875,
            -0.24,
            -0.18328125,
            -0.12375,
            -0.06234375,
            0.0,
        ]
    )


def test_parse_beam_notation():
    beam_str = "E20F"
    (L, EI, R, eType) = cba.parse_beam_string(beam_str)

    assert L == [20.0]
    assert EI == np.array([30e4])
    assert R == [-1, -1, 0, 0]
    assert eType == [1]

    beam_str = "E30R30H30R30E"
    (L, EI, R, eType) = cba.parse_beam_string(beam_str)

    assert L == [30.0, 30.0, 30.0, 30.0]
    assert EI == pytest.approx([300000.0, 300000.0, 300000.0, 300000.0])
    assert R == [-1, -1, -1, 0, 0, 0, -1, 0, -1, -1]
    assert eType == [1, 2, 1, 1]


def test_il_arbitrary_poi():
    """
    Regression test for issue #89: influence line plotting fails when the poi
    does not fall exactly on the result grid (e.g. longer spans with default
    100-point discretization).
    """
    beam_string = "E30R30H30R30E"
    (L, EI, R, eType) = cba.parse_beam_string(beam_string)
    ils = cba.InfluenceLines(L, EI, R, eType)
    ils.create_ils(step=0.05)

    # poi=40.0 does not land on the 0.3m result grid for 30m spans
    (x, y) = ils.get_il(40.0, "M")
    assert np.linalg.norm(y) > 0

    (x, y) = ils.get_il(40.0, "V")
    assert np.linalg.norm(y) > 0
    # The nearest result station is 39.9 m. Keep the original 0.05 m
    # marching grid's ordinate at the shear jump (main, 329aa6e).
    assert x[798] == pytest.approx(39.9)
    assert y[798] == pytest.approx(0.8877481428571427)

    # Also verify at support locations
    (x, y) = ils.get_il(30.0, "M")
    assert np.linalg.norm(y) > 0

    # Moment at hinge should be zero
    (x, y) = ils.get_il(60.0, "M")
    assert np.linalg.norm(y) == pytest.approx(0.0, abs=1e-10)


def test_discretization():
    """
    Confirm that poi rounding to find the closest idx for ILs works
    """

    beam_str = "P7R7R"
    (L, EI, R, eType) = cba.parse_beam_string(beam_str)

    ils = cba.InfluenceLines(L, EI, R, eType)
    ils.create_ils(step=0.1)
    (x, y) = ils.get_il(7.0, "M")
    assert np.linalg.norm(y) >= 5.7


@pytest.mark.parametrize("step", [0.5, 0.6, 0.7, 0.3])
def test_simple_span_end_reactions(step):
    ils = cba.InfluenceLines([10.0], 1e8, [-1, 0] * 2)
    ils.create_ils(step=step)
    for support, expected in [(0.0, [1.0, 0.0]), (10.0, [0.0, 1.0])]:
        x, reaction = ils.get_il(support, "R")
        np.testing.assert_array_equal(x[[0, -1]], [0.0, 10.0])
        np.testing.assert_allclose(reaction[[0, -1]], expected, atol=1e-12)


def test_repeated_create_ils_replaces_the_grid():
    ils = cba.InfluenceLines([10.0], 1e8, [-1, 0] * 2)
    ils.create_ils(step=1.0)
    old_x, old_eta = ils.get_il(5.0, "M")

    ils.create_ils(step=1.0)
    x, eta = ils.get_il(5.0, "M")
    assert len(x) == len(eta)
    np.testing.assert_array_equal(x, old_x)
    np.testing.assert_array_equal(eta, old_eta)


def test_decimal_step_dividing_span_preserves_grid_and_moments():
    # 2.1 / 0.3 rounds just above seven in binary floating point.
    # These mid-span moment ordinates are from the original uniform grid.
    ils = cba.InfluenceLines([2.1], 1e8, [-1, 0] * 2)
    ils.create_ils(step=0.3)
    x, moment = ils.get_il(1.05, "M")
    np.testing.assert_allclose(x, np.arange(8) * 0.3, atol=1e-14, rtol=0)
    np.testing.assert_allclose(moment, [0, 0.15, 0.3, 0.45, 0.45, 0.3, 0.15, 0])


@pytest.mark.parametrize("step", [0.3, None, 150.0])
def test_all_nodes_on_member_grids(step):
    lengths = [40.0, 50.0, 40.0]
    nodes = [0.0, 40.0, 90.0, 130.0]
    ils = cba.InfluenceLines(lengths, 1e8, [-1, 0] * 4)
    ils.create_ils(step=step)
    x = np.asarray(ils.pos)
    assert x[0] == 0.0
    assert x[-1] == x.max() == 130.0
    assert np.all(np.diff(x) > 0)

    max_step = 1.3 if step is None else step
    for start, end, length in zip(nodes, nodes[1:], lengths):
        intervals = int(np.ceil(length / max_step))
        member_grid = x[(x >= start) & (x <= end)]
        assert len(member_grid) == intervals + 1
        np.testing.assert_allclose(np.diff(member_grid), length / intervals)

    node_indices = np.searchsorted(x, nodes)
    np.testing.assert_array_equal(x[node_indices], nodes)
    for support, expected in zip(nodes, np.eye(4)):
        _, reaction = ils.get_il(support, "R")
        np.testing.assert_allclose(reaction[node_indices], expected, atol=1e-12)


@pytest.mark.parametrize("step", [0.3, 0.7])
def test_il_matches_direct_loads_at_and_around_interior_support(step):
    lengths = [40.0, 50.0, 40.0]
    supports = [-1, 0] * 4
    ils = cba.InfluenceLines(lengths, 1e8, supports)
    ils.create_ils(step=step)
    x, moment = ils.get_il(65.0, "M")
    _, reaction = ils.get_il(40.0, "R")
    # get_il samples the nearest station in the requested member. These
    # sections select the two member-end faces at the 40 m support.
    _, left_shear = ils.get_il(39.99, "V")
    _, right_shear = ils.get_il(40.01, "V")

    # At the interior support, put the load at the start of the right member.
    for position, member, offset in [(20.0, 1, 20.0), (40.0, 2, 0.0), (110.0, 3, 20.0)]:
        direct = cba.BeamAnalysis(lengths, 1e8, supports)
        direct.add_pl(member, 1.0, offset)
        direct.analyze()
        results = direct.beam_results
        idx = np.abs(x - position).argmin()
        assert x[idx] == pytest.approx(position, abs=1e-12, rel=0)
        assert moment[idx] == pytest.approx(results.at(65.0)["M"], abs=1e-12)
        assert reaction[idx] == pytest.approx(results.R[1], abs=1e-12)
        assert left_shear[idx] == pytest.approx(results.vRes[0].V[-2], abs=1e-12)
        assert right_shear[idx] == pytest.approx(results.vRes[1].V[1], abs=1e-12)
