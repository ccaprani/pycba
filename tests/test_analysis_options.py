# -*- coding: utf-8 -*-
"""
Tests for the analysis options: the options object itself, the geometric
tolerance that places a load on a node of the beam, the shear convention at a
support under a point load, the critical shear distance held in the options,
and the critical shear ``Vcrit`` of a moving-load run.
"""

import pytest
import numpy as np
import matplotlib

matplotlib.use("Agg")
import pycba as cba


EI = 30e11 * 1e-6  # kNm^2, a typical bridge value


def _simple_span(L=8.0, **opts):
    return cba.BeamAnalysis(
        [L], EI, [-1, 0, -1, 0], options=cba.AnalysisOptions(**opts)
    )


def _end_shears(ba):
    """Shear at the left-end and right-end stations of a one-member beam."""
    V = ba.beam_results.vRes[0].V
    return V[1], V[-2]


# ---------------------------------------------------------------------------
# The options object
# ---------------------------------------------------------------------------
def test_defaults():
    opts = cba.AnalysisOptions()
    assert opts.npts == 100
    assert opts.tol == 1e-9
    assert opts.support_shear == "reaction"
    assert opts.dv is None
    assert opts.shear_points is None


def test_beam_analysis_owns_options_and_npts_is_shorthand():
    ba = cba.BeamAnalysis([10.0], EI, [-1, 0, -1, 0])
    assert isinstance(ba.options, cba.AnalysisOptions)
    assert ba.npts == 100
    ba.npts = 500
    assert ba.options.npts == 500
    ba.options.npts = 250
    assert ba.npts == 250
    ba.add_udl(1, 10.0)
    ba.analyze()
    assert len(ba.beam_results.vRes[0].x) == 250 + 3
    ba.analyze(npts=50)  # the argument of analyze still sets it
    assert ba.options.npts == 50


def test_options_passed_at_construction_are_held_not_copied():
    opts = cba.AnalysisOptions(npts=300)
    ba = cba.BeamAnalysis([10.0], EI, [-1, 0, -1, 0], options=opts)
    assert ba.options is opts
    bridge = cba.BridgeAnalysis()
    held = bridge.add_bridge([10.0], EI, [-1, 0, -1, 0], options=opts)
    assert held.options is opts


@pytest.mark.parametrize(
    "name, value",
    [
        ("npts", 0),
        ("npts", 10.5),
        ("npts", None),
        ("npts", "100"),
        ("tol", "1e-9"),
        ("dv", "1.2"),
        ("dv", True),
        ("tol", -1e-9),
        ("tol", np.inf),
        ("support_shear", "face"),
        ("dv", 0.0),
        ("dv", -1.0),
        ("dv", [1.0, 2.0]),
        ("shear_points", [1.0, np.nan]),
    ],
)
def test_invalid_values_are_refused(name, value):
    with pytest.raises(ValueError):
        cba.AnalysisOptions(**{name: value})
    opts = cba.AnalysisOptions()
    with pytest.raises(ValueError):
        setattr(opts, name, value)


def test_unknown_option_is_refused():
    with pytest.raises(AttributeError):
        cba.AnalysisOptions().step = 0.1


def test_copy_and_as_dict():
    opts = cba.AnalysisOptions(npts=500, dv=1.2, shear_points=[3.0, 4.5])
    other = opts.copy(support_shear="span")
    assert other is not opts
    assert other.support_shear == "span" and opts.support_shear == "reaction"
    assert other.npts == 500 and other.dv == 1.2
    assert opts.as_dict() == {
        "npts": 500,
        "tol": 1e-9,
        "support_shear": "reaction",
        "dv": 1.2,
        "shear_points": [3.0, 4.5],
    }


def test_options_with_the_same_values_are_equal():
    a = cba.AnalysisOptions(dv=1.2, shear_points=[3.0, 4.5])
    b = cba.AnalysisOptions(dv=1.2, shear_points=np.array([3.0, 4.5]))
    assert a == b
    assert a != b.copy(shear_points=[3.0, 4.6])
    assert a.shear_points == (3.0, 4.5)
    assert cba.AnalysisOptions(shear_points=2.5).shear_points == (2.5,)


def test_load_case_model_takes_a_copy_of_the_options():
    template = _simple_span(10.0, npts=40, support_shear="span", tol=1e-6)
    model = cba.build_pycba_model(template, [[1, 1, 10.0]])
    assert model.options is not template.options
    assert model.options.as_dict() == template.options.as_dict()


# ---------------------------------------------------------------------------
# Geometric tolerance
# ---------------------------------------------------------------------------
def test_position_is_snapped_onto_a_node_within_tol():
    beam = cba.BeamAnalysis([10.0, 12.0], EI, [-1, 0, -1, 0, -1, 0]).beam
    assert beam.get_local_span_coords(-1e-12) == (0, 0.0)
    assert beam.get_local_span_coords(22.0 + 1e-12) == (1, 12.0)
    # A point on an interior node goes to the member on its right, from
    # whichever side round-off has put it.
    assert beam.get_local_span_coords(10.0 - 1e-12) == (1, 0.0)
    assert beam.get_local_span_coords(10.0 + 1e-12) == (1, 0.0)
    # Beyond the tolerance a point is off the beam, or where it is.
    assert beam.get_local_span_coords(-1e-6)[0] == -1
    assert beam.get_local_span_coords(22.0 + 1e-6)[0] == -1
    ispan, x = beam.get_local_span_coords(10.0 - 1e-6)
    assert ispan == 0 and x == pytest.approx(10.0 - 1e-6, abs=1e-12)


def test_position_is_snapped_onto_the_nearest_node():
    """Where two nodes are within the tolerance, the nearer one is taken."""
    beam = cba.BeamAnalysis([10.0, 3.0, 10.0], EI, [-1, 0] * 4).beam
    beam.tol = 4.0
    assert beam.get_local_span_coords(12.5) == (2, 0.0)  # node at 13, not 10
    assert beam.get_local_span_coords(10.5) == (1, 0.0)  # node at 10
    short = cba.BeamAnalysis([1e-10, 10.0], EI, [-1, 0, 0, 0, -1, 0]).beam
    assert short.get_local_span_coords(1e-9) == (1, 0.0)  # node at 1e-10, not 0


def test_zero_tol_is_the_strict_comparison():
    ba = cba.BeamAnalysis([10.0, 12.0], EI, [-1, 0, -1, 0, -1, 0])
    ba.options.tol = 0.0
    beam = ba.beam
    assert beam.get_local_span_coords(-1e-15)[0] == -1
    assert beam.get_local_span_coords(22.0 + 1e-14)[0] == -1
    assert beam.get_local_span_coords(0.0) == (0, 0.0)
    assert beam.get_local_span_coords(22.0) == (1, 12.0)
    ispan, x = beam.get_local_span_coords(10.0 - 1e-12)
    assert ispan == 0 and x > 9.9


def test_axle_on_the_end_support_is_kept():
    """
    300LA on an 8 m span.  The largest end reaction has the last axle of the
    first group on the support, with the three axles ahead of it and the
    leading axle on the span::

        R = 300*(8 + 6.3 + 5.2 + 3.5)/8 + 360*1.5/8 = 930 kN

    The coordinate of that axle is a running sum of the axle spacings and
    carries round-off, which without a tolerance leaves it off the beam.
    """
    veh = cba.VehicleLibrary.AU.get_la_rail(axle_weight=300)
    assert veh.axle_coords[4] != 6.5  # the round-off this guards against

    bridge = _simple_span(8.0)
    ba = cba.BridgeAnalysis(bridge, veh)
    cv = ba.critical_values(ba.run_vehicle(0.1))
    assert cv["Rmax0"]["val"] == pytest.approx(930.0, abs=1e-9)
    # At the far end the leading axle arrives first: with it on the support,
    # R = 360 + 300*(6 + 4.3 + 3.2 + 1.5)/8 = 922.5 kN.
    assert cv["Rmax1"]["val"] == pytest.approx(922.5, abs=1e-9)

    # The position itself: every axle that is on the span is in the reactions.
    res = ba.static_vehicle(6.5)
    assert res.R[0] == pytest.approx(930.0, abs=1e-9)
    assert res.R.sum() == pytest.approx(360.0 + 4 * 300.0, abs=1e-9)

    strict = _simple_span(8.0, tol=0.0)
    cv0 = cba.BridgeAnalysis(strict, veh)
    cv0 = cv0.critical_values(cv0.run_vehicle(0.1))
    assert cv0["Rmax0"]["val"] < 930.0 - 1.0


def test_vehicle_and_its_reverse_give_mirrored_reactions():
    veh = cba.VehicleLibrary.AU.get_la_rail(axle_weight=300)
    rev = cba.VehicleLibrary.AU.get_la_rail(axle_weight=300)
    rev.reverse()
    out = []
    for v in (veh, rev):
        ba = cba.BridgeAnalysis(_simple_span(8.0), v)
        cv = ba.critical_values(ba.run_vehicle(0.1))
        out.append((cv["Rmax0"]["val"], cv["Rmax1"]["val"]))
    assert out[0][0] == pytest.approx(out[1][1], abs=1e-9)
    assert out[0][1] == pytest.approx(out[1][0], abs=1e-9)


def test_traverse_leaves_the_loads_of_the_beam_as_they_were():
    """
    With the tolerance, the last axle is on the end support at the last
    position of a traverse.  It must not stay on the beam afterwards.
    """
    bridge = _simple_span(8.0)
    bridge.add_udl(1, 10.0)
    before = [list(row) for row in bridge.beam.loads]
    veh = cba.VehicleLibrary.AU.get_la_rail(axle_weight=300)

    first = cba.BridgeAnalysis(bridge, veh).run_vehicle(0.5)
    assert [list(row) for row in bridge.beam.loads] == before
    second = cba.BridgeAnalysis(bridge, veh).run_vehicle(0.5)
    assert np.array_equal(first.Rmax, second.Rmax)
    assert np.array_equal(first.Vmax, second.Vmax)

    cba.BridgeAnalysis(bridge, veh).run_load_model(step=0.5, w_lane=5.0)
    assert [list(row) for row in bridge.beam.loads] == before


# ---------------------------------------------------------------------------
# Shear at a support under a point load
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("a", [0.0, 8.0])
def test_point_load_on_end_support(a):
    """The reaction takes the load; the end shear follows the convention."""
    P = 100.0
    for convention, expected in (("reaction", P), ("span", 0.0)):
        ba = _simple_span(8.0, support_shear=convention)
        ba.add_pl(1, P, a)
        ba.analyze()
        R = ba.beam_results.R
        assert R[0 if a == 0.0 else 1] == pytest.approx(P)
        assert R.sum() == pytest.approx(P)
        left, right = _end_shears(ba)
        on, other = (left, right) if a == 0.0 else (right, left)
        assert abs(on) == pytest.approx(expected, abs=1e-9)
        assert other == pytest.approx(0.0, abs=1e-9)
        # No moment anywhere: the load is on the support.
        assert np.allclose(ba.beam_results.results.M, 0.0, atol=1e-9)


def test_each_convention_is_the_same_at_both_ends():
    P = 100.0
    for convention, at_support in (("span", 0.0), ("reaction", P)):
        left = _simple_span(8.0, support_shear=convention)
        left.add_pl(1, P, 0.0)
        left.analyze()
        right = _simple_span(8.0, support_shear=convention)
        right.add_pl(1, P, 8.0)
        right.analyze()
        assert _end_shears(left)[0] == pytest.approx(at_support)
        assert _end_shears(right)[1] == pytest.approx(-at_support)


def test_conventions_on_a_40_m_span_under_300la():
    """
    300LA on a 40 m span at a 0.1 m step: the end shear under the "span"
    convention rounds to 2505 kN, the value in AS 5100.2 Table C2 for this
    span, and the reaction to 2515 kN, which is the end shear under the
    default "reaction" convention.  (The
    table follows neither convention throughout: at this step its shear is the
    span value on 6 to 7 m and 20 to 75 m, and the reaction on 1 to 3 m, 13 m,
    15 to 19 m and 76 to 100 m.)
    """
    vehicle = cba.VehicleLibrary.AU.get_la_rail(axle_weight=300)
    values = {}
    for convention in ("span", "reaction"):
        bridge = _simple_span(40.0, npts=500, support_shear=convention)
        analysis = cba.BridgeAnalysis(bridge, vehicle)
        cvals = analysis.critical_values(analysis.run_vehicle(0.1))
        shear = max(cvals["Vmax"]["val"], -cvals["Vmin"]["val"])
        reaction = max(cvals["Rmax0"]["val"], cvals["Rmax1"]["val"])
        values[convention] = (round(shear / 5) * 5, round(reaction / 5) * 5)
    assert _simple_span(40.0).options.support_shear == "reaction"
    assert values["span"] == (2505, 2515)
    assert values["reaction"] == (2515, 2515)


def test_load_within_tol_of_a_support_is_on_it():
    P = 100.0
    for a in (1e-12, 8.0 - 1e-12):
        ba = _simple_span(8.0, support_shear="span")
        ba.add_pl(1, P, a)
        ba.analyze()
        assert np.allclose(_end_shears(ba), 0.0, atol=1e-6)
        ba.options.support_shear = "reaction"
        ba.analyze()
        assert max(abs(v) for v in _end_shears(ba)) == pytest.approx(P, abs=1e-6)


def test_point_load_on_interior_support():
    """
    A load on the middle support of two spans goes to that support alone.  On
    the span side of the load both members have no shear.  The "reaction"
    convention shows the load in the end shear of each member at the support,
    whichever of the two members holds the load.
    """
    P = 100.0
    for convention, expected in (("reaction", P), ("span", 0.0)):
        ends = []
        for i_member, a in ((2, 0.0), (1, 10.0)):
            ba = cba.BeamAnalysis(
                [10.0, 10.0],
                EI,
                [-1, 0, -1, 0, -1, 0],
                options=cba.AnalysisOptions(support_shear=convention),
            )
            ba.add_pl(i_member, P, a)
            ba.analyze()
            left, right = ba.beam_results.vRes
            assert ba.beam_results.R == pytest.approx([0.0, P, 0.0], abs=1e-9)
            assert left.V[-2] == pytest.approx(-expected, abs=1e-9)
            assert right.V[1] == pytest.approx(expected, abs=1e-9)
            assert left.V[-3] == pytest.approx(0.0, abs=1e-9)
            assert right.V[2] == pytest.approx(0.0, abs=1e-9)
            ends.append((left.V[-2], right.V[1]))
        assert ends[0] == pytest.approx(ends[1], abs=1e-9)


# A 1 kN point load on a support: the shear at the (start, end) station,
# V[1] and V[-2], of each member.  1.0.2 included the load in the start shear
# of the member that held it and left it out of every end shear:
#   pier, held by member 1 (a = 10)  (0, 0), (0, 0)
#   pier, held by member 2 (a = 0)   (0, 0), (1, 0)
#   left support                     (1, 0)
#   right support                    (0, 0)
# "span" leaves the load out everywhere; "reaction" includes it at every
# member end on the support, so it only adds the load where 1.0.2 left it out.
_ON_SUPPORT_CASES = {
    "pier, member 1": ([10.0, 10.0], 1, 10.0),
    "pier, member 2": ([10.0, 10.0], 2, 0.0),
    "left support": ([10.0], 1, 0.0),
    "right support": ([10.0], 1, 10.0),
}
_ON_SUPPORT_SHEARS = {
    "span": {
        "pier, member 1": [(0, 0), (0, 0)],
        "pier, member 2": [(0, 0), (0, 0)],
        "left support": [(0, 0)],
        "right support": [(0, 0)],
    },
    "reaction": {
        "pier, member 1": [(0, -1), (1, 0)],
        "pier, member 2": [(0, -1), (1, 0)],
        "left support": [(1, 0)],
        "right support": [(0, -1)],
    },
}


@pytest.mark.parametrize("case", list(_ON_SUPPORT_CASES))
@pytest.mark.parametrize("convention", [None, "span", "reaction"])
def test_member_end_shears_with_a_load_on_a_support(case, convention):
    """
    The member-end shears of the table above, under each setting and under the
    default, which is "reaction".
    """
    L, i_member, a = _ON_SUPPORT_CASES[case]
    opts = {} if convention is None else {"support_shear": convention}
    ba = cba.BeamAnalysis(
        L, EI, [-1, 0] * (len(L) + 1), options=cba.AnalysisOptions(**opts)
    )
    assert cba.AnalysisOptions().support_shear == "reaction"
    ba.add_pl(i_member, 1.0, a)
    ba.analyze()
    ends = [(m.V[1], m.V[-2]) for m in ba.beam_results.vRes]
    expected = _ON_SUPPORT_SHEARS[convention or "reaction"][case]
    assert np.array(ends) == pytest.approx(np.array(expected, float), abs=1e-9)


def test_envelope_at_an_interior_support_is_symmetric():
    """
    A symmetric vehicle over two equal spans gives the same largest shear on
    each side of the middle support, whichever member holds an axle that is on
    the support.
    """
    for convention in ("reaction", "span"):
        bridge = cba.BeamAnalysis(
            [10.0, 10.0],
            EI,
            [-1, 0, -1, 0, -1, 0],
            options=cba.AnalysisOptions(npts=200, support_shear=convention),
        )
        vehicle = cba.Vehicle(axle_spacings=np.array([3.0]), axle_weights=[100.0] * 2)
        env = cba.BridgeAnalysis(bridge, vehicle).run_vehicle(0.1)
        left_of_support = env.Vmin[np.isclose(env.x, 10.0)][0]
        right_of_support = env.Vmax[np.isclose(env.x, 10.0)][-1]
        assert left_of_support == pytest.approx(-right_of_support, rel=1e-9)
        assert env.Rmaxval[0] == pytest.approx(env.Rmaxval[2], rel=1e-9)


@pytest.mark.parametrize("a", [0.0, 10.0])
def test_shear_deformation_does_not_take_the_load_on_a_support(a):
    """
    A load on a support of a shear-deformable (Timoshenko) member strains
    nothing: the deflections are zero under either convention.
    """
    for convention in ("reaction", "span"):
        ba = cba.BeamAnalysis(
            [10.0],
            3e4,
            [-1, 0, -1, 0],
            GAv=5e3,
            options=cba.AnalysisOptions(support_shear=convention),
        )
        ba.add_pl(1, 100.0, a)
        ba.analyze()
        assert np.allclose(ba.beam_results.vRes[0].D, 0.0, atol=1e-12)
        assert ba.beam_results.R == pytest.approx(
            [100.0, 0.0] if a == 0.0 else [0.0, 100.0], abs=1e-9
        )


@pytest.mark.parametrize("a", [4.0, 4.03, 9.97])
@pytest.mark.parametrize("npts", [100, 37])
def test_shear_deflection_under_a_point_load_is_the_closed_form(a, npts):
    """
    Simply supported Timoshenko span under a point load: the deflection less
    that of the same span without shear deformation is the shear deflection,
    ``P b x / (L GAv)`` up to the load and ``P a (L - x) / (L GAv)`` beyond it,
    whether or not the load is on a station.
    """
    L, GAv, P = 10.0, 5e3, 100.0
    D = []
    for kwargs in ({"GAv": GAv}, {}):
        ba = cba.BeamAnalysis(
            [L], 3e4, [-1, 0, -1, 0], options=cba.AnalysisOptions(npts=npts), **kwargs
        )
        ba.add_pl(1, P, a)
        ba.analyze()
        x = ba.beam_results.vRes[0].x[1:-1]
        D.append(ba.beam_results.vRes[0].D[1:-1])
    exact = np.where(x <= a, P * (L - a) * x, P * a * (L - x)) / (L * GAv)
    assert np.allclose(D[1] - D[0], exact, atol=1e-12)


# ---------------------------------------------------------------------------
# Rotation and deflection of prismatic members: closed form
# ---------------------------------------------------------------------------
def _varied_beam(npts, **kwargs):
    ba = cba.BeamAnalysis(
        [10.0, 12.0, 6.0],
        3e4,
        [-1, 0, -1, 0, 0, 0, -1, -1],
        eletype=[1, 2, 1],
        options=cba.AnalysisOptions(npts=npts),
        **kwargs,
    )
    ba.add_udl(1, 10.0)
    ba.add_pl(1, 60.0, 4.03)
    ba.add_pudl(2, 8.0, 2.1, 4.3)
    ba.add_ml(2, -35.0, 6.0)
    ba.add_pl(3, 25.0, 2.0)
    ba.analyze()
    return ba.beam_results.vRes


@pytest.mark.parametrize("kwargs", [{}, {"GAv": 5e3}])
def test_deflection_of_a_prismatic_member_does_not_depend_on_npts(kwargs):
    """
    The values at the stations of a coarse grid are those at the same stations
    of a grid 16 times finer; the deflection is continuous from member to
    member and is zero at each rigid support.
    """
    coarse, fine = _varied_beam(50, **kwargs), _varied_beam(800, **kwargs)
    for c, f in zip(coarse, fine):
        assert np.allclose(c.D[1:-1], f.D[1:-1][::16], rtol=0, atol=1e-13)
        assert np.allclose(c.R[1:-1], f.R[1:-1][::16], rtol=0, atol=1e-13)
    for left, right in zip(coarse[:-1], coarse[1:]):
        assert left.D[-2] == pytest.approx(right.D[1], abs=1e-13)
    assert coarse[0].D[1] == 0.0
    assert coarse[0].D[-2] == pytest.approx(0.0, abs=1e-13)
    assert coarse[2].D[-2] == pytest.approx(0.0, abs=1e-13)
    assert coarse[2].R[-2] == pytest.approx(0.0, abs=1e-13)  # fixed end


def test_deflection_matches_the_textbook_values():
    L, EI, w, P = 10.0, 3e4, 10.0, 100.0
    ss = cba.BeamAnalysis([L], EI, [-1, 0, -1, 0], options=cba.AnalysisOptions(npts=10))
    ss.add_udl(1, w)
    ss.analyze()
    assert min(ss.beam_results.vRes[0].D) == pytest.approx(
        -5 * w * L**4 / (384 * EI), rel=1e-13
    )
    assert ss.beam_results.vRes[0].R[1] == pytest.approx(
        -w * L**3 / (24 * EI), rel=1e-13
    )
    tip = cba.BeamAnalysis([L], EI, [-1, -1, 0, 0], options=cba.AnalysisOptions(npts=7))
    tip.add_pl(1, P, L)
    tip.analyze()
    assert tip.beam_results.vRes[0].D[-2] == pytest.approx(
        -P * L**3 / (3 * EI), rel=1e-12
    )
    assert tip.beam_results.vRes[0].R[-2] == pytest.approx(
        -P * L**2 / (2 * EI), rel=1e-12
    )


def test_member_on_a_foundation_follows_the_convention():
    """
    A point load on the support between an ordinary member and a member on a
    Winkler foundation is in the end shear of both, or of neither.
    """
    for convention, P_node in (("reaction", 150.0), ("span", 0.0)):
        ba = cba.BeamAnalysis(
            [10.0, 10.0],
            3e4,
            [-1, 0, -1, 0, -1, 0],
            kf=[None, 500.0],
            options=cba.AnalysisOptions(support_shear=convention),
        )
        ba.add_pl(1, 100.0, 10.0)
        ba.add_pl(2, 50.0, 0.0)
        ba.add_pl(1, 40.0, 5.0)
        ba.add_pl(2, 30.0, 10.0)
        ba.analyze()
        ordinary, founded = ba.beam_results.vRes
        assert ordinary.V[-2] == pytest.approx(ordinary.V[-3] - P_node, abs=1e-9)
        assert founded.V[1] == pytest.approx(founded.V[2] + P_node, abs=0.05)
        assert founded.V[-2] == pytest.approx(
            founded.V[-3] - (30.0 if convention == "reaction" else 0.0), abs=0.05
        )


def test_results_of_different_members_are_not_superimposed():
    a = cba.types.MemberResults(n=5)
    b = cba.types.MemberResults(n=5)
    b.x = np.linspace(0.0, 1.0, 5)
    with pytest.raises(AssertionError):
        a + b
    assert (a + a).n == 5


def test_shear_deformation_is_the_same_under_either_convention():
    """Two-span Timoshenko beam with a load on the middle support and in span."""
    results = []
    for convention in ("reaction", "span"):
        ba = cba.BeamAnalysis(
            [10.0, 10.0],
            3e4,
            [-1, 0, -1, 0, -1, 0],
            GAv=5e3,
            options=cba.AnalysisOptions(support_shear=convention),
        )
        ba.add_pl(1, 100.0, 10.0)
        ba.add_pl(1, 50.0, 4.0)
        ba.analyze()
        results.append(ba.beam_results)
    for m_r, m_s in zip(results[0].vRes, results[1].vRes):
        assert np.allclose(m_r.D, m_s.D, atol=1e-14)
        assert np.allclose(m_r.M, m_s.M, atol=1e-9)
    assert results[0].R == pytest.approx(results[1].R, abs=1e-9)


def test_convention_applies_at_supports_only():
    """A load on the free end of a cantilever is not on a support."""
    P = 100.0
    shears = []
    for convention in ("reaction", "span"):
        ba = cba.BeamAnalysis(
            [5.0],
            EI,
            [-1, -1, 0, 0],
            options=cba.AnalysisOptions(support_shear=convention),
        )
        ba.add_pl(1, P, 5.0)
        ba.analyze()
        shears.append(ba.beam_results.vRes[0].V.copy())
    assert np.array_equal(shears[0], shears[1])
    assert shears[0][1:-1] == pytest.approx(P)


def test_convention_does_not_change_shear_away_from_the_support():
    P = 100.0
    out = []
    for convention in ("reaction", "span"):
        ba = _simple_span(8.0, support_shear=convention)
        ba.add_pl(1, P, 0.0)
        ba.add_pl(1, P, 3.0)
        ba.add_pl(1, P, 8.0)
        ba.analyze()
        out.append(ba.beam_results.vRes[0])
    assert np.array_equal(out[0].V[2:-2], out[1].V[2:-2])
    assert np.array_equal(out[0].M, out[1].M)


def test_moving_load_span_convention_is_below_the_reaction():
    """
    With the "span" convention an axle on the support is not in the end shear,
    so at a finite step the largest end shear is short of the largest
    reaction; with "reaction" it equals it.
    """
    veh = cba.VehicleLibrary.AU.get_la_rail(axle_weight=300)
    vals = {}
    for convention in ("reaction", "span"):
        ba = cba.BridgeAnalysis(_simple_span(8.0, support_shear=convention), veh)
        cv = ba.critical_values(ba.run_vehicle(0.1))
        vals[convention] = max(cv["Vmax"]["val"], abs(cv["Vmin"]["val"]))
        assert cv["Rmax0"]["val"] == pytest.approx(930.0, abs=1e-9)
    assert vals["reaction"] == pytest.approx(930.0, abs=1e-9)
    assert vals["span"] < 930.0 - 1.0


# ---------------------------------------------------------------------------
# Critical shear distance in the options, and Vcrit
# ---------------------------------------------------------------------------
def _m1600_two_span(**opts):
    L = [25, 25]
    ba = cba.BridgeAnalysis()
    ba.add_bridge(
        L,
        EI * np.ones(len(L)),
        [-1, 0, -1, 0, -1, 0],
        options=cba.AnalysisOptions(**opts),
    )
    ba.set_vehicle(cba.VehicleLibrary.AU.get_m1600(6.25))
    return ba


def test_dv_in_options_is_the_dv_of_the_run():
    by_call = _m1600_two_span()
    env_call = by_call.run_load_model(step=0.5, w_lane=6.0, dv=2.0)
    cv_call = by_call.critical_values(env_call)

    by_opts = _m1600_two_span(dv=2.0)
    env_opts = by_opts.run_load_model(step=0.5, w_lane=6.0)
    cv_opts = by_opts.critical_values(env_opts)

    assert np.array_equal(env_call.x, env_opts.x)
    assert np.array_equal(env_call.Vmax, env_opts.Vmax)
    assert list(cv_opts["shear_points"]) == [2.0, 23.0, 27.0, 48.0]
    assert cv_opts["shear_points"] == cv_call["shear_points"]
    assert cv_opts["Vcrit"] == cv_call["Vcrit"]


def test_argument_of_the_run_overrides_the_options():
    ba = _m1600_two_span(dv=2.0)
    cv = ba.critical_values(ba.run_vehicle(0.5, dv=1.0))
    assert list(cv["shear_points"]) == [1.0, 24.0, 26.0, 49.0]
    # ... for that run only
    cv = ba.critical_values(ba.run_vehicle(0.5))
    assert list(cv["shear_points"]) == [2.0, 23.0, 27.0, 48.0]


def test_shear_points_in_options_are_added_to_dv():
    ba = _m1600_two_span(dv=2.0, shear_points=[10.0])
    cv = ba.critical_values(ba.run_vehicle(0.5))
    assert list(cv["shear_points"]) == [2.0, 10.0, 23.0, 27.0, 48.0]


def test_no_sections_no_vcrit():
    ba = _m1600_two_span()
    cv = ba.critical_values(ba.run_vehicle(0.5))
    assert "shear_points" not in cv
    assert "Vcrit" not in cv


def test_vcrit_is_the_largest_shear_over_the_sections():
    ba = _m1600_two_span(dv=2.0)
    env = ba.run_load_model(step=0.5, w_lane=6.0)
    cv = ba.critical_values(env)
    vcrit = cv["Vcrit"]

    every = [
        entry[f"{which}_{limit}"]
        for entry in cv["shear_points"].values()
        for which in ("Vmax", "Vmin")
        for limit in ("left", "right")
    ]
    assert abs(vcrit["val"]) == pytest.approx(max(abs(v) for v in every))
    # The section 2 m to the left of the middle support governs.
    assert vcrit["val"] == pytest.approx(-793.4715, abs=1e-3)
    assert vcrit["at"] == 23.0
    assert vcrit["support"] == 25.0 and vcrit["side"] == "left"
    assert vcrit["limit"] == "right"
    assert len(vcrit["pos"]) >= 1

    # It is below the largest shear on the beam, which is at the support.
    assert abs(vcrit["val"]) < max(cv["Vmax"]["val"], abs(cv["Vmin"]["val"]))


def test_vcrit_position_reproduces_the_shear():
    ba = _m1600_two_span(dv=2.0)
    cv = ba.critical_values(ba.run_vehicle(0.5))
    vcrit = cv["Vcrit"]
    res = ba.static_vehicle(vcrit["pos"][0])
    x, V = res.results.x, res.results.V
    side = x > vcrit["at"] if vcrit["limit"] == "right" else x < vcrit["at"]
    i = np.nonzero(side)[0]
    i = i[np.argmin(np.abs(x[i] - vcrit["at"]))]
    assert V[i] == pytest.approx(vcrit["val"])
    assert res.results.M[i] == pytest.approx(vcrit["Mco"])


def test_static_analysis_uses_the_sections_of_the_options():
    ba = _simple_span(20.0, dv=2.0)
    ba.add_pl(1, 100.0, 2.0)
    ba.analyze()
    res = ba.beam_results.vRes[0]
    off = 1e-9 * 20.0
    i = np.nonzero(np.isclose(res.x, 2.0, rtol=0.0, atol=2 * off))[0]
    # the grid station at 2 m and the pair either side of it
    assert len(i) == 3
    # 90 kN on the left of the load and -10 kN on its right
    assert res.V[i].max() == pytest.approx(90.0)
    assert res.V[i].min() == pytest.approx(-10.0)

    plain = _simple_span(20.0)
    plain.add_pl(1, 100.0, 2.0)
    plain.analyze()
    assert len(plain.beam_results.vRes[0].x) == len(res.x) - 4
