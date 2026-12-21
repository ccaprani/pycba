# -*- coding: utf-8 -*-
"""
Tests for the result-panel ordering of ``BeamAnalysis.plot_results``, the
``decorate``/``shade`` options of the single-diagram plotters, and
``BeamAnalysis.plot_deflected_beam``.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import pycba as cba
from matplotlib.collections import PolyCollection


def _two_span():
    ba = cba.BeamAnalysis([7.5, 7.0], 30 * 600e7 * 1e-6, supports=["p", "r", "r"])
    ba.add_udl(i_member=1, w=20)
    ba.add_udl(i_member=2, w=20)
    ba.analyze()
    return ba


# --------------------------------------------------------------------------- #
# plot_results(panels=...)
# --------------------------------------------------------------------------- #
def test_default_panels_unchanged():
    fig, axs = _two_span().plot_results(show=False, units="SI")
    assert [a.get_ylabel() for a in axs] == [
        "",
        "Bending Moment (kNm)",
        "Shear Force (kN)",
        "Deflection (mm)",
        "Reactions",
    ]
    assert [a.get_xlabel() for a in axs][-1] == "Distance along beam (m)"
    assert all(a.get_xlabel() == "" for a in axs[:-1])
    plt.close(fig)


def test_custom_panel_order():
    fig, axs = _two_span().plot_results(
        panels=("reactions", "V", "M", "D"), show=False, units="SI"
    )
    assert len(axs) == 4
    assert [a.get_ylabel() for a in axs] == [
        "Reactions",
        "Shear Force (kN)",
        "Bending Moment (kNm)",
        "Deflection (mm)",
    ]
    # sagging-positive moment axis wherever the moment panel sits
    assert [a.yaxis_inverted() for a in axs] == [False, False, True, False]
    assert axs[-1].get_xlabel() == "Distance along beam (m)"
    assert all(a.get_xlabel() == "" for a in axs[:-1])
    # moment and shear are shaded as in the default layout, deflection is not
    n_fill = [sum(isinstance(c, PolyCollection) for c in a.collections) for a in axs]
    assert n_fill[1] == 1 and n_fill[2] == 1 and n_fill[3] == 0
    plt.close(fig)


def test_panels_replace_show_flags():
    fig, axs = _two_span().plot_results(
        panels=["M"], show_beam=True, show_reactions=True, show=False
    )
    assert len(axs) == 1
    assert axs[0].yaxis_inverted()
    plt.close(fig)


def test_panel_height_ratios():
    fig, axs = _two_span().plot_results(panels=("beam", "D"), show=False)
    h = [a.get_position().height for a in axs]
    assert h[0] == pytest.approx(0.6 * h[1], rel=1e-6)
    plt.close(fig)


@pytest.mark.parametrize(
    "bad", ["MVD", (), ("M", "M"), ("M", "bmd"), ("beam", "Reactions")]
)
def test_invalid_panels(bad):
    with pytest.raises(ValueError):
        _two_span().plot_results(panels=bad, show=False)
    plt.close("all")


def test_panels_checked_before_analysis():
    ba = cba.BeamAnalysis([5.0], 1.0, supports=["p", "r"])
    with pytest.raises(ValueError):
        ba.plot_results(panels=("X",), show=False)
    assert ba.plot_results(panels=("M",), show=False) is None


# --------------------------------------------------------------------------- #
# plot_bmd / plot_sfd / plot_dsd: decorate and shade
# --------------------------------------------------------------------------- #
def test_supplied_axes_not_decorated_by_default():
    _, ax = plt.subplots()
    _two_span().plot_bmd(ax=ax)
    assert ax.get_ylabel() == ""
    assert not ax.yaxis_inverted()
    plt.close("all")


def test_decorate_supplied_axes():
    _, ax = plt.subplots()
    ba = _two_span()
    ba.plot_bmd(ax=ax, decorate=True, units="SI")
    assert ax.get_ylabel() == "Bending Moment (kNm)"
    assert ax.get_xlabel() == "Distance along beam (m)"
    assert ax.yaxis_inverted()
    # decorating the same axes again does not flip the moment axis back
    ba.plot_bmd(ax=ax, decorate=True)
    assert ax.yaxis_inverted()
    plt.close("all")


def test_shade_option():
    ba = _two_span()
    ax = ba.plot_sfd(shade=True)
    assert sum(isinstance(c, PolyCollection) for c in ax.collections) == 1
    ax2 = ba.plot_sfd()
    assert sum(isinstance(c, PolyCollection) for c in ax2.collections) == 0
    plt.close("all")


def test_decorated_dsd_on_supplied_axes():
    _, ax = plt.subplots()
    _two_span().plot_dsd(ax=ax, decorate=True, units="SI")
    assert ax.get_ylabel() == "Deflection (mm)"
    plt.close("all")


# --------------------------------------------------------------------------- #
# plot_deflected_beam
# --------------------------------------------------------------------------- #
def _deflected_line(ax):
    return next(ln for ln in ax.lines if ln.get_label().startswith("Deflected shape"))


def test_deflected_beam_auto_magnification():
    ba = _two_span()
    fig, ax = ba.plot_deflected_beam(show=False)
    line = _deflected_line(ax)
    y = np.asarray(line.get_ydata())
    L = ba.beam.length
    # the largest deflection is drawn at the support glyph height
    assert np.max(np.abs(y)) == pytest.approx(1.5 * 0.05 * L, rel=1e-9)
    _, d = ba.beam_results.deflection_curve()
    mag = np.max(np.abs(y)) / np.max(np.abs(d))
    assert f"\u00d7{mag:.3g}" in line.get_label()
    # the curve is inside the axes
    ymin, ymax = ax.get_ylim()
    assert ymin < y.min() and y.max() < ymax
    plt.close(fig)


def test_deflected_beam_explicit_magnification():
    ba = _two_span()
    fig, ax = ba.plot_deflected_beam(100.0, show=False)
    _, d = ba.beam_results.deflection_curve()
    y = np.asarray(_deflected_line(ax).get_ydata())
    np.testing.assert_allclose(y, 100.0 * d)
    plt.close(fig)


def test_deflected_beam_scale_bar_reads_true_deflection():
    ba = _two_span()
    fig, ax = ba.plot_deflected_beam(show=False, units="SI")
    _, d = ba.beam_results.deflection_curve()
    labels = [t.get_text() for t in ax.texts]
    assert "mm" in labels and "0" in labels
    # every numeric tick label lies within the plotted range of deflection (mm)
    vals = [
        float(s.replace("\u2212", "-"))
        for s in labels
        if s.replace("\u2212", "-").lstrip("-").replace(".", "", 1).isdigit()
    ]
    dmm = d * 1000.0
    assert vals and min(vals) >= dmm.min() - 1e-9 and max(vals) <= 1e-9
    # the distance axis keeps to the beam
    xt = ax.get_xticks()
    assert xt.min() >= 0.0 and xt.max() <= ba.beam.length
    plt.close(fig)


def test_deflected_beam_without_scale_bar():
    ba = _two_span()
    fig, ax = ba.plot_deflected_beam(show=False, scale_bar=False, units="SI")
    assert "mm" not in [t.get_text() for t in ax.texts]
    plt.close(fig)


def test_deflected_beam_into_existing_axes_bare_structure():
    ba = _two_span()
    fig0, ax0 = plt.subplots()
    fig, ax = ba.plot_deflected_beam(ax=ax0, loads=[], show=False)
    assert ax is ax0 and fig is fig0
    plt.close("all")


@pytest.mark.parametrize("bad", ["big", 0, -1.0, True, float("nan")])
def test_deflected_beam_bad_magnification(bad):
    with pytest.raises(ValueError):
        _two_span().plot_deflected_beam(bad, show=False)
    plt.close("all")


def test_deflected_beam_before_analysis():
    ba = cba.BeamAnalysis([5.0], 1.0, supports=["p", "r"])
    assert ba.plot_deflected_beam(show=False) is None
