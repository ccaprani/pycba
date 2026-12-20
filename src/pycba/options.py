"""
PyCBA - Continuous Beam Analysis - Analysis Options Module
"""
from __future__ import annotations
from dataclasses import dataclass, asdict, replace
from typing import Any, Dict, Optional, Sequence, Union
import numpy as np

SUPPORT_SHEAR = ("reaction", "span")


@dataclass
class AnalysisOptions:
    """
    The numerical settings of an analysis, held in one place.

    A :class:`pycba.analysis.BeamAnalysis` owns one of these as its ``options``
    attribute, and a :class:`pycba.bridge.BridgeAnalysis` reads the options of
    the beam analysis it holds, so a static analysis and a moving-load traverse
    of the same beam use the same settings::

        opts = cba.AnalysisOptions(npts=500, dv=1.2)
        bridge = cba.BeamAnalysis([25, 25], EI, R, options=opts)
        bridge.options.support_shear = "span"

    Parameters
    ----------
    npts : int
        Number of evaluation points along each member.  The default is 100.
        ``BeamAnalysis.npts`` reads and writes this value.
    tol : float
        Geometric tolerance, an absolute length in the length unit of the beam.
        A position within ``tol`` of a node of the beam (a member end) is taken
        to be on that node, and a position within ``tol`` beyond either end of
        the beam is taken to be on the end.  This makes a point load that is
        meant to sit on a support sit on it whatever the floating-point
        round-off of its coordinate (the running sum of the axle spacings of a
        vehicle, for example).  The default is ``1e-9``.  Set ``0`` for a strict
        comparison with no snapping.
    support_shear : {"reaction", "span"}
        The shear reported at a support section when a point load sits on the
        support.  The shear is double-valued there, and the reaction always
        includes the load.

        ``"reaction"`` (default)
            The shear at the member end includes the load, as though the load
            were just inside the member.  At a simple end support the end shear
            then equals the reaction.  This is the limit of the end shear as a
            load approaches the support from the span, and does not depend on
            the step of a traverse.  It is the default because it is that
            limit, and because it only adds the load at the member ends where
            PyCBA 1.0.2 left it out (1.0.2 included the load at the start of a
            member and not at its end).
        ``"span"``
            The shear is taken on the span side of the load: the load passes
            directly to the support and does not appear in the shear of the
            member.  In a moving-load traverse the largest end shear then
            comes from the position with an axle nearest to the support
            without being on it, and so depends on the step of the traverse.

        The setting applies to a point load within ``tol`` of a node that has a
        vertical support (fixed or spring).  At a support between two members
        ``"reaction"`` includes the load in the end shear of each of them: each
        is the limit as the load approaches the support along that member, so
        the two values do not occur together.  The reactions, the moments and
        the deflections are the same under either setting, and shear away from
        the supports is not affected; for the shear that governs design use
        ``dv``.
    dv : float, optional
        Critical shear distance.  Adds a section at this distance from every
        vertical support, on each side that is on the beam, at which the shear
        is recovered exactly on both sides (see
        :func:`pycba.bridge.resolve_shear_points`).  The distance is measured
        from the support node, the centreline of the bearing: include half the
        width of the support in ``dv`` where the section is wanted at a
        distance from the face of the support.  The default (``None``) places
        no sections.  The ``dv=`` and ``shear_points=`` arguments of a
        moving-load run, where either is given, replace both ``dv`` and
        ``shear_points`` of the options for that run.
    shear_points : float or array-like, optional
        Further sections at which the shear is recovered exactly on both sides,
        as global coordinates from the left end of the beam.  Use these where
        one distance from every support does not describe the beam: supports of
        different widths, members of different depths, or a critical section
        beside a node that has no support, such as a halving joint at a hinge.
    """

    npts: int = 100
    tol: float = 1e-9
    support_shear: str = "reaction"
    dv: Optional[float] = None
    shear_points: Optional[Union[float, Sequence[float], np.ndarray]] = None
    # (stored as a tuple of floats, so that two sets of options compare equal)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, self._checked(name, value))

    @staticmethod
    def _checked(name: str, value: Any) -> Any:
        """Validate one option value on assignment; returns the value to store."""
        if name in ("npts", "tol", "dv") and isinstance(value, (str, bool)):
            raise ValueError(f"{name} must be a number, not {value!r}")
        if name == "npts":
            try:
                whole = int(value) == value and int(value) >= 1
            except (TypeError, ValueError):
                whole = False
            if not whole:
                raise ValueError(f"npts must be a positive integer, not {value!r}")
            return int(value)
        if name == "tol":
            value = float(value)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError("tol must be a finite, non-negative length")
            return value
        if name == "support_shear":
            if value not in SUPPORT_SHEAR:
                raise ValueError(
                    f"support_shear must be one of {SUPPORT_SHEAR}, not {value!r}"
                )
            return value
        if name == "dv":
            if value is None:
                return None
            if np.ndim(value) != 0:
                raise ValueError(
                    "dv is one distance, applied at every vertical support; "
                    "give sections that differ by support as shear_points"
                )
            value = float(value)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError("dv must be a finite, positive distance")
            return value
        if name == "shear_points":
            if value is None:
                return None
            pts = np.atleast_1d(np.asarray(value, dtype=float))
            if pts.ndim != 1 or not np.all(np.isfinite(pts)):
                raise ValueError(
                    "shear_points must be finite global coordinate(s) along the beam"
                )
            return tuple(float(p) for p in pts)
        raise AttributeError(f"AnalysisOptions has no option {name!r}")

    def copy(self, **changes) -> "AnalysisOptions":
        """
        A copy of these options, with any ``changes`` given by keyword applied.
        """
        return replace(self, **changes)

    def as_dict(self) -> Dict[str, Any]:
        """
        The options as a plain dictionary (``shear_points`` as a list), for
        recording with a set of results.
        """
        out = asdict(self)
        if out["shear_points"] is not None:
            out["shear_points"] = list(self.shear_points)
        return out
