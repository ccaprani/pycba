"""
PyCBA - Beam Results module
"""

from __future__ import annotations  # https://bit.ly/3KYiL2o
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate
from .beam import Beam
from .section import SectionEI
from .types import MemberResults
from .load import LoadMaMb, LoadCNL, LoadIC, LoadPL, LoadML
from copy import deepcopy


# Relative half-spacing of the paired "shear point" stations placed either side
# of a requested section.  The pair straddles the section (at ``xs - off`` and
# ``xs + off``) so the closed-form shear is sampled just-left and just-right of
# it; this captures the shear discontinuity when a point load (e.g. an axle)
# sits exactly at the section, since ``np.heaviside(0) == 0`` would otherwise
# return only the left-hand limit at a coincident station.
_SHEAR_POINT_REL_OFFSET = 1e-9


def _constant_rigidity(rigidity) -> Optional[float]:
    """
    The value of a rigidity (``EI`` or ``GAv``) that is the same all along a
    member: a scalar, or a :class:`~pycba.section.SectionEI` whose pieces are
    all constant at exactly one value.  ``None`` for one that varies.
    """
    if not isinstance(rigidity, SectionEI):
        return float(rigidity)
    pieces = rigidity.pieces
    if pieces and all(p.degree == 0 for p in pieces):
        values = {float(p.coeffs[-1]) for p in pieces}
        if len(values) == 1:
            return values.pop()
    return None


def _shear_point_offset(L: float) -> float:
    """Absolute half-spacing of a shear-point station pair on a member of length ``L``."""
    return _SHEAR_POINT_REL_OFFSET * L


class BeamResults:
    """
    BeamResults Class for processing and containing the results for each member
    """

    def __init__(
        self,
        beam: Beam,
        d: np.ndarray,
        r: np.ndarray,
        npts: int = 100,
        rs: np.ndarray = None,
        shear_points: Optional[Dict[int, np.ndarray]] = None,
        support_shear: str = "reaction",
        tol: float = 1e-9,
    ):
        """
        Initialize member results from global results

        Parameters
        ----------
        beam : Beam
            The :class:`pycba.beam.Beam` object for which the results are to be stored.
        d : np.ndarray
            The vector of nodal displacements (from the stiffness method).
        r : np.ndarray
            The vector of reactions at fixed restraints (restraint == -1).
        npts : int, optional
            The number of points along the member at which to calculate the load
            effects. The default is 100.
        rs : np.ndarray, optional
            The vector of spring forces (k_s * u_i) for spring restraints (restraint > 0).
        shear_points : Optional[Dict[int, np.ndarray]], optional
            Extra "shear point" sections requested per member, as a mapping of
            0-based member index to a vector of member-local coordinates.  Each
            section is sampled by a station pair straddling it, so the shear is
            recovered just-left and just-right of the section.  The default
            (``None``) leaves the uniform evaluation grid bit-for-bit unchanged.
        support_shear : {"reaction", "span"}, optional
            The shear reported at a member end on a vertical support when a
            point load sits on the support (within ``tol``): ``"reaction"``
            (default) includes the load, so the end shear of a simple end
            support equals the reaction; ``"span"`` takes the shear on the span
            side of the load.  See :class:`pycba.options.AnalysisOptions`.
        tol : float, optional
            The distance from a member end within which a point load is taken
            to sit on the node.  The default is ``1e-9``.

        Returns
        -------
        None.
        """
        if support_shear not in ("reaction", "span"):
            raise ValueError("support_shear must be 'reaction' or 'span'")
        self.npts = npts
        self.support_shear = support_shear
        self.tol = tol
        self.shear_points = shear_points or {}
        self.vRes = self._member_analysis(beam, d)
        self.D = d  # nodal displacements
        self.R = r  # reactions at fixed restraints (restraint == -1)
        self.Rs = rs if rs is not None else np.array([])  # spring forces
        self.results = self._concatenate_results()

    def _concatenate_results(self):
        """
        Assemble the vector of results by member into a long vector of each result
        and store in a :class:`pycba.MemberResults` object.

        Parameters
        ----------
        None

        Returns
        -------
        MemberResults
            Stores all results along the whole beam as if it were a notional
            member.

        """
        x = []  # global coordinate along member
        M = []  # bending moment
        V = []  # shear force
        R = []  # rotation
        D = []  # deflection

        for res in self.vRes:
            x.append(res.x)
            M.append(res.M)
            V.append(res.V)
            R.append(res.R)
            D.append(res.D)
        x = np.concatenate(x)
        M = np.concatenate(M)
        V = np.concatenate(V)
        R = np.concatenate(R)
        D = np.concatenate(D)

        return MemberResults(vals=(x, M, V, R, D))

    def _member_analysis(self, beam: Beam, d: np.ndarray) -> List[MemberResults]:
        """
        Establish the results for each member from the stiffness method results.

        Parameters
        ----------
        beam : Beam
            The :class:`pycba.beam.Beam` object for which the results are required.
        d : np.ndarray
            The vector of nodal displacements from the stiffness analysis.

        Returns
        -------
        List[MemberResults]
            A list of the :class:`pycba.MemberResults` objects for each member.
        """

        vRes = []
        sumL = 0
        self._node_P = self._point_loads_on_nodes(beam)
        # The loads of each member, in the order they were given.
        self._mbr_loads = [[] for _ in range(beam.no_spans)]
        for load in beam._loads:
            if 0 <= load.i_span < beam.no_spans:
                self._mbr_loads[load.i_span].append(load)
        for i in range(beam.no_spans):
            kb = beam.get_span_k(i)
            dof_i = 2 * i
            dmbr = d[dof_i : dof_i + 4]
            fmbr = np.zeros(4)
            for j in range(4):
                fmbr[j] = np.sum(kb[j][:] * dmbr[:])
            fmbr += beam.get_ref(i)
            res = self._member_values(beam, i, fmbr, dmbr)
            # Shift x vals by location of mbr starting point
            res.x += sumL
            sumL += beam.mbr_lengths[i]
            vRes.append(res)
        return vRes

    def _member_values(
        self, beam: Beam, i_span: int, f: List[float], d: List[float]
    ) -> MemberResults:
        """
        Calculate the load effects along a single member given its nodal
        displacements and forces.

        Parameters
        ----------
        beam : Beam
            The :class:`pycba.beam.Beam` object for which the results are required.
        i_span : : int
            The index of the member along the beam.
        f : List[float]
            The vector of nodal forces from the stiffness analysis.
        d : List[float]
            The vector of nodal displacements from the stiffness analysis.

        Returns
        -------
        MemberResults
            The load effects values along the member.
        """

        L = beam.mbr_lengths[i_span]
        EI = beam.mbr_EIs[i_span]
        etype = beam.mbr_eletype[i_span]
        mbr_GAv = getattr(beam, "mbr_GAv", [])
        GAv = mbr_GAv[i_span] if i_span < len(mbr_GAv) else None

        # Winkler foundation span: recover via the condensed super-element, which
        # reconstructs the internal sub-element displacements and concatenates
        # their exact Euler-Bernoulli diagrams.
        mbr_kf = getattr(beam, "mbr_kf", [])
        if i_span < len(mbr_kf) and mbr_kf[i_span] is not None:
            fdn = beam._foundation(i_span)
            res = fdn.recover(d, self._mbr_loads[i_span], self.npts)
            V_in = self._shear_inside_member(
                i_span,
                res,
                L,
                past_right_end=lambda a: fdn.right_end_station_is_past(a, self.npts),
            )
            self._set_support_shear(beam, i_span, res, V_in)
            return res

        dx = L / self.npts
        xr = dx * np.arange(0, self.npts + 1)  # uniform interior stations [0, L]

        # Optionally splice in paired "shear point" stations either side of each
        # requested section so the closed-form shear is sampled just-left and
        # just-right of it (capturing the jump when a point load sits exactly
        # there).  The points are fixed per member, so the station grid stays
        # identical across a moving-load traverse, as :class:`Envelopes` requires.
        sp = self.shear_points.get(i_span)
        augmented = sp is not None and len(sp) > 0
        if augmented:
            off = _shear_point_offset(L)
            pairs = [p for xs in sp if off < xs < L - off for p in (xs - off, xs + off)]
            if pairs:
                xr = np.sort(np.concatenate([xr, np.asarray(pairs, dtype=float)]))
            else:
                augmented = False

        # Pad with duplicated end stations (these carry the end-shear
        # discontinuity at the supports); the interior ``x[1:-1]`` is the
        # evaluation grid used for the moment-area integration.
        x = np.empty(len(xr) + 2)
        x[0] = xr[0]
        x[1:-1] = xr
        x[-1] = xr[-1]

        # Non-uniform integration is needed only when the grid was augmented;
        # the default path keeps ``dx`` so results are bit-for-bit unchanged.
        int_kw = {"x": x[1:-1]} if augmented else {"dx": dx}

        # Get the results for the end moments alone
        MaMb = LoadMaMb(i_span=i_span, Ma=f[1], Mb=f[3])
        res = MaMb.get_mbr_results(x, L)

        # Now get the results for all the applied loads on a simple span.  Any
        # imposed-curvature (initial-strain) load contributes a free curvature
        # kappa_imp(x) which is accumulated here for the moment-area integration.
        Ma = 0
        Mb = 0
        kappa_imp = np.zeros_like(x)
        for load in self._mbr_loads[i_span]:
            res += load.get_mbr_results(x, L)
            cnl = load.get_cnl(L, etype)
            Ma += cnl.Ma
            Mb += cnl.Mb
            if isinstance(load, LoadIC):
                kappa_imp += load.kappa_imp(x)

        # Total curvature along the member: flexural M(x)/EI(x) plus any free
        # (imposed) curvature.  EI(x) is evaluated point-wise for non-prismatic
        # members and is constant for the prismatic path.
        if isinstance(EI, SectionEI):
            curv = res.M / EI(x)
        else:
            curv = res.M / EI
        curv = curv + kappa_imp

        # The shear inside the member at its two end stations: a point load
        # that sits on an end of the member is not in it.  This is the shear
        # of the shear strain below; the shear reported at a support follows
        # the ``support_shear`` convention and is set once the deflections
        # have been integrated.
        V_in = self._shear_inside_member(i_span, res, L)

        # Shear-deformable (Timoshenko) member: the rotation reported (and used
        # as the integration constant) is the *cross-section* rotation ``psi``;
        # the slope of the deflected shape is ``psi + gamma`` with the shear
        # strain ``gamma = V/GAv``.  For Euler–Bernoulli (``GAv is None``) the
        # shear slope is zero and ``psi`` is the slope, so the result below is
        # bit-for-bit identical to the previous behaviour.
        if GAv is not None:
            GAv_x = GAv(x[1:-1]) if isinstance(GAv, SectionEI) else GAv
            # PyCBA's shear sign is opposite to the (dw/dx = psi + gamma)
            # convention, so the shear slope enters with a leading minus.
            gamma = -V_in[1:-1] / GAv_x
            # The trapezoidal rule is exact for the shear strain of the
            # distributed loads, but not across the step at a point load
            # within the member; D_step is the difference.
            D_step = self._shear_step_deflection(i_span, x[1:-1], L, GAv_x)
        else:
            gamma = 0.0
            D_step = None

        # Shear deformation forces the boundary-condition integration for a
        # released member (the closed-form rotation correction is
        # Euler–Bernoulli only); non-prismatic and imposed-curvature members
        # likewise recover the i-end rotation from the kinematic BC D(L) = d[2].
        use_bc = (
            isinstance(EI, SectionEI) or np.any(kappa_imp != 0.0) or GAv is not None
        )

        # A prismatic member with no imposed curvature has its rotation and
        # deflection in closed form: each load (and the pair of end moments)
        # carries those of a simple span, which ``res`` has superposed, and the
        # member adds the chord between the deflections of its two nodes.
        # Nothing is integrated for the bending, so the deflection at the far
        # node is the nodal value whatever the number of stations.
        EI_const = _constant_rigidity(EI)
        closed_form = EI_const is not None and not np.any(kappa_imp != 0.0)

        if closed_form:
            xs = x[1:-1]
            GAv_const = None if GAv is None else _constant_rigidity(GAv)
            if GAv is None:
                D_shear, D_shear_end = 0.0, 0.0
            elif GAv_const is None:
                # Shear deflection: the shear strain integrated from the left
                # end, exactly across the point loads.
                D_shear = integrate.cumulative_trapezoid(gamma, initial=0, **int_kw)
                if D_step is not None:
                    D_shear = D_shear + D_step
                D_shear_end = D_shear[-1]
            else:
                # Constant shear rigidity: the integral of the shear is the
                # change in moment, less the steps of any applied moments.
                D_shear = -self._moment_less_steps(i_span, res, L) / GAv_const
                D_shear_end = D_shear[-1]
            # Rigid-body rotation that closes the deflection on the far node.
            chord = (d[2] - d[0] - D_shear_end) / L
            psi = res.R[1:-1] / EI_const + chord
            D = res.D[1:-1] / EI_const + chord * xs + d[0] + D_shear
        else:
            psi, D = self._integrate_curvature(
                curv, gamma, D_step, int_kw, etype, use_bc, d, f, L, EI, Ma, Mb
            )

        res.R[1:-1] = psi
        res.D[1:-1] = D

        # The padding stations at index 0 and -1 duplicate the true end
        # stations (x[1] and x[-2]) so that M and V can show their
        # discontinuity at a support/point load. Rotation and deflection
        # have no such discontinuity, so the padding should carry the same
        # (properly computed) value as the true end station, not the raw
        # per-load superposition value left over from before ``psi``/``D``
        # were computed above.
        res.R[0] = psi[0]
        res.R[-1] = psi[-1]
        res.D[0] = D[0]
        res.D[-1] = D[-1]

        self._set_support_shear(beam, i_span, res, V_in)

        return res

    @staticmethod
    def _integrate_curvature(
        curv, gamma, D_step, int_kw, etype, use_bc, d, f, L, EI, Ma, Mb
    ):
        """
        Rotation and deflection at the stations of a member by integration of
        its curvature (and shear strain): the path for a member whose flexural
        rigidity varies along it, or that has an imposed curvature.  The
        trapezoidal rule leaves an error of the order of the square of the
        station spacing.
        """
        # Provisional cross-section rotation from the bending curvature.
        psi_prov = integrate.cumulative_trapezoid(curv[1:-1], initial=0, **int_kw)

        if etype > 1 and use_bc:
            # Recover the i-end rotation from the kinematic BC D(L) = d[2],
            # valid for any EI(x), GAv(x) and curvature field.
            slope_prov = psi_prov + gamma
            D_prov = integrate.cumulative_trapezoid(slope_prov, initial=0, **int_kw)
            if D_step is not None:
                D_prov = D_prov + D_step
            psi_i = (d[2] - d[0] - D_prov[-1]) / L
            psi = psi_prov + psi_i
        elif etype > 1:
            # Euler–Bernoulli closed-form release correction (no shear).
            theta = (d[2] - d[0]) / L
            phi = (L / (3 * EI)) * (-(f[1] - 0.5 * f[3]) + (Ma - 0.5 * Mb))
            psi = psi_prov + (theta - phi)
        else:
            # No release: the i-end cross-section rotation is the nodal DOF.
            psi = psi_prov + d[1]

        slope = psi + gamma
        D = integrate.cumulative_trapezoid(slope, initial=0, **int_kw) + d[0]
        if D_step is not None:
            D = D + D_step
        return psi, D

    def _point_loads_on_nodes(self, beam: Beam) -> Dict[int, float]:
        """
        The total point load that sits on each node of the beam (within
        ``tol``), from the members on either side of it, by node index.
        """
        tol = self.tol
        node_P: Dict[int, float] = {}
        for load in beam._loads:
            if not isinstance(load, LoadPL):
                continue
            if abs(load.a) <= tol:
                node = load.i_span
            elif abs(load.a - beam.mbr_lengths[load.i_span]) <= tol:
                node = load.i_span + 1
            else:
                continue
            node_P[node] = node_P.get(node, 0.0) + load.P
        return node_P

    def _moment_less_steps(
        self, i_span: int, res: MemberResults, L: float
    ) -> np.ndarray:
        """
        The integral of the shear from the left end of the member to each of
        its stations: the moment there less the moment at the left end, with
        the step of each applied moment load taken out (a moment load steps
        the moment and leaves the shear as it is).
        """
        xs = res.x[1:-1]
        M = res.M[1:-1].copy()
        for load in self._mbr_loads[i_span]:
            if isinstance(load, LoadML):
                # The step as LoadML.get_mbr_results evaluates it.
                at_step = 1.0 if load.a == 0 else 0.0 if load.a == L else 0.5
                M += load.M * load.H(xs - load.a, at_step)
        return M - M[0]

    def _shear_step_deflection(
        self, i_span: int, xs: np.ndarray, L: float, GAv_x
    ) -> Optional[np.ndarray]:
        """
        The part of the shear deflection of a shear-deformable member that the
        trapezoidal integration of the shear strain misses at the point loads
        within the member, at the stations ``xs``.

        A point load ``P`` at ``a`` steps the shear strain by ``P/GAv``.  Over
        the interval of stations ``[x_k, x_k+1]`` that holds the load the
        trapezoidal rule takes the step over half the interval; it acts over
        ``x_k+1 - a``.  The difference is carried by every station beyond the
        load.  Returns ``None`` where no point load lies within the member, so
        that such a member is integrated as before.
        """
        tol = self.tol
        D_step = None
        for load in self._mbr_loads[i_span]:
            if not isinstance(load, LoadPL):
                continue
            a = load.a
            if a <= tol or a >= L - tol:
                continue  # on an end of the member: not in its shear strain
            k = int(np.searchsorted(xs, a, side="right")) - 1
            if k < 0 or k + 1 >= len(xs):
                continue
            GAv_a = GAv_x[k + 1] if np.ndim(GAv_x) else GAv_x
            step = (load.P / GAv_a) * ((xs[k + 1] - a) - 0.5 * (xs[k + 1] - xs[k]))
            if D_step is None:
                D_step = np.zeros(len(xs))
            D_step[k + 1 :] += step
        return D_step

    def _shear_inside_member(
        self,
        i_span: int,
        res: MemberResults,
        L: float,
        past_right_end: Optional[Callable[[float], bool]] = None,
    ) -> np.ndarray:
        """
        The member shear with its two end stations on the member side of any
        point load that sits on an end of the member (within ``tol``).

        The closed-form shear of a point load is ``Va - P*H(x - a)`` with
        ``H(0) = 0``: the value on the left of the load at a station that
        coincides with it.  For a load on the left end of its member that is
        the value outside the member, which includes the load.  Returns
        ``res.V`` itself where no point load sits on an end of the member.

        The stations of a member are padded: index 1 is the station at its
        left end and index -2 the station at its right end.  ``past_right_end``
        says whether the right-end station lies beyond a load at ``a`` for a
        member that is recovered in sub-elements (a Winkler foundation member),
        whose comparison is made in the coordinates of a sub-element.
        """
        tol = self.tol
        V_in = res.V
        for load in self._mbr_loads[i_span]:
            if not isinstance(load, LoadPL):
                continue
            if abs(load.a) <= tol:
                # Left end: inside the member the load has been taken off.
                i_stn, change = 1, -load.P
                wrong_side = not (res.x[1] - load.a) > 0.0
            elif abs(load.a - L) <= tol:
                # Right end: inside the member the load has not been taken off.
                i_stn, change = -2, load.P
                if past_right_end is not None:
                    wrong_side = past_right_end(load.a)
                else:
                    wrong_side = (res.x[-2] - load.a) > 0.0
            else:
                continue
            if wrong_side:
                if V_in is res.V:
                    V_in = res.V.copy()
                V_in[i_stn] += change
        return V_in

    def _set_support_shear(
        self, beam: Beam, i_span: int, res: MemberResults, V_in: np.ndarray
    ) -> None:
        """
        Set the shear at the end stations of a member that are on a vertical
        support with a point load on it, by the ``support_shear`` convention.

        ``"span"`` reports the shear inside the member (``V_in``): the load is
        not in it.  ``"reaction"`` adds the load on the support to the end
        shear of each member that meets there, which is the limit of that end
        shear as the load approaches the support along the member.  The total
        load on the node is used, whichever of the adjacent members holds it.
        An end of the member with no vertical support, or with no point load on
        it, keeps the closed-form value.
        """
        restraints = beam.restraints
        for node, i_stn, sign in ((i_span, 1, 1.0), (i_span + 1, -2, -1.0)):
            P = self._node_P.get(node)
            if P is None or restraints[2 * node] == 0:
                continue
            res.V[i_stn] = V_in[i_stn]
            if self.support_shear == "reaction":
                res.V[i_stn] += sign * P

    def at(self, x: float, attrs: Tuple[str, ...] = ("M", "V", "R", "D")) -> Dict:
        """
        Interpolate the load effects at a global coordinate.

        Parameters
        ----------
        x : float
            Global coordinate measured from the left end of the beam.
        attrs : tuple of str, optional
            Which member-result arrays to evaluate: any of ``"M"`` (moment),
            ``"V"`` (shear), ``"R"`` (rotation) and ``"D"`` (deflection). The
            default returns all four.

        Returns
        -------
        dict
            Each requested attribute mapped to its interpolated value at ``x``.
            The station array repeats span-boundary coordinates, so it is
            de-duplicated first; at a step in the shear (a support or point
            load) the left-hand value is returned.
        """
        res = self.results
        ux, uidx = np.unique(res.x, return_index=True)
        out: Dict[str, float] = {}
        for a in attrs:
            vals = np.asarray(getattr(res, a))
            out[a] = float(np.interp(float(x), ux, vals[uidx]))
        return out

    def deflection_curve(self):
        """
        Return ``(x, D)`` for the continuous deflected shape.

        Each member's result grid duplicates its end stations so the
        bending-moment and shear diagrams *close* to the baseline; for the
        deflected shape those closure points would otherwise draw spurious
        vertical lines at member ends (e.g. dropping to zero at a cantilever
        tip).  This drops the closure padding, giving the continuous
        deflection along the beam.

        Returns
        -------
        (numpy.ndarray, numpy.ndarray)
            The coordinate and deflection arrays (native units, unscaled).
        """
        x = np.concatenate([m.x[1:-1] for m in self.vRes])
        d = np.concatenate([m.D[1:-1] for m in self.vRes])
        return x, d

    def to_dataframe(self):
        """
        Return the member load effects as a :class:`pandas.DataFrame` with
        columns ``x``, ``M`` (moment), ``V`` (shear), ``R`` (rotation) and ``D``
        (deflection).  Requires :mod:`pandas`.
        """
        try:
            import pandas as pd
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError(
                "to_dataframe() requires pandas; install it with `pip install pandas`."
            ) from e
        res = self.results
        return pd.DataFrame(
            {"x": res.x, "M": res.M, "V": res.V, "R": res.R, "D": res.D}
        )

    def to_csv(self, path, **kwargs):
        """
        Write the member load effects (columns ``x, M, V, R, D``) to a CSV file.

        Uses :func:`numpy.savetxt` so no pandas dependency is needed; any extra
        keyword arguments are forwarded to it.  Returns ``path``.
        """
        res = self.results
        data = np.column_stack([res.x, res.M, res.V, res.R, res.D])
        kwargs.setdefault("delimiter", ",")
        kwargs.setdefault("header", "x,M,V,R,D")
        kwargs.setdefault("comments", "")
        np.savetxt(path, data, **kwargs)
        return path


class Envelopes:
    """
    Envelopes load effects from a vector of BeamResults.

    Attributes
    ----------
    x : np.ndarray
        Coordinates along the beam.
    Vmax, Vmin : np.ndarray
        Maximum and minimum shear force envelopes.
    Mmax, Mmin : np.ndarray
        Maximum and minimum bending moment envelopes.
    Vco_Mmax : np.ndarray
        Shear coincident with the moment maximum at each point.
    Vco_Mmin : np.ndarray
        Shear coincident with the moment minimum at each point.
    Mco_Vmax : np.ndarray
        Moment coincident with the shear maximum at each point.
    Mco_Vmin : np.ndarray
        Moment coincident with the shear minimum at each point.
    Rmax, Rmin : np.ndarray
        Reaction history matrices (nsup x nres).
    Rmaxval, Rminval : np.ndarray
        Maximum and minimum reaction per support.
    """

    def __init__(self, vResults: List[MemberResults]):
        """
        Constructs the envelope of each load effect given a vector of results for
        the beam. Also tracks coincident (co-existing) load effects: the value of
        the other effect (V or M) at the analysis that caused each envelope extreme.

        Parameters
        ----------
        vResults : List[MemberResults]
            The vector of results from each analysis that are to be enveloped.

        Returns
        -------
        None.

        """
        self.vResults = vResults
        self.x = vResults[0].results.x
        self.npts = len(self.x)
        self.nres = len(vResults)
        self.nsup = len(vResults[0].R)

        (
            self.Vmax,
            self.Vmin,
            self.Mmax,
            self.Mmin,
            self.Vco_Mmax,
            self.Vco_Mmin,
            self.Mco_Vmax,
            self.Mco_Vmin,
        ) = self._get_envelopes_VM()
        self.Rmax, self.Rmin = self._get_envelope_R()
        self.Rmaxval = self.Rmax.max(axis=1)
        self.Rminval = self.Rmin.min(axis=1)

    def _get_envelopes_VM(
        self,
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """
        Creates the envelopes for shear and moment, and tracks the coincident
        (co-existing) value of the other effect at the truck position that
        caused each extreme.

        Returns
        -------
        Vmax, Vmin : np.ndarray
            Enveloped maximum and minimum shear.
        Mmax, Mmin : np.ndarray
            Enveloped maximum and minimum moment.
        Vco_Mmax, Vco_Mmin : np.ndarray
            Shear coincident with the moment extreme at each point.
        Mco_Vmax, Mco_Vmin : np.ndarray
            Moment coincident with the shear extreme at each point.
        """
        Vmax = np.zeros(self.npts)
        Vmin = np.zeros(self.npts)
        Mmax = np.zeros(self.npts)
        Mmin = np.zeros(self.npts)

        Vco_Mmax = np.zeros(self.npts)
        Vco_Mmin = np.zeros(self.npts)
        Mco_Vmax = np.zeros(self.npts)
        Mco_Vmin = np.zeros(self.npts)

        for res in self.vResults:
            V = res.results.V
            M = res.results.M

            mask = M > Mmax
            Vco_Mmax = np.where(mask, V, Vco_Mmax)
            Mmax = np.where(mask, M, Mmax)

            mask = M < Mmin
            Vco_Mmin = np.where(mask, V, Vco_Mmin)
            Mmin = np.where(mask, M, Mmin)

            mask = V > Vmax
            Mco_Vmax = np.where(mask, M, Mco_Vmax)
            Vmax = np.where(mask, V, Vmax)

            mask = V < Vmin
            Mco_Vmin = np.where(mask, M, Mco_Vmin)
            Vmin = np.where(mask, V, Vmin)

        return (Vmax, Vmin, Mmax, Mmin, Vco_Mmax, Vco_Mmin, Mco_Vmax, Mco_Vmin)

    def _get_envelope_R(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates the envelopes for reaction. Strictly this is not an envelope but
        the history of reaction as the vehicle traverses the bridge.

        The returned matrices are of dimension `[nps,nsup]`:

            - `npts` is the number of positions the load was moved
            - `nsup` is the number of full vertical supports

        Parameters
        ----------
        None

        Returns
        -------
        Rmax : np.ndarray
            The matrix of enveloped maximum values.
        Rmin : np.ndarray
            The matrix of enveloped minimum values.
        """
        Rmax = np.zeros((self.nsup, self.nres))
        Rmin = np.zeros((self.nsup, self.nres))
        zero = np.zeros(self.nsup)

        for i, res in enumerate(self.vResults):
            Rmax[:, i] = np.maximum(zero, res.R)  # remove negatives
            Rmin[:, i] = np.minimum(zero, res.R)  # remove positives
        return (Rmax, Rmin)

    @classmethod
    def zero_like(cls, env: Envelopes) -> Envelopes:
        """
        Returns a zeroed zet of envelopes like the reference :class:`pycba.results.Envelopes`.
        This is necessary since a :class:`pycba.results.Envelopes` object stores information
        about the beam from which it came. This facilitates the creation of an
        envelope of envelopes.

        Parameters
        ----------
        env : Envelopes
            A :class:`pycba.results.Envelopes` to be used as the basis for a zeroed
            :class:`pycba.results.Envelopes` object.

        Returns
        -------
        Envelopes
            A :class:`pycba.results.Envelopes` object of zero-valued envelopes.
        """
        zero_env = deepcopy(env)
        zero_env.Vmax = np.zeros(env.npts)
        zero_env.Vmin = np.zeros(env.npts)
        zero_env.Mmax = np.zeros(env.npts)
        zero_env.Mmin = np.zeros(env.npts)
        zero_env.Vco_Mmax = np.zeros(env.npts)
        zero_env.Vco_Mmin = np.zeros(env.npts)
        zero_env.Mco_Vmax = np.zeros(env.npts)
        zero_env.Mco_Vmin = np.zeros(env.npts)
        for i in range(env.nsup):
            zero_env.Rmax[i] = np.zeros(env.nres)
            zero_env.Rmin[i] = np.zeros(env.nres)
        zero_env.Rmaxval = np.zeros(env.nsup)
        zero_env.Rminval = np.zeros(env.nsup)
        return zero_env

    @classmethod
    def combine(cls, envs: Sequence[Envelopes], mode: str = "envelope") -> Envelopes:
        """
        Merge several compatible envelopes into a new :class:`Envelopes`.

        This is a one-call replacement for the
        ``zero_like`` + repeated :meth:`augment`/:meth:`sum` ritual. The input
        envelopes are left unmutated; a fresh :class:`Envelopes` is returned.

        Parameters
        ----------
        envs : Sequence[Envelopes]
            One or more compatible :class:`pycba.results.Envelopes` objects (same
            ``npts`` and ``nsup``). All must come from the same beam geometry.
        mode : str, optional
            ``"envelope"`` (default) takes the governing maxima/minima of moment
            and shear (plus coincident effects and reaction extremes) by calling
            :meth:`augment` for each input. ``"sum"`` superimposes the envelopes
            element-wise by calling :meth:`sum` for each input.

        Returns
        -------
        Envelopes
            A new merged :class:`pycba.results.Envelopes` object.

        Raises
        ------
        ValueError
            If ``envs`` is empty or ``mode`` is not ``"envelope"`` or ``"sum"``.

        Notes
        -----
        When the merged envelopes come from analyses with differing numbers of
        results (``nres``), only the reaction extremes (``Rmaxval``/``Rminval``)
        are retained; the per-analysis reaction history is zeroed. This is the
        pre-existing behaviour of :meth:`augment`/:meth:`sum`.
        """

        envs = list(envs)
        if len(envs) == 0:
            raise ValueError("combine requires at least one envelope.")
        if mode not in ("envelope", "sum"):
            raise ValueError("mode must be 'envelope' or 'sum'.")

        out = cls.zero_like(envs[0])
        for env in envs:
            if mode == "envelope":
                out.augment(env)
            else:
                out.sum(env)
        return out

    @classmethod
    def from_beam_analysis(cls, ba) -> Envelopes:
        """
        Build a single-result :class:`Envelopes` from one analysed beam.

        This is the discoverable adapter that lifts an ordinary
        :class:`pycba.analysis.BeamAnalysis` result (for example the result of a
        :meth:`pycba.load_cases.LoadCombination.analyze` call) into a first-class
        :class:`pycba.results.Envelopes`, so it can be merged with
        :meth:`combine` or the ``|``/``+`` operators and plotted.

        Parameters
        ----------
        ba : BeamAnalysis
            An analysed beam whose ``beam_results`` are available.

        Returns
        -------
        Envelopes
            A one-result :class:`pycba.results.Envelopes`.

        Raises
        ------
        ValueError
            If ``ba`` has not been analysed (``ba.beam_results`` is ``None``).
        """

        beam_results = getattr(ba, "beam_results", None)
        if beam_results is None:
            raise ValueError(
                "BeamAnalysis has no results; call analyze() before "
                "Envelopes.from_beam_analysis()."
            )
        return cls([beam_results])

    def augment(self, env: Envelopes):
        """
        Augments this set of envelopes with another compatible set, making this the
        envelopes of the two sets of envelopes. Coincident values are updated to
        match whichever envelope governs at each point.

        All envelopes must be from the same :class:`pycba.bridge.BridgeAnalysis` object.

        If the envelopes have a different number of analyses (due to differing vehicle
        lengths, for example), then only the reaction extreme are retained, and not
        the entire reaction history.

        Parameters
        ----------
        env : Envelopes
            A compatible :class:`pycba.results.Envelopes` object.

        Raises
        ------
        ValueError
            All envelopes must be for the same bridge.

        Returns
        -------
        None.
        """

        if self.npts != env.npts or self.nsup != env.nsup:
            raise ValueError("Cannot augment with an inconsistent envelope")

        # Track where envelope values will change BEFORE updating them
        vmax_update = env.Vmax > self.Vmax
        vmin_update = env.Vmin < self.Vmin
        mmax_update = env.Mmax > self.Mmax
        mmin_update = env.Mmin < self.Mmin

        self.Vmax = np.maximum(self.Vmax, env.Vmax)
        self.Vmin = np.minimum(self.Vmin, env.Vmin)
        self.Mmax = np.maximum(self.Mmax, env.Mmax)
        self.Mmin = np.minimum(self.Mmin, env.Mmin)

        # Update coincident values where the envelope changed
        self.Vco_Mmax = np.where(mmax_update, env.Vco_Mmax, self.Vco_Mmax)
        self.Vco_Mmin = np.where(mmin_update, env.Vco_Mmin, self.Vco_Mmin)
        self.Mco_Vmax = np.where(vmax_update, env.Mco_Vmax, self.Mco_Vmax)
        self.Mco_Vmin = np.where(vmin_update, env.Mco_Vmin, self.Mco_Vmin)

        self.Rmaxval = np.maximum(self.Rmaxval, env.Rmaxval)
        self.Rminval = np.minimum(self.Rminval, env.Rminval)

        if self.nres == env.nres:
            self.Rmax = np.maximum(self.Rmax, env.Rmax)
            self.Rmin = np.minimum(self.Rmin, env.Rmin)
        else:
            # Ensure no misleading results returned
            self.Rmax = np.zeros((self.nsup, self.nres))
            self.Rmin = np.zeros((self.nsup, self.nres))

    def sum(self, env: Envelopes):
        """
        Adds another compatible set of envelopes to this one element-wise. This is
        useful for superimposing load effects from different sources, e.g. a patterned
        UDL envelope with a moving vehicle envelope.

        All envelopes must be for the same beam geometry.

        If the envelopes have a different number of analyses (due to differing vehicle
        lengths, for example), then only the reaction extremes are retained, and not
        the entire reaction history.

        Parameters
        ----------
        env : Envelopes
            A compatible :class:`pycba.results.Envelopes` object.

        Raises
        ------
        ValueError
            All envelopes must be for the same beam geometry.

        Returns
        -------
        None.
        """

        if self.npts != env.npts or self.nsup != env.nsup:
            raise ValueError("Cannot sum with an inconsistent envelope")
        self.Vmax = np.add(self.Vmax, env.Vmax)
        self.Vmin = np.add(self.Vmin, env.Vmin)

        self.Mmax = np.add(self.Mmax, env.Mmax)
        self.Mmin = np.add(self.Mmin, env.Mmin)

        self.Rmaxval = np.add(self.Rmaxval, env.Rmaxval)
        self.Rminval = np.add(self.Rminval, env.Rminval)

        if self.nres == env.nres:
            self.Rmax = np.add(self.Rmax, env.Rmax)
            self.Rmin = np.add(self.Rmin, env.Rmin)
        else:
            # Ensure no misleading results returned
            self.Rmax = np.zeros((self.nsup, self.nres))
            self.Rmin = np.zeros((self.nsup, self.nres))

    def __or__(self, other: Envelopes) -> Envelopes:
        """
        Enclosing envelope of ``self`` and ``other`` (non-mutating).

        ``a | b`` is sugar for ``Envelopes.combine([a, b], mode="envelope")`` and
        returns a new :class:`Envelopes` taking the governing maxima/minima of the
        two operands. Neither operand is mutated.

        Note that this differs from :meth:`augment`, which mutates in place and
        returns ``None``.
        """

        return Envelopes.combine([self, other], mode="envelope")

    def __add__(self, other: Envelopes) -> Envelopes:
        """
        Superposition of ``self`` and ``other`` (non-mutating).

        ``a + b`` is sugar for ``Envelopes.combine([a, b], mode="sum")`` and
        returns a new :class:`Envelopes` with the two operands summed
        element-wise. Neither operand is mutated.

        Note that this differs from :meth:`sum`, which mutates in place and
        returns ``None``.
        """

        return Envelopes.combine([self, other], mode="sum")

    def _unique_x(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return the de-duplicated station coordinates and their indices."""

        return np.unique(self.x, return_index=True)

    def at(
        self,
        x: float,
        attrs: Tuple[str, ...] = ("Mmax", "Mmin", "Vmax", "Vmin"),
    ) -> Dict[str, float]:
        """
        Return envelope values at a global coordinate by interpolation.

        The station array ``self.x`` repeats span-boundary coordinates (each span
        contributes its own start and end), so this method de-duplicates the
        stations with :func:`numpy.unique` before interpolating. It replaces the
        manual ``idx = (np.abs(env.x - x)).argmin()`` lookup.

        Parameters
        ----------
        x : float
            Global coordinate measured from the left end of the beam.
        attrs : tuple of str, optional
            Envelope attribute names to evaluate. The default returns the moment
            and shear extremes.

        Returns
        -------
        dict
            Mapping from each requested attribute name to its interpolated value
            at ``x``.
        """

        unique_x, unique_index = self._unique_x()
        out: Dict[str, float] = {}
        for attr in attrs:
            values = np.asarray(getattr(self, attr))
            out[attr] = float(np.interp(float(x), unique_x, values[unique_index]))
        return out

    def to_dataframe(self, attrs: Tuple[str, ...] = ("Mmax", "Mmin", "Vmax", "Vmin")):
        """
        Return the envelopes as a :class:`pandas.DataFrame` with an ``x`` column
        and one column per requested envelope attribute (default the moment and
        shear extremes).  Requires :mod:`pandas`.
        """
        try:
            import pandas as pd
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError(
                "to_dataframe() requires pandas; install it with `pip install pandas`."
            ) from e
        data = {"x": self.x}
        for a in attrs:
            data[a] = np.asarray(getattr(self, a))
        return pd.DataFrame(data)

    def to_csv(
        self, path, attrs: Tuple[str, ...] = ("Mmax", "Mmin", "Vmax", "Vmin"), **kwargs
    ):
        """
        Write the envelopes (an ``x`` column plus each requested attribute) to a
        CSV file with :func:`numpy.savetxt` (no pandas needed).  Returns ``path``.
        """
        cols = [self.x] + [np.asarray(getattr(self, a)) for a in attrs]
        data = np.column_stack(cols)
        kwargs.setdefault("delimiter", ",")
        kwargs.setdefault("header", ",".join(["x", *attrs]))
        kwargs.setdefault("comments", "")
        np.savetxt(path, data, **kwargs)
        return path

    def per_span(self, attr: str = "Mmax", reduce: str = "auto") -> np.ndarray:
        """
        Split a station-indexed envelope array into per-span values.

        The station array concatenates each member's stations, so this method
        chunks the requested attribute using the per-member station counts read
        from ``self.vResults[0].vRes`` (each member's ``x`` length, i.e.
        ``npts + 3``) rather than a hard-coded constant. It replaces the manual
        ``env.Vmax[i * (n + 3):(i + 1) * (n + 3)]`` slicing.

        Parameters
        ----------
        attr : str, optional
            Envelope attribute name to split (default ``"Mmax"``).
        reduce : str, optional
            How to reduce each per-span chunk. ``"auto"`` (default) takes the
            maximum for ``*max`` attributes and the minimum for ``*min``
            attributes; ``"max"``/``"min"`` force the reduction; ``"none"``
            returns the list of raw chunks.

        Returns
        -------
        numpy.ndarray or list of numpy.ndarray
            One reduced value per span, or the list of raw chunks when
            ``reduce="none"``.

        Raises
        ------
        ValueError
            If ``reduce`` is not one of ``"auto"``, ``"max"``, ``"min"``,
            ``"none"``.
        """

        if reduce not in ("auto", "max", "min", "none"):
            raise ValueError("reduce must be 'auto', 'max', 'min', or 'none'.")

        values = np.asarray(getattr(self, attr))
        counts = [len(member.x) for member in self.vResults[0].vRes]

        chunks = []
        start = 0
        for count in counts:
            chunks.append(values[start : start + count])
            start += count

        if reduce == "none":
            return chunks

        if reduce == "auto":
            op = np.min if attr.endswith("min") else np.max
        else:
            op = np.max if reduce == "max" else np.min

        return np.array([op(chunk) for chunk in chunks])

    def plot(self, each=False, units=None, backend=None, **kwargs):
        """
        Plots the envelopes of bending and shear.

        Parameters
        ----------
        each : Boolean
            Wether or not to show each BMD and SFD in the enveloping. The default is False
        units : str or pycba.units.UnitSystem, optional
            Display unit system for the labels (see :func:`pycba.set_units`).
        backend : {"matplotlib", "plotly"}, optional
            Plotting backend; defaults to the global default (see
            :func:`pycba.set_backend`).  With ``"plotly"`` an interactive,
            hover-to-read envelope figure (a ``plotly.graph_objects.Figure``) is
            returned, with the max/min band shaded; ``each`` and ``**kwargs`` do
            not apply.
        **kwargs : Dict
            Matplotlib keyword arguments for plotting.

        Returns
        -------
        None.

        """
        from .units import resolve
        from .plotting import resolve_backend

        if self.nres < 1:
            raise ValueError("No results to display")
        if resolve_backend(backend) == "plotly":
            from .plotting import envelope_figure

            return envelope_figure(self, units=units)
        us = resolve(units)

        L = self.x[-1]

        kwargs.setdefault("figsize", (10, 6))
        fig, axs = plt.subplots(2, 1, sharex=True, **kwargs)

        ax = axs[0]
        ax.plot([0, L], [0, 0], "k", lw=2)
        ax.plot(self.x, self.Mmax, "r")
        ax.plot(self.x, self.Mmin, "b")
        ax.grid()
        ax.invert_yaxis()
        ax.set_ylabel(us.moment_axis)

        ax = axs[1]
        ax.plot([0, L], [0, 0], "k", lw=2)
        ax.plot(self.x, self.Vmax, "r")
        ax.plot(self.x, self.Vmin, "b")
        ax.grid()
        ax.set_ylabel(us.shear_axis)
        ax.set_xlabel(us.distance_axis)

        if each:
            for res in self.vResults:
                axs[0].plot(self.x, res.results.M, "r", lw=0.5)
                axs[1].plot(self.x, res.results.V, "b", lw=0.5)

        return fig, ax

    def plot_coincidents(self, units=None, show=True, figsize=(10, 6)):
        """
        Plot each load-effect envelope together with the **coincident** value
        of the other effect, grouped by which extreme drives them.

        For combined-action checks at a section you need not the extreme of one
        effect but the value of the *other* effect at the vehicle position that
        produced it.  Two panels share the distance axis, each with **dual
        y-axes** (so both quantities are solid lines on their own scale):

        * the **moment** panel — the moment envelope ``Mmax``/``Mmin`` (left
          axis) and the shear that coexists with those moment extremes,
          ``Vco_Mmax``/``Vco_Mmin`` (right axis);
        * the **shear** panel — the shear envelope ``Vmax``/``Vmin`` (left
          axis) and the moment that coexists with those shear extremes,
          ``Mco_Vmax``/``Mco_Vmin`` (right axis).

        Parameters
        ----------
        units : str or pycba.units.UnitSystem, optional
            Display unit system for the labels (see :func:`pycba.set_units`).
        show : bool
            Call ``matplotlib.pyplot.show()`` before returning (default True).
        figsize : tuple(float, float), optional
            Figure size in inches.

        Returns
        -------
        matplotlib.figure.Figure
        numpy.ndarray of matplotlib.axes.Axes
            The two primary (left-axis) panel axes; the coincident (right-axis)
            twins are reachable via ``fig.axes``.
        """
        from .units import resolve

        if self.nres < 1:
            raise ValueError("No results to display")
        us = resolve(units)
        L = self.x[-1]
        # max effects in red, min in blue; the primary envelope is the strong
        # shade and the coincident value the light shade of the same colour.
        c_max, c_min, c_comax, c_comin = (
            "tab:red",
            "tab:blue",
            "lightcoral",
            "lightskyblue",
        )

        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=figsize)

        # --- moment envelope (left) + coincident shear (right) ----------- #
        ax1.plot([0, L], [0, 0], "k", lw=0.8)
        h = [
            ax1.plot(self.x, self.Mmax, c_max, lw=1.8, label="Mmax")[0],
            ax1.plot(self.x, self.Mmin, c_min, lw=1.8, label="Mmin")[0],
        ]
        ax1.invert_yaxis()  # sagging-positive
        ax1.set_ylabel(us.moment_axis)
        ax1.grid()
        ax1c = ax1.twinx()
        h += [
            ax1c.plot(
                self.x, self.Vco_Mmax, c_comax, lw=1.2, label="V coincident @ Mmax"
            )[0],
            ax1c.plot(
                self.x, self.Vco_Mmin, c_comin, lw=1.2, label="V coincident @ Mmin"
            )[0],
        ]
        ax1c.set_ylabel("Coincident " + us.shear_axis)
        ax1.legend(handles=h, loc="best", fontsize=8)

        # --- shear envelope (left) + coincident moment (right) ----------- #
        ax2.plot([0, L], [0, 0], "k", lw=0.8)
        h = [
            ax2.plot(self.x, self.Vmax, c_max, lw=1.8, label="Vmax")[0],
            ax2.plot(self.x, self.Vmin, c_min, lw=1.8, label="Vmin")[0],
        ]
        ax2.set_ylabel(us.shear_axis)
        ax2.grid()
        ax2.set_xlabel(us.distance_axis)
        ax2c = ax2.twinx()
        h += [
            ax2c.plot(
                self.x, self.Mco_Vmax, c_comax, lw=1.2, label="M coincident @ Vmax"
            )[0],
            ax2c.plot(
                self.x, self.Mco_Vmin, c_comin, lw=1.2, label="M coincident @ Vmin"
            )[0],
        ]
        ax2c.invert_yaxis()  # sagging-positive moment on the right axis too
        ax2c.set_ylabel("Coincident " + us.moment_axis)
        ax2.legend(handles=h, loc="best", fontsize=8)

        if show:
            plt.show()
        return fig, np.array([ax1, ax2])
