"""
PyCBA - Continuous Beam Analysis - Influence Lines Module
"""
from typing import Optional, Union
import numpy as np
import matplotlib.pyplot as plt
from .analysis import BeamAnalysis


class InfluenceLines:
    """
    Creates influence lines for an arbitrary beam configuration using CBA
    """

    def __init__(
        self,
        L: np.ndarray,
        EI: Union[float, np.ndarray],
        R: np.ndarray,
        eletype: Optional[np.ndarray] = None,
    ):
        """
        Constructs an influence line object for a beam

        Parameters
        ----------
        L : np.ndarray
            A vector of span lengths.
        EI : Union[float, np.ndarray]
            A vector of member flexural rigidities.
        R : np.ndarray
            A vector describing the support conditions at each member end.
        eletype : Optional[np.ndarray]
            A vector of the member types. Defaults to a fixed-fixed element.

        Returns
        -------
        None.

        """
        self.ba = BeamAnalysis(L=L, EI=EI, R=R, eletype=eletype)
        self.L = self.ba.beam.length
        self.vResults = []
        self.pos = []

    def create_ils(self, step: Optional[float] = None, load_val: float = 1.0):
        """
        Creates the influence lines by moving a point load across the beam.
        The grid includes each node once. A load at an interior node acts on
        the left end of the member to its right. At the final node it acts on
        the right end of the last member.

        Parameters
        ----------
        step : Optional[float]
            Maximum distance between successive load positions. Defaults to the
            beam length divided by 100. A member of length ``L_i`` has
            ``n_i = max(1, ceil(L_i / step))`` equal intervals of length
            ``L_i / n_i``.
        load_val : float, optional
            The nominal value of the "unit load". The default is 1.0.

        Raises
        ------
        ValueError
            If the step is nonpositive or nonfinite, a load position is off
            the beam, or a static beam analysis fails.

        Returns
        -------
        None.
        """
        self.pos = []
        self.vResults = []

        if step is None:
            step = self.L / 100

        if not np.isfinite(step) or step <= 0:
            raise ValueError("Influence-line step must be positive and finite")

        lengths = np.asarray(self.ba.beam.mbr_lengths, dtype=float)
        # An exact decimal multiple can divide to one float above an integer.
        counts = np.maximum(1, np.ceil(np.nextafter(lengths / step, 0.0))).astype(int)
        uniform = np.all(np.abs(lengths - counts * step) <= np.spacing(lengths))

        positions = [0.0]
        start = 0.0
        for length, count in zip(self.ba.beam.mbr_lengths, counts):
            end = start + length
            if uniform:
                # Keep the original i * step rounding at shear discontinuities.
                indices = np.arange(len(positions), len(positions) + count, dtype=float)
                member_pos = indices * step
            else:
                member_pos = (
                    float(start) + np.linspace(0.0, float(length), count + 1)[1:]
                )
            member_pos[-1] = end
            positions.extend(member_pos)
            start = end

        results = []
        for pos in positions:
            ispan, pos_in_span = self.ba.beam.get_local_span_coords(pos)
            if ispan == -1:
                raise ValueError(f"Influence-line load position {pos} is off the beam")
            self.ba.set_loads([[ispan + 1, 2, load_val, pos_in_span, 0]])
            out = self.ba.analyze()
            if out != 0:
                raise ValueError("IL analysis did not succeed")
            results.append(self.ba.beam_results)

        self.pos = positions
        self.vResults = results

    def get_il(self, poi: float, load_effect: str) -> (np.ndarray, np.ndarray):
        """
        Returns the influence line at a point of interest for a load effect.

        Parameters
        ----------
        poi : float
            The position of interest in global coordinates along the length of the
            beam.
        load_effect : str
            A single character to identify the load effect of interest, currently
            one of:

                - **V**: shear force
                - **M**: bending moment
                - **R**: vertical reaction at a fully restrained support

            The vertical reaction nearest the `poi` is used. For moment reactions
            use a poi at or just beside the support.

        Returns
        -------
        (x,eta) : tuple(np.ndarray,np.ndarray)
            A tuple of the vectors of abcissa and influence ordinates.
        """
        if not self.vResults:
            self.create_ils()

        x = self.vResults[0].results.x
        npts = len(self.vResults)
        eta = np.zeros(npts)

        # Preparations for reaction ILs
        #
        # Get vector of the node locations
        node_locations = np.cumsum(np.insert(self.ba.beam.mbr_lengths, 0, 0))
        # Link the supported DOF to the index in the BeamAnalysis reactions vector
        idx_mask = np.zeros_like(self.ba._beam.restraints)
        idx_mask[np.where(np.array(self.ba._beam.restraints) == -1)] = np.arange(
            self.ba.beam.no_fixed_restraints
        )

        # Find the span containing the poi and the closest non-padding index
        # within that span. Padding indices (first/last per span) have M/V
        # forced to zero, so we must avoid them.
        ispan, _ = self.ba.beam.get_local_span_coords(poi)
        if ispan == -1:
            ispan = self.ba.beam.no_spans - 1
        span_x = self.vResults[0].vRes[ispan].x
        # Skip padding at indices 0 and -1; real data is at 1:-1
        idx_in_span = np.abs(span_x[1:-1] - poi).argmin() + 1

        if load_effect.upper() == "V":
            for i, res in enumerate(self.vResults):
                eta[i] = res.vRes[ispan].V[idx_in_span]

        elif load_effect.upper() == "R":
            #
            # Getting the correct reaction is tricky
            #
            # The indices of the supported DOFs wrt the node locations vector
            vert_sups_dof_idx = np.where(np.array(self.ba._beam.restraints)[::2] == -1)[
                0
            ]
            # The locations then of these supports
            vert_sups_locs = node_locations[vert_sups_dof_idx]
            # The index of the closest support
            closest_vert_sup_idx = np.abs(vert_sups_locs - poi).argmin()
            # And its value
            closest_vert_sup = vert_sups_locs[closest_vert_sup_idx]
            # And now the index of this support in the node locations vector
            vert_sup_node_idx = np.where(node_locations == closest_vert_sup)[0][0]
            # And hence its index in the overall DOFs vector
            vert_sup_dof_idx = 2 * vert_sup_node_idx
            # And finally the index of the support nearest the POI in the reactions vector
            vert_sup_idx = idx_mask[vert_sup_dof_idx]

            for i, res in enumerate(self.vResults):
                eta[i] = res.R[vert_sup_idx]

        elif load_effect.upper() == "MR":
            #
            # Follows the same logic for the vertical reaction
            #
            mt_sups_dof_idx = np.where(np.array(self.ba._beam.restraints)[1::2] == -1)[
                0
            ]
            mt_sups_locs = node_locations[mt_sups_dof_idx]
            closest_mt_sup_idx = np.abs(mt_sups_locs - poi).argmin()
            closest_mt_sup = mt_sups_locs[closest_mt_sup_idx]
            mt_sup_node_idx = np.where(node_locations == closest_mt_sup)[0][0]
            mt_sup_dof_idx = 2 * mt_sup_node_idx + 1
            mt_sup_idx = idx_mask[mt_sup_dof_idx]

            for i, res in enumerate(self.vResults):
                eta[i] = res.R[mt_sup_idx]

        else:
            for i, res in enumerate(self.vResults):
                eta[i] = res.vRes[ispan].M[idx_in_span]

        return (np.array(self.pos), eta)

    def plot_il(
        self, poi: float, load_effect: str, ax: Optional[plt.Axes] = None, units=None
    ):
        """
        Retrieves and plots the IL on either a supplied or new axes.

        Parameters
        ----------
        poi : float
            The position of interest in global coordinates along the length of the
            beam.
        load_effect : str
            A single character to identify the load effect of interest, currently
            one of:

                - **V**: shear force
                - **M**: bending moment
                - **R**: vertical reaction at a fully restrained support

            The vertical reaction nearest the `poi` is used. For moment reactions
            use a poi at or just beside the support.
        ax : Optional[plt.Axes]
            A user-supplied matplotlib Axes object; when None (default), one is
            created for the plot.
        units : str or pycba.units.UnitSystem, optional
            Display unit system for the distance axis (see :func:`pycba.set_units`).
        """
        from .units import resolve

        us = resolve(units)
        (x, y) = self.get_il(poi, load_effect)

        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 3.5))

        ax.plot([0, self.L], [0, 0], "k", lw=2)
        ax.plot(x, y, "r")
        ax.grid()
        ax.set_ylabel("Influence Ordinate")
        ax.set_xlabel(us.distance_axis)
        ax.set_title(f"IL for {load_effect} at {poi}")
        plt.tight_layout()
