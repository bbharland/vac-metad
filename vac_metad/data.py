"""Convenient handles for one simulation's extracted, learned, and projected data."""

import itertools
from pathlib import Path

import numpy as np
import mdtraj as md
from openmm import unit

# Project-specific imports — adjust these to match your package layout.
from .paths import DATA
from .param import SimulationParameters
from .DataHandles import DataHandles
from .grid2d import periodic_grid, periodic_index


def simulation_data(p, subdir=None, lagframes=1, mmap_mode=None):
    """Build a :class:`SimulationData` for ``basedir/subdir``.

    Parameters
    ----------
    p : SimulationParameters or Path or str
        Determines the base directory.  A ``SimulationParameters`` also supplies
        the ``frametime`` (time between saved frames); a bare path/string
        defaults the frametime to 1.

    subdir : None, int, or str
        - ``None``: use the base directory directly.
        - int ``n``: use the ``step_n`` subdirectory.
        - str: use the named subdirectory.

    lagframes : int
        Number of frames spanning one transition (one lag).  Together with the
        frametime this fixes the lag time ``tau = frametime * lagframes``; see
        :class:`SimulationData.__init__` for the full definition.

    mmap_mode : None or str
        If given (e.g. ``"r"``), ``.npy`` attributes such as ``features`` and
        ``dihedrals`` are memory-mapped rather than read fully into RAM.  See
        :class:`DataHandles`.

    Returns
    -------
    SimulationData
    """
    if isinstance(p, SimulationParameters):
        basedir = Path(p.working_dir)
        frametime = p.frametime.value_in_unit(unit.picosecond)
    elif isinstance(p, (str, Path)):
        basedir = Path(p) if Path(p).is_absolute() else DATA / p
        frametime = 1
    else:
        raise TypeError(f"Cannot build simulation_data from p of type {type(p).__name__}")

    if subdir is None:
        working_dir = basedir
    elif isinstance(subdir, str):
        working_dir = basedir / subdir
    elif isinstance(subdir, (int, np.integer)):
        working_dir = basedir / f"step_{subdir}"
    else:
        raise TypeError(f"Cannot handle subdir of type {type(subdir).__name__}")

    return SimulationData(working_dir, frametime, lagframes, mmap_mode=mmap_mode)


def simulation_data_test(working_dir, sd, labels):
    """Create and return a new SimulationData object at 'working_dir' for testing purposes.

    It will match variables from passed SimulationData object 'sd':
        * frametime, lagframes, lagtime  (kept mutually consistent)
        * items from list 'labels' will be symlinked
    """

    # create new working_dir and symlinked files
    working_dir.mkdir(parents=True, exist_ok=True)
    for label in labels:
        src = sd.files[label].resolve()
        dst = working_dir / src.name
        dst.unlink(missing_ok=True)
        dst.symlink_to(src)

    # create new SimulationData object and return it.  Copy the primal
    # frametime and lagframes; lagtime = frametime * lagframes then follows.
    sd2 = simulation_data(working_dir)
    sd2.frametime = sd.frametime
    sd2.lagframes = sd.lagframes
    sd2.lagtime = sd.lagtime
    return sd2


def gather_feature_data(p, num_steps, labels=("dihedrals", "features")):
    """Concatenate per-step ``.npy`` arrays into memmapped files in the base dir.

    Replaces the ``list.append`` + :func:`numpy.vstack` idiom, which holds every
    step in RAM and then briefly doubles that at the vstack call.  Instead, for
    each label the per-step ``step_i/<label>.npy`` arrays are streamed row-block
    by row-block into a single pre-sized ``<label>.npy`` in the base directory,
    so peak memory stays at roughly one step's worth regardless of *num_steps*.

    Two passes are made per label: the first reads only the ``.npy`` headers (via
    ``mmap_mode="r"``) to size the output, the second fills it.  Steps are opened
    one at a time so the file-descriptor count stays flat even for many steps.
    Ragged per-step row counts are supported; the row order matches
    ``vstack`` over ``step_0 .. step_{num_steps-1}`` so that a given row of
    ``dihedrals`` still lines up with the same row of ``features``.

    Parameters
    ----------
    p : SimulationParameters or Path or str
        Passed to :func:`simulation_data` to locate the base directory.
    num_steps : int
        Number of ``step_i`` subdirectories to concatenate (``i`` in
        ``0 .. num_steps - 1``).
    labels : sequence of str
        Which ``.npy`` data labels to concatenate.

    Returns
    -------
    SimulationData
        Handle to the base directory, with caches for *labels* dropped so the
        next access reads the freshly written files.
    """
    base = simulation_data(p)

    for label in labels:
        # -- pass 1: size the output from per-step headers only --------------
        total_rows, ncols, dtype = 0, None, None
        for i in range(num_steps):
            a = getattr(simulation_data(p, subdir=i, mmap_mode="r"), label)
            if a is None:
                raise FileNotFoundError(f"{label!r} missing in step_{i}")
            if ncols is None:
                ncols, dtype = a.shape[1], a.dtype
            elif a.shape[1] != ncols or a.dtype != dtype:
                raise ValueError(
                    f"step_{i} {label!r} has ({a.shape[1]}, {a.dtype}), "
                    f"expected ({ncols}, {dtype})"
                )
            total_rows += a.shape[0]
            del a  # release the memmap before opening the next step

        # -- pass 2: stream each step into the pre-sized output memmap --------
        out = np.lib.format.open_memmap(
            base.files[label], mode="w+", dtype=dtype, shape=(total_rows, ncols)
        )
        row = 0
        for i in range(num_steps):
            a = getattr(simulation_data(p, subdir=i, mmap_mode="r"), label)
            n = a.shape[0]
            out[row:row + n] = a  # copies one step's rows into the output
            row += n
            del a
        out.flush()
        del out

        base.reload(label)  # drop any stale cache for the rewritten file

    return base


class SimulationData(DataHandles):
    """Handles for one simulation's extracted, learned, and projected data.

    Typical sequence:
        1. Extract ``dihedrals`` and ``features`` from a trajectory
           (:meth:`save_feature_data`), usually from a ``.h5`` file.
        2. Train an SRV on the features, then save eigenfunctions/CVs
           (:meth:`save_eigen_data`).
        3. Project eigenfunctions onto a dihedral grid
           (:meth:`save_grid_data`).

    TODO: extend to an EnhancedSimulationData that also stores bias-potential
    values and frame weights — without adding those calculations here.
    """

    data_filenames = [
        "final_positions.pickle",
        # Extracted simulation data
        "dihedrals.npy",
        "features.npy",
        "solvent_features.npy",  # (n, 19) raw solvent features
        "features_solvent.npy",  # (n, 64) = 45 distances + 19 z-scored solvent
        "psi.npy",
        "cvs.npy",
        # SRV
        "vampnet.pickle",
        "srv.pickle",
        "srv_net.pt",
        "eigvals.npy",
        "timescales.npy",
        # Histograms for quick view of dataset
        "dihedrals_pdf.npz",
        "cvs_pdf.npz",
        # Data projected onto dihedral grids
        "theta_grid.npy",
        "feature_grid.npy",
        "psi_grid.npy",
        # MSM states
        "states.npy",
        "states_core.npy",
        # Enhanced sampling
        "weights.npy",
        "biases.npy"
    ]
    other_filenames = {
        "h5file": "traj.h5",
        "dcdfile": "traj.dcd",
        "xtcfile": "traj.xtc",
        "outfile": "traj.out",
    }

    def __init__(self, working_dir, frametime, lagframes, mmap_mode=None):
        """Handles for one simulation's data, plus its time vocabulary.

        This is the *single* place the three time quantities are tied together.
        Downstream code (SRV timescales, ACF integration) should read them from
        here rather than recomputing them.

        Time vocabulary
        ---------------
        frametime : float (or unit)
            The frame spacing, Delta t: the time between two successive *saved*
            frames of the trajectory.  This is the primal quantity -- it is a
            property of the data on disk, set by the OpenMM reporter interval.
            A float is assumed to be in ps.

        lagframes : int
            The lag expressed in frames -- the number of frames spanning one
            "transition" (one lag).  This is the analysis-side integer ``k`` in
            ``tau = k * frametime``; it is *not* a property of the trajectory,
            which is why it is supplied here and not in SimulationParameters.

        lagtime : float
            The lag time tau, the familiar object from the MSM / VAC / TICA
            literature: the time interval over which a transition is counted and
            over which the transfer operator / Koopman matrix is estimated.  It
            is assembled here, once, as

                tau = frametime * lagframes.                              (I)

            An eigenvalue lambda_i estimated at lag tau decays over one lag as

                lambda_i = exp(-tau / t_i),                              (II)

            so the implied (relaxation) timescale of eigenfunction i is

                t_i = -tau / ln(lambda_i)                              (III)

            (the literature writes ln|lambda_i|).  The lag that appears in
            (II)-(III) is tau, NOT the frame spacing: it must match the lag at
            which lambda_i was actually estimated (lagframes frames apart), which
            is exactly what (I) guarantees.  When ``lagframes == 1`` frame
            spacing and lag time coincide (tau == frametime) and the distinction
            is invisible -- but only then.

        mmap_mode : None or str
            Forwarded to :class:`DataHandles`; if given, ``.npy`` files are
            memory-mapped in that mode instead of read into RAM.
        """
        super().__init__(working_dir, mmap_mode=mmap_mode)
        self.frametime = frametime
        self.lagframes = lagframes
        self.lagtime = frametime * lagframes  # tau, assembled once (Eq. I)

    def __repr__(self):
        return (
            f"{type(self).__name__}(dir={self.working_dir.name!r}, "
            f"frametime={self.frametime} ps, lagframes={self.lagframes}, "
            f"lagtime={self.lagtime} ps)"
        )

    def save_feature_data(self, periodic=True, recalculate=False, pdbfile=None):
        """Compute and save ``dihedrals`` and ``features`` if missing.

        Writes (when absent, or when *recalculate* is True):

            dihedrals.npy : (num_frames, 2)
            features.npy  : (num_frames, num_features)

        The trajectory is only loaded if at least one file needs writing.  A
        ``.dcd`` file is used when *pdbfile* is given and the dcd exists;
        otherwise the ``.h5`` file is read.

        Parameters
        ----------
        periodic : bool
            Whether heavy-atom distances respect periodic boundaries.
        recalculate : bool
            Recompute and overwrite even if the files already exist.
        pdbfile : str, optional
            Topology for reading the ``.dcd`` trajectory.  If omitted, the
            ``.h5`` file is used instead.
        """
        need_dihedrals = recalculate or not self.files["dihedrals"].exists()
        need_features = recalculate or not self.files["features"].exists()
        if not (need_dihedrals or need_features):
            print("dihedrals and features already present in", self.working_dir)
            return

        traj = self._load_trajectory(pdbfile)

        if need_dihedrals:
            print("writing", self.files["dihedrals"])
            dihedrals = np.hstack([md.compute_phi(traj)[1], md.compute_psi(traj)[1]])
            self._save_object("dihedrals", dihedrals)

        if need_features:
            print("writing", self.files["features"])
            features = self.heavy_atom_distances(traj, periodic=periodic)
            self._save_object("features", features)

    def _load_trajectory(self, pdbfile=None):
        """Load this simulation's trajectory, preferring dcd+pdb, then h5, then xtc+pdb."""
        if pdbfile and self.files["dcdfile"].exists():
            return md.load_dcd(self.files["dcdfile"], top=pdbfile)
        if self.files["h5file"].exists():
            return md.load(self.files["h5file"])
        if pdbfile and self.files["xtcfile"].exists():
            return md.load_xtc(self.files["xtcfile"], top=pdbfile)
        raise FileNotFoundError(
            "Need either an h5 file, a dcd file plus pdbfile, or an xtc file plus pdbfile"
        )

    @staticmethod
    def heavy_atom_distances(traj, periodic=True):
        """Pairwise distances between all heavy (non-water, non-H) atoms.

        Returns
        -------
        np.ndarray
            Shape ``(num_frames, num_pairs)``.  For alanine dipeptide this is
            the 45 heavy-atom-pair distances.
        """
        heavy_atoms = traj.topology.select("resname != HOH && type != H")
        atom_pairs = np.array(list(itertools.combinations(heavy_atoms, 2)))
        return md.compute_distances(traj, atom_pairs, periodic=periodic)

    def save_eigen_data(self, srv, features=None, num_cvs=2):
        """Transform and save SRV eigenfunction data for this simulation.

        Call once the SRV has been fitted.  The SRV is not intended to be used
        afterwards, since ``srv.srv_net()`` moves ``srv.net`` to the CPU (it is
        restored to ``srv.device`` before the objects are written).

        Parameters
        ----------
        srv : fitted SRV
        features : np.ndarray, optional
            Defaults to ``self.features``.
        num_cvs : int
            Number of leading eigenfunctions to keep as collective variables.
            Sets both the columns of ``cvs`` and the outputs of ``srv_net``.
            Pass ``p.num_cvs`` so the choice is made in one place.
        """
        if features is None:
            features = self.features
        psi = srv(features)

        labels_objects = {
            "srv": srv,
            "eigvals": srv.eigvals,
            "timescales": srv.timescales(),
            "psi": psi,
            "cvs": psi[:, :num_cvs],
            "srv_net": srv.srv_net(num_cvs=num_cvs),  # moves srv.net to the CPU
        }
        srv.net.to(device=srv.device)  # restore before pickling srv
        self.save_and_assign_objects(labels_objects)

    def save_grid_data(self, srv, num_points):
        """Project eigenfunctions onto a ``num_points`` dihedral grid.

        Call after :meth:`save_eigen_data` (or with an SRV whose ``net`` is on
        ``srv.device``, which :meth:`save_eigen_data` leaves it as).
        """
        theta_grid = periodic_grid(num_points)  # bin centers; edges on +/- pi

        feature_grid = feature_grid_over_dihedrals(
            self.features, self.dihedrals, theta_grid
        )
        psi_grid = psi_grid_from_feature_grid(feature_grid, srv)

        self.save_and_assign_objects(
            {
                "theta_grid": theta_grid,
                "feature_grid": feature_grid,
                "psi_grid": psi_grid,
            }
        )


def feature_grid_over_dihedrals(features, dihedrals, theta_grid):
    """Map one feature vector to each occupied dihedral grid point.

    ``theta_grid`` holds the bin centers from :func:`periodic_grid`.  Each cell
    stores the feature vector of the FIRST frame (in trajectory order) that
    falls in it -- a single sample, not an average over the cell.  Angles wrap,
    so phi = pi and phi = -pi land in the same cell.

    Returns
    -------
    np.ndarray
        Shape ``(num_points, num_points, num_features)``; grid points with no
        sampled frame are NaN.
    """
    num_points = len(theta_grid)
    i = periodic_index(dihedrals[:, 0], num_points)
    j = periodic_index(dihedrals[:, 1], num_points)

    # np.unique returns the index of the first occurrence of each cell, which
    # reproduces the "first frame wins" rule without a Python loop.
    cells, first = np.unique(i * num_points + j, return_index=True)

    feature_grid = np.full((num_points, num_points, features.shape[1]), np.nan)
    feature_grid[cells // num_points, cells % num_points] = features[first]
    return feature_grid


def psi_grid_from_feature_grid(feature_grid, srv):
    """Evaluate the SRV eigenfunctions across the occupied grid points.

    The network is applied once to all occupied points (rather than one point
    at a time), and the number of eigenfunctions is taken from the SRV output.

    Returns
    -------
    np.ndarray
        Shape ``(num_points, num_points, num_eigfuncs)``; empty grid points
        are NaN.
    """
    num_points = feature_grid.shape[0]
    filled = ~np.isnan(feature_grid[:, :, 0])  # (num_points, num_points)
    psi = np.asarray(srv(feature_grid[filled]))  # (num_filled, num_eigfuncs)

    psi_grid = np.full((num_points, num_points, psi.shape[1]), np.nan)
    psi_grid[filled] = psi
    return psi_grid
