"""Solvent features for solvated alanine dipeptide (ACE-ALA-NME in TIP3P).

Permutation-invariant solvent coordinates from the literature, computed per frame
from an MDTraj trajectory that still contains the waters. Every feature is a sum
over water molecules, so relabelling waters leaves it unchanged, and every
feature is a scalar built from distances, dot and cross products, so rigid
rotations and translations leave it unchanged too.

Feature families (see inbox/solvent-features/solvent-features-review.md):

    V_<site>    electrostatic potential of the water at a solute atom
                (Kawashima et al. 2025: V_ele(H18), the NME amide H)
    Epar_<bond> water electric field at a bond's end atom, projected on the bond
    torque_MD   torque about the ACE C - ALA N peptide bond (the axis of the
                theta = O-C-N-CA dihedral) from the water's electrostatic
                force on the NME amide H (Ma & Dinner 2005, as described by
                Escobedo et al.; the paper's own definition is unverified)
    torque_phi, torque_psi
                the same force on the NME amide H, as torques about the phi
                axis (ALA N - CA) and the psi axis (ALA CA - C): a hedge in
                case the Ma-Dinner axis is read wrongly, and the natural
                versions for the phi flip
    n_<site>    number of hydrogen-bonded waters at a backbone donor/acceptor

Units: nm, e, kJ/mol. V in kJ/mol/e, E in kJ/mol/nm/e, torque in kJ/mol.

Electrostatics use a group (whole-water) cutoff on the water O distance with a
quintic taper between r_on and r_off. This keeps every feature continuous in
time: a water crossing the cutoff fades out instead of jumping. r_off must be
below half the box edge (1.3 nm for Ben's 2.6 nm box).

Usage (streams one 1 ns segment at a time, ~1000 frames):

    import mdtraj as md
    feats = []
    for chunk in md.iterload(h5file, chunk=1000):
        X, names = solvent_features(chunk)
        feats.append(X)
"""

import numpy as np
import mdtraj as md

COULOMB = 138.935456  # kJ mol^-1 nm e^-2
TIP3P_Q = (-0.834, 0.417, 0.417)  # O, H1, H2

# (residue name, atom name) of the backbone polar atoms.
SITES = {
    "ACE_C": ("ACE", "C"),
    "ACE_O": ("ACE", "O"),
    "ALA_N": ("ALA", "N"),
    "ALA_H": ("ALA", "H"),
    "ALA_C": ("ALA", "C"),
    "ALA_O": ("ALA", "O"),
    "NME_N": ("NME", "N"),
    "NME_H": ("NME", "H"),
}
# bond (from, to) whose end atom gets the projected field E . u(from->to)
BONDS = {
    "ALA_NH": ("ALA_N", "ALA_H"),
    "NME_NH": ("NME_N", "NME_H"),
    "ACE_CO": ("ACE_C", "ACE_O"),
    "ALA_CO": ("ALA_C", "ALA_O"),
}
# torque on the NME amide H about the axis (from, to); "ALA_CA" is looked up separately
TORQUE_AXES = {
    "torque_MD": ("ACE_C", "ALA_N"),
    "torque_phi": ("ALA_N", "ALA_CA"),
    "torque_psi": ("ALA_CA", "ALA_C"),
}
DONORS = ("ALA_H", "NME_H")  # count water O near these
ACCEPTORS = ("ACE_O", "ALA_O")  # count water H near these

# column names of solvent_features(), in order
NAMES = (
    [f"V_{k}" for k in SITES]
    + [f"Epar_{b}" for b in BONDS]
    + list(TORQUE_AXES)
    + [f"n_{k}" for k in DONORS + ACCEPTORS]
)


def site_indices(top):
    """Atom index of each backbone site, by residue and atom name."""
    out = {}
    for key, (res, name) in SITES.items():
        sel = top.select(f"resname {res} and name {name}")
        if len(sel) != 1:
            raise ValueError(f"{key}: expected one atom, found {len(sel)}")
        out[key] = int(sel[0])
    return out


def water_indices(top):
    """(n_water, 3) array of O, H1, H2 indices, one row per water."""
    rows = []
    for res in top.residues:
        if res.is_water:
            names = {a.name: a.index for a in res.atoms}
            rows.append((names["O"], names["H1"], names["H2"]))
    return np.array(rows, dtype=int)


def taper(r, r_on, r_off):
    """1 below r_on, 0 above r_off, quintic smoothstep between (C2 continuous)."""
    x = np.clip((r - r_on) / (r_off - r_on), 0.0, 1.0)
    return 1.0 - x**3 * (10.0 - 15.0 * x + 6.0 * x**2)


def switch(r, r0, n=6, m=12):
    """Rational switching function (1 - (r/r0)^n) / (1 - (r/r0)^m)."""
    x = np.asarray(r, dtype=np.float64) / r0
    near = np.isclose(x, 1.0)
    xs = np.where(near, 2.0, x)          # placeholder, replaced below
    return np.where(near, n / m, (1.0 - xs**n) / (1.0 - xs**m))


def _site_to_water(traj, sites, waters):
    """Displacements from each site to each water atom.

    Returns d of shape (n_frames, n_sites, n_water, 3, 3): last-but-one axis is
    O, H1, H2. The O is minimum-imaged relative to the site and the H atoms are
    placed relative to their own O, so each water stays whole.
    """
    n_s, n_w = len(sites), len(waters)
    pairs = np.array([(s, o) for s in sites for o in waters[:, 0]])
    d_o = md.compute_displacements(traj, pairs, periodic=True)
    d_o = d_o.reshape(traj.n_frames, n_s, n_w, 3)
    oh = np.concatenate([waters[:, [0, 1]], waters[:, [0, 2]]])
    d_oh = md.compute_displacements(traj, oh, periodic=True)
    d_oh1, d_oh2 = d_oh[:, :n_w], d_oh[:, n_w:]
    return np.stack(
        [d_o, d_o + d_oh1[:, None], d_o + d_oh2[:, None]], axis=3
    )  # (F, S, W, 3 atoms, 3 xyz)


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def solvent_features(
    traj,
    r_on=0.9,
    r_off=1.2,
    r0_hbond=0.25,
    q_water=TIP3P_Q,
    q_nme_h=0.2719,
):
    """Solvent features for every frame of *traj*.

    Parameters
    ----------
    traj : md.Trajectory with waters and periodic box.
    r_on, r_off : taper of the whole-water electrostatic cutoff (nm).
    r0_hbond : switching-function midpoint for H-bond counts (nm).
    q_water : charges of water O, H1, H2 (e).
    q_nme_h : charge of the NME amide H (e), only scales the torques.
        0.2719 is amber99sb; any constant is removed by standardisation.

    Returns
    -------
    X : (n_frames, n_features) float64
    names : list of str
    """
    top = traj.topology
    idx = site_indices(top)
    keys = list(SITES)
    sites = np.array([idx[k] for k in keys])
    waters = water_indices(top)

    d = _site_to_water(traj, sites, waters)  # vectors site -> water atom
    r = np.linalg.norm(d, axis=-1)  # (F, S, W, 3)
    q = np.asarray(q_water)[None, None, None, :]
    w = taper(r[..., 0], r_on, r_off)[..., None]  # whole-water weight

    V = COULOMB * np.sum(w * q / r, axis=(2, 3))  # (F, S)
    # field at the site: sum q (r_site - r_a)/|.|^3 = -sum q d/|d|^3
    E = -COULOMB * np.sum((w * q / r**3)[..., None] * d, axis=(2, 3))  # (F,S,3)

    X, names = [], []
    for j, k in enumerate(keys):
        X.append(V[:, j])
        names.append(f"V_{k}")

    for b, (a0, a1) in BONDS.items():
        pair = np.array([[idx[a0], idx[a1]]])
        u = _unit(md.compute_displacements(traj, pair, periodic=True)[:, 0])
        X.append(np.sum(E[:, keys.index(a1)] * u, axis=-1))
        names.append(f"Epar_{b}")

    # torques on the NME amide H: Gamma = e . (lever x F), lever from the axis start
    ax_idx = dict(idx, ALA_CA=int(top.select("resname ALA and name CA")[0]))
    force = q_nme_h * E[:, keys.index("NME_H")]
    for name, (a0, a1) in TORQUE_AXES.items():
        pairs = np.array([[ax_idx[a0], ax_idx[a1]], [ax_idx[a0], ax_idx["NME_H"]]])
        dd = md.compute_displacements(traj, pairs, periodic=True)
        axis, lever = _unit(dd[:, 0]), dd[:, 1]
        X.append(np.sum(axis * np.cross(lever, force), axis=-1))
        names.append(name)

    for k in DONORS:  # water O near peptide H
        X.append(np.sum(switch(r[:, keys.index(k), :, 0], r0_hbond), axis=1))
        names.append(f"n_{k}")
    for k in ACCEPTORS:  # water H near peptide O
        rr = r[:, keys.index(k), :, 1:]
        X.append(np.sum(switch(rr, r0_hbond), axis=(1, 2)))
        names.append(f"n_{k}")

    assert names == NAMES
    return np.column_stack(X), names
