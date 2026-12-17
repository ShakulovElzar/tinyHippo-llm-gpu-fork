#!/usr/bin/env python3
"""
bidirectional_replay_watson2025_scaled.py
==========================================
Bidirectional sequence replay — Watson et al. 2025 two-layer CA3 circuit.
Bio-plausible scaling for MareNostrum5 (or any MPI+OpenMP HPC cluster).

SCALE OPTIONS
=============
  --scale 1pct    (default)  Test/debug.  ~7.7k  neurons.  1 node,  <5 min.
  --scale 12pct              HPC dev.    ~93k   neurons. 16 nodes, ~25 min.
  --scale 100pct             Full rat.  ~781k   neurons. 256 nodes, ~3-5 h.

Reference neuron counts (Andersen et al. 2007, "The Hippocampus Book"):
  CA3 pyramidal total : ~330,000  (SUP 80% = 264k, DEEP 20% = 66k)
  CA3 interneurons    : ~33,000   (INT_SUP 75%, INT_DEEP 25%)
  CA1 pyramidal       : ~460,000
  CA1 basket          : ~14,000
  CA1 OLM             : ~9,000

CONNECTIVITY STRATEGY
======================
v2 KEY CHANGE: All large-population connections use NEST-native C++ rules
(fully MPI-parallel) instead of the Python bernoulli_connect() loop:

  fixed_indegree     — E<->I, Schaffer collaterals, CA1 local.
                       Each post neuron gets exactly K inputs from pre.
  pairwise_bernoulli — group-to-group sequence chain (small groups,
                       variable p; also handles p near 0 for D->S).

This eliminates the dominant serial bottleneck and makes the build phase
scale with MPI ranks rather than running in a single Python process.

Target in-degrees (scale-invariant, biologically motivated):
  Sequence chain (group-level, per neuron):
    fwd SUP: 20   bwd SUP: 5   local SUP: 15
    SUP->DEEP: 20  local DEEP: 8  fwd DEEP: 5  D->S: 1 (~0.18% Watson)
  Full-population (per post neuron):
    CA3 SUP->INT_SUP: 50    INT_SUP->SUP: 150
    CA3 DEEP->INT_DEEP: 20  INT_DEEP->DEEP: 80
    Cross-layer inh: 10     INT->INT: 30
    Schaffer SUP->CA1 PYR: 3000   DEEP->CA1 PYR: 1000
    Schaffer SUP->basket: 500     DEEP->basket: 200
    CA1: EE=5  EI=10  IE=50  OE=20

Usage
-----
  python bidirectional_replay_watson2025_scaled.py              # 1pct
  python bidirectional_replay_watson2025_scaled.py --scale 12pct
  python bidirectional_replay_watson2025_scaled.py --scale 100pct --no-figures
  mpirun -n 64 python bidirectional_replay_watson2025_scaled.py --scale 12pct

Requirements:  NEST >= 3.x, numpy, matplotlib, scipy (optional), tiny.py
"""

import argparse
import sys
import os
import time
import types
import warnings
from dataclasses import dataclass
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

_script_dir = os.path.dirname(os.path.abspath(__file__))
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

try:
    import h5py as _h5py_module
    _HDF5_AVAILABLE = True
except ImportError:
    _HDF5_AVAILABLE = False

try:
    from mpi4py import MPI as _MPI
    _MPI_AVAILABLE = True
except ImportError:
    _MPI_AVAILABLE = False

import simbackend as sim


# ============================================================================
# MPI helpers
# ============================================================================

def _mpi_rank() -> int:
    """Return this process's MPI rank (0 if not running under MPI).

    Prefers mpi4py over nest.GetKernelStatus() because NEST may be built
    without MPI support, in which case every srun task reports rank=0 and
    all tasks race to write the same HDF5 file.
    """
    if _MPI_AVAILABLE:
        return _MPI.COMM_WORLD.Get_rank()
    ks = sim.GetKernelStatus()
    return int(ks.get("rank", ks.get("process_id", 0)))


def _mpi_size() -> int:
    """Return total number of MPI ranks (1 if not running under MPI).

    Prefers mpi4py for the same reason as _mpi_rank().
    """
    if _MPI_AVAILABLE:
        return _MPI.COMM_WORLD.Get_size()
    ks = sim.GetKernelStatus()
    return int(ks.get("total_num_processes",
               ks.get("num_processes",
               ks.get("mpi_num_processes", 1))))


def _gather_spikes(local_t: np.ndarray, local_s: np.ndarray):
    """
    Gather spike arrays from all MPI ranks to rank 0, returned sorted by time.

    On rank 0  : returns (all_times, all_senders) merged and time-sorted.
    On rank > 0: returns (empty, empty) — caller must not use the result.

    Falls back gracefully when mpi4py is unavailable (single-rank case).
    """
    if _mpi_size() == 1:
        # Single rank: nothing to gather
        order = np.argsort(local_t, kind="stable")
        return local_t[order], local_s[order]

    if not _MPI_AVAILABLE:
        # Multi-rank MPI run but mpi4py not importable — warn once from rank 0
        if _mpi_rank() == 0:
            import warnings
            warnings.warn(
                "mpi4py is not installed.  HDF5 will contain only rank-0 spikes.\n"
                "Install mpi4py (e.g. pip install mpi4py) for complete data.",
                RuntimeWarning, stacklevel=3,
            )
        # Return local data on rank 0, empty on others — partial but not corrupt
        if _mpi_rank() == 0:
            order = np.argsort(local_t, kind="stable")
            return local_t[order], local_s[order]
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int32)

    comm = _MPI.COMM_WORLD
    comm.Barrier()                         # ensure all ranks finished Simulate()

    all_t = comm.gather(local_t, root=0)
    all_s = comm.gather(local_s, root=0)

    if comm.Get_rank() == 0:
        t_merged = np.concatenate(all_t).astype(np.float32)
        s_merged = np.concatenate(all_s).astype(np.int32)
        order    = np.argsort(t_merged, kind="stable")
        return t_merged[order], s_merged[order]

    return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int32)
from tiny import (
    safe_set_seeds,
    maybe_make_theta_generators,
    make_swr_event_generators,
    set_rhythm_generator,
    rhythm_info,
)


# ============================================================================
# GRADUAL SCALE  (any integer percentage 1–100)
# ============================================================================

# Reference neuron counts at 100% (Andersen et al. 2007)
_REF_100PCT = dict(
    N_ca3_sup      = 264_000,
    N_ca3_deep     =  66_000,
    N_ca3_int_sup  =  24_000,
    N_ca3_int_deep =   8_000,
    N_ca1_pyr      = 460_000,
    N_ca1_basket   =  14_000,
    N_ca1_olm      =   9_000,
)

# Reference counts for cortical modules (kept separate so gradual-scale
# hippocampal calculations are unaffected when --ec-lii is not requested).
_REF_CORTEX = dict(
    N_ec_lii = 100_000,   # EC layer II/III stellate cells (direct CA1 recipient)
)

# Reference counts for the dentate gyrus (Phase 6.2, --dg). Kept separate for
# the same reason as _REF_CORTEX: hippocampal (CA3/CA1) gradual-scale maths is
# untouched when --dg is not requested. Andersen et al. 2007, "The Hippocampus
# Book", rat:
#   granule cells    ~1,200,000  (the input/pattern-separation stage)
#   mossy cells         ~30,000  (hilar; split into low/high threshold per
#                                 Kassab & Alexandre 2018 — see the confirmed
#                                 f-I calibration, nest_dg_ca3_fi_calibration.py)
#   DG basket/HIPP      ~10,000  (feedback inhibition -> sparse coding)
_REF_DG = dict(
    N_dg_gc       = 1_200_000,
    N_dg_mc_low   =    15_000,   # 50% of ~30k mossy cells
    N_dg_mc_high  =    15_000,   # 50%
    N_dg_basket   =    10_000,
)


def _round_to_multiple(n: float, m: int) -> int:
    """Round n to the nearest multiple of m, minimum m."""
    return max(m, int(round(n / m)) * m)


def build_scale_config(pct: int, n_groups_override: "int | None" = None) -> dict:
    """
    Build a scale configuration for any integer percentage 1–100.

    n_seq_groups scales as max(10, round(10 * sqrt(pct))):
      1% → 10 groups,  4% → 20,  25% → 50,  100% → 100
    This keeps groups-per-population in a biologically sensible range
    (~130–2640 CA3 SUP neurons per group) regardless of scale.

    All neuron counts are rounded to the nearest multiple of n_seq_groups
    so that N % n_seq_groups == 0 is always satisfied.

    Suggested CPUs (single-node OpenMP):
      total_N <   20k → 8   threads
      total_N <  100k → 16  threads
      total_N <  300k → 28  threads
      total_N >= 300k → 50  threads  (full node)
    """
    pct = int(pct)
    if not 1 <= pct <= 100:
        raise ValueError(f"--scale must be an integer 1–100, got {pct}")

    f = pct / 100.0  # linear scaling factor

    # n_seq_groups: sub-linear so small runs still have meaningful sequences
    n_groups = max(10, round(10 * pct ** 0.5))
    if n_groups_override is not None:
        n_groups = int(n_groups_override)

    cfg = {"label": f"{pct}% scale", "n_seq_groups": n_groups}
    for key, ref in _REF_100PCT.items():
        cfg[key] = _round_to_multiple(ref * f, n_groups)

    total_N = sum(cfg[k] for k in _REF_100PCT)
    if   total_N <  20_000:  cfg["n_threads_default"] = 8
    elif total_N < 100_000:  cfg["n_threads_default"] = 16
    elif total_N < 300_000:  cfg["n_threads_default"] = 28
    else:                    cfg["n_threads_default"] = 50

    return cfg


# ============================================================================
# TARGET IN-DEGREES  (biologically motivated; scale-invariant)
# p = min(1.0, K / N_pre)   for pairwise_bernoulli
# K = min(K, N_pre)          for fixed_indegree
# ============================================================================

TARGET_INDEGREE = {
    # Sequence chain (group-level, per post neuron)
    "seq_fwd"              :    20,
    "seq_bwd"              :     5,
    "sup_local"            :    15,
    "sup_to_deep"          :    20,
    "deep_local"           :     8,
    "deep_fwd"             :     5,
    "deep_to_sup"          :     1,   # D->S near-absent (Watson ~0.18%)
    # CA3 E<->I (full population)
    "ca3_EI_sup"           :    50,
    "ca3_EI_deep"          :    20,
    "ca3_IE_sup"           :   150,
    "ca3_IE_deep"          :    80,
    "ca3_IE_cross"         :    10,
    "ca3_II"               :    30,
    # Schaffer collaterals (Ishizuka et al. 1990)
    "schaffer_sup_pyr"     : 3_000,
    "schaffer_deep_pyr"    : 1_000,
    "schaffer_sup_basket"  :   500,
    "schaffer_deep_basket" :   200,
    # CA1 local
    "ca1_EE"               :     5,
    "ca1_EI"               :    10,
    "ca1_IE"               :    50,
    "ca1_OE"               :    20,
    # Cortical projections (phase 1+)
    "ca1_ec_lii"           :   500,   # CA1 PYR -> EC LII (Naber et al. 2001)
    # Dentate gyrus (Phase 6.2, --dg). Scale-invariant in-degrees.
    "dg_gc_basket"         :    50,   # GC -> DG basket  (E->I, recruits inhibition)
    "dg_basket_gc"         :   140,   # DG basket -> GC  (I->E, feedback -> sparse)
    "dg_gc_mc"             :    30,   # GC -> mossy cell (mossy collaterals in hilus)
    "dg_mc_gc"             :     8,   # mossy cell -> GC (associational back-projection)
    "dg_mc_basket"         :    20,   # mossy cell -> DG basket (drives feedback inh)
    # Mossy fibre DG -> CA3: the "detonator" synapse. Each CA3 pyramidal cell
    # receives very FEW mossy-fibre inputs (~15-50 in rat; Acsady et al. 1998,
    # Henze et al. 2002) but each is disproportionately powerful. Low in-degree,
    # high weight -- the opposite of the dense Schaffer collaterals.
    "dg_mf_ca3_sup"        :    15,   # GC -> CA3 SUP  (primary MF target)
    "dg_mf_ca3_deep"       :     8,   # GC -> CA3 DEEP (weaker; SUP is main target)
    # Perforant path EC LII -> DG granule cells. This is the projection that
    # CLOSES the EC->DG->CA3->CA1->EC loop; without it DG is driven by a Poisson
    # stand-in and the "loop" is open at its entry point. Rat granule cells
    # receive ~4,000 PP synapses each (Andersen 2007); the scale-invariant
    # in-degree here is the usual reduced-model surrogate.
    # NOTE this closes a POSITIVE-FEEDBACK loop, so its gain must stay well
    # below unity. At K=100 w=1.2 the loop ran away (CA3 7.8 -> 73 Hz, granule
    # cells 100% active, pattern separation destroyed). See w_ec_dg/pp_residual.
    "ec_dg_pp"             :    50,   # EC LII -> GC
}


def K(key, n_pre):
    """Indegree clamped to pre-population size (for fixed_indegree)."""
    return min(TARGET_INDEGREE[key], int(n_pre))


def p(key, n_pre):
    """Probability achieving target indegree from n_pre (for pairwise_bernoulli)."""
    return min(1.0, TARGET_INDEGREE[key] / max(n_pre, 1))


# ============================================================================
# NEST helpers
# ============================================================================

def _to_nc(x):
    if isinstance(x, sim.NodeCollection):
        return x
    if isinstance(x, (int, np.integer)):
        return sim.NodeCollection([int(x)])
    return sim.NodeCollection([int(i) for i in x])


_NEST_MAX_LCID = 134_217_726          # 2^27 - 2: hard NEST per-VP per-synapse limit
_conn_count_per_vp: dict = {}         # cumulative static_synapse connections per VP


def _preflight_conn_check(pre_size: int, post_size: int, indegree: int, label: str = "") -> None:
    """Raise an informative error before NEST does if adding this fixed_indegree
    connection would push the cumulative static_synapse count past NEST's limit."""
    ks  = sim.GetKernelStatus()
    thr = ks.get("local_num_threads", ks.get("num_threads", ks.get("threads", 1)))
    mpi = ks.get("total_num_processes",
                  ks.get("num_processes", ks.get("mpi_num_processes", 1)))
    n_vp = max(thr * mpi, 1)

    new_total   = post_size * indegree
    new_per_vp  = new_total / n_vp
    prev        = _conn_count_per_vp.get("static_synapse", 0.0)
    after       = prev + new_per_vp

    tag = f" [{label}]" if label else ""
    print(f"  [conn-check{tag}] +{new_per_vp:,.0f}/VP  cumul={after:,.0f}/VP  "
          f"limit={_NEST_MAX_LCID:,}  VPs={n_vp}  ({after/_NEST_MAX_LCID*100:.1f}%)")

    if after > _NEST_MAX_LCID:
        raise RuntimeError(
            f"\n[Too many connections — would exceed NEST limit BEFORE calling Connect]\n"
            f"  Connection{tag}: {pre_size} pre × {post_size} post, indegree={indegree}\n"
            f"  This call adds ~{new_per_vp:,.0f} synapses/VP to static_synapse.\n"
            f"  Cumulative after this call: {after:,.0f}/VP  (limit {_NEST_MAX_LCID:,})\n"
            f"  Current VPs: {mpi} MPI × {thr} threads = {n_vp}\n\n"
            f"  Fixes:\n"
            f"   1) Increase MPI ranks: add --ntasks-per-node=2 (doubles VPs per node)\n"
            f"   2) Verify NEST actually accepted local_num_threads={thr} (check VP printout above)\n"
            f"   3) Reduce INDEGREES['schaffer_sup_pyr'/'schaffer_deep_pyr'] until sum < "
            f"{int(_NEST_MAX_LCID * n_vp / post_size):,}\n"
        )
    _conn_count_per_vp["static_synapse"] = after


def jittered_delay(base, jitter, lo=0.5):
    """Per-synapse delay: scalar when jitter<=0, else uniform(base-j, base+j).

    Axonal conduction delays are heterogeneous in reality, and the homogeneity
    here is load-bearing: with one delay per projection every downstream neuron
    integrates its inputs with ZERO temporal differentiation, so the timing
    structure that carries pattern identity in CA3 averages out at each hop
    (measured cell-level separation CA3 +0.143 -> CA1 +0.063 -> EC ~0).
    Heterogeneous delays make different post neurons sensitive to different
    input timings, which is the substrate a polychronous group needs
    (Izhikevich 2006).

    Applied only to FEEDFORWARD readout projections. The CA3 sequence chain
    keeps its scalar d_seq: that delay is tuned against the scaffold step and
    randomising it would break replay itself rather than test transmission.
    """
    if jitter is None or jitter <= 0:
        return float(base)
    return sim.random.uniform(min=max(lo, base - jitter), max=base + jitter)


# ============================================================================
# Global heterogeneity — every cell and every synapse is an individual
# ============================================================================
# Real neurons are not copies of one another. This model treated them as copies:
# within a population every cell shared identical a/b/c/d/I_e (only V_m varied,
# and that is a transient -- all cells relax to the same rest), and every
# synapse of a projection carried an identical weight and an identical delay.
#
# That homogeneity is the root of the synchrony ceiling in §13: K identical
# inputs arriving at one instant sum to exactly K*w, so the gain of any
# projection is capped by the postsynaptic threshold gap divided by K, rather
# than by anything biological. Spreading delays turns that instantaneous sum
# into a temporal integral, and spreading weights and cell excitability means
# the same input recruits a reproducible SUBSET rather than all-or-none.
_HET = {"w_cv": 0.0, "delay_cv": 0.0, "neuron_cv": 0.0, "wcomp": 1.0}


def set_heterogeneity(w_cv=0.0, delay_cv=0.0, neuron_cv=0.0, wcomp=1.0):
    """Set the model-wide defaults consulted by fixed_connect / het_params.

    wcomp scales every weight. Heterogeneity LOWERS effective gain: spreading
    arrival times reduces coincident summation, and because firing is a
    threshold nonlinearity, spreading input around a fixed mean moves the
    population mean rate DOWN rather than leaving it unchanged. The model's
    operating point was tuned with synchronous volleys, so switching it on
    without compensation drops CA1 PYR ~4x at cv 0.15 (4.05 -> 0.97 Hz) while
    interneurons barely move. --delay-jitter-wcomp already does this for the
    five jittered projections; this is the model-wide equivalent.
    """
    _HET["w_cv"] = float(w_cv or 0.0)
    _HET["delay_cv"] = float(delay_cv or 0.0)
    _HET["neuron_cv"] = float(neuron_cv or 0.0)
    _HET["wcomp"] = float(wcomp if wcomp else 1.0)
    if any(v for k, v in _HET.items() if k != "wcomp") or _HET["wcomp"] != 1.0:
        print(f"  [het] model-wide heterogeneity: weights cv={_HET['w_cv']}, "
              f"delays cv={_HET['delay_cv']}, neuron params cv={_HET['neuron_cv']}, "
              f"weight compensation x{_HET['wcomp']}")


def wcomp_w(weight):
    """Apply the excitatory compensation to an externally-driven weight.

    fixed_connect handles projection weights, but the Poisson drives -- the
    tonic CA3 excitation, the per-population background, the sharp-wave/ripple
    shaping -- are wired with a direct nest.Connect and so were never
    compensated. That is why CA3 SUP stayed pinned at ~4.5 Hz across wcomp
    1.5/2.0/3.0 while CA1, which is driven through fixed_connect Schaffer
    collaterals, did respond.

    Compensation must reach excitation onto PRINCIPAL cells only. Applying it
    to excitation onto interneurons -- whether an E->I projection or a Poisson
    drive aimed at a basket population -- amplifies the inhibitory side harder
    than the excitatory one, because interneurons sit closer to threshold.
    Measured when the drives were compensated indiscriminately: CA1 basket
    52.8 -> 99.5 Hz and CA1 PYR 4.05 -> 0.06 Hz at wcomp 2.5. Call sites
    targeting interneurons pass compensate=False.
    """
    w = float(weight)
    return w * _HET["wcomp"] if (w > 0 and _HET["wcomp"] != 1.0) else w


# Izhikevich parameters that may be spread per cell. a and d are strictly
# positive; b enters the fixed points as (5-b) so it is kept well away from 5;
# c is the reset potential. I_e shifts rheobase directly and is the persistent
# excitability knob (V_m heterogeneity is not -- it washes out at rest).
# A CV is only meaningful for a parameter with a true zero. a, b and d are
# rates/gains and scale relatively; c and I_e are voltages/currents whose zero
# point is arbitrary, so a relative CV is nonsense for them -- 30% of c = -65 mV
# is 19.5 mV, which drew cells with a reset potential ABOVE the -50 mV threshold
# and made them self-ignite (measured: interneurons 20 -> 48 Hz, CA1 PYR
# collapsing to 0.32 Hz, rho_rev failing at -0.309). Those get an absolute
# reference scale instead, multiplied by the same cv knob.
_HET_NEURON_KEYS = ("a", "b", "c", "d", "I_e")
# b is the BIFURCATION parameter: rheobase = (5-b)^2/0.16 - 140 - I_e goes
# NEGATIVE (the cell fires tonically with no input at all) once
# (5-b)^2 < 0.16*(140+I_e). At cv 0.30 a symmetric Gaussian around b=0.2 puts
# 13% of cells past that for I_e=0, and 39% for EC LV's I_e=3.0. Measured
# consequence at 12%: 25-30% of DG baskets ran at 38-189 Hz and clamped the
# granule population to 0.49% active against a 2-4% target. b therefore gets a
#
# The model deliberately places cells NEAR that bifurcation -- EC LV sits at
# b=0.2 with b_crit=0.217, a 1.0 pA rheobase -- so b cannot carry much spread.
# It gets B_CV_FACTOR of the global cv plus a hard ceiling just below b_crit,
# and populations already at or above that ceiling keep their calibrated b
# unchanged rather than being clipped down to it (clipping there would move the
# mean and undo the f-I calibration). Excitability heterogeneity is carried by
# I_e instead, which is monotone and has no bifurcation.
B_CV_FACTOR = 0.10
B_MARGIN = 0.02
_HET_SCALE = {"a": ("rel", None), "b": ("rel", None), "d": ("rel", None),
              "c": ("abs", 5.0),      # cv 0.3 -> 1.5 mV spread of reset
              "I_e": ("abs", 3.0)}    # cv 0.3 -> 0.9 pA spread of drive
# c stays clear of the ~-50 mV threshold: a cell must not reset above it.
_HET_CLIP = {"a": (1e-3, 1.0), "b": (0.01, 4.5), "c": (-80.0, -55.0),
             "d": (0.05, 30.0), "I_e": (None, None)}


def het_params(params, n, rng, cv=None):
    """Expand a scalar Izhikevich param dict into per-cell distributions.

    Keeps the calibrated value as the MEAN, so f-I calibration (e.g. the
    MC_HIGH/MC_LOW 4.97x rheobase ratio) is preserved in expectation while the
    cells stop being copies of one another.
    """
    cv = _HET["neuron_cv"] if cv is None else float(cv)
    if cv <= 0 or n <= 0:
        return dict(params)
    out = dict(params)
    for k in _HET_NEURON_KEYS:
        if k not in out:
            continue
        if not isinstance(out[k], (int, float)):
            continue            # already per-cell (e.g. I_e set explicitly)
        base = float(out[k])
        mode, ref = _HET_SCALE.get(k, ("rel", None))
        if mode == "rel":
            if base == 0.0:
                continue        # nothing to scale relatively
            sd = abs(base) * cv
        else:
            sd = float(ref) * cv    # absolute: applies even when base is 0
        if sd <= 0:
            continue
        vals = rng.normal(base, sd, n)
        lo, hi = _HET_CLIP.get(k, (None, None))
        if k == "b":
            # keep every cell on the quiescent side of the saddle-node
            _ie = params.get("I_e", 0.0)
            _ie = float(np.mean(_ie)) if not isinstance(_ie, (int, float)) else float(_ie)
            b_crit = 5.0 - np.sqrt(max(0.16 * (140.0 + _ie), 0.0))
            cap = b_crit - B_MARGIN
            if base >= cap:
                continue        # already at the edge by design: leave it alone
            vals = rng.normal(base, sd * B_CV_FACTOR, n)
            hi = cap if hi is None else min(hi, cap)
        if lo is not None or hi is not None:
            vals = np.clip(vals, lo if lo is not None else -np.inf,
                           hi if hi is not None else np.inf)
        out[k] = vals.tolist()
    return out


_CORTEX_SEED = None   # --cortex-seed (WORKLOG 67)


def cortex_rng(base, stream=0):
    """RNG for EC LII / EC LV / mPFC cell draws. Default: the fixed `base` seed, so the cells are the
    same in every run (and a and I_e share one draw). --cortex-seed S: cells differ with S and each
    stream is independent."""
    return np.random.default_rng(base if _CORTEX_SEED is None else [_CORTEX_SEED, base, stream])


def jittered_weight(base, cv):
    """Per-synapse weight: scalar when cv<=0, else normal(base, |base|*cv).

    Sign is preserved by clipping at 5% of base -- a Gaussian around a small
    weight will otherwise cross zero and silently turn inhibitory synapses
    excitatory (the failure already seen once in the mPFC recurrent hook).

    Why this matters: with a scalar weight every one of a cell's K inputs is
    identical, so the only thing distinguishing two postsynaptic cells is which
    presynaptic cells they happened to draw. Combined with a scalar delay that
    makes the whole volley land at one instant with one amplitude, which is the
    synchrony ceiling that caps K*w at the 20 mV granule gap.
    """
    if cv is None or cv <= 0:
        return float(base)
    b = float(base)
    sd = abs(b) * float(cv)
    par = sim.random.normal(mean=b, std=sd)
    return sim.math.max(par, 0.05 * b) if b > 0 else sim.math.min(par, 0.05 * b)


def fixed_connect(pre, post, indegree, weight, delay, w_cv=None,
                  compensate=True):
    """
    NEST native fixed_indegree — C++, fully MPI-parallel.
    Pre-flight checks cumulative static_synapse count vs NEST's 134M/VP limit.
    Each post neuron receives exactly `indegree` inputs drawn from pre.

    `weight` and `delay` may each be a scalar or a NEST parameter; w_cv>0 turns
    a scalar weight into normal(weight, |weight|*w_cv).
    """
    if w_cv is None:
        w_cv = _HET["w_cv"]
    # Compensation applies to EXCITATORY weights only. Scaling inhibition by
    # the same factor leaves E/I unchanged and merely raises loop gain, which
    # in this inhibition-dominated network suppresses the pyramids further:
    # measured at wcomp 1.5, ca1_basket held at 52.8 Hz (unmoved) while CA3 SUP
    # fell 4.54 -> 3.57 Hz. What heterogeneity costs is coincident EXCITATORY
    # summation, so that is what has to be restored.
    if compensate and isinstance(weight, (int, float)) and weight > 0:
        weight = wcomp_w(weight)
    # Global delay heterogeneity: a scalar delay becomes uniform(d+/-cv*d).
    if isinstance(delay, (int, float)) and _HET["delay_cv"] > 0:
        delay = jittered_delay(float(delay), float(delay) * _HET["delay_cv"])
    pre_nc  = _to_nc(pre)
    post_nc = _to_nc(post)
    _preflight_conn_check(
        pre_size  = len(pre_nc),
        post_size = len(post_nc),
        indegree  = int(indegree),
        label     = f"pre={len(pre_nc)} post={len(post_nc)} K={indegree}",
    )
    sim.Connect(
        pre_nc, post_nc,
        conn_spec={"rule": "fixed_indegree", "indegree": int(indegree)},
        # delay may be a scalar OR a NEST parameter (e.g. nest.random.uniform)
        # for per-synapse heterogeneity -- see jittered_delay().
        syn_spec={"weight": (jittered_weight(weight, w_cv)
                             if isinstance(weight, (int, float)) else weight),
                  "delay": float(delay) if isinstance(delay, (int, float)) else delay},
    )


def clustered_fixed_connect(pre, post, indegree, weight, delay, field_centers,
                             cluster_sigma, w_cv=None, compensate=True, seed=42):
    """Like fixed_connect, but each post neuron's `indegree` sources are drawn
    from a LOCAL neighbourhood of `pre` (ring distance, sigma=cluster_sigma)
    around that post neuron's own topographic location, instead of uniformly
    at random across all of `pre`.

    Post neurons are assigned a topographic centre by an even tiling of the
    ring by creation index (post[0] -> 0.0, post[-1] -> just under 1.0) -- an
    arbitrary but well-defined stand-in for a medial-lateral anatomical
    gradient, since `post` (e.g. DG granule cells) has no spatial coordinate
    of its own. `field_centers` gives each `pre` cell's own ring location
    (e.g. EC LII's assigned place-field centre) and must be in the same
    creation-index order as `pre`.

    Modelling assumption: axons that are close on this ring are more likely
    to synapse onto the same dendritic-tree neighbourhood -- the biological
    motivation for clustering, vs. today's uniform-random sampling. Verified
    to restore a real pattern-identity signal at the single-cell level (see
    RESULTS.md SS17): DG's mean ring-distance from the active pattern's
    centre drops from 0.273 (uniform K=50, worse than the 0.25 chance null)
    to 0.236 (clustered K=50, sigma=0.05) -- closer to EC LII's own 0.22 than
    either the uniform baseline or a naive K=1 fan-in cut (0.253) reached.

    One nest.Connect call per post neuron (all_to_all, indegree pre cells to
    1 post cell) -- ~7s for 12,000 post neurons at 1% scale; not vectorized
    further since indegree differs in identity (not just count) per neuron.
    """
    if w_cv is None:
        w_cv = _HET["w_cv"]
    if compensate and isinstance(weight, (int, float)) and weight > 0:
        weight = wcomp_w(weight)
    weight_param = (jittered_weight(weight, w_cv)
                    if isinstance(weight, (int, float)) else weight)

    pre_nc = _to_nc(pre)
    post_nc = _to_nc(post)
    pre_ids = np.array(pre_nc.tolist())
    post_ids = np.array(post_nc.tolist())
    n_pre, n_post = len(pre_ids), len(post_ids)
    field_centers = np.asarray(field_centers)
    post_center = (np.arange(n_post) / n_post) % 1.0
    rng = np.random.default_rng(seed + 97)

    for i in range(n_post):
        d = np.abs(field_centers - post_center[i])
        d = np.minimum(d, 1.0 - d)
        w = np.exp(-(d ** 2) / (2 * cluster_sigma ** 2))
        w = w / w.sum()
        chosen = rng.choice(n_pre, size=int(indegree), replace=False, p=w)
        src_nc = sim.NodeCollection(sorted(pre_ids[chosen].tolist()))
        tgt_nc = sim.NodeCollection([int(post_ids[i])])
        sim.Connect(src_nc, tgt_nc, conn_spec="all_to_all",
                     syn_spec={"weight": weight_param, "delay": delay})


def grouped_fixed_connect(pre, post, indegree, weight, delay, n_groups, group_frac,
                           w_cv=None, compensate=True, seed=42, pre_group_of=None,
                           post_group_of=None):
    """Like fixed_connect, but each post neuron's `indegree` sources are drawn
    with a bias toward ONE of `n_groups` contiguous blocks `pre` is
    partitioned into, instead of uniformly across all of `pre`.

    Built for Schaffer collaterals (CA3->CA1), where clustered_fixed_connect's
    continuous-ring approach doesn't apply: CA3's sequence groups are
    deliberately INTERLEAVED by neuron index (patterns = groups {p, p+P, ...}
    for stride P, see build_replay_network's docstring on `patterns`) so that
    nearby-index CA3 cells belong to DIFFERENT patterns by design -- clustering
    by index the way clustered_fixed_connect does for EC LII->GC would be
    close to meaningless here. Group membership (not index proximity) is
    where identity actually lives in CA3, so that is the axis this clusters
    on: `pre` group g = pre[g*len(pre)//n_groups : (g+1)*len(pre)//n_groups]
    (matching build_replay_network's own `sup_nc`/`deep_nc` slicing), and each
    post neuron is assigned a home group by creation index modulo n_groups
    (post[i] -> group i % n_groups) -- post has no group of its own (e.g. CA1
    PYR), so this just needs an arbitrary, well-defined, evenly-distributed
    assignment.

    `group_frac` in [0, 1]: expected fraction of a post neuron's `indegree`
    drawn from its home group specifically; the rest is drawn uniformly from
    the REST of `pre` (excluding the home group). 0 reproduces fixed_connect's
    uniform behaviour exactly (up to RNG draw); only meaningful when
    `indegree` is well under len(pre) -- at indegree==len(pre) (today's
    default, 100% dense Schaffer) every pre cell is included regardless of
    this bias, so group_frac has no effect (see --schaffer-k, which must be
    set below len(pre) for this to do anything).

    One nest.Connect call per post neuron (all_to_all), same cost profile as
    clustered_fixed_connect. The per-group "rest of pre" index array is
    precomputed ONCE per group (not per post neuron) to keep this
    O(n_groups x len(pre) + n_post x indegree) rather than O(n_post x len(pre)),
    which would be infeasible at CA1's population sizes (55,195 at 12% scale).

    `pre_group_of` (optional, int array of len(pre)): explicit group label per
    pre neuron, replacing the contiguous-block default. Used for CA1 -> EC LII,
    where the source (CA1 PYR) has no groups of its own and its "group" is the
    home group grouped_fixed_connect gave it as a Schaffer TARGET (index mod
    n_groups) -- so group g's identity can be followed one more hop.

    `post_group_of` (optional, int array of len(post)): explicit home group per
    post neuron, replacing index mod n_groups. Used when the target has groups
    of its own (CA3: contiguous blocks) or labels set by place fields (EC LII
    under --pattern-source ec-lii, see ec_lii_group_labels).
    """
    if w_cv is None:
        w_cv = _HET["w_cv"]
    if compensate and isinstance(weight, (int, float)) and weight > 0:
        weight = wcomp_w(weight)
    weight_param = (jittered_weight(weight, w_cv)
                    if isinstance(weight, (int, float)) else weight)

    pre_nc = _to_nc(pre)
    post_nc = _to_nc(post)
    pre_ids = np.array(pre_nc.tolist())
    post_ids = np.array(post_nc.tolist())
    n_pre, n_post = len(pre_ids), len(post_ids)
    group_size = n_pre // n_groups
    rng = np.random.default_rng(seed + 151)

    # Precompute each group's own index set and its complement, once.
    all_idx = np.arange(n_pre)
    if pre_group_of is None:
        pre_group_of = np.minimum(all_idx // group_size, n_groups - 1)
    pre_group_of = np.asarray(pre_group_of)
    assert len(pre_group_of) == n_pre, "pre_group_of must label every pre neuron"
    home_sets = [all_idx[pre_group_of == g] for g in range(n_groups)]
    other_idx = [all_idx[pre_group_of != g] for g in range(n_groups)]

    post_home_group = (np.arange(n_post) % n_groups if post_group_of is None
                       else np.asarray(post_group_of))
    assert len(post_home_group) == n_post, "post_group_of must label every post neuron"
    k_home_target = int(round(indegree * group_frac))

    for i in range(n_post):
        home_idx = home_sets[post_home_group[i]]
        k_home = min(k_home_target, len(home_idx))
        k_other = min(int(indegree) - k_home, len(other_idx[post_home_group[i]]))
        chosen_home = (rng.choice(home_idx, size=k_home, replace=False)
                       if k_home > 0 else np.empty(0, dtype=int))
        chosen_other = (rng.choice(other_idx[post_home_group[i]], size=k_other, replace=False)
                        if k_other > 0 else np.empty(0, dtype=int))
        chosen = np.concatenate([chosen_home, chosen_other]).astype(int)
        src_nc = sim.NodeCollection(sorted(pre_ids[chosen].tolist()))
        tgt_nc = sim.NodeCollection([int(post_ids[i])])
        sim.Connect(src_nc, tgt_nc, conn_spec="all_to_all",
                     syn_spec={"weight": weight_param, "delay": delay})


def bernoulli_connect(pre, post, prob, weight, delay):
    """
    NEST native pairwise_bernoulli — C++, fully MPI-parallel.
    Used for group-to-group sequence wiring (small groups, variable p).
    """
    if prob <= 0.0:
        return
    sim.Connect(
        _to_nc(pre), _to_nc(post),
        conn_spec={"rule": "pairwise_bernoulli", "p": min(float(prob), 1.0)},
        syn_spec={"weight": float(weight), "delay": float(delay)},
    )


def conn_stats(label, n_pre, n_post, n_conn_expected):
    """
    Lightweight connectivity summary using expected synapse count.
    Does NOT call nest.GetConnections() — that does a serial Python-level
    scan over all synapses and takes hours on large populations.
    Counts are exact for fixed_indegree, approximate for pairwise_bernoulli.
    """
    density = n_conn_expected / (n_pre * n_post) if n_pre * n_post > 0 else 0.0
    print(f"  {label:32s}: ~{n_conn_expected:9,d} conns | density={density:.5f} | "
          f"out~{n_conn_expected/max(n_pre,1):.1f} | in~{n_conn_expected/max(n_post,1):.1f}")


def mean_rate(pop, spk, sim_ms):
    ev = sim.GetStatus(spk, "events")[0]
    return len(ev["senders"]) / (len(pop) * (sim_ms / 1000.0))


# ============================================================================
# sequence_connect_ca3_layered  (Watson et al. 2025 UPDATE-4)
# All group-to-group steps use NEST pairwise_bernoulli (C++, MPI-parallel).
# ============================================================================

def sequence_connect_ca3_layered(
    ca3_sup, ca3_deep, n_groups,
    p_sup_fwd,     w_sup_fwd,
    p_sup_bwd,     w_sup_bwd,
    p_sup_local,   w_sup_local,
    p_sup_to_deep, w_sup_to_deep,
    p_deep_local,  w_deep_local,
    p_deep_fwd,    w_deep_fwd,
    p_deep_to_sup, w_deep_to_sup,
    delay,
):
    """
    Wire CA3 SUP and DEEP with group-level connectivity using
    NEST-native pairwise_bernoulli (C++, MPI-parallel).

    Watson 2025 asymmetry: S->S ~3.64%  S->D ~3.03%  D->D ~2.25%  D->S ~0.18%
    Returns (sup_groups, deep_groups) as list[list[int]].
    """
    sup_ids  = list(ca3_sup.tolist())
    deep_ids = list(ca3_deep.tolist())
    n_sup    = len(sup_ids);  n_deep = len(deep_ids)

    assert n_sup  % n_groups == 0, f"N_ca3_sup ({n_sup}) not divisible by n_groups ({n_groups})"
    assert n_deep % n_groups == 0, f"N_ca3_deep ({n_deep}) not divisible by n_groups ({n_groups})"

    gs_sup  = n_sup  // n_groups
    gs_deep = n_deep // n_groups

    # Build NodeCollection slices once upfront
    sup_nc  = [sim.NodeCollection(sup_ids [k*gs_sup  : (k+1)*gs_sup ])
               for k in range(n_groups)]
    deep_nc = [sim.NodeCollection(deep_ids[k*gs_deep : (k+1)*gs_deep])
               for k in range(n_groups)]

    for k in range(n_groups):
        s = sup_nc[k];  d = deep_nc[k]

        # SUP local recurrence (Watson S->S ~3.64%)
        bernoulli_connect(s, s, p_sup_local, w_sup_local, delay)

        # SUP sequence chain (forward and backward for bidirectional replay)
        if k + 1 < n_groups:
            bernoulli_connect(s, sup_nc[k+1], p_sup_fwd, w_sup_fwd, delay)
        if k - 1 >= 0:
            bernoulli_connect(s, sup_nc[k-1], p_sup_bwd, w_sup_bwd, delay)

        # SUP->DEEP unidirectional (Watson S->D ~3.03%, NO D->S return)
        bernoulli_connect(s, d, p_sup_to_deep, w_sup_to_deep, delay)

        # DEEP local recurrence (Watson D->D ~2.25%)
        bernoulli_connect(d, d, p_deep_local, w_deep_local, delay)
        if k + 1 < n_groups:
            bernoulli_connect(d, deep_nc[k+1], p_deep_fwd, w_deep_fwd, delay)

        # DEEP->SUP near-absent (Watson D->S ~0.18% — critical asymmetry)
        bernoulli_connect(d, s, p_deep_to_sup, w_deep_to_sup, delay)

    # Return as plain int lists for triggers, stats, and plotting
    return ([list(g.tolist()) for g in sup_nc],
            [list(g.tolist()) for g in deep_nc])


# ============================================================================
# Replay trigger / scaffold
# ============================================================================

def make_replay_trigger(group_ids, trigger_start_ms, trigger_dur_ms=16.0,
                        trigger_rate=2600.0, weight=0.95, delay=1.0):
    ids  = [int(i) for i in group_ids]
    gens = sim.Create("poisson_generator", len(ids), params={
        "rate": float(trigger_rate),
        "start": float(trigger_start_ms),
        "stop":  float(trigger_start_ms + trigger_dur_ms),
    })
    sim.Connect(gens, sim.NodeCollection(ids), conn_spec="one_to_one",
                 syn_spec={"weight": float(weight), "delay": float(delay)})
    return gens


def make_staggered_replay_drive(seq_groups, swr_start_ms, direction="forward",
                                inter_step_ms=8.0, drive_dur_ms=10.0,
                                drive_rate=750.0, weight=0.55, delay=1.0):
    n     = len(seq_groups)
    order = list(range(n)) if direction == "forward" else list(range(n-1, -1, -1))
    all_gens = []
    for step, k in enumerate(order):
        # Round to 0.1 ms resolution — NEST BadProperty if not a multiple
        t0  = round(swr_start_ms + step * inter_step_ms, 1)
        ids = [int(i) for i in seq_groups[k]]
        gens = sim.Create("poisson_generator", len(ids), params={
            "rate": float(drive_rate), "start": float(t0),
            "stop": float(t0 + drive_dur_ms),
        })
        sim.Connect(gens, sim.NodeCollection(ids), conn_spec="one_to_one",
                     syn_spec={"weight": float(weight), "delay": float(delay)})
        all_gens.append(gens)
    return all_gens


# ---- Phase 7: encoding-direction pattern drive (place fields on a ring) ----
# The trigger/scaffold above inject pattern identity straight into CA3 SUP --
# the replay/consolidation direction (CA3 -> CA1 -> EC -> cortex), not the
# encoding direction (cortex -> EC -> DG -> CA3). These three functions give
# EC LII a pattern-specific drive instead, so CA3 only ever learns which
# pattern is active via the existing EC LII -> DG perforant path -> mossy
# fibre route, making CA3's (and DG's) assembly identity a CONSEQUENCE of
# DG's own separation ability rather than an externally-given label.
#
# Patterns are place-field-like tuning curves rather than disjoint groups:
# each EC LII cell gets a fixed random preferred location on a ring, and each
# pattern is a location on that same ring. Two patterns close together on the
# ring recruit overlapping cell sets (nearby fields respond to both); two far
# apart recruit disjoint sets. `sigma` (field width relative to the ring)
# is the tunable overlap knob -- this is the "overlapping but not fully
# random" input the DG selectivity question actually needs to be tested
# against (Leutgeb et al.-style pattern separation), rather than the fully
# disjoint CA3-group split used by the replay-direction trigger above.

def ec_lii_group_labels(n_cells, n_groups, n_patterns, field_centers=None):
    """Group label per EC LII cell, shared by every grouped EC LII projection.

    Without place fields (--pattern-source ca3): cell i -> group i % n_groups,
    the scheme used since RESULTS.md SS25. With place fields (--pattern-source
    ec-lii) the cell's PATTERN is fixed by its field: p = the pattern centre
    (p / n_patterns on the ring) nearest to its field centre. It is then given
    one of p's sequence groups (g with g % n_patterns == p, as in
    build_replay_network's `patterns`), cycling by cell index. Index-based labels
    in that mode would fight the place-field code that actually drives EC LII.
    """
    idx = np.arange(n_cells)
    if field_centers is None:
        return idx % n_groups
    centres = np.arange(n_patterns) / n_patterns
    d = np.abs(np.asarray(field_centers)[:, None] - centres[None, :])
    pat = np.argmin(np.minimum(d, 1.0 - d), axis=1)
    out = np.empty(n_cells, dtype=int)
    for p in range(n_patterns):
        groups_p = np.arange(p, n_groups, n_patterns)
        cells = np.flatnonzero(pat == p)
        out[cells] = groups_p[np.arange(len(cells)) % len(groups_p)]
    return out


def assign_place_fields(n_cells, rng):
    """Fixed random preferred location per cell on a ring of circumference 1."""
    return rng.uniform(0.0, 1.0, n_cells)


def place_field_gain(field_centers, pattern_center, sigma):
    """Per-cell tuning-curve gain in [0, 1] for one pattern location.

    Circular distance on the ring (circumference 1), Gaussian tuning curve.
    sigma is in the same ring units (e.g. 0.15 -> a field influences roughly
    the nearest 30-40% of the ring).
    """
    d = np.abs(field_centers - pattern_center)
    d = np.minimum(d, 1.0 - d)  # wrap around the ring
    return np.exp(-(d ** 2) / (2.0 * sigma ** 2))


def make_place_field_drive(population, field_centers, pattern_center, sigma,
                            t0_ms, dur_ms, base_rate, peak_rate,
                            weight, delay=1.0, mask=None, gain=None):
    """Per-cell poisson_generator batch, rate = base_rate + gain*peak_rate.

    Same mechanics as make_replay_trigger/make_staggered_replay_drive (fixed
    start/stop generators, one_to_one connect) -- just parameterized by the
    tuning-curve gain per cell instead of by group membership. base_rate/
    peak_rate need the same empirical bracketing every other DG/EC parameter
    in this model has needed; there is no principled a-priori value.
    """
    if gain is None:   # WORKLOG 83 (--ec-codes): a given gain per cell replaces the ring tuning curve
        gain = place_field_gain(field_centers, pattern_center, sigma)
    if mask is not None:            # WORKLOG 64: partial cue, only these cells get the pattern drive
        gain = gain * mask
    rates = base_rate + gain * peak_rate
    ids   = population.tolist() if hasattr(population, "tolist") else list(population)
    gens  = sim.Create("poisson_generator", len(ids), params={
        "start": float(t0_ms), "stop": float(t0_ms + dur_ms),
    })
    sim.SetStatus(gens, "rate", rates.tolist())
    sim.Connect(gens, sim.NodeCollection([int(i) for i in ids]),
                 conn_spec="one_to_one",
                 syn_spec={"weight": float(weight), "delay": float(delay)})
    return gens


# ============================================================================
# Network builder
# ============================================================================

def build_replay_network(
    # Population sizes
    N_ca3_sup=2_640, N_ca3_deep=660,
    N_ca3_int_sup=240, N_ca3_int_deep=80,
    N_ca1_pyr=4_600, N_ca1_basket=140, N_ca1_olm=90,
    # Sequence
    n_seq_groups=20,
    # SWR windows [ms]
    swr_fwd_start=300.0, swr_fwd_stop=420.0,
    swr_rev_start=600.0, swr_rev_stop=720.0,
    # SWR generator params
    swr_sharpwave_rate=280.0, swr_ripple_hz=180.0,
    swr_ripple_mean=1100.0,   swr_ripple_amp=850.0,
    # Replay trigger
    trigger_dur_ms=16.0, trigger_rate=2600.0, trigger_weight=0.95,
    # Staggered scaffold
    # scaffold_step_ms=None → auto: fit n_seq_groups steps inside 90% of SWR window
    # With 35 groups and 120 ms window: step = 120*0.90/35 ≈ 3.1 ms
    # Previous default of 8 ms gave 35×8=280 ms >> 120 ms → groups 15-34
    # never received scaffold, making the second half of each replay fail.
    scaffold_on=True, scaffold_step_ms=None,
    # trigger_on gates the two SWR replay triggers on group0/group[-1]. The
    # pattern-completion protocol turns them off (and the scaffold) so a partial
    # cue is the only stimulus, isolating recurrent completion from driven replay.
    trigger_on=True,
    # d_seq: axonal delay for the SEQUENCE CHAIN only (ms).
    # Must be > scaffold_step (≈2.9ms) to ensure the scaffold fires each
    # group BEFORE the recurrent cascade from the previous group arrives.
    # d_fast (1.5ms) is still used for E↔I, Schaffer, and CA1 local.
    d_seq=4.0,
    # Scaffold now DOMINANT: each group fires from scaffold alone.
    # 2000 Hz × 4 ms × 2.50 wt ≈ 20 mV net drive → suprathreshold
    # without needing cascade from the previous group.
    scaffold_rate=2000.0, scaffold_weight=2.50,
    scaffold_dur_ms=4.0,    # ms per group (was 10; shorter = sharper)
    # Background drive rates [Hz]
    # Watson UPDATE-2: SUP receives ~3.4x stronger DG/EC input than DEEP
    rate_ec_ca1_pyr=40.0,          # reduced 70→40 Hz: with Schaffer 8× reduced,
                                    # EC background can also be lower.  CA1 target: ~5 Hz.
                                    # At 200 Hz CA1 fired at 39.7 Hz (4× bio target),
                                    # causing every EC neuron to fire in every SWR
                                    # window → non-selective PRP → mass L-LTP at event 3.
    rate_dg_ca3_sup=820.0,  rate_dg_ca3_deep=220.0,
    rate_ec_ca3_sup=530.0,  rate_ec_ca3_deep=150.0,
    rate_ca3_drive_sup=400.0, rate_ca3_drive_deep=120.0,
    # CA3 tonic excitability, applied ONLY when suppress_dg_drive=True (real DG).
    # The Poisson DG proxy (rate_dg_ca3_sup=820 @ 3.0) had bundled in CA3's tonic
    # drive; removing it dropped CA3_SUP to 2.8 Hz, which collapsed CA1 below its
    # E/I threshold (0.2 Hz) and left EC/STC consolidation completely inert at
    # 12% (res/2026-08-02 Job C: 0 EC fired, 0 L-LTP). Biologically this tonic
    # floor is the EC LII direct perforant path + recurrent/neuromodulatory
    # background, NOT the mossy fibre (a sparse detonator). Heterogeneous rate,
    # like the old proxy, so CA3 firing stays structured (a flat drive
    # over-synchronises CA3 and starves CA1). At 600 Hz @ 3.0 (1% scale):
    # CA3_SUP ~7.5 Hz, CA1_PYR ~3.4 Hz, and consolidation runs again (EC fires,
    # L-LTP forms, weights grow). DEEP already sits ~8 Hz, so it gets none.
    # NOTE (1% caveat): forward replay + DG separation PASS at every tonic
    # tried; reverse replay is weak at 1% (10 groups, noise-dominated), but was
    # robust at 12% (rho_rev -0.54) -- the 12% Job C re-run is the acceptance
    # test for reverse replay AND consolidation together.
    ca3_tonic_rate_sup=600.0, ca3_tonic_rate_deep=0.0, ca3_tonic_weight=3.0,
    rate_drive_ca1_basket=820.0,
    rate_drive_ca3_int_sup=820.0, rate_drive_ca3_int_deep=820.0,
    # Theta
    theta_on=True, theta_hz=8.0, theta_mean=1100.0, theta_amp=1000.0,
    ca3_drive_scale=1.0,   # experiment: multiplies the constant Poisson inputs to CA3
    swr_bg_gain=None,      # experiment: SWR background in every epoch, rates x gain
    # Synaptic weights (mV; fixed across scales — synapse count scales instead)
    # w_seq_bwd raised 0.30→0.70: the backward chain must self-sustain reverse
    # replay until STDP asymmetry takes over.  w_fwd/w_bwd ≈ 2.1 still gives
    # a clear forward bias; STDP will sharpen it epoch-by-epoch (Frey & Morris).
    # w_seq_fwd: 1.50→0.60 — feedforward drive must be sub-threshold alone.
    # Combined with scaffold (now dominant), cascade cannot pre-empt it.
    # Ratio fwd/bwd = 0.60/0.50 = 1.2: barely forward-biased; STDP will
    # asymmetrically strengthen forward traces over epochs (Frey & Morris).
    # d_seq: separate delay for the sequence chain (MUST exceed scaffold_step
    # ≈2.9 ms so scaffold beats the cascade to each group).
    w_seq_fwd=0.60,  w_seq_bwd=0.50,  w_sup_local=0.90,
    # CA3 INT->SUP feedback-inhibition weight. Exposed (was hardcoded -2.0) so
    # the pattern-completion probe can rebalance E/I for its isolated build
    # without touching replay runs, which keep the -2.0 default.
    w_ca3_ie_sup=-2.0,
    w_sup_to_deep=1.30, w_deep_local=0.85, w_deep_fwd=0.70, w_deep_to_sup=0.20,
    # Schaffer collateral weights (mV per synapse)
    # Bio: single Schaffer EPSP ~0.1-0.3 mV (Andersen 2007).
    # Previous values (1.8/2.2) were 9-11× too high → CA1 fired at 296 Hz.
    # Reduced by 6× to bring CA1 into the 5-20 Hz biological range.
    # Schaffer weights: 8× reduction from 0.30→0.04 (biological: single
    # Schaffer EPSP ~0.1-0.3 mV; with K=3000 convergence the total drive
    # at 0.30 mV gave CA1 40 Hz — 8× bio target. At 0.04 mV:
    # 3000×8.4×0.04 + 1000×13.8×0.05 = 1,008+690 = 1,698 mV/s → ~5 Hz
    w_schaffer_sup_pyr=0.04,    w_schaffer_deep_pyr=0.05,
    w_schaffer_sup_basket=0.15, w_schaffer_deep_basket=0.18,
    # CA1 basket gets stronger Schaffer drive (0.15 vs 0.04) so fast-spiking
    # interneurons remain faster than pyramidal cells (bio: FS cells have
    # higher rheobase but still dominate at 30-80 Hz vs PYR 2-5 Hz in sleep)
    w_ca1_ie=-6.0,    # basket→PYR increased -3.5→-6.0: restore E/I balance
    w_ca1_ee=0.5,     # PYR→PYR (unchanged)
    w_ca1_ei=0.5,     # PYR→basket (unchanged)
    w_ca1_oe=-1.5,    # OLM→PYR (unchanged)
    # Parallel
    n_threads=8,
    seed_connect=42,  # RNG seed for V_m heterogeneity + connectivity
    # NEST kernel RNG (Poisson drive, connectivity draws, delay jitter).
    # Separate from seed_connect, which drives the numpy side (V_m spread,
    # DG wiring). Replication must vary BOTH or runs differ only partially.
    master_seed=20260111,
    # Multi-pattern replay. n_patterns > 1 partitions the CA3 sequence groups
    # into disjoint interleaved assemblies, one replayed per epoch, so that
    # downstream selectivity ("engram for A but not B") becomes measurable.
    # n_epochs/epoch_ms are needed here because SWR generators and scaffolds
    # carry ABSOLUTE times and must be created for every epoch.
    n_patterns=1, n_epochs=1, epoch_ms=1000.0,
    # Restrict replay to ONE pattern index while keeping the n_patterns
    # partition. Needed to ask whether the cortical trace is pattern-
    # SPECIFIC: train A-only and B-only on the SAME network (same seed, so
    # the same synapses exist) and compare the resulting weight changes.
    train_pattern=None,
    # Control (opt-in): each SWR drives the same number of CA3 SUP cells with
    # the same trigger/scaffold timing, but the cells are drawn at random
    # (new draw per epoch) instead of from the pattern's groups.
    random_replay=False,
    # WORKLOG 147 (opt-in): per pattern, CA3 SUP cell offsets ranked by how selectively the cell fired for that pattern in
    # a previous wake run. Sleep epochs drive these cells (at most as many as the groups hold) in place of the groups.
    replay_sets=None,
    replay_sets_deep=None,
    # Phase 7: where the pattern-defining external drive attaches.
    # "ca3" (default) is the original Watson-replay direction: the trigger/
    # scaffold below inject pattern identity straight into CA3 SUP, modelling
    # an SWR reactivating an already-encoded memory. "ec-lii" is the encoding
    # direction (sensory/cortex -> EC -> DG -> CA3): CA3 gets NO direct
    # injection at all here, and the pattern-specific place-field drive is
    # wired onto EC LII instead, in main(), after build_ec_lii() runs (EC LII
    # does not exist yet at this point in the build). patterns/epoch_pattern
    # are still computed and returned in both modes so that drive can reuse
    # the same epoch-to-pattern-index sequence.
    pattern_source="ca3",
    # Phase C: per-synapse delay jitter (ms) on the FEEDFORWARD readout
    # projections (Schaffer, and the cortical hops in the modules). 0 = the
    # original single-scalar delays. See jittered_delay().
    delay_jitter=0.0,
    # Weight compensation for the jittered projections. Spreading arrival
    # times reduces coincident summation, so jitter alone LOWERS downstream
    # rates (measured: EC LII -51%, mPFC -61%) and that drop confounds any
    # discrimination comparison. Scaling the jittered weights restores drive
    # so the two conditions can be compared at matched firing rates.
    delay_jitter_wcomp=1.0,
    # Schaffer in-degree override. The default (3000, clamped to the CA3 SUP
    # size) makes every CA1 cell sample essentially ALL of CA3 at small
    # scales -- density 1.0 at 1% -- so every CA1 cell sees the same input
    # and 12.1M synapses make a Python-side plasticity hook impractical.
    # Weights are scaled by K_default/K so mean CA1 drive is preserved.
    schaffer_k=None,
    # Static multiplier on the Schaffer weights ONLY. This is the control for
    # the Schaffer-STDP experiment: STDP raised cortical rates 28-68%, so a
    # static run at the same elevated Schaffer drive isolates 'did the
    # SELECTION of delay-matched paths matter' from 'did the drive go up'.
    # Using delay_jitter_wcomp for this would be wrong -- that also scales
    # CA1->EC and EC->mPFC, which STDP never touched.
    schaffer_w_scale=1.0,
    # WORKLOG 137 (opt-in, 1.0 = off): one multiplier on every CA3 -> CA3 weight of the sequence chain (write-mode test, wake-only runs).
    ca3_rec_scale=1.0,
    # WORKLOG 142 (opt-in, 1.0 = off): multipliers on CA3 -> CA1 basket (feedforward inhibition) and CA1 basket -> CA1 PYR weights.
    ca1_ff_scale=1.0,
    ca1_ie_scale=1.0,
    # WORKLOG 143 (opt-in): CA1 PYR -> basket in-degree (0 = default) and weight multiplier (feedback inhibition).
    ca1_ei_k=0,
    ca1_ei_scale=1.0,
    # Phase 12: >0 biases each CA1 PYR cell's (reduced, via schaffer_k) K
    # Schaffer sources toward ONE CA3 sequence group instead of sampling
    # uniformly -- see grouped_fixed_connect's docstring for why group
    # membership, not neuron index, is the right clustering axis here.
    # Only meaningful together with schaffer_k < the population size.
    schaffer_group_frac=0.0,
    # Phase 6.2: when a real DG circuit (--dg) drives CA3 via mossy fibres,
    # the Poisson DG proxy on CA3 SUP/DEEP is suppressed so drive is not
    # double-counted. The EC and background CA3 drives are kept -- they model
    # the direct perforant path and tonic background, distinct from DG input.
    suppress_dg_drive=False,
    swr_rev_on=True,   # WORKLOG 67: False = forward event only (--no-swr-rev)
    sleep_schedule=None,  # WORKLOG 103: pattern replayed in each sleep epoch (default: in turn)
    ca3_sleep_epochs=0,  # WORKLOG 68: with pattern_source="ec-lii", epochs < N get the CA3 trigger + scaffold
):
    """
    Build Watson 2025 two-layer CA1+CA3 replay network.

    v2: All connections use NEST-native fixed_indegree or pairwise_bernoulli
    (C++, MPI-parallel). The Python bernoulli_connect() serial loop is gone.
    """
    t0 = time.perf_counter()

    sim.ResetKernel()
    sim.SetKernelStatus({
        "resolution":        0.1,
        "local_num_threads": n_threads,
        "print_time":        True,
        "overwrite_files":   True,
    })

    # --- VP verification (critical: NEST may silently ignore local_num_threads) ---
    ks_post = sim.GetKernelStatus()
    actual_thr = ks_post.get("local_num_threads",
                  ks_post.get("num_threads", ks_post.get("threads", 1)))
    actual_mpi = ks_post.get("total_num_processes",
                  ks_post.get("num_processes",
                  ks_post.get("mpi_num_processes", 1)))
    n_vp_actual = actual_thr * actual_mpi
    print(f"  NEST kernel: {actual_mpi} MPI rank(s) × {actual_thr} thread(s) = {n_vp_actual} VP(s)")
    if actual_thr != n_threads:
        import warnings
        warnings.warn(
            f"[NEST thread mismatch] requested {n_threads} threads but NEST "
            f"accepted {actual_thr}. VPs={n_vp_actual}. "
            f"Connection limit may be hit if VPs < MPI_ranks × requested_threads.",
            RuntimeWarning, stacklevel=2,
        )

    safe_set_seeds(master_seed)

    try:
        available = list(sim.node_models())
    except AttributeError:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            available = list(sim.Models("nodes"))
    if "izhikevich" not in available:
        raise RuntimeError("NEST model 'izhikevich' not found.")

    # -------------------------------------------------------------------------
    # Izhikevich parameters (Watson et al. 2025, Fig 4H)
    # SUP: regular adapting  (rheobase ~128 pA, Rn ~240 MOhm, Vm -63.2 mV)
    # DEEP: intrinsic burst  (rheobase  ~77 pA, Rn ~261 MOhm, Vm -64.7 mV)
    # -------------------------------------------------------------------------
    ca3_sup_params  = dict(a=0.02, b=0.2,  c=-65.0, d=8.0, V_m=-63.2, U_m=-13.0,  I_e=0.0)
    ca3_deep_params = dict(a=0.02, b=0.2,  c=-55.0, d=4.0, V_m=-64.7, U_m=-13.0,  I_e=3.0)
    ca1_pyr_params  = dict(a=0.02, b=0.2,  c=-65.0, d=8.0, V_m=-65.0, U_m=-13.0,  I_e=0.0)
    basket_params   = dict(a=0.10, b=0.2,  c=-65.0, d=2.0, V_m=-65.0, U_m=-13.0,  I_e=0.0)
    olm_params      = dict(a=0.02, b=0.25, c=-65.0, d=2.0, V_m=-65.0, U_m=-16.25, I_e=0.0)

    # -------------------------------------------------------------------------
    # Populations — with Gaussian V_m heterogeneity
    # Neurons start at heterogeneous membrane potentials (σ=4–5 mV).
    # This creates Gaussian-distributed spike timing within each population:
    # near-threshold neurons fire first, sub-threshold ones fire later.
    # Critical for visible sequential replay and smooth burst envelopes.
    # -------------------------------------------------------------------------
    print("  Creating populations (with V_m heterogeneity)...")
    _rng_vm = np.random.default_rng(seed_connect + 1)  # reproducible

    CA1_PYR      = sim.Create("izhikevich", N_ca1_pyr,      params=het_params(ca1_pyr_params, N_ca1_pyr, _rng_vm))
    # CA1 PYR: σ=5 mV spread → Gaussian burst envelope (bio: ~15 mV cell-to-cell)
    sim.SetStatus(CA1_PYR, "V_m",
                   _rng_vm.normal(-65.0, 5.0, N_ca1_pyr).clip(-75,-55).tolist())

    CA1_BASKET   = sim.Create("izhikevich", N_ca1_basket,   params=het_params(basket_params, N_ca1_basket, _rng_vm))
    CA1_OLM      = sim.Create("izhikevich", N_ca1_olm,      params=het_params(olm_params, N_ca1_olm, _rng_vm))

    CA3_SUP      = sim.Create("izhikevich", N_ca3_sup,      params=het_params(ca3_sup_params, N_ca3_sup, _rng_vm))
    # CA3 SUP: σ=4 mV → spread within each group → smooth diagonal heatmap
    sim.SetStatus(CA3_SUP, "V_m",
                   _rng_vm.normal(-63.2, 4.0, N_ca3_sup).clip(-72,-54).tolist())

    CA3_DEEP     = sim.Create("izhikevich", N_ca3_deep,     params=het_params(ca3_deep_params, N_ca3_deep, _rng_vm))
    sim.SetStatus(CA3_DEEP, "V_m",
                   _rng_vm.normal(-64.7, 4.0, N_ca3_deep).clip(-72,-55).tolist())

    CA3_INT_SUP  = sim.Create("izhikevich", N_ca3_int_sup,  params=het_params(basket_params, N_ca3_int_sup, _rng_vm))
    CA3_INT_DEEP = sim.Create("izhikevich", N_ca3_int_deep, params=het_params(basket_params, N_ca3_int_deep, _rng_vm))

    # -------------------------------------------------------------------------
    # Background inputs (one_to_one Poisson — cheap, no bottleneck)
    # UPDATE-2: SUP receives ~3.4x stronger DG/EC drive than DEEP
    # -------------------------------------------------------------------------
    print("  Connecting background inputs...")
    d_fast = 1.5;  d_slow = 3.0

    def _drive(n, rate, target, weight, delay, compensate=True):
        gen = sim.Create("poisson_generator", n, params={"rate": float(rate)})
        sim.Connect(gen, target, conn_spec="one_to_one",
                     syn_spec={"weight": (wcomp_w(weight) if compensate
                                          else float(weight)),
                               "delay": float(delay)})

    _drive(N_ca1_pyr,      rate_ec_ca1_pyr,         CA1_PYR,      2.0, d_slow)
    _drive(N_ca1_basket,   rate_drive_ca1_basket,   CA1_BASKET,   2.0, d_fast, compensate=False)
    if suppress_dg_drive:
        # A real DG circuit will drive CA3 via mossy fibres (build_dg_module);
        # skip the Poisson proxy so the mossy-fibre input is not double-counted.
        # BUT restore CA3's tonic excitability (which the proxy had bundled in)
        # through a generic tonic drive standing for the EC LII direct perforant
        # path + recurrent/neuromodulatory background — otherwise CA3_SUP falls
        # to ~2.8 Hz, CA1 collapses below its E/I threshold, and EC/STC
        # consolidation goes inert (observed at 12%, res/2026-08-02 Job C).
        print("    [DG] Poisson DG->CA3 proxy suppressed; real DG mossy fibres "
              "(detonator) + heterogeneous CA3 tonic drive replace it")
        # Heterogeneous tonic (rates spread like the old proxy) -- a flat drive
        # over-synchronises CA3, which both under-drives CA1 and kills the weak
        # reverse chain. The spread reproduces the proxy's structured firing that
        # gave CA3~5 -> CA1~5 and bidirectional replay; it is now attributed to
        # EC-direct/recurrent excitability, with the mossy fibre as a separate
        # sparse detonator on top.
        if ca3_tonic_rate_sup > 0:
            _tr = _rng_vm.normal(ca3_tonic_rate_sup, 100.0,
                                 N_ca3_sup).clip(400.0, 1400.0) * ca3_drive_scale
            _tg = sim.Create("poisson_generator", N_ca3_sup)
            sim.SetStatus(_tg, "rate", _tr.tolist())
            sim.Connect(_tg, CA3_SUP, conn_spec="one_to_one",
                         syn_spec={"weight": wcomp_w(ca3_tonic_weight), "delay": d_fast})
        if ca3_tonic_rate_deep > 0:
            _drive(N_ca3_deep, ca3_tonic_rate_deep * ca3_drive_scale, CA3_DEEP, ca3_tonic_weight, d_fast)
    else:
        # DG→CA3 SUP: heterogeneous rates (σ=100 Hz) to spread membrane potentials
        _dg_rates_sup = _rng_vm.normal(rate_dg_ca3_sup, 100.0,
                                        N_ca3_sup).clip(400.0, 1400.0)
        _dg_gen_sup   = sim.Create("poisson_generator", N_ca3_sup)
        sim.SetStatus(_dg_gen_sup, "rate", _dg_rates_sup.tolist())
        sim.Connect(_dg_gen_sup, CA3_SUP, conn_spec="one_to_one",
                     syn_spec={"weight": 3.0, "delay": d_fast})
        # DG→CA3 DEEP: uniform (smaller pop, less impact on replay clarity)
        _drive(N_ca3_deep,     rate_dg_ca3_deep,        CA3_DEEP,     1.0, d_fast)
    _drive(N_ca3_sup,      rate_ec_ca3_sup * ca3_drive_scale,     CA3_SUP,  2.0, d_slow)
    _drive(N_ca3_deep,     rate_ec_ca3_deep * ca3_drive_scale,    CA3_DEEP, 1.2, d_slow)
    _drive(N_ca3_sup,      rate_ca3_drive_sup * ca3_drive_scale,  CA3_SUP,  2.0, d_fast)
    _drive(N_ca3_deep,     rate_ca3_drive_deep * ca3_drive_scale, CA3_DEEP, 1.5, d_fast)
    _drive(N_ca3_int_sup,  rate_drive_ca3_int_sup,  CA3_INT_SUP,  2.0, d_fast, compensate=False)
    _drive(N_ca3_int_deep, rate_drive_ca3_int_deep, CA3_INT_DEEP, 2.0, d_fast, compensate=False)

    # -------------------------------------------------------------------------
    # Theta drive
    # -------------------------------------------------------------------------
    if theta_on:
        print("  Connecting theta drive...")
        for pop, w_th in [
            (CA3_SUP, 0.80), (CA3_DEEP, 0.60),
            (CA3_INT_SUP, 1.80), (CA3_INT_DEEP, 1.80),
            (CA1_PYR, 1.00), (CA1_BASKET, 2.00), (CA1_OLM, 2.00),
        ]:
            th = maybe_make_theta_generators(len(pop), theta_mean, theta_amp, theta_hz)
            if th is not None:
                sim.Connect(th, pop, conn_spec="one_to_one",
                             syn_spec={"weight": float(w_th), "delay": 1.0})

    # -------------------------------------------------------------------------
    # SWR event generators
    # -------------------------------------------------------------------------
    print("  Connecting SWR generators...")
    # NOTE: the sharp-wave/ripple BACKGROUND is created for epoch 0 only.
    # Repeating it per epoch was tried and is prohibitively expensive: each
    # window needs ~16k sinusoidal_poisson_generators (one per neuron across
    # CA3+CA1), and NEST steps every generator at every one of the ~60k
    # timesteps whether or not it is inside its start/stop window. At 6 epochs
    # that is ~195k generators / ~1e10 node updates — a 1% run that normally
    # takes ~7 min had not finished after 3 hours.
    # The per-epoch REPLAY (trigger + staggered scaffold, below) is ~10x
    # cheaper and is what carries pattern identity, so that is repeated per
    # epoch instead. Making the ripple background per-epoch cheaply would need
    # inhomogeneous_poisson_generator (one node, scheduled rate profile).
    # --swr-bg-gain: the same background in EVERY epoch, rates x gain. The trains are
    # drawn in numpy and fed through spike_generators (one node per cell, spikes only
    # inside the windows), which is cheap, unlike one sinusoidal generator per window.
    _swr_rng = np.random.default_rng(seed_connect + 77)

    def _swr_trains(n, wins, rate, amp, hz):
        gens = sim.Create("spike_generator", int(n))
        peak = rate + amp
        if peak <= 0:
            return gens
        trains = [[] for _ in range(int(n))]
        for a, b in wins:
            k = _swr_rng.poisson(peak * (b - a) / 1000.0, int(n))
            for i in range(int(n)):
                t = np.sort(_swr_rng.uniform(a, b, k[i]))
                if amp > 0:   # thinning to rate + amp*sin(2 pi hz t)
                    lam = rate + amp * np.sin(2 * np.pi * hz * (t - a) / 1000.0)
                    t = t[_swr_rng.uniform(0, peak, t.size) < lam]
                trains[i].append(t)
        sim.SetStatus(gens, [{"spike_times": np.round(np.concatenate(tr), 1).clip(0.1).tolist()}
                             for tr in trains])
        return gens

    def _swr(n, start_ms, stop_ms, sharpwave_rate, ripple_rate_mean, ripple_rate_amp, ripple_hz):
        if swr_bg_gain is None:
            return make_swr_event_generators(
                n=n, start_ms=start_ms, stop_ms=stop_ms, sharpwave_rate=sharpwave_rate,
                ripple_rate_mean=ripple_rate_mean, ripple_rate_amp=ripple_rate_amp,
                ripple_hz=ripple_hz)
        wins = [(ep * epoch_ms + start_ms, ep * epoch_ms + stop_ms)
                for ep in range(max(1, n_epochs))]
        g = float(swr_bg_gain)
        return (_swr_trains(n, wins, sharpwave_rate * g, 0.0, 0.0),
                _swr_trains(n, wins, ripple_rate_mean * g, ripple_rate_amp * g, ripple_hz))

    for swr_s, swr_e in [(swr_fwd_start, swr_fwd_stop),
                         (swr_rev_start, swr_rev_stop)][:2 if swr_rev_on else 1]:
        sw_sh_sup, sw_rip_sup = _swr(
            n=N_ca3_sup, start_ms=swr_s, stop_ms=swr_e,
            sharpwave_rate=swr_sharpwave_rate,
            ripple_rate_mean=swr_ripple_mean, ripple_rate_amp=swr_ripple_amp,
            ripple_hz=swr_ripple_hz)
        sim.Connect(sw_sh_sup,  CA3_SUP, conn_spec="one_to_one", syn_spec={"weight": wcomp_w(0.35), "delay": 1.0})
        sim.Connect(sw_rip_sup, CA3_SUP, conn_spec="one_to_one", syn_spec={"weight": wcomp_w(0.15), "delay": 1.0})

        sw_sh_deep, sw_rip_deep = _swr(
            n=N_ca3_deep, start_ms=swr_s, stop_ms=swr_e,
            sharpwave_rate=swr_sharpwave_rate * 0.35,
            ripple_rate_mean=swr_ripple_mean * 0.35,
            ripple_rate_amp=swr_ripple_amp   * 0.35,
            ripple_hz=swr_ripple_hz)
        sim.Connect(sw_sh_deep,  CA3_DEEP, conn_spec="one_to_one", syn_spec={"weight": wcomp_w(0.35), "delay": 1.0})
        sim.Connect(sw_rip_deep, CA3_DEEP, conn_spec="one_to_one", syn_spec={"weight": wcomp_w(0.15), "delay": 1.0})

        _, sw_rip_int_sup = _swr(
            n=N_ca3_int_sup, start_ms=swr_s, stop_ms=swr_e,
            sharpwave_rate=0.0, ripple_rate_mean=swr_ripple_mean,
            ripple_rate_amp=swr_ripple_amp, ripple_hz=swr_ripple_hz)
        sim.Connect(sw_rip_int_sup, CA3_INT_SUP, conn_spec="one_to_one",
                     syn_spec={"weight": 0.60, "delay": 1.0})

        _, sw_rip_int_deep = _swr(
            n=N_ca3_int_deep, start_ms=swr_s, stop_ms=swr_e,
            sharpwave_rate=0.0, ripple_rate_mean=swr_ripple_mean,
            ripple_rate_amp=swr_ripple_amp, ripple_hz=swr_ripple_hz)
        sim.Connect(sw_rip_int_deep, CA3_INT_DEEP, conn_spec="one_to_one",
                     syn_spec={"weight": 0.60, "delay": 1.0})

        sw_sh_c1, sw_rip_c1 = _swr(
            n=N_ca1_pyr, start_ms=swr_s, stop_ms=swr_e,
            sharpwave_rate=swr_sharpwave_rate * 0.6,
            ripple_rate_mean=swr_ripple_mean * 0.6,
            ripple_rate_amp=swr_ripple_amp   * 0.6, ripple_hz=swr_ripple_hz)
        sim.Connect(sw_sh_c1,  CA1_PYR, conn_spec="one_to_one", syn_spec={"weight": wcomp_w(0.20), "delay": 1.0})
        sim.Connect(sw_rip_c1, CA1_PYR, conn_spec="one_to_one", syn_spec={"weight": wcomp_w(0.10), "delay": 1.0})

        _, sw_rip_c1b = _swr(
            n=N_ca1_basket, start_ms=swr_s, stop_ms=swr_e,
            sharpwave_rate=0.0,
            ripple_rate_mean=swr_ripple_mean * 0.8,
            ripple_rate_amp=swr_ripple_amp   * 0.8, ripple_hz=swr_ripple_hz)
        sim.Connect(sw_rip_c1b, CA1_BASKET, conn_spec="one_to_one",
                     syn_spec={"weight": 0.55, "delay": 1.0})

    # =========================================================================
    # RECURRENT CONNECTIVITY — all NEST-native C++ rules (MPI-parallel)
    # =========================================================================

    gs_sup  = N_ca3_sup  // n_seq_groups
    gs_deep = N_ca3_deep // n_seq_groups

    # ---- CA3 sequence chain (pairwise_bernoulli) ----------------------------
    print("  Wiring CA3 sequence chain (pairwise_bernoulli)...")
    t_seq = time.perf_counter()

    p_seq_fwd     = p("seq_fwd",      gs_sup)
    p_seq_bwd     = p("seq_bwd",      gs_sup)
    p_sup_local   = p("sup_local",    gs_sup)
    p_sup_to_deep = p("sup_to_deep",  gs_sup)
    p_deep_local  = p("deep_local",   gs_deep)
    p_deep_fwd    = p("deep_fwd",     gs_deep)
    p_deep_to_sup = p("deep_to_sup",  gs_deep)

    print(f"    gs_sup={gs_sup}  gs_deep={gs_deep}")
    print(f"    p_fwd={p_seq_fwd:.4f}  p_bwd={p_seq_bwd:.4f}  "
          f"p_sup_local={p_sup_local:.4f}  p_S->D={p_sup_to_deep:.4f}  "
          f"p_D->S={p_deep_to_sup:.5f}")

    ca3_sup_groups, ca3_deep_groups = sequence_connect_ca3_layered(
        CA3_SUP, CA3_DEEP, n_seq_groups,
        p_sup_fwd=p_seq_fwd,      w_sup_fwd=w_seq_fwd * ca3_rec_scale,
        p_sup_bwd=p_seq_bwd,      w_sup_bwd=w_seq_bwd * ca3_rec_scale,
        p_sup_local=p_sup_local,  w_sup_local=w_sup_local * ca3_rec_scale,
        p_sup_to_deep=p_sup_to_deep, w_sup_to_deep=w_sup_to_deep * ca3_rec_scale,
        p_deep_local=p_deep_local,   w_deep_local=w_deep_local * ca3_rec_scale,
        p_deep_fwd=p_deep_fwd,       w_deep_fwd=w_deep_fwd * ca3_rec_scale,
        p_deep_to_sup=p_deep_to_sup, w_deep_to_sup=w_deep_to_sup * ca3_rec_scale,
        delay=d_seq,   # sequence chain uses longer delay to prevent avalanche
    )
    print(f"    done in {time.perf_counter()-t_seq:.1f}s")

    # ---- CA3 E<->I  (fixed_indegree, UPDATE-5) ------------------------------
    print("  Wiring CA3 E<->I (fixed_indegree)...")
    t_ei = time.perf_counter()

    fixed_connect(CA3_SUP,      CA3_INT_SUP,  K("ca3_EI_sup",   N_ca3_sup),      0.5,  d_fast, compensate=False)
    fixed_connect(CA3_DEEP,     CA3_INT_DEEP, K("ca3_EI_deep",  N_ca3_deep),     0.5,  d_fast, compensate=False)
    fixed_connect(CA3_INT_SUP,  CA3_SUP,      K("ca3_IE_sup",   N_ca3_int_sup),  w_ca3_ie_sup, d_fast)
    fixed_connect(CA3_INT_DEEP, CA3_DEEP,     K("ca3_IE_deep",  N_ca3_int_deep), -2.0, d_fast)
    fixed_connect(CA3_INT_SUP,  CA3_DEEP,     K("ca3_IE_cross", N_ca3_int_sup),  -0.2, d_fast)
    fixed_connect(CA3_INT_DEEP, CA3_SUP,      K("ca3_IE_cross", N_ca3_int_deep), -0.2, d_fast)
    fixed_connect(CA3_INT_SUP,  CA3_INT_SUP,  K("ca3_II",       N_ca3_int_sup),  -1.5, d_fast)
    fixed_connect(CA3_INT_DEEP, CA3_INT_DEEP, K("ca3_II",       N_ca3_int_deep), -1.5, d_fast)
    print(f"    done in {time.perf_counter()-t_ei:.1f}s")

    # ---- Schaffer collaterals (fixed_indegree, UPDATE-6) --------------------
    print("  Wiring Schaffer collaterals (fixed_indegree)...")
    t_sch = time.perf_counter()

    _d_sch = jittered_delay(d_slow, delay_jitter)
    _wc = delay_jitter_wcomp if delay_jitter > 0 else 1.0
    _K_sup_def  = K("schaffer_sup_pyr",  N_ca3_sup)
    _K_deep_def = K("schaffer_deep_pyr", N_ca3_deep)
    if schaffer_k is not None:
        _K_sup  = max(1, min(int(schaffer_k), N_ca3_sup))
        _K_deep = max(1, min(int(round(schaffer_k * _K_deep_def / max(_K_sup_def, 1))),
                             N_ca3_deep))
        # preserve mean drive: fewer inputs, proportionally stronger
        _sc_sup  = _K_sup_def  / _K_sup
        _sc_deep = _K_deep_def / _K_deep
        print(f"    Schaffer in-degree override: SUP {_K_sup_def}->{_K_sup} "
              f"(w x{_sc_sup:.1f})  DEEP {_K_deep_def}->{_K_deep} (w x{_sc_deep:.1f})")
    else:
        _K_sup, _K_deep, _sc_sup, _sc_deep = _K_sup_def, _K_deep_def, 1.0, 1.0
    if schaffer_w_scale != 1.0:
        print(f"    Schaffer static weight scale x{schaffer_w_scale:.2f} "
              f"(STDP control)")
    if schaffer_group_frac > 0:
        print(f"    Schaffer group clustering: group_frac={schaffer_group_frac} "
              f"({n_seq_groups} groups, home group by CA1 PYR creation index)")
        grouped_fixed_connect(CA3_SUP, CA1_PYR, _K_sup,
                              w_schaffer_sup_pyr*_wc*_sc_sup*schaffer_w_scale, _d_sch,
                              n_seq_groups, schaffer_group_frac, seed=seed_connect)
        grouped_fixed_connect(CA3_DEEP, CA1_PYR, _K_deep,
                              w_schaffer_deep_pyr*_wc*_sc_deep*schaffer_w_scale, _d_sch,
                              n_seq_groups, schaffer_group_frac, seed=seed_connect)
    else:
        fixed_connect(CA3_SUP,  CA1_PYR, _K_sup,
                      w_schaffer_sup_pyr*_wc*_sc_sup*schaffer_w_scale,   _d_sch)
        fixed_connect(CA3_DEEP, CA1_PYR, _K_deep,
                      w_schaffer_deep_pyr*_wc*_sc_deep*schaffer_w_scale, _d_sch)
    if ca1_ff_scale != 1.0 or ca1_ie_scale != 1.0:
        print(f"    CA1 inhibition (WORKLOG 142): CA3 -> basket x{ca1_ff_scale:.2f}, basket -> PYR x{ca1_ie_scale:.2f}")
    fixed_connect(CA3_SUP,  CA1_BASKET, K("schaffer_sup_basket",  N_ca3_sup),  w_schaffer_sup_basket * ca1_ff_scale, d_fast, compensate=False)
    fixed_connect(CA3_DEEP, CA1_BASKET, K("schaffer_deep_basket", N_ca3_deep), w_schaffer_deep_basket * ca1_ff_scale, d_fast, compensate=False)
    print(f"    done in {time.perf_counter()-t_sch:.1f}s")

    # ---- CA1 local (fixed_indegree) -----------------------------------------
    print("  Wiring CA1 local (fixed_indegree)...")
    t_ca1 = time.perf_counter()

    fixed_connect(CA1_PYR,    CA1_PYR,    K("ca1_EE", N_ca1_pyr),     w_ca1_ee,  d_slow)
    if ca1_ei_k or ca1_ei_scale != 1.0:
        print(f"    CA1 feedback inhibition (WORKLOG 143): PYR -> basket K {ca1_ei_k or K('ca1_EI', N_ca1_pyr)}, w x{ca1_ei_scale:.2f}")
    fixed_connect(CA1_PYR,    CA1_BASKET, min(ca1_ei_k, N_ca1_pyr) if ca1_ei_k else K("ca1_EI", N_ca1_pyr),
                  w_ca1_ei * ca1_ei_scale,  d_fast, compensate=False)
    fixed_connect(CA1_BASKET, CA1_PYR,    K("ca1_IE", N_ca1_basket),  w_ca1_ie * ca1_ie_scale,  d_fast)
    fixed_connect(CA1_OLM,    CA1_PYR,    K("ca1_OE", N_ca1_olm),     w_ca1_oe,  d_slow)
    print(f"    done in {time.perf_counter()-t_ca1:.1f}s")

    # ---- Replay triggers and scaffold ---------------------------------------
    print("  Connecting replay triggers and scaffold...")

    # ---- Pattern definitions -------------------------------------------------
    # An engram is only meaningful if there is more than one thing to remember:
    # "selective" means selective for A rather than B. With a single stored
    # sequence, uniform potentiation downstream is the CORRECT outcome, and no
    # selectivity metric can say anything. n_patterns partitions the CA3
    # sequence groups into that many disjoint assemblies, each replayed in its
    # own SWR events, so cortical discrimination becomes measurable.
    patterns = [list(range(n_seq_groups))] if n_patterns <= 1 else [
        list(range(i, n_seq_groups, n_patterns)) for i in range(n_patterns)
    ]
    # Interleaved (stride) rather than contiguous blocks so the assemblies are
    # spatially intermingled in CA3 — a contiguous split would let downstream
    # cells discriminate on gross topography rather than on assembly identity.
    gs_per_pattern = min(len(p) for p in patterns)
    if n_patterns > 1:
        print(f"    {n_patterns} patterns x ~{gs_per_pattern} groups each "
              f"(interleaved); each SWR epoch replays one pattern in turn")

    # Auto-compute scaffold step so one pattern's groups fit within the SWR
    # window. We use 85% of the window so the last group still fires 15% before
    # window end, leaving time for Schaffer → CA1 propagation.
    if scaffold_step_ms is None:
        raw_step = (swr_fwd_stop - swr_fwd_start) * 0.85 / max(gs_per_pattern, 1)
        # Round to nearest 0.1 ms: NEST requires start times to be exact
        # multiples of the resolution.  120*0.85/35 = 2.9142... fails.
        scaffold_step_ms = round(raw_step, 1)
    print(f"    scaffold_step_ms={scaffold_step_ms:.1f}  "
          f"(span = {scaffold_step_ms * gs_per_pattern:.1f} ms, "
          f"SWR window = {swr_fwd_stop - swr_fwd_start:.0f} ms)")

    # ---- Per-epoch replay ----------------------------------------------------
    # The replay drive IS created for every epoch (unlike the ripple background
    # above). Previously it carried absolute times from epoch 0 only, so in an
    # n-epoch run epochs 1..n-1 contained no replay at all and the STC hook
    # tagged on background activity. Each epoch now replays
    # patterns[epoch % n_patterns], which is also what lets different patterns
    # occupy different epochs so downstream selectivity can be measured.
    epoch_pattern = []
    deferred_sleep_drive = []
    for ep in range(max(1, n_epochs)):
        t0_ep = ep * epoch_ms
        _p = ep % len(patterns) if train_pattern is None else train_pattern % len(patterns)
        if sleep_schedule is not None and ep < len(sleep_schedule):
            _p = sleep_schedule[ep]
        pat = patterns[_p]
        epoch_pattern.append(_p)
        grp   = [ca3_sup_groups[i] for i in pat]
        if random_replay:
            _pool = np.concatenate([np.asarray([int(i) for i in g]) for g in ca3_sup_groups])
            _rr = np.random.default_rng(seed_connect * 1000 + 777 + ep)
            _pick = _rr.choice(_pool, size=sum(len(g) for g in grp), replace=False)
            _cuts = np.cumsum([len(g) for g in grp])[:-1]
            grp = [sorted(int(x) for x in c) for c in np.split(_pick, _cuts)]
        if replay_sets is not None and ep < ca3_sleep_epochs:   # WORKLOG 147: the cells the network chose in wake
            _sup0 = int(CA3_SUP.tolist()[0])
            _cells = [_sup0 + int(i) for i in replay_sets[_p][: sum(len(g) for g in grp)]]   # at most the groups' size
            if len(_cells) < len(grp):
                raise ValueError(f"--ca3-replay-sets: pattern {_p} has only {len(_cells)} cells")
            grp = [sorted(int(x) for x in c) for c in np.array_split(np.asarray(_cells), len(grp))]
            if replay_sets_deep is not None:   # the fact's DEEP cells too, at most as many as its DEEP groups hold
                _dp0 = int(CA3_DEEP.tolist()[0]); _nd = sum(len(ca3_deep_groups[i]) for i in pat)
                _dc = [_dp0 + int(i) for i in replay_sets_deep[_p][:_nd]]
                for _g, _c in zip(grp, np.array_split(np.asarray(_dc, dtype=np.int64), len(grp))):
                    _g.extend(int(x) for x in _c); _g.sort()
        f_s, r_s = t0_ep + swr_fwd_start, t0_ep + swr_rev_start
        # pattern_source="ec-lii": CA3 gets no direct pattern-specific
        # injection at all -- the encoding-direction drive is wired onto
        # EC LII instead, in main(), after build_ec_lii() runs.
        # WORKLOG 68 sleep epochs: in ec-lii mode, CA3 gets the scaffold (and EC LII no drive)
        ca3_here = pattern_source in ("ca3", "both") or ep < ca3_sleep_epochs
        if replay_sets is not None and ca3_here:
            # WORKLOG 147: created after the whole model (main), so the cell ids and the random wiring of every later
            # module stay those of the day run (a generator created here shifts every later id and the wiring drawn on it)
            deferred_sleep_drive.append((grp, f_s, r_s))
            continue
        if trigger_on and ca3_here:
            make_replay_trigger(grp[0],  f_s, trigger_dur_ms=trigger_dur_ms,
                                trigger_rate=trigger_rate, weight=trigger_weight)
            if swr_rev_on:
                make_replay_trigger(grp[-1], r_s, trigger_dur_ms=trigger_dur_ms,
                                    trigger_rate=trigger_rate, weight=trigger_weight)
        if scaffold_on and ca3_here:
            make_staggered_replay_drive(
                grp, f_s, direction="forward",
                inter_step_ms=scaffold_step_ms, drive_rate=scaffold_rate,
                drive_dur_ms=scaffold_dur_ms, weight=scaffold_weight)
            if swr_rev_on:
                make_staggered_replay_drive(
                    grp, r_s, direction="reverse",
                    inter_step_ms=scaffold_step_ms, drive_rate=scaffold_rate,
                    drive_dur_ms=scaffold_dur_ms, weight=scaffold_weight)

    # ---- Recorders ----------------------------------------------------------
    spk_ca1_pyr      = sim.Create("spike_recorder")
    spk_ca1_ba       = sim.Create("spike_recorder")
    spk_ca1_olm      = sim.Create("spike_recorder")
    spk_ca3_sup      = sim.Create("spike_recorder")
    spk_ca3_deep     = sim.Create("spike_recorder")
    spk_ca3_int_sup  = sim.Create("spike_recorder")
    spk_ca3_int_deep = sim.Create("spike_recorder")

    sim.Connect(CA1_PYR,      spk_ca1_pyr)
    sim.Connect(CA1_BASKET,   spk_ca1_ba)
    sim.Connect(CA1_OLM,      spk_ca1_olm)
    sim.Connect(CA3_SUP,      spk_ca3_sup)
    sim.Connect(CA3_DEEP,     spk_ca3_deep)
    sim.Connect(CA3_INT_SUP,  spk_ca3_int_sup)
    sim.Connect(CA3_INT_DEEP, spk_ca3_int_deep)

    # Fixed small sample for Vm — does NOT grow with scale
    try:
        vm = sim.Create("multimeter", params={"record_from": ["V_m", "U_m"], "interval": 0.2})
    except Exception:
        vm = sim.Create("multimeter", params={"record_from": ["V_m"], "interval": 0.2})
    sim.Connect(vm, CA1_PYR[:5])
    sim.Connect(vm, CA3_SUP[:5])
    sim.Connect(vm, CA3_DEEP[:min(3, N_ca3_deep)])

    print(f"\n  Total build time: {time.perf_counter()-t0:.1f}s")

    # ---- Connectivity stats (lightweight — no GetConnections) ---------------
    print("\n=== Connectivity stats (expected synapse counts) ===")
    gs_sup_n  = N_ca3_sup  // n_seq_groups
    gs_deep_n = N_ca3_deep // n_seq_groups

    # Sequence chain (pairwise_bernoulli — expected counts)
    conn_stats("CA3 SUP->SUP  (S-S)", N_ca3_sup,  N_ca3_sup,
               int(n_seq_groups * gs_sup_n * (p_sup_local * gs_sup_n        # local
               + p_seq_fwd * gs_sup_n + p_seq_bwd * gs_sup_n)))             # fwd+bwd
    conn_stats("CA3 SUP->DEEP (S-D)", N_ca3_sup,  N_ca3_deep,
               int(n_seq_groups * gs_sup_n * p_sup_to_deep * gs_deep_n))
    conn_stats("CA3 DEEP->DEEP(D-D)", N_ca3_deep, N_ca3_deep,
               int(n_seq_groups * gs_deep_n * (p_deep_local * gs_deep_n
               + p_deep_fwd * gs_deep_n)))
    conn_stats("CA3 DEEP->SUP (D-S)", N_ca3_deep, N_ca3_sup,
               int(n_seq_groups * gs_deep_n * p_deep_to_sup * gs_sup_n))
    conn_stats("Seq SUP g0->g1",      gs_sup_n,   gs_sup_n,
               int(p_seq_fwd * gs_sup_n * gs_sup_n))

    # E<->I (fixed_indegree — exact)
    conn_stats("CA3 SUP->INT_SUP",  N_ca3_sup,       N_ca3_int_sup,
               N_ca3_int_sup  * K("ca3_EI_sup",   N_ca3_sup))
    conn_stats("CA3 INT_SUP->SUP",  N_ca3_int_sup,   N_ca3_sup,
               N_ca3_sup      * K("ca3_IE_sup",   N_ca3_int_sup))
    conn_stats("CA3 DEEP->INT_DEEP",N_ca3_deep,      N_ca3_int_deep,
               N_ca3_int_deep * K("ca3_EI_deep",  N_ca3_deep))
    conn_stats("CA3 INT_DEEP->DEEP",N_ca3_int_deep,  N_ca3_deep,
               N_ca3_deep     * K("ca3_IE_deep",  N_ca3_int_deep))

    # Schaffer (fixed_indegree — exact)
    conn_stats("Sch SUP->CA1 PYR",  N_ca3_sup,  N_ca1_pyr,
               N_ca1_pyr    * K("schaffer_sup_pyr",  N_ca3_sup))
    conn_stats("Sch DEEP->CA1 PYR", N_ca3_deep, N_ca1_pyr,
               N_ca1_pyr    * K("schaffer_deep_pyr", N_ca3_deep))
    conn_stats("Sch SUP->CA1 BSK",  N_ca3_sup,  N_ca1_basket,
               N_ca1_basket * K("schaffer_sup_basket",  N_ca3_sup))
    conn_stats("Sch DEEP->CA1 BSK", N_ca3_deep, N_ca1_basket,
               N_ca1_basket * K("schaffer_deep_basket", N_ca3_deep))

    # Total synapse count
    total_synapses = (
        N_ca1_pyr    * K("schaffer_sup_pyr",   N_ca3_sup)
        + N_ca1_pyr  * K("schaffer_deep_pyr",  N_ca3_deep)
        + N_ca3_sup  * K("ca3_IE_sup",         N_ca3_int_sup)
        + N_ca3_deep * K("ca3_IE_deep",        N_ca3_int_deep)
        + N_ca3_int_sup  * K("ca3_EI_sup",     N_ca3_sup)
        + N_ca3_int_deep * K("ca3_EI_deep",    N_ca3_deep)
    )
    print(f"  {'Total synapses (approx)':32s}: ~{total_synapses:,d}")

    return dict(
        PYR=CA1_PYR, BASKET=CA1_BASKET, OLM=CA1_OLM,
        spk_pyr=spk_ca1_pyr, spk_ba=spk_ca1_ba, spk_olm=spk_ca1_olm,
        CA3_SUP=CA3_SUP, CA3_DEEP=CA3_DEEP,
        CA3_INT_SUP=CA3_INT_SUP, CA3_INT_DEEP=CA3_INT_DEEP,
        spk_ca3_sup=spk_ca3_sup, spk_ca3_deep=spk_ca3_deep,
        spk_ca3_int_sup=spk_ca3_int_sup, spk_ca3_int_deep=spk_ca3_int_deep,
        CA3_PYR=CA3_SUP, CA3_INT=CA3_INT_SUP,
        spk_ca3_pyr=spk_ca3_sup, spk_ca3_int=spk_ca3_int_sup,
        vm=vm,
        patterns=patterns, epoch_pattern=epoch_pattern, n_patterns=len(patterns),
        deferred_sleep_drive=deferred_sleep_drive,
        replay_drive=dict(trigger_on=trigger_on, scaffold_on=scaffold_on, swr_rev_on=swr_rev_on,
                          trigger_dur_ms=trigger_dur_ms, trigger_rate=trigger_rate, trigger_weight=trigger_weight,
                          scaffold_step_ms=scaffold_step_ms, scaffold_rate=scaffold_rate,
                          scaffold_dur_ms=scaffold_dur_ms, scaffold_weight=scaffold_weight),
        ca3_seq_groups=ca3_sup_groups, ca3_sup_groups=ca3_sup_groups,
        ca3_deep_groups=ca3_deep_groups, n_seq_groups=n_seq_groups,
        swr_on=True,
        swr_fwd=(swr_fwd_start, swr_fwd_stop),
        swr_rev=(swr_rev_start, swr_rev_stop),
        swr_events=[(swr_fwd_start, swr_fwd_stop), (swr_rev_start, swr_rev_stop)],
        swr_ripple_hz=swr_ripple_hz, theta_on=theta_on, theta_hz=theta_hz,
    )


# ============================================================================
# Dentate gyrus module  (Phase 6.2 — real DG replacing the CA3 Poisson proxy)
# ============================================================================
#
# Motivation
# ----------
# "DG" in build_replay_network() was a Poisson generator, not a spiking
# population -- the largest bio-plausibility gap in the EC->DG->CA3->CA1->EC
# loop. This module builds a real DG: granule cells (the pattern-separation
# stage), two mossy-cell classes, and a basket-cell feedback loop, then drives
# CA3 through the mossy-fibre "detonator" synapse.
#
# Neuron parameters come verbatim from CANDIDATE_PARAMS in
# nest_dg_ca3_fi_calibration.py, whose MC_LOW/MC_HIGH threshold split was
# confirmed on MN5 (NEST 3.9) at a 4.97x DC-rheobase ratio against the 5.0x
# Kassab & Alexandre target (MC_HIGH I_e = -15.1).
#
# Circuit
# -------
#   perforant path (Poisson, models EC LII)  --> GC        [sparse, strong]
#   GC        --> DG_BASKET   (E->I)   recruits feedback inhibition
#   DG_BASKET --> GC          (I->E)   winner-take-all -> ~2-4% sparse coding
#   GC        --> MC_LOW/HIGH (mossy collaterals in the hilus)
#   MC        --> GC          (associational back-projection, weak excitatory)
#   MC        --> DG_BASKET   (mossy cells drive feedback inhibition of GC)
#   GC        --> CA3 SUP/DEEP (mossy fibre, LOW in-degree, HIGH weight)
#
# Sparse coding is the DG hallmark and the substrate of pattern separation:
# strong DG_BASKET->GC feedback keeps only the most-driven granule cells above
# threshold, so overlapping cortical inputs map to near-orthogonal CA3 inputs.
# dg_pattern_separation_stats() measures the active fraction as the validation
# metric, alongside the existing CA3 replay-score check.

@dataclass
class DGModule:
    """Dentate gyrus: granule cells, two mossy-cell classes, basket cells.

    Built optionally via --dg, self-contained like ECModule so no existing
    hippocampal code changes when DG is absent. When present, the caller passes
    suppress_dg_drive=True to build_replay_network so the Poisson DG proxy on
    CA3 is replaced by this module's mossy fibres.
    """
    GC          : object   # nest.NodeCollection — granule cells
    MC_LOW      : object   # nest.NodeCollection — low-threshold mossy cells
    MC_HIGH     : object   # nest.NodeCollection — high-threshold mossy cells
    BASKET      : object   # nest.NodeCollection — DG basket/HIPP interneurons
    spk_gc      : object
    spk_mc_low  : object
    spk_mc_high : object
    spk_basket  : object
    N_gc        : int
    N_mc_low    : int
    N_mc_high   : int
    N_basket    : int
    K_mf_sup    : int      # mossy-fibre in-degree onto CA3 SUP
    K_mf_deep   : int      # mossy-fibre in-degree onto CA3 DEEP
    ec_driven   : bool = False   # True when the real EC LII perforant path is wired
                                 # (i.e. the EC->DG->CA3->CA1->EC loop is closed)
    pp_gen       : object = None   # nest.NodeCollection -- original population's
                                    # Poisson-residual generators (one per GC),
                                    # re-randomized every epoch by
                                    # run_dg_residual_refresh_hook
    pp_rate_mean : float  = 0.0
    pp_rate_sigma: float  = 0.0
    pp_scale     : float  = 1.0    # pp_residual if ec_driven else 1.0


def build_dg_module(
    ca3_sup, ca3_deep,
    N_gc, N_mc_low, N_mc_high, N_basket,
    # Real EC LII population for the perforant path. When given, the loop
    # EC LII -> DG -> CA3 -> CA1 -> EC LII is CLOSED; when None, DG falls back
    # to the Poisson stand-in and the loop is open at its entry point.
    # Loop gain: EC LII->GC must contribute only a MODEST share of granule
    # drive, because it closes a positive-feedback loop
    # (EC->DG->CA3->CA1->EC). Budget per granule cell, at 1% scale:
    # The binding constraint is SYNCHRONY, not mean rate. EC LII fires in
    # SWR-locked bursts, so a granule cell's K perforant inputs arrive together:
    # the instantaneous kick is K * w_ec_dg, and the granule rest->threshold gap
    # is 20 mV (-70 -> -50, from the f-I calibration). Any K*w near 20 detonates
    # every granule cell the moment EC bursts, destroying the sparse code.
    #   K=100 w=1.2 (120 mV) residual=0.5 -> runaway: CA3 73 Hz, DG 100% active
    #   K=50  w=0.4 ( 20 mV) residual=0.9 -> DG fine in SWR-1 (1.4%) but
    #                                        saturates to 98.8% by SWR-2 once
    #                                        the loop has built up
    #   K=50  w=0.15 (7.5 mV) residual=0.95 -> subthreshold alone: EC modulates
    #                                        which granule cells win rather than
    #                                        firing them outright. <- current
    # Mean-rate budget at the current setting: Poisson 0.95 * 520 = 494 mV/s
    # plus EC 50 * ~3 Hz * 0.15 = 23, total ~517 vs the tuned 520.
    ec_lii=None, w_ec_dg=0.15, pp_residual=0.95,
    # WORKLOG 135 (opt-in, 0 = off): feedforward inhibition, EC LII -> DG basket cells, same in-degree and delay as EC LII -> GC.
    w_ec_dg_basket=0.0,
    # Perforant-path sampling. field_centers/cluster_sigma together turn on
    # LOCAL (topographic) sampling of the perforant path instead of uniform-
    # random -- see clustered_fixed_connect's docstring and RESULTS.md SS17.
    # field_centers must be in ec_lii's own creation-index order (i.e. the
    # array assign_place_fields(N_ec_lii, ...) returned in main()).
    ec_field_centers=None, dg_ec_cluster_sigma=0.0,
    # Mossy-fibre grouping (RESULTS.md SS32): with the clustered perforant
    # path each granule cell i sits at ring position i/N_gc, so its pattern is
    # the pattern centre nearest that position; FRAC of each CA3 cell's mossy
    # inputs then come from granule cells of its own sequence group's pattern.
    mf_group_frac=0.0, n_seq_groups=None, n_patterns=None,
    # Heterogeneity for the DG pathway. The whole module used scalar weights and
    # delays, so a granule cell's K perforant inputs arrived at one instant with
    # one amplitude -- the synchrony ceiling that forces w_ec_dg down to 0.15
    # and leaves the pattern-carrying input at 0.6% of granule drive (§13).
    # Spreading arrival over delay_jitter ms drops the instantaneous kick from
    # K*w to roughly (K/spread_bins)*w, which is what buys headroom on w_ec_dg.
    delay_jitter=0.0, w_cv=None,   # None => inherit the global --het w_cv
                                   # (an explicit 0.0 here silently disabled
                                   #  weight heterogeneity on every DG synapse:
                                   #  JOB H1/H2 both printed cv=0.0 despite --het 0.30)
    # Perforant path (EC LII proxy) — heterogeneous Poisson onto GC.
    # Bracketing the granule sparse-coding target across three 1% runs:
    #   pp_weight 8.0 -> 97% active per window (dense; drowned CA3 replay)
    #   pp_weight 3.0 -> 0.1% active per window (too sparse; CA3_SUP 2.9 Hz)
    # Both bidirectional replay directions PASSED at 3.0 (rho_fwd +0.855,
    # rho_rev -0.782), so the regime is right -- but 0.1%/window is below the
    # 2-4% DG target and CA3 is under-driven. pp_weight 4.0 steps back up toward
    # 2-4% and should lift CA3_SUP back toward ~5 Hz. The relationship is steep,
    # so expect to bracket once more.
    pp_rate_mean=130.0, pp_rate_sigma=70.0, pp_weight=4.0,
    # mossy-fibre DG->CA3 detonator weights (LOW in-degree set in TARGET_INDEGREE).
    # Division of labour: CA3's ~5 Hz baseline comes from the tonic floor
    # (build_replay_network ca3_tonic_rate_sup = EC-direct/recurrent); the mossy
    # fibre adds a sparse pattern-specific kick. Tuning (2026-08-04) showed a
    # strong detonator (w>=6) over-drives CA3 with CA1-ineffective bursty firing
    # that breaks the replay-tuned E/I balance (reverse replay collapses, CA1
    # stays low). At w=2.5 (still ~60x the Schaffer weight of 0.04) the mossy
    # fibre is a real, pattern-specific input that perturbs rather than dominates
    # CA3, so the tonic floor sets the CA1-effective baseline.
    w_mf_ca3_sup=2.5, w_mf_ca3_deep=1.5,
    # intra-DG weights. w_basket_gc strengthened -4.5 -> -7.0 for a sharper
    # k-winners-take-all cutoff.
    w_gc_basket=2.5, w_basket_gc=-7.0,
    w_gc_mc=2.0, w_mc_gc=0.6, w_mc_basket=1.4,
    # Background drive to keep mossy cells / interneurons near threshold.
    # First 1% run (2026-07-24) fired the interneurons and mossy cells at 0 Hz
    # at rate_bg=200-300 / w=1.5, so DG_BASKET->GC feedback never engaged and
    # granule cells ran to ~98% active (dense, no pattern separation). These
    # values are anchored to the PROVEN CA1-basket recipe in this same model
    # (rate_drive_ca1_basket=820 @ w=2.0 -> 47 Hz). MC gets identical background
    # to both classes, so MC_HIGH (I_e=-15.1) fires less than MC_LOW under equal
    # drive -- the confirmed rheobase split. NEEDS a local re-run to confirm the
    # interneurons now fire and to tune w_basket_gc for the 2-4% target.
    rate_bg_mc=700.0, w_bg_mc=2.0,
    rate_bg_basket=820.0, w_bg_basket=2.0,
    seed_connect=42,
) -> DGModule:
    """Create the DG populations and wire them, incl. mossy fibres onto CA3.

    Weights below reproduce the *net* excitatory drive the suppressed Poisson
    proxy delivered to CA3 SUP, but through a sparse, spiking, feedback-shaped
    granule population. The absolute values need confirmation on MN5 (the local
    environment has no NEST); they are set from the confirmed single-neuron f-I
    gains and the removed proxy's drive budget, and flagged for tuning.
    """
    import simbackend as sim
    t0 = time.perf_counter()

    print(f"\n  [DGModule] Building dentate gyrus")
    print(f"  [DGModule]   N_gc={N_gc:,}  N_mc_low={N_mc_low:,}  "
          f"N_mc_high={N_mc_high:,}  N_basket={N_basket:,}")

    # ---- Populations (params verbatim from the confirmed calibration) -------
    gc_params      = dict(a=0.02, b=0.2, c=-65.0, d=8.0, V_m=-65.0, U_m=-13.0, I_e=0.0)
    mc_low_params  = dict(a=0.02, b=0.2, c=-65.0, d=8.0, V_m=-65.0, U_m=-13.0, I_e=0.0)
    mc_high_params = dict(a=0.02, b=0.2, c=-65.0, d=8.0, V_m=-65.0, U_m=-13.0, I_e=-15.1)
    basket_params  = dict(a=0.10, b=0.2, c=-65.0, d=2.0, V_m=-65.0, U_m=-13.0, I_e=0.0)

    _rng = np.random.default_rng(seed_connect + 7)

    GC = sim.Create("izhikevich", N_gc, params=het_params(gc_params, N_gc, _rng))
    # V_m heterogeneity → graded excitability → sparse, ordered recruitment
    sim.SetStatus(GC, "V_m",
                   _rng.normal(-65.0, 4.0, N_gc).clip(-75, -55).tolist())
    MC_LOW  = sim.Create("izhikevich", N_mc_low,  params=het_params(mc_low_params, N_mc_low, _rng))
    MC_HIGH = sim.Create("izhikevich", N_mc_high, params=het_params(mc_high_params, N_mc_high, _rng))
    BASKET  = sim.Create("izhikevich", N_basket,  params=het_params(basket_params, N_basket, _rng))

    d_fast = 1.5

    # ---- Perforant path onto GC ---------------------------------------------
    # Two sources, mirroring the biology:
    #   * the REAL EC LII projection (when available) -- this is what closes
    #     the EC->DG->CA3->CA1->EC loop;
    #   * a heterogeneous Poisson residual standing for the cortical input not
    #     modelled here. It is also what breaks the cold-start deadlock: EC LII
    #     is silent until CA1 drives it, and CA1 needs DG->CA3 first, so DG
    #     needs some input that does not depend on the loop being already
    #     running. Scaled by pp_residual when the real projection is present so
    #     total granule drive (and hence the tuned 2-4% sparse code) is roughly
    #     preserved.
    #
    # pp_rates is drawn ONCE here and was never touched again -- confirmed
    # (2026-09-05, MN5 12% jobs 45358807/45358815) to bake in a persistent,
    # EC-content-independent per-cell "loudness" bias that dominates DG's
    # winner-take-all: ~1,000+ granule cells were active in >=8/14 epochs
    # regardless of which pattern played (chance predicts ~0), and 66% of
    # that "always-on" set was IDENTICAL between two runs with different
    # --seed, because seed_connect (below, and at the build_dg_module call
    # site) was never threaded from --seed either -- see main()'s dg_module
    # construction. This is why EC LII's real, measured pattern-identity
    # signal (sep +0.18) never reached DG (sep ~0.00) across every mechanism
    # tried: the perforant path's per-epoch kick (K=50 * w_ec_dg) is small
    # next to this fixed per-cell bias, so the same cells win regardless of
    # input. run_dg_residual_refresh_hook (below) re-draws these rates every
    # epoch to fix this -- pp_gen/pp_rate_mean/pp_rate_sigma/pp_scale are
    # kept on DGModule so it can do that.
    ec_driven = ec_lii is not None
    pp_scale  = pp_residual if ec_driven else 1.0
    pp_rates = _rng.normal(pp_rate_mean * pp_scale, pp_rate_sigma * pp_scale,
                           N_gc).clip(5.0, None)
    pp = sim.Create("poisson_generator", N_gc)
    sim.SetStatus(pp, "rate", pp_rates.tolist())
    sim.Connect(pp, GC, conn_spec="one_to_one",
                 syn_spec={"weight": float(pp_weight), "delay": d_fast})
    if ec_driven:
        K_pp = K("ec_dg_pp", len(ec_lii))
        # 3 ms: entorhinal->dentate conduction, same as the other cortical hops
        if dg_ec_cluster_sigma > 0:
            if ec_field_centers is None:
                raise ValueError("dg_ec_cluster_sigma > 0 needs ec_field_centers "
                                  "(the real EC LII place-field centres)")
            clustered_fixed_connect(ec_lii, GC, K_pp, w_ec_dg,
                                    jittered_delay(3.0, delay_jitter),
                                    ec_field_centers, dg_ec_cluster_sigma,
                                    w_cv=w_cv, seed=seed_connect)
        else:
            fixed_connect(ec_lii, GC, K_pp, w_ec_dg,
                          jittered_delay(3.0, delay_jitter), w_cv=w_cv)
        print(f"  [DGModule] perforant path EC LII->GC: K={K_pp} w={w_ec_dg} "
              f"(cv={w_cv}, delay 3.0+/-{delay_jitter} ms"
              f"{f', CLUSTERED sigma={dg_ec_cluster_sigma}' if dg_ec_cluster_sigma > 0 else ''}) "
              f"({len(ec_lii):,} EC -> {N_gc:,} GC)  ** loop CLOSED **")
        if w_ec_dg_basket > 0:
            fixed_connect(ec_lii, BASKET, K_pp, w_ec_dg_basket, jittered_delay(3.0, delay_jitter), w_cv=w_cv, compensate=False)
            print(f"  [DGModule] feedforward inhibition EC LII->DG basket: K={K_pp} w={w_ec_dg_basket}")
    else:
        print("  [DGModule] perforant path: Poisson stand-in only "
              "(no --ec-lii; EC->DG loop OPEN)")

    # ---- Background drive: mossy cells + interneurons near threshold ---------
    # These hold cells NEAR THRESHOLD -- they set an operating point, they do
    # not carry signal, so weight compensation must not touch the interneuron
    # ones. Compensating the basket background at wcomp 2.3 drove DG baskets
    # 0.79 -> 58 Hz (73x) and, through w_basket_gc = -7.0, silenced the granule
    # cells completely: DG active fraction 1.88% -> 0.00%.
    # NONE of these are compensated. The mossy-cell drive was left compensated
    # in the first pass on the argument that mossy cells are principal cells;
    # JOB H1/H2 at 12% showed that is wrong in effect. At wcomp 2.3 it drove
    # MC_LOW to 11.8 Hz (27x its homogeneous 0.43 Hz), which through MC->BASKET
    # put DG baskets at 22.3 Hz and clamped granule cells to 0.45% active
    # against the 2-4% target. With GC inhibition-clamped, an 8x rise in the
    # perforant weight moved nothing: H2 changed DG selectivity by 0.002.
    for pop, rate, w, comp in [(MC_LOW, rate_bg_mc, w_bg_mc, False),
                               (MC_HIGH, rate_bg_mc, w_bg_mc, False),
                               (BASKET, rate_bg_basket, w_bg_basket, False)]:
        bg = sim.Create("poisson_generator", len(pop), params={"rate": float(rate)})
        sim.Connect(bg, pop, conn_spec="one_to_one",
                     syn_spec={"weight": wcomp_w(w) if comp else float(w),
                               "delay": d_fast})

    # ---- Intra-DG feedback loops (fixed_indegree, C++/MPI-parallel) ---------
    print("  [DGModule] Wiring intra-DG feedback (fixed_indegree)...")
    MC = MC_LOW + MC_HIGH        # combined mossy-cell NodeCollection for GC/basket wiring

    # GC -> basket (E->I): recruit feedback inhibition
    fixed_connect(GC, BASKET, K("dg_gc_basket", N_gc), w_gc_basket,
                  jittered_delay(d_fast, delay_jitter), w_cv=w_cv,
                  compensate=False)
    # basket -> GC (I->E): the sparsifying feedback loop
    fixed_connect(BASKET, GC, K("dg_basket_gc", N_basket), w_basket_gc,
                  jittered_delay(d_fast, delay_jitter), w_cv=w_cv)
    # GC -> mossy cells (mossy collaterals in the hilus)
    fixed_connect(GC, MC_LOW,  K("dg_gc_mc", N_gc), w_gc_mc,
                  jittered_delay(d_fast, delay_jitter), w_cv=w_cv)
    fixed_connect(GC, MC_HIGH, K("dg_gc_mc", N_gc), w_gc_mc,
                  jittered_delay(d_fast, delay_jitter), w_cv=w_cv)
    # mossy cells -> GC (associational back-projection, net excitatory but weak)
    fixed_connect(MC, GC, K("dg_mc_gc", len(MC)), w_mc_gc,
                  jittered_delay(d_fast, delay_jitter), w_cv=w_cv)
    # mossy cells -> basket (drive feedback inhibition of GC: the MC "gain control")
    fixed_connect(MC, BASKET, K("dg_mc_basket", len(MC)), w_mc_basket, d_fast, compensate=False)

    # ---- Mossy fibre DG -> CA3 (detonator: low in-degree, high weight) -------
    print("  [DGModule] Wiring mossy fibres GC->CA3 (detonator)...")
    t_mf = time.perf_counter()
    K_mf_sup  = K("dg_mf_ca3_sup",  N_gc)
    K_mf_deep = K("dg_mf_ca3_deep", N_gc)
    if mf_group_frac > 0:
        # Pattern of each granule cell = pattern centre (p / n_patterns) nearest
        # its clustered ring position i / N_gc; pattern of a CA3 cell = its
        # sequence group (contiguous blocks) mod n_patterns. Weights, delays and
        # w_cv exactly as the uniform call below -- only the sampling changes.
        _pos = np.arange(N_gc) / N_gc
        _cen = np.arange(n_patterns) / n_patterns
        _d = np.abs(_pos[:, None] - _cen[None, :])
        _gc_pat = np.argmin(np.minimum(_d, 1.0 - _d), axis=1)
        print(f"  [DGModule] mossy-fibre grouping: group_frac={mf_group_frac} "
              f"({n_patterns} patterns; GC pattern from clustered ring position)")
        for _tgt, _K, _w, _off in [(ca3_sup, K_mf_sup, w_mf_ca3_sup, 37),
                                   (ca3_deep, K_mf_deep, w_mf_ca3_deep, 41)]:
            _n = len(_tgt)
            _ca3_pat = np.minimum(np.arange(_n) // (_n // n_seq_groups),
                                  n_seq_groups - 1) % n_patterns
            grouped_fixed_connect(GC, _tgt, _K, _w, jittered_delay(d_fast, delay_jitter),
                                  n_patterns, mf_group_frac, w_cv=w_cv,
                                  seed=seed_connect + _off,
                                  pre_group_of=_gc_pat, post_group_of=_ca3_pat)
    else:
        fixed_connect(GC, ca3_sup,  K_mf_sup,  w_mf_ca3_sup,
                      jittered_delay(d_fast, delay_jitter), w_cv=w_cv)
        fixed_connect(GC, ca3_deep, K_mf_deep, w_mf_ca3_deep,
                      jittered_delay(d_fast, delay_jitter), w_cv=w_cv)
    n_mf = len(ca3_sup) * K_mf_sup + len(ca3_deep) * K_mf_deep
    print(f"  [DGModule] mossy fibres: ~{n_mf:,} synapses "
          f"(K_sup={K_mf_sup}, K_deep={K_mf_deep})  "
          f"in {time.perf_counter()-t_mf:.2f}s")

    # ---- Recorders ----------------------------------------------------------
    spk_gc      = sim.Create("spike_recorder")
    spk_mc_low  = sim.Create("spike_recorder")
    spk_mc_high = sim.Create("spike_recorder")
    spk_basket  = sim.Create("spike_recorder")
    sim.Connect(GC,      spk_gc)
    sim.Connect(MC_LOW,  spk_mc_low)
    sim.Connect(MC_HIGH, spk_mc_high)
    sim.Connect(BASKET,  spk_basket)

    print(f"  [DGModule] Total DG build: {time.perf_counter()-t0:.1f}s")

    return DGModule(
        GC=GC, MC_LOW=MC_LOW, MC_HIGH=MC_HIGH, BASKET=BASKET,
        spk_gc=spk_gc, spk_mc_low=spk_mc_low, spk_mc_high=spk_mc_high,
        spk_basket=spk_basket,
        N_gc=N_gc, N_mc_low=N_mc_low, N_mc_high=N_mc_high, N_basket=N_basket,
        K_mf_sup=K_mf_sup, K_mf_deep=K_mf_deep, ec_driven=ec_driven,
        pp_gen=pp, pp_rate_mean=pp_rate_mean, pp_rate_sigma=pp_rate_sigma,
        pp_scale=pp_scale,
    )


def dg_pattern_separation_stats(dg_module, sim_ms, window=None, spikes=None):
    """Sparse-coding / pattern-separation metric for the granule population.

    The DG hallmark is a very low active fraction (~2-4% of granule cells per
    input pattern; Chawla et al. 2005, Jung & McNaughton 1993). A high active
    fraction means feedback inhibition is too weak and pattern separation is
    lost -- the DG-specific analog of a failed replay score.

    Returns a dict: active_fraction, n_active, n_gc, mean_rate_hz,
    plus a PASS/FLAG verdict against the 2-4% sparse-coding band.
    """
    if spikes is None:   # this rank's recorder only; under MPI pass the gathered (t, s) instead
        ev = sim.GetStatus(dg_module.spk_gc, "events")[0]
        t = np.asarray(ev["times"]);  s = np.asarray(ev["senders"])
    else:
        t, s = (np.asarray(x) for x in spikes)
    if window is not None:
        m = (t >= window[0]) & (t <= window[1])
        t, s = t[m], s[m]
        dur_s = (window[1] - window[0]) / 1000.0
    else:
        dur_s = sim_ms / 1000.0
    n_active = int(np.unique(s).size)
    frac = n_active / max(dg_module.N_gc, 1)
    mean_hz = len(t) / (max(dg_module.N_gc, 1) * max(dur_s, 1e-9))
    verdict = "PASS" if 0.005 <= frac <= 0.06 else "FLAG"
    return dict(active_fraction=frac, n_active=n_active, n_gc=dg_module.N_gc,
                mean_rate_hz=mean_hz, verdict=verdict)


def run_dg_residual_refresh_hook(dg_module, rng):
    """Re-draw the original GC population's Poisson-residual firing rates.

    build_dg_module drew dg_module.pp_gen's per-cell rates ONCE and never
    touched them again -- confirmed (2026-09-05) to bake in a persistent,
    pattern-independent "loudness" bias strong enough to dominate DG's
    winner-take-all over the real, measurably pattern-locked EC LII
    perforant-path input (see the comment at pp_rates' first draw in
    build_dg_module). Redrawing every epoch, between nest.Simulate() calls
    (same interleaving as every other per-epoch hook here), turns this
    input back into pure trial-to-trial noise instead of a fixed per-cell
    identity, so it can no longer determine which cells win regardless of
    which pattern is active.

    Call once per epoch whenever --dg is on, independent of neurogenesis
    (this refreshes the ORIGINAL population; neurogenesis cohorts' own
    residual generators are refreshed inside run_dg_neurogenesis_hook).
    """
    import simbackend as sim
    n = len(dg_module.pp_gen)
    rates = rng.normal(dg_module.pp_rate_mean * dg_module.pp_scale,
                        dg_module.pp_rate_sigma * dg_module.pp_scale,
                        n).clip(5.0, None)
    sim.SetStatus(dg_module.pp_gen, "rate", rates.tolist())


# ---- Phase 8: DG neurogenesis (adult-born granule cell turnover) ----------
# Young adult-born granule cells are transiently hyperexcitable (lower
# rheobase), receive substantially less perisomatic GABAergic inhibition, and
# show enhanced afferent synaptic gain (Aimone et al. 2009/2011; Marin-Burgin
# et al. 2012) -- then mature into ordinary granule cells indistinguishable
# from the rest of the population over a period here compressed to a few
# epochs. The leading functional hypothesis is TEMPORAL pattern separation:
# a different cohort of hyperexcitable cells is present at any given time, so
# similar experiences separated in time get different codes even when a
# static network would conflate them.
#
# Population size only grows here -- NEST has no clean mid-run node deletion,
# and the claim under test (young cells behave differently) does not require
# old cells to actually die, only new ones to exist. Over a typical 8-14
# epoch run that is a bounded, modest increase (~10-15% of the original
# granule count).

@dataclass
class DGNeurogenesisCohort:
    """One birth-cohort of granule cells, aging toward the mature baseline.

    Holds ONE target-only SynapseCollection (all of this cohort's incoming
    synapses) plus boolean masks and a full weight vector, rather than
    separate per-source-population handles -- SetStatus is always called on
    the full collection with a full-length weight list (non-aged entries,
    e.g. the Poisson residual and MC associational input, write back their
    own unchanged value as a no-op). This is the same technique
    build_homeostasis_hook uses, and for the same reason: see the note in
    run_dg_neurogenesis_hook about why source+target GetConnections is
    never used here.
    """
    gc           : object       # nest.NodeCollection -- this cohort's cells
    birth_epoch  : int
    in_conns     : object       # nest.SynapseCollection, target=gc (ALL incoming)
    pp_mask      : np.ndarray   # bool -- which in_conns entries are EC LII->gc
    inhib_mask   : np.ndarray   # bool -- which in_conns entries are BASKET->gc
    base_weights : np.ndarray   # current full weight vector (mutated + written back)
    pre_idx      : np.ndarray   # index into EC LII population (Phase 10 plasticity;
                                 # only meaningful where pp_mask is True, else -1)
    post_idx     : np.ndarray   # index into THIS cohort's own gc (every entry has
                                 # a valid target here, since in_conns is target=gc)
    pp_gen       : object = None   # nest.NodeCollection -- this cohort's own
                                    # Poisson-residual generators, re-randomized
                                    # every epoch for the same reason
                                    # run_dg_residual_refresh_hook does for the
                                    # original population (see that docstring)


@dataclass
class DGNeurogenesisHook:
    """State for Phase 8 neurogenesis. Built once, then run_dg_neurogenesis_
    hook() is called once per epoch, between nest.Simulate() calls -- exactly
    the same interleaving the STC/mPFC-association hooks already use, which
    is what makes creating/wiring new cells here safe: NEST supports Create/
    Connect/SetStatus freely between Simulate() calls."""
    ec_lii            : object   # nest.NodeCollection, perforant-path source
    ca3_sup           : object
    ca3_deep          : object
    original_n_gc     : int
    maturation_epochs : int
    young_ie          : float
    young_inhib_scale : float
    young_pp_scale    : float
    w_ec_dg           : float    # mature baseline weights, to relax toward
    w_basket_gc       : float
    w_gc_basket       : float
    w_gc_mc           : float
    w_mc_gc           : float
    w_mf_ca3_sup      : float
    w_mf_ca3_deep     : float
    pp_rate_mean      : float
    pp_rate_sigma     : float
    pp_weight         : float
    rng               : object
    cohorts           : list = None


def _dg_refresh_cohort(coh, ec_lii, basket_pop):
    """WORKLOG §71: look a cohort's incoming synapses up again before writing them. On CPU NEST the handles cached at
    birth go stale once later cohorts are connected (analysis/check_hooks.py: 1% of targets still matched), so the
    writes landed on other cells' synapses. base_weights is re-read from NEST, which is the true current state."""
    (coh.in_conns, coh.pp_mask, coh.inhib_mask, coh.base_weights, coh.pre_idx,
     coh.post_idx) = _dg_cache_cohort_incoming(coh.gc, ec_lii, basket_pop)


def _dg_cache_cohort_incoming(gc_pop, ec_lii, basket_pop):
    """Target-only GetConnections snapshot of gc_pop's incoming synapses,
    post-filtered by source in Python. NOT nest.GetConnections(source=,
    target=) -- see run_dg_neurogenesis_hook's note on why. Shared by
    build_dg_neurogenesis_hook (the original population, cohort -1) and
    run_dg_neurogenesis_hook (every later cohort), so the two never drift
    out of sync with each other.
    """
    import simbackend as sim
    in_conns     = sim.GetConnections(target=gc_pop)
    src          = np.array(sim.GetStatus(in_conns, "source"), dtype=np.int64)
    tgt          = np.array(sim.GetStatus(in_conns, "target"), dtype=np.int64)
    base_weights = np.array(sim.GetStatus(in_conns, "weight"), dtype=np.float64)
    ec_map  = {g: i for i, g in enumerate(ec_lii.tolist())}
    bsk_ids = set(basket_pop.tolist())
    gc_map  = {g: i for i, g in enumerate(gc_pop.tolist())}
    pre_idx    = np.array([ec_map.get(g, -1) for g in src], dtype=np.int64)
    pp_mask    = pre_idx >= 0
    inhib_mask = np.array([g in bsk_ids for g in src], dtype=bool)
    post_idx   = np.array([gc_map[g] for g in tgt], dtype=np.int64)
    return in_conns, pp_mask, inhib_mask, base_weights, pre_idx, post_idx


def build_dg_neurogenesis_hook(
    dg_module, ec_lii, ca3_sup, ca3_deep,
    maturation_epochs=4, young_ie=4.0, young_inhib_scale=0.3, young_pp_scale=2.0,
    w_ec_dg=0.15,
    # The rest match build_dg_module's own defaults verbatim -- new cohorts
    # must converge on the SAME mature baseline the original GC population
    # was built with, not independently-chosen values.
    w_basket_gc=-7.0, w_gc_basket=2.5, w_gc_mc=2.0, w_mc_gc=0.6,
    w_mf_ca3_sup=2.5, w_mf_ca3_deep=1.5,
    pp_rate_mean=130.0, pp_rate_sigma=70.0, pp_weight=4.0,
    seed=42,
) -> DGNeurogenesisHook:
    """Builds the hook with an empty cohort list -- the original
    (pre-neurogenesis) granule population is NOT tracked here and gets NO
    plasticity; only cohorts born by run_dg_neurogenesis_hook are ever
    added to hook.cohorts, so run_dg_perforant_plasticity_hook has nothing
    to do until neurogenesis actually births a cohort.

    An earlier version of this also seeded a synthetic "cohort -1" for the
    original population, giving it the same mature-baseline plasticity as
    aged neurogenesis cohorts. Reverted: on MN5 at 12% scale, dg_module.GC
    is 143,990 cells / ~28.65M incoming synapses, and the one-time
    GetConnections(target=...) cache alone cost 50,130-56,536s (14-16
    hours) -- confirmed by two killed MN5 runs (job 45305940, 45305945),
    versus build_mpfc_assoc_hook's comparable cache (~28,800 synapses,
    3.5-4h) at essentially the SAME total kernel size at call time (~5.2M
    conns/VP both cases) -- so the cost tracks the target population's own
    size, not overall kernel size, and does not scale down by reordering.
    Re-touching that many synapses via SetStatus every epoch would not
    scale either. --dg-perforant-stdp therefore now REQUIRES
    --dg-neurogenesis (enforced in argument validation) since without any
    cohorts it would be a silent no-op.
    """
    hook = DGNeurogenesisHook(
        ec_lii=ec_lii, ca3_sup=ca3_sup, ca3_deep=ca3_deep,
        original_n_gc=dg_module.N_gc, maturation_epochs=maturation_epochs,
        young_ie=young_ie, young_inhib_scale=young_inhib_scale,
        young_pp_scale=young_pp_scale, w_ec_dg=w_ec_dg, w_basket_gc=w_basket_gc,
        w_gc_basket=w_gc_basket, w_gc_mc=w_gc_mc, w_mc_gc=w_mc_gc,
        w_mf_ca3_sup=w_mf_ca3_sup, w_mf_ca3_deep=w_mf_ca3_deep,
        pp_rate_mean=pp_rate_mean, pp_rate_sigma=pp_rate_sigma, pp_weight=pp_weight,
        rng=np.random.default_rng(seed + 31), cohorts=[],
    )
    return hook


def _dg_cohort_age_frac(hook, age):
    """0 at birth -> 1 at maturation_epochs, clamped. Shared by
    run_dg_neurogenesis_hook (intrinsic-property relaxation) and
    run_dg_perforant_plasticity_hook (Phase 10 learning-rate relaxation) so
    both age a cohort identically."""
    return min(1.0, age / hook.maturation_epochs) if hook.maturation_epochs > 0 else 1.0


def _permute_per_synapse(obj, order, n):
    """Reorder every per-synapse array (length n) of a hook, including nested namespaces (LIILVHook.M / .S)."""
    for k, v in list(vars(obj).items()):
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n:
            setattr(obj, k, v[order])
        elif isinstance(v, types.SimpleNamespace):
            _permute_per_synapse(v, order, n)


def refresh_hook_conns(run):
    """WORKLOG §71: --dg-neurogenesis connects new cells between Simulate calls, and on CPU NEST that moves the synapses
    behind every cached SynapseCollection (analysis/check_hooks.py: mPFC hooks 0% of targets matched). Look each hook's
    synapses up again and reorder the hook's per-synapse arrays to the new lookup's order. Synapses are matched by
    (source, target, weight); the hook's weight mirror must equal NEST before the move, so a match is exact except
    between multapses with equal source, target and weight, which are interchangeable for the hook."""
    def gid(pop, idx):
        return np.asarray(pop.tolist(), dtype=np.int64)[np.asarray(idx)]

    todo = []
    for h, mod in ((run.stc_hook, run.ec_module), (run.stc_lv_hook, run.stc_lv_mod)):
        if h is not None:
            todo.append(("stc", h, mod.pre_nc, mod.population, "pre_ids", "post_ids_g", None))
    for name, h, pre_m, post_m in (("mpfc_assoc", run.mpfc_assoc_hook, run.eclv_module, run.mpfc_module),
                                   ("mpfc_rec", run.mpfc_rec_hook, run.mpfc_module, run.mpfc_module)):
        if h is not None:
            todo.append((name, h, pre_m.population, post_m.population, "pre_idx", "post_idx", (pre_m.population, post_m.population)))
    if getattr(run, "lii_lv_hook", None) is not None:
        todo.append(("lii_lv", run.lii_lv_hook, run.ec_module.population, run.eclv_module.population, "pre", "post", None))
    for name, h, pre, post, a_src, a_tgt, idx_pops in todo:
        src0, tgt0 = getattr(h, a_src), getattr(h, a_tgt)
        if idx_pops is not None:
            src0, tgt0 = gid(idx_pops[0], src0), gid(idx_pops[1], tgt0)
        c, src, tgt, w = get_conns_between(pre, post)
        src, tgt, w = np.asarray(src), np.asarray(tgt), np.round(np.asarray(w, dtype=float), 5)
        w0 = np.round(np.asarray(h.w, dtype=float), 5) if name != "lii_lv" else w * 0
        if name == "lii_lv":
            w = w * 0
        n = len(src0)
        o_old, o_new = np.lexsort((w0, tgt0, src0)), np.lexsort((w, tgt, src))
        if len(src) != n or not (np.array_equal(src[o_new], src0[o_old]) and np.array_equal(tgt[o_new], tgt0[o_old])
                                 and np.array_equal(w[o_new], w0[o_old])):
            raise RuntimeError(f"refresh_hook_conns: {name}: the re-looked-up synapses do not match the cached ones")
        old_for_new = np.empty(n, dtype=np.int64)
        old_for_new[o_new] = o_old
        _permute_per_synapse(h, old_for_new, n)
        h.conns = c


def run_dg_neurogenesis_hook(hook, dg_module, epoch, rate):
    """Birth one new cohort and age every tracked cohort's INTRINSIC
    properties (excitability, inhibition received) toward maturity. Does
    NOT touch perforant-path weights -- those are governed entirely by
    run_dg_perforant_plasticity_hook now (Phase 10); see that function for
    why a static young-cell weight multiplier was retired in favour of an
    age-dependent LEARNING RATE.

    Call once per epoch (including epoch 0), BEFORE that epoch's
    nest.Simulate(), so newly created cells are wired in time to participate.
    """
    import simbackend as sim

    def _intrinsic_state(age):
        frac = _dg_cohort_age_frac(hook, age)
        inhib_scale = hook.young_inhib_scale + frac * (1.0 - hook.young_inhib_scale)
        ie_val      = hook.young_ie * (1.0 - frac)
        return inhib_scale, ie_val

    # ---- birth a new cohort --------------------------------------------------
    n_new = max(1, round(rate * hook.original_n_gc))
    inhib0, ie0 = _intrinsic_state(0)
    gc_params = dict(a=0.02, b=0.2, c=-65.0, d=8.0, V_m=-65.0, U_m=-13.0, I_e=ie0)
    new_gc = sim.Create("izhikevich", n_new, params=gc_params)
    sim.SetStatus(new_gc, "V_m",
                   hook.rng.normal(-65.0, 4.0, n_new).clip(-75, -55).tolist())

    # perforant path IN: plain baseline weight, same as the mature
    # population, for every cohort regardless of age -- Phase 10 moved the
    # young-cell effect from a static weight multiplier here to the
    # LEARNING RATE in run_dg_perforant_plasticity_hook, so what makes a
    # young cohort's synapses end up different is what they experience
    # while young, not an arbitrary age-indexed scalar.
    K_pp = K("ec_dg_pp", len(hook.ec_lii))
    fixed_connect(hook.ec_lii, new_gc, K_pp, hook.w_ec_dg, 3.0,
                  compensate=False)

    pp_rates = hook.rng.normal(hook.pp_rate_mean, hook.pp_rate_sigma,
                               n_new).clip(5.0, None)
    pp = sim.Create("poisson_generator", n_new)
    sim.SetStatus(pp, "rate", pp_rates.tolist())
    sim.Connect(pp, new_gc, conn_spec="one_to_one",
                 syn_spec={"weight": float(hook.pp_weight), "delay": 1.5})

    K_basket_gc = K("dg_basket_gc", len(dg_module.BASKET))
    fixed_connect(dg_module.BASKET, new_gc, K_basket_gc,
                  hook.w_basket_gc * inhib0, 1.5, compensate=False)

    # associational back-projection IN (MC -> new cells): full K, same
    # reasoning as perforant path / inhibition above. Wired here, BEFORE the
    # GetConnections snapshot below, so that snapshot captures every one of
    # new_gc's incoming connections in a single pass.
    MC = dg_module.MC_LOW + dg_module.MC_HIGH
    fixed_connect(MC, new_gc, K("dg_mc_gc", len(MC)), hook.w_mc_gc, 1.5,
                  compensate=False)

    # Cache ONE target-only GetConnections snapshot of ALL of new_gc's
    # incoming synapses, post-filtered by source in Python -- NOT
    # nest.GetConnections(source=, target=), which forces NEST 3.9 to walk
    # the FULL kernel connectome (>15h on MN5 at 12% scale, confirmed: this
    # exact mistake, made twice per epoch, is what killed the first MN5
    # neurogenesis run at epoch 2/14 after >13h -- see build_homeostasis_
    # hook's docstring for the same lesson learned earlier for CA3). A
    # target-only query walks only new_gc's own incoming slots (a few
    # hundred synapses per cell), the same trick STCHook/homeostasis use.
    in_conns, pp_mask, inhib_mask, base_weights, pre_idx, post_idx = \
        _dg_cache_cohort_incoming(new_gc, hook.ec_lii, dg_module.BASKET)

    # new cells as SOURCE into fixed-size populations (basket recruitment,
    # mossy collaterals, mossy fibre onto CA3): a TOKEN indegree only, not
    # the full K. A fresh full-strength K from every cohort would compound
    # -- each cohort adding another whole K's worth of convergence would
    # inflate basket drive and CA3's mossy-fibre input epoch over epoch.
    # Real young cells are a small fraction of the total granule pool and
    # should perturb their targets proportionally, not repeat the full
    # detonator every time a cohort is born.
    def _token_k(key):
        return max(1, round(TARGET_INDEGREE[key] * n_new / hook.original_n_gc))

    fixed_connect(new_gc, dg_module.BASKET, _token_k("dg_gc_basket"),
                  hook.w_gc_basket, 1.5, compensate=False)
    fixed_connect(new_gc, dg_module.MC_LOW, _token_k("dg_gc_mc"),
                  hook.w_gc_mc, 1.5, compensate=False)
    fixed_connect(new_gc, dg_module.MC_HIGH, _token_k("dg_gc_mc"),
                  hook.w_gc_mc, 1.5, compensate=False)
    fixed_connect(new_gc, hook.ca3_sup, _token_k("dg_mf_ca3_sup"),
                  hook.w_mf_ca3_sup, 1.5, compensate=False)
    fixed_connect(new_gc, hook.ca3_deep, _token_k("dg_mf_ca3_deep"),
                  hook.w_mf_ca3_deep, 1.5, compensate=False)

    # Grow the module: every existing consumer (dg_pattern_separation_stats,
    # pattern_discrimination) just reads dg_module.GC/N_gc, so this is the
    # only change needed for them to see the new cells automatically.
    sim.Connect(new_gc, dg_module.spk_gc)
    dg_module.GC = dg_module.GC + new_gc
    dg_module.N_gc = dg_module.N_gc + n_new

    hook.cohorts.append(DGNeurogenesisCohort(
        gc=new_gc, birth_epoch=epoch, in_conns=in_conns,
        pp_mask=pp_mask, inhib_mask=inhib_mask, base_weights=base_weights,
        pre_idx=pre_idx, post_idx=post_idx, pp_gen=pp))

    # ---- age every tracked cohort's INTRINSIC properties, including the
    # one just born (age 0). Perforant-path weights are NOT touched here --
    # see run_dg_perforant_plasticity_hook.
    for coh in hook.cohorts:
        age = epoch - coh.birth_epoch
        # Poisson-residual refresh runs for EVERY cohort EVERY epoch,
        # regardless of age -- same reason run_dg_residual_refresh_hook
        # refreshes the original population: a fixed per-cell rate becomes
        # a persistent, pattern-independent bias (confirmed 2026-09-05) that
        # would otherwise dominate this cohort's contribution to DG's
        # winner-take-all just as it did for the original population.
        pp_rates = hook.rng.normal(hook.pp_rate_mean, hook.pp_rate_sigma,
                                   len(coh.pp_gen)).clip(5.0, None)
        sim.SetStatus(coh.pp_gen, "rate", pp_rates.tolist())
        if age > hook.maturation_epochs:
            continue  # intrinsic properties already relaxed to baseline
        inhib_scale, ie_val = _intrinsic_state(age)
        _dg_refresh_cohort(coh, hook.ec_lii, dg_module.BASKET)
        coh.base_weights[coh.inhib_mask] = hook.w_basket_gc * inhib_scale
        # SetStatus on the full collection -- non-aged entries (perforant
        # path, Poisson residual, MC associational input) write back their
        # own unchanged value as a no-op, same as run_homeostasis_hook.
        sim.SetStatus(coh.in_conns, "weight", coh.base_weights.tolist())
        sim.SetStatus(coh.gc, "I_e", float(ie_val))

    print(f"  [DGNeurogenesis] epoch {epoch}: +{n_new} new GC (I_e={ie0:+.1f}), "
          f"total N_gc={dg_module.N_gc:,}, {len(hook.cohorts)} cohort(s) tracked")


# ---- Phase 10: EC LII -> GC perforant-path plasticity ----------------------
# Retires the Phase 8 static young_pp_scale weight multiplier. Without any
# learning, "young" vs "old" was purely a function of time-since-birth --
# there was no mechanism by which a granule cell's response could depend on
# WHICH pattern it has been exposed to, so there was no way for a young
# cohort to respond differently to a novel pattern than to a familiar one
# even in principle. This gives EC LII->GC an actual Hebbian rule, using the
# exact same co-activation-potentiates / post-without-pre-depresses
# algorithm as run_mpfc_assoc_hook (EC LV->mPFC) -- see that function's
# docstring for the rule itself. young_pp_scale now multiplies the LEARNING
# RATE (not the weight directly): a young cohort's synapses move toward
# whatever is co-active WHILE THEY ARE YOUNG much faster than a mature
# cohort's would, which is the actual mechanism real adult-born granule
# cells are thought to use (enhanced LTP during a critical period), not an
# arbitrary age-indexed scalar.
#
# Applies ONLY to neurogenesis cohorts (hook.cohorts, birthed by
# run_dg_neurogenesis_hook) -- the original mature GC population is NOT
# tracked and keeps fixed baseline perforant-path weights. An earlier
# version also tracked a synthetic "cohort -1" for the original
# population so every GC had some baseline plasticity; reverted after two
# MN5 runs (12% scale) showed its one-time GetConnections cache alone
# (143,990 cells / ~28.65M synapses) cost 14-16 hours -- most of the 20h
# wall-time budget -- with no epoch of simulation completed either time.
# See build_dg_neurogenesis_hook's docstring for the measurements. This
# means --dg-perforant-stdp is a no-op without --dg-neurogenesis (enforced
# in argument validation), and the effect under test is now simply
# "do young, plastic cohorts show a different response to a novel pattern
# than the static mature population does", not a within-population
# young-vs-baseline comparison.

def run_dg_perforant_plasticity_hook(hook, dg_module, ec_module,
                                     t_swr_start, t_swr_end, epoch,
                                     A_assoc=0.01, A_hetero=0.002,
                                     w_max=1.5, w_min=0.05):
    """Hebbian EC LII -> GC learning, per cohort. Call twice per epoch
    (forward + reverse SWR window), same as run_stc_hook/run_mpfc_assoc_hook.
    """
    import simbackend as sim

    def fired(spk_rec, pop):
        ev = sim.GetStatus(spk_rec, "events")[0]
        t = np.asarray(ev["times"]); s = np.asarray(ev["senders"])
        act = np.unique(s[(t >= t_swr_start) & (t <= t_swr_end)])
        idx = {g: i for i, g in enumerate(pop.tolist())}
        m = np.zeros(len(pop), dtype=bool)
        for g in act:
            i = idx.get(int(g))
            if i is not None:
                m[i] = True
        return m

    pre_fired = fired(ec_module.spike_rec, ec_module.population)

    for coh in hook.cohorts:
        age = epoch - coh.birth_epoch
        frac = _dg_cohort_age_frac(hook, age)
        a_eff = A_assoc * (hook.young_pp_scale + frac * (1.0 - hook.young_pp_scale))

        _dg_refresh_cohort(coh, hook.ec_lii, dg_module.BASKET)
        post_fired = fired(dg_module.spk_gc, coh.gc)
        pre_a  = np.zeros(len(coh.base_weights), dtype=bool)
        pre_a[coh.pp_mask] = pre_fired[coh.pre_idx[coh.pp_mask]]
        post_a = post_fired[coh.post_idx]

        both   = coh.pp_mask & pre_a & post_a     # Hebbian: co-activation -> potentiate
        hetero = coh.pp_mask & post_a & ~pre_a    # post without pre -> weak depression
        coh.base_weights[both]   = np.minimum(coh.base_weights[both]   + a_eff,   w_max)
        coh.base_weights[hetero] = np.maximum(coh.base_weights[hetero] - A_hetero, w_min)
        # SetStatus on the full collection -- non-pp entries (inhibition,
        # Poisson residual, MC associational input) write back their own
        # unchanged value as a no-op, same as run_homeostasis_hook.
        sim.SetStatus(coh.in_conns, "weight", coh.base_weights.tolist())


# ============================================================================
# CA3 pattern completion  (auto-association probe)
# ============================================================================
#
# Pattern separation (DG, above) and pattern completion (CA3) are the classic
# complementary pair. Completion is CA3's auto-associative hallmark: a PARTIAL
# cue of a stored assembly is restored to the full pattern by the recurrent
# collaterals. The sequence-replay experiment never tests this -- its triggers
# activate a whole group. This probe cues only a fraction of one group and
# measures how much of the REST the recurrent loop reactivates.
#
# Clean isolation: the probe runs on a network built with the between-group
# sequence chain OFF (w_seq_fwd = w_seq_bwd = 0) so no hetero-associative
# propagation contaminates the measurement -- only the within-group recurrence
# (sup_local, the auto-associative loop) can complete the pattern. The control
# ablates that loop (w_sup_local = 0); completion should then collapse, proving
# the recurrent collaterals -- not the cue -- did the work (Marr 1971;
# Nakazawa et al. 2002, CA3-NMDA knockout abolishes completion).

def make_partial_cue(group_cells, cue_frac, start_ms, dur_ms,
                     rate, weight, rng, delay=1.0):
    """Drive only a random `cue_frac` subset of one group's cells.

    Returns (cued_ids, uncued_ids) as int arrays so the completion measurement
    can separate the cue from the cells the recurrent loop must recover.
    """
    cells   = np.asarray([int(i) for i in group_cells], dtype=np.int64)
    n_cue   = max(1, int(round(cue_frac * len(cells))))
    cued    = np.sort(rng.choice(cells, size=n_cue, replace=False))
    uncued  = np.setdiff1d(cells, cued)
    gens = sim.Create("poisson_generator", len(cued), params={
        "rate": float(rate), "start": float(start_ms),
        "stop":  float(start_ms + dur_ms),
    })
    sim.Connect(gens, sim.NodeCollection([int(i) for i in cued]),
                 conn_spec="one_to_one",
                 syn_spec={"weight": float(weight), "delay": float(delay)})
    return cued, uncued


def completion_index(spk_times, spk_senders, cued, uncued, win_start, win_stop):
    """Fraction of un-cued assembly cells reactivated within the window.

    completion = |uncued cells that fired| / |uncued cells|
    cue_recall = |cued cells that fired|  / |cued cells|   (sanity: ~1.0)

    A high completion with a small cue is auto-association; near-zero
    completion (with cue_recall still ~1) is the ablated / no-recurrence case.
    """
    m = (spk_times >= win_start) & (spk_times <= win_stop)
    fired = np.unique(spk_senders[m])
    # NaN (not 0) when the cue is the whole assembly: there is nothing to
    # complete, so completion is undefined rather than failed.
    comp = (np.intersect1d(uncued, fired).size / uncued.size
            if uncued.size else float("nan"))
    rec  = np.intersect1d(cued,   fired).size / max(cued.size, 1)
    return dict(completion=comp, cue_recall=rec,
                n_uncued=int(uncued.size), n_cued=int(cued.size),
                n_uncued_fired=int(np.intersect1d(uncued, fired).size))


def pattern_recall_specificity(mpfc_module, epoch_pattern, n_epochs, epoch_ms,
                               swr_wins, t_start, n_patterns, cue_frac,
                               trials_per_pattern=4, iti_ms=250.0, win_ms=80.0,
                               n_perm=2000, seed=11, fixed_cue=False, plant_dw=0.0,
                               assemblies_from=None):
    """Gate G2: after the hippocampal lesion, does a partial cue of pattern p's
    cortical assembly reactivate p's assembly rather than the others?

    1. Assemblies are FUNCTIONAL, read from the consolidation run: each mPFC
       cell's mean SWR-window spike count per pattern; a cell belongs to the
       pattern it prefers most (strength = preferred minus mean of the rest,
       relative to its mean). Each assembly keeps its m most strongly
       preferring cells, m equal across patterns, so no pattern wins by size.
    2. Interleaved trials from t_start, iti_ms apart: cue cue_frac of pattern
       p's assembly (cortical_recall_probe), score [t, t + win_ms]. For every
       assembly q, the response is the fraction of its cells that fired,
       excluding that trial's cued cells.
    3. Specificity per trial = response of the cued pattern's assembly minus
       the mean response of the others. Significance: shuffle which pattern
       each trial cued (n_perm). A pre-cue window gives the baseline.

    Schedules the cues and simulates; returns a dict of results.
    """
    import simbackend as sim
    rng = np.random.default_rng(seed)
    gids = np.asarray(mpfc_module.population.tolist(), dtype=np.int64)
    g0, N = int(gids[0]), len(gids)
    ev = sim.GetStatus(mpfc_module.spike_rec, "events")[0]
    t, snd = np.asarray(ev["times"]), np.asarray(ev["senders"])
    ep = (t // epoch_ms).astype(int)
    r = t - ep * epoch_ms
    m = np.zeros(len(t), bool)
    for a, b in swr_wins:
        m |= (r >= a) & (r <= b)
    m &= ep < n_epochs
    cnt = np.zeros((n_epochs, N))
    np.add.at(cnt, (ep[m], snd[m] - g0), 1)
    pats = np.asarray(epoch_pattern[:n_epochs])
    R = np.stack([cnt[pats == q].mean(0) if (pats == q).any() else np.zeros(N)
                  for q in range(n_patterns)])                     # (P, N)
    pref = np.argmax(R, 0)
    others = (R.sum(0) - R.max(0)) / max(n_patterns - 1, 1)
    strength = (R.max(0) - others) / (R.mean(0) + 1e-9)
    ok = R.max(0) > 0
    cand = [np.flatnonzero(ok & (pref == q) & (strength > 0)) for q in range(n_patterns)]
    msize = min(len(c) for c in cand)
    if msize < 4:
        return dict(ok=False, reason=f"assemblies too small (min {msize} cells)")
    assemblies = [gids[c[np.argsort(-strength[c])][:msize]] for c in cand]
    if assemblies_from is not None:
        import h5py
        with h5py.File(assemblies_from, "r") as _f:
            _A = np.asarray(_f["g2_recall/assemblies"][:], dtype=np.int64)
        if not np.isin(_A, gids).all():
            raise ValueError(f"--g2-assemblies-from {assemblies_from}: GIDs not in this mPFC")
        assemblies = [a for a in _A]
        msize = _A.shape[1]
        print(f"  [g2] assemblies from {assemblies_from} ({_A.shape[0]} x {msize})")

    # --plant-trace: test-only positive control. Add plant_dw mV to every
    # recurrent mPFC synapse inside one assembly, before the first cue.
    n_planted = 0
    if plant_dw > 0:
        _c, _src, _tgt, _w = get_conns_between(mpfc_module.population,
                                               mpfc_module.population)
        lab = np.full(N, -1)
        for q, A in enumerate(assemblies):
            lab[A - g0] = q
        a_, b_ = lab[np.asarray(_src) - g0], lab[np.asarray(_tgt) - g0]
        inside = (a_ >= 0) & (a_ == b_)
        _w = np.asarray(_w, dtype=float)
        _w[inside] += plant_dw
        sim.SetStatus(_c, "weight", _w)
        n_planted = int(inside.sum())
        _back = np.asarray(sim.GetStatus(_c, "weight"), dtype=float).reshape(-1)
        if not np.allclose(_back, _w, atol=1e-5):
            raise RuntimeError("--plant-trace: weights did not take effect")
        print(f"  [plant-trace] +{plant_dw} mV on {n_planted} within-assembly synapses")

    order = []
    for _ in range(trials_per_pattern):
        order += list(rng.permutation(n_patterns))
    order = np.asarray(order)
    t_cues = t_start + iti_ms * np.arange(len(order))
    # --g2-fixed-cue: one cue subset per pattern for all its trials, so a
    # decoder can drop every cue cell and read only the cells the cue did
    # not drive directly. Off: a new random subset per trial (old behaviour).
    cue_sets = None
    if fixed_cue:
        n_cue = max(1, int(round(cue_frac * msize)))
        cue_sets = [np.sort(rng.choice(A, size=n_cue, replace=False)) for A in assemblies]
    cued = []
    for k, q in enumerate(order):
        if cue_sets is not None:
            c, _u = cortical_recall_probe(mpfc_module, cue_sets[q], 1.0,
                                          float(t_cues[k]), rng=rng)
        else:
            c, _u = cortical_recall_probe(mpfc_module, assemblies[q], cue_frac,
                                          float(t_cues[k]), rng=rng)
        cued.append(c)
    sim.Simulate(float(t_cues[-1] - sim.GetKernelStatus("biological_time")
                        + iti_ms))
    ev = sim.GetStatus(mpfc_module.spike_rec, "events")[0]
    t, snd = np.asarray(ev["times"]), np.asarray(ev["senders"])

    def resp(w0, w1, exclude):
        fired = np.unique(snd[(t >= w0) & (t <= w1)])
        out = []
        for A in assemblies:
            A_ = np.setdiff1d(A, exclude)
            out.append(np.intersect1d(A_, fired).size / max(A_.size, 1))
        return np.asarray(out)

    Rt = np.stack([resp(tc, tc + win_ms, cued[k]) for k, tc in enumerate(t_cues)])
    base = resp(t_start - win_ms - 20.0, t_start - 20.0, np.array([], dtype=np.int64))
    cue_recall = np.array([np.isin(cued[k], np.unique(
        snd[(t >= tc) & (t <= tc + win_ms)])).mean() for k, tc in enumerate(t_cues)])

    def spec(lab):
        own = Rt[np.arange(len(lab)), lab]
        oth = (Rt.sum(1) - own) / max(n_patterns - 1, 1)
        return own - oth
    sp = spec(order)
    null = np.array([spec(rng.permutation(order)).mean() for _ in range(n_perm)])
    p = (np.sum(null >= sp.mean()) + 1) / (n_perm + 1)
    return dict(ok=True, assembly_size=int(msize), order=order, t_cues=t_cues,
                responses=Rt, baseline=base, cue_recall=cue_recall,
                specificity=sp, specificity_mean=float(sp.mean()), p=float(p),
                own=np.array([Rt[k, q] for k, q in enumerate(order)]),
                assemblies=np.stack(assemblies), n_planted=n_planted,
                cue_sets=(np.stack(cue_sets) if cue_sets is not None else None))


def run_pattern_completion(cfg, n_threads, cue_fracs,
                           ablate=False, cue_rate=2600.0, cue_weight=2.5,
                           cue_dur_ms=16.0, win_ms=60.0, gap_ms=150.0,
                           prime_rate=250.0, w_sup_local=3.0, w_ca3_ie_sup=-0.5,
                           seed=42, master_seed=None):
    """Auto-association probe: partial cue -> recurrent completion of a group.

    Builds a CA3 with the between-group sequence chain OFF (so no replay
    propagation contaminates the measurement). Only the within-group recurrence
    (sup_local) can restore the pattern. `ablate=True` zeroes sup_local -- the
    control in which completion should vanish while cue_recall stays ~1.

    Priming
    -------
    The first (cold-baseline) version returned 0 completion everywhere: from
    rest, cued cells recruited CA3's fast feedback inhibition (E->I->E ~3 ms)
    before the slower within-group recurrence (sup_local at the 4 ms sequence
    delay) could ignite the un-cued cells. Biologically, completion happens
    during a sharp-wave, when CA3 is broadly depolarised. `prime_rate` gives
    CA3 SUP a subthreshold background so cells sit near threshold (low baseline
    firing) and cue-driven recurrence can tip them over. The pre-cue baseline
    window is measured over an equal-length slice and subtracted, so priming
    cannot manufacture a false completion signal -- if priming alone fired the
    un-cued cells, baseline would rise by the same amount.

    Each cue fraction is delivered to a DISTINCT group at a DISTINCT time
    (spaced by gap_ms) so all fractions are swept in one build.
    """
    # Auto-association needs the within-group recurrence to be able to win
    # locally against feedback inhibition -- the replay-tuned default
    # (w_sup_local 0.90 vs INT->SUP -2.0) cannot, so the probe strengthens the
    # recurrence and weakens the inhibition. These apply ONLY to this isolated
    # probe build; replay runs keep the -2.0 / 0.90 defaults.
    print(f"\n  [PatternCompletion] build: ablate={ablate}  "
          f"cue_fracs={cue_fracs}  cue(rate={cue_rate},w={cue_weight})  "
          f"prime_rate={prime_rate}  w_sup_local={0.0 if ablate else w_sup_local}  "
          f"w_ca3_ie_sup={w_ca3_ie_sup}")

    net = build_replay_network(
        N_ca3_sup      = cfg["N_ca3_sup"],
        N_ca3_deep     = cfg["N_ca3_deep"],
        N_ca3_int_sup  = cfg["N_ca3_int_sup"],
        N_ca3_int_deep = cfg["N_ca3_int_deep"],
        N_ca1_pyr      = cfg["N_ca1_pyr"],
        N_ca1_basket   = cfg["N_ca1_basket"],
        N_ca1_olm      = cfg["N_ca1_olm"],
        n_seq_groups   = cfg["n_seq_groups"],
        n_threads      = n_threads,
        # isolate auto-association: no sequence chain, no replay stimulation
        trigger_on=False, scaffold_on=False, theta_on=False,
        w_seq_fwd=0.0, w_seq_bwd=0.0, w_deep_fwd=0.0,
        w_sup_local=(0.0 if ablate else w_sup_local),
        w_ca3_ie_sup=w_ca3_ie_sup,
        # sharp-wave-like priming: CA3 SUP near threshold, low baseline firing,
        # so cue-driven recurrence can complete. Other external drive off; INT
        # drive off leaves feedback inhibition responsive rather than tonic.
        suppress_dg_drive=True,
        rate_ec_ca3_sup=0.0, rate_ec_ca3_deep=0.0,
        rate_ca3_drive_sup=prime_rate, rate_ca3_drive_deep=0.0,
        rate_drive_ca3_int_sup=0.0, rate_drive_ca3_int_deep=0.0,
        # --seed: same kernel/connection seeding as the main run
        **({} if master_seed is None else
           dict(master_seed=master_seed, seed_connect=master_seed)),
    )

    rng    = np.random.default_rng(seed)
    groups = net["ca3_sup_groups"]
    n_grp  = len(groups)
    if len(cue_fracs) > n_grp:
        raise ValueError(f"{len(cue_fracs)} cue fractions but only {n_grp} groups; "
                         f"use --scale with more groups or fewer fractions.")

    # Assign each fraction to its own group, spread across the middle of the
    # sequence (avoid the endpoint groups 0 and n-1, which are smaller targets
    # for replay elsewhere and keep the probe comparable across scales).
    grp_choices = np.linspace(1, n_grp - 2, num=len(cue_fracs)).round().astype(int)
    t0 = 100.0   # baseline window is [0, t0]
    cues = []
    t = t0
    for frac, gidx in zip(cue_fracs, grp_choices):
        cued, uncued = make_partial_cue(groups[int(gidx)], frac, t, cue_dur_ms,
                                        cue_rate, cue_weight, rng)
        cues.append((frac, int(gidx), t, cued, uncued))
        t += gap_ms
    total_ms = t + gap_ms

    print(f"  [PatternCompletion] simulating {total_ms:.0f} ms "
          f"({len(cues)} cues, gap={gap_ms:.0f} ms)...")
    sim.Simulate(total_ms)

    t_sup, s_sup = _get_spikes(net["spk_ca3_sup"])
    results = []
    for frac, gidx, tc, cued, uncued in cues:
        ci   = completion_index(t_sup, s_sup, cued, uncued, tc, tc + win_ms)
        # baseline over an EQUAL-length quiet slice just before the first cue,
        # so completion-above-baseline is a fair comparison
        base = completion_index(t_sup, s_sup, cued, uncued, t0 - win_ms, t0)
        results.append(dict(cue_frac=float(frac), group=gidx, t_cue=tc,
                            completion=ci["completion"],
                            completion_baseline=base["completion"],
                            cue_recall=ci["cue_recall"],
                            n_cued=ci["n_cued"], n_uncued=ci["n_uncued"],
                            n_uncued_fired=ci["n_uncued_fired"]))
    return results


def print_pattern_completion(intact, ablated):
    print(f"\n{'='*72}")
    print("CA3 PATTERN COMPLETION  (auto-association: partial cue -> full pattern)")
    print(f"{'='*72}")
    print(f"  {'cue%':>6s} {'grp':>4s} | {'intact':>18s} | {'ablated (sup_local=0)':>22s}")
    print(f"  {'':>6s} {'':>4s} | {'compl':>7s} {'recall':>7s} base | {'compl':>7s} {'recall':>7s}")
    abl = {r["group"]: r for r in ablated} if ablated else {}
    passes = 0
    n_valid = 0
    for r in intact:
        a = abl.get(r["group"], {})
        ci, ai = r["completion"], a.get("completion", float("nan"))
        if np.isnan(ci):                       # full-cue row: nothing to complete
            print(f"  {r['cue_frac']*100:5.0f}% {r['group']:>4d} | "
                  f"{'   n/a':>7s} {r['cue_recall']:7.2f} {'  - ':>4s} | "
                  f"{'   n/a':>7s} {a.get('cue_recall', float('nan')):7.2f}")
            continue
        n_valid += 1
        # auto-association signature: substantial completion intact, near-zero ablated
        good = (ci - r["completion_baseline"] > 0.3) and (np.isnan(ai) or ci - ai > 0.3)
        passes += int(good)
        mark = "  <-" if good else ""
        print(f"  {r['cue_frac']*100:5.0f}% {r['group']:>4d} | "
              f"{ci:7.2f} {r['cue_recall']:7.2f} {r['completion_baseline']:4.2f} | "
              f"{ai:7.2f} {a.get('cue_recall', float('nan')):7.2f}{mark}")
    if ablated:
        print(f"\n  Auto-association confirmed for {passes}/{n_valid} testable cue levels "
              f"(intact completion >> baseline AND >> ablated).")
        print("  A sharp rise in the intact column as cue% grows, with the ablated")
        print("  column flat near 0, is the recurrent-completion signature (Marr 1971).")
    print(f"{'='*72}")


# ============================================================================
# EC LII/III module  (Phase 1 cortical addition)
# ============================================================================

@dataclass
class ECModule:
    """
    Entorhinal cortex layer II/III — minimal cortical consolidation target.

    Kept as a self-contained dataclass so it can be built optionally (via
    --ec-lii) without touching any existing hippocampal code.

    CA1→EC synapses use static_synapse (fast parallel connect on NEST 3.9.0).
    STDP weight updates are applied by the Python STC hook between SWR events
    via GetConnections(pre_nc, population) + GetStatus/SetStatus (Phase 2).

    Why GetConnections is NOT called at build time
    -----------------------------------------------
    nest.GetConnections(source, target) scans ALL synapses in the kernel to
    find matching source/target pairs.  With 226M hippocampal synapses already
    in the kernel, that scan runs at ~32k syn/s and takes ~2 hours.  Instead,
    we store the pre/post NodeCollections and call GetConnections only when the
    STC hook actually needs weights — at which point we will use
    GetConnections(target=EC_LII) which scans only EC neurons' incoming slots
    (~600k synapses) rather than all 226M.

    Attributes
    ----------
    population  NEST NodeCollection  — EC LII/III stellate cells
    spike_rec   NEST NodeCollection  — spike recorder
    pre_nc      NEST NodeCollection  — CA1 PYR source population (for STC hook)
    N           neuron count
    K_ca1_ec    in-degree of the CA1→EC projection
    w_init      initial synaptic weight
    """
    population    : object   # nest.NodeCollection  — EC LII/III
    spike_rec     : object   # nest.NodeCollection  — EC spike_recorder
    ca1_spike_rec : object   # nest.NodeCollection  — CA1 PYR spike_recorder (for STC)
    pre_nc        : object   # nest.NodeCollection  — CA1 PYR neurons (reference)
    N             : int
    K_ca1_ec   : int
    w_init     : float
    group_of   : object = None   # int array: group label per EC LII cell (ec_lii_group_labels)
    ff_pv      : object = None   # nest.NodeCollection -- feedforward PV pool (--ec-lii-ff-inhib)



# ============================================================================
# Phase 3 — EC Layer V and mPFC modules
# ============================================================================

@dataclass
class ECLVModule:
    """
    Entorhinal cortex Layer V — closes the hippocampo-cortical loop.

    EC LV pyramidal cells (burst-capable, layer-5 type) receive:
      • CA1 PYR input  : direct projection from hippocampus (K=30, static)
      • EC LII input   : within-EC feedforward (K=20, static)
    And project back to:
      • CA3 SUP        : feedback closes the loop (K=5, static_synapse)
      • mPFC           : downstream cortical consolidation target

    Biological references
    ----------------------
    EC LV principal cells receive direct CA1 input (Köhler 1985) and project
    to deep-layer cortex including mPFC (Insausti et al. 1987).  The CA1→LV
    projection is denser than CA1→LII, making EC LV the primary readout of
    hippocampal output.  The LV→CA3 feedback (via the angular bundle) provides
    the cortical re-entry that sustains offline replay without external drive.
    """
    population  : object  # NodeCollection — EC LV pyramids
    spike_rec   : object  # NodeCollection — spike recorder
    N           : int
    K_ca1_lv    : int     # in-degree from CA1 PYR
    K_eclii_lv  : int     # in-degree from EC LII
    w_init      : float
    ff_pv       : object = None   # nest.NodeCollection -- feedforward PV pool (--ec-lv-ff-inhib)


@dataclass
class MPFCModule:
    """
    Medial prefrontal cortex — terminal cortical consolidation target.

    Receives convergent input from EC LV.  The weight distribution of
    EC LV → mPFC synapses (tracked via the STC hook analogue in Phase 3)
    represents the final "cortical engram" — the stable long-term memory
    trace that persists after hippocampal lesion.

    Biological references
    ----------------------
    mPFC receives a dense projection from EC LV (Insausti 1993) and shows
    place-cell-like activity during sleep replay (Peyrache et al. 2009).
    Remote memory is maintained by mPFC even after hippocampal lesion
    (Frankland & Bontempi 2005) — the endpoint this module models.
    """
    population  : object  # NodeCollection — mPFC layer-5 pyramids
    spike_rec   : object  # NodeCollection — spike recorder
    N           : int
    K_eclv_mpfc : int     # in-degree from EC LV
    w_init      : float
    INT         : object = None   # NodeCollection — FS interneurons (lateral inhibition)
    spk_int     : object = None
    N_int       : int   = 0

def build_ec_lii(
    ca1_pyr,
    ca1_spike_rec,           # spike_recorder for CA1 PYR (net["spk_pyr"])
    N_ec_lii     : int,
    K_ca1_ec     : int   = 50,
    w_ca1_ec     : float = 0.30,   # K=50 -> 15 mV volley (0.75x threshold)
    delay_ca1_ec : float = 3.0,   # axonal conduction delay CA1→EC [ms]
    delay_jitter : float = 0.0,   # per-synapse jitter (Phase C); 0 = scalar
    delay_jitter_wcomp: float = 1.0,  # weight scale when jitter>0 (rate matching)
    rate_bg      : float = 0.0,   # EC background Poisson drive set to ZERO.
                                   # CA1→EC K=50 inputs at 7.5 Hz provides 375 Hz
                                   # of drive → EC fires at ~5-8 Hz from CA1 alone.
                                   # During SWR bursts only CA1-driven EC neurons
                                   # fire → selective PRP → gradual consolidation.
                                  # (2-6× bio target of 5-15 Hz), causing every EC
                                  # neuron to fire in every SWR window → non-selective
                                  # PRP accumulation.  Target: EC baseline ~8 Hz.
    w_bg         : float = 1.5,
    ca1_ec_group_frac: float = 0.0,  # >0: group-clustered CA1->EC (RESULTS SS25)
    ec_group_of  : object = None,    # EC LII group labels (default: index mod n_groups)
    n_groups     : int   = None,     # CA3 sequence-group count (for the above)
    seed_connect : int   = 42,
) -> ECModule:
    """
    Create EC LII/III population and wire it to CA1 with static synapses.

    Neuron model
    ------------
    Izhikevich stellate-cell parameters (regular spiking, lightly adapting):
    a=0.02, b=0.2, c=-65, d=6.  Initial membrane potential -65 mV.

    CA1 → EC projection
    -------------------
    Rule         : pairwise_bernoulli  p = K / N_ca1
    Synapse model: static_synapse  ← fast parallel C++ kernel on NEST 3.9.0
    Delay        : 3 ms (hippocampal-entorhinal axonal conduction)

    Why static_synapse, not stdp_synapse
    -------------------------------------
    On NEST 3.9.0 / MN5, ANY Connect() call using stdp_synapse runs at
    ~80-300 synapses/s regardless of connection rule.  static_synapse
    uses the vectorised parallel kernel.  STDP weight updates are applied
    by the Python STC hook between SWR events (Phase 2).

    Why fixed_indegree, not pairwise_bernoulli
    -------------------------------------------
    Three combinations were tested on MN5 before finding what works:

      fixed_indegree  + stdp_synapse   → ~300 syn/s  (stdp serial path)
      pairwise_bern.  + stdp_synapse   → ~86  syn/s  (both problems)
      pairwise_bern.  + static_synapse → hangs ~2h   (O(N_pre×N_post) pair
                                          iteration: 55k×12k = 662M checks)
      fixed_indegree  + static_synapse → <0.1s        ← this one

    fixed_indegree samples K sources per post neuron — O(K × N_post) — and
    never iterates the full pre×post matrix, matching the Schaffer collateral
    pattern that completes 165M synapses in 3s.

    Returns
    -------
    ECModule — holds the synapse collection handle for the STC hook.
    """
    import simbackend as sim

    t0    = time.perf_counter()
    N_ca1 = len(ca1_pyr)
    K     = min(K_ca1_ec, N_ca1)          # clamp to pre-population size
    n_exp = int(N_ec_lii * K)

    print(f"\n  [ECModule] Building EC LII/III")
    print(f"  [ECModule]   N_ec={N_ec_lii:,}  N_ca1={N_ca1:,}  "
          f"K={K}  expected_synapses={n_exp:,}")

    # ---- Stellate cell (Izhikevich) ----------------------------------------
    EC_LII = sim.Create("izhikevich", N_ec_lii,
                         params=het_params(dict(a=0.02, b=0.2, c=-65.0, d=6.0,
                                                V_m=-65.0, U_m=-13.0, I_e=0.0),
                                           N_ec_lii, cortex_rng(21)))
    # Graded excitability, as every hippocampal population already has. With a
    # uniform V_m every cell is identical, so a synchronous volley fires all of
    # them or none -- nothing for lateral inhibition to select between, and no
    # sparse code can form however strong that inhibition is.
    sim.SetStatus(EC_LII, "V_m",
                   cortex_rng(11).normal(-65.0, 4.0, N_ec_lii)
                   .clip(-75, -55).tolist())
    # PERSISTENT excitability spread. V_m heterogeneity above is only a
    # transient -- every initial condition relaxes to the same rest (-70), which
    # is why adding it left EC LII at 87% active. I_e shifts the rest/threshold
    # gap itself (gap = 25*sqrt(0.64 - 0.16*I_e)), so with I_e ~ N(0.0, 1.5) the
    # gap spans ~15-24 mV and a near-threshold volley recruits only the
    # excitable tail.
    sim.SetStatus(EC_LII, "I_e",
                   cortex_rng(21, 1).normal(0.0, 1.5, len(EC_LII))
                   .clip(-3.0, 3.0).tolist())

    # ---- Tonic background drive --------------------------------------------
    bg = sim.Create("poisson_generator", N_ec_lii, params={"rate": float(rate_bg)})
    sim.Connect(bg, EC_LII, conn_spec="one_to_one",
                 syn_spec={"weight": float(w_bg), "delay": 1.0})

    # ---- CA1 → EC : fixed_indegree + static_synapse ------------------------
    # Each EC neuron receives exactly K inputs drawn randomly from CA1.
    # O(K × N_post) — same algorithm as Schaffer collaterals, confirmed fast.
    # STDP updates applied by Python STC hook (Phase 2).
    t_conn = time.perf_counter()
    _w_ca1_ec = float(w_ca1_ec) * (delay_jitter_wcomp if delay_jitter>0 else 1.0)
    if ca1_ec_group_frac > 0:
        # Follow CA3 group identity one more hop: CA1 PYR cell i's "group" is
        # the home group it got as a grouped Schaffer target (i mod n_groups),
        # and each EC LII cell draws ca1_ec_group_frac of its K inputs from
        # one such CA1 group. Weight and delay exactly as the uniform branch
        # (static, no wcomp, no weight jitter) -- only the sampling changes.
        print(f"  [ECModule] CA1->EC group clustering: group_frac="
              f"{ca1_ec_group_frac} ({n_groups} groups, CA1 group = index mod "
              f"{n_groups}, EC home group = index mod {n_groups})")
        grouped_fixed_connect(
            ca1_pyr, EC_LII, K, _w_ca1_ec,
            jittered_delay(delay_ca1_ec, delay_jitter),
            n_groups, ca1_ec_group_frac, w_cv=0.0, compensate=False,
            seed=seed_connect + 7,
            pre_group_of=np.arange(len(ca1_pyr)) % n_groups,
            post_group_of=ec_group_of)
    else:
        sim.Connect(
            ca1_pyr,
            EC_LII,
            conn_spec={"rule": "fixed_indegree", "indegree": K},
            syn_spec={"synapse_model": "static_synapse",
                      "weight": _w_ca1_ec,
                      "delay":  jittered_delay(delay_ca1_ec, delay_jitter)},
        )
    dt_conn = time.perf_counter() - t_conn

    # Do NOT call GetConnections here — it scans all 226M synapses in the
    # kernel at ~32k syn/s (2+ hours).  Phase 2 STC hook will use
    # GetConnections(target=EC_LII) which only scans EC neurons' ~600k
    # incoming slots.  Store NodeCollections for that deferred call.
    n_actual = int(N_ec_lii * K)   # exact for fixed_indegree
    rate     = n_actual / max(dt_conn, 1e-6)

    print(f"  [ECModule] CA1→EC static: {n_actual:,} synapses  "
          f"in {dt_conn:.2f}s  ({rate:,.0f} syn/s)")
    if rate < 1_000_000:
        print(f"  [ECModule] WARNING: {rate:,.0f} syn/s — expected >1M syn/s for "
              f"fixed_indegree + static_synapse on this build.")

    # ---- Spike recorder ----------------------------------------------------
    spk_ec = sim.Create("spike_recorder")
    sim.Connect(EC_LII, spk_ec)

    print(f"  [ECModule] Total EC build: {time.perf_counter()-t0:.1f}s")

    return ECModule(
        population    = EC_LII,
        spike_rec     = spk_ec,
        ca1_spike_rec = ca1_spike_rec,
        pre_nc        = ca1_pyr,
        N             = N_ec_lii,
        K_ca1_ec      = K,
        w_init        = w_ca1_ec,
        group_of      = ec_group_of,
    )


def build_ff_inhibition(module, ca1_pyr, w_inh, seed,
                        K_in=200, w_in=0.3, K_out=40, delay=1.0, label="EC LII"):
    """Feedforward PV inhibition onto an EC population (WORKLOG sections 8-10, experiment).

    `module` is the EC LII or EC LV module; the pool is stored as module.ff_pv.

    A pool of fast-spiking cells (N_ec / 10) gets the same CA1 PYR output as
    EC LII and inhibits EC LII. The inhibition grows with the size of the CA1
    burst, so EC LII cells compete on their relative input instead of on
    their own excitability. Inhibition onto MEC LII stellate cells comes from
    fast-spiking PV+ interneurons (Couey et al. 2013).

    Wired with numpy (fixed in-degree, multapses allowed) and node-ID arrays,
    not with NEST's RNG: the NEST random streams, and so all Poisson noise in
    the run, stay the same as in a run without this pool.
    """
    import simbackend as sim
    N_pv = max(1, module.N // 10)
    PV = sim.Create("izhikevich", N_pv, params=dict(a=0.1, b=0.2, c=-65.0, d=2.0))
    rng = np.random.default_rng(seed)
    ca1 = np.asarray(ca1_pyr.tolist(), dtype=np.int64)
    pv = np.asarray(PV.tolist(), dtype=np.int64)
    ec = np.asarray(module.population.tolist(), dtype=np.int64)
    # node-ID arrays need per-synapse weight and delay arrays
    n_in, n_out = N_pv * K_in, len(ec) * K_out
    sim.Connect(ca1[rng.integers(0, len(ca1), n_in)], np.repeat(pv, K_in), "one_to_one",
                {"synapse_model": "static_synapse", "weight": np.full(n_in, float(w_in)),
                 "delay": np.full(n_in, float(delay))})
    sim.Connect(pv[rng.integers(0, N_pv, n_out)], np.repeat(ec, K_out), "one_to_one",
                {"synapse_model": "static_synapse", "weight": np.full(n_out, float(w_inh)),
                 "delay": np.full(n_out, float(delay))})
    print(f"  [FFInhib] feedforward PV inhibition onto {label}: {N_pv} cells, "
          f"CA1->PV K={K_in} w={w_in}, PV->{label} K={K_out} w={w_inh}")
    module.ff_pv = PV
    return PV


# ============================================================================
# Phase 2 — Python STC (Synaptic Tagging and Capture) hook
# ============================================================================

@dataclass
class STCHook:
    """
    Between-SWR synaptic tagging and capture state for the CA1→EC projection.

    Called once after each SWR simulation epoch via run_stc_hook().
    Maintains per-synapse tag strength and a per-EC-neuron PRP pool across
    calls, then applies L-LTP weight capture when PRP threshold is crossed.

    Why this is in Python, not NEST
    --------------------------------
    NEST 3.9.0 on MN5 serialises all stdp_synapse Connect() calls regardless
    of rule — see build_ec_lii() docstring.  Python-level STDP using
    GetStatus / SetStatus on a pre-fetched SynapseCollection is both faster
    and gives full control over the two-timescale (tag + PRP) logic.

    Algorithm (Frey & Morris 1997 / Redondo & Morris 2011)
    -------------------------------------------------------
    After each SWR epoch [t_swr_start, t_swr_end]:

    1. CA1 PYR -> EC LII synapses fetched once, source-side (get_conns_between)
    2. Identify coincident CA1→EC pairs: CA1 pre fires before EC post within
       the STDP window → LTP tag;  post before pre → LTD tag.
    3. Tag strength decays exponentially with sim time (tau_tag).
    4. PRP pool per EC neuron accumulates with each SWR activation.
       When PRP_pool[i] ≥ PRP_threshold: all tagged synapses onto neuron i
       capture to L-LTP (permanent weight increase up to w_max).
    5. Weight changes written back via SetStatus.

    Attributes stored between calls
    --------------------------------
    conns        SynapseCollection — fetched once, reused every call
    w            float32 array     — current weights (mirrors NEST state)
    tag          float32 array     — per-synapse tag strength (0 = untagged)
    tag_time_ms  float32 array     — sim time when tag was last set
    prp_pool     float32 array     — per-EC-neuron PRP accumulation
    ltp_done     bool array        — synapses that have captured to L-LTP
    post_idx     int32 array       — EC neuron index for each synapse (for PRP)
    n_calls      int               — number of SWR events processed so far
    history      list[dict]        — per-event summary (for HDF5 export)
    """
    conns         : object             # nest.SynapseCollection
    w             : np.ndarray         # [n_syn] float32
    tag           : np.ndarray         # [n_syn] float32
    tag_time_ms   : np.ndarray         # [n_syn] float32
    prp_pool      : np.ndarray         # [n_ec]  float32  — per-EC-neuron PRP (units: SWR events)
    ltp_done      : np.ndarray         # [n_syn] bool
    post_idx      : np.ndarray         # [n_syn] int32  (EC neuron index for PRP)
    pre_ids       : np.ndarray         # [n_syn] int64  — source GIDs (cached at build)
    post_ids_g    : np.ndarray         # [n_syn] int64  — target GIDs (cached at build)
    ec_gids       : np.ndarray         # [n_ec]  int64  — EC neuron GIDs (for PRP lookup)
    # ---- Structural plasticity (3rd timescale) ---------------------------------
    # Analogy: after struct_threshold L-LTP epochs, a synapse undergoes spine
    # enlargement (Bhatt et al. 2009): w_max raised 1.5→2.0 and weight boosted.
    # This models AMPA-receptor clustering + actual spine volume increase that
    # makes long-term memory effectively permanent on a days-weeks timescale.
    struct_count  : np.ndarray = None  # [n_syn] int16 — cumulative L-LTP epochs
    struct_done   : np.ndarray = None  # [n_syn] bool  — structurally potentiated
    n_calls       : int = 0
    history       : list = None
    # baseline weight, so the L-LTP ceiling can be expressed RELATIVE to it
    # (an absolute ceiling re-saturates the cortex whenever w_ca1_ec is rescaled)
    w_init        : float = 1.0
    # True where the synapse is plastic (CA1 PYR -> EC LII). All True since
    # build_stc_hook fetches source-side; before that, target=EC_LII also
    # returned EC LII's stimulator inputs, which must stay out of w_init and
    # the weight clip (RESULTS.md SS22).
    plastic       : np.ndarray = None  # [n_syn] bool

    def __post_init__(self):
        if self.history is None:
            self.history = []
        # struct arrays initialised lazily in build_stc_hook (need n_syn)



def get_conns_between(pre, post):
    """All synapses pre -> post, found by querying the SOURCE side only.

    NEST 3.9's GetConnections cost here depends on which side is specified:
    source= walks just those neurons' outgoing slots, while target= and
    (source=, target=) both scaled with the whole kernel at 12% -- JOB H10
    spent 1.0h in GetConnections(target=EC_LII) for 948k synapses and 3.7h in
    GetConnections(source=EC_LV, target=mPFC) for 28,800. Querying by source
    and filtering targets in numpy did the same jobs in seconds-to-minutes
    (JOB H9: 7.2M outgoing EC LII synapses in ~960s incl. reading them back).

    A SynapseCollection cannot be indexed by an array, but it is a list of
    per-connection datums internally, so the matching entries are rebuilt into
    a new SynapseCollection -- setting weights on it touches only pre -> post.
    Also excludes stimulator inputs by construction (they are not in `pre`).

    Returns (conns, src_gids, tgt_gids, weights) for the pre -> post subset.
    """
    import simbackend as sim
    out = sim.GetConnections(source=pre)
    if len(out) == 0:
        return out, np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32)
    tgt = np.asarray(out.get("target"), dtype=np.int64).reshape(-1)
    idx = np.flatnonzero(np.isin(tgt, np.asarray(post.tolist(), dtype=np.int64)))
    datums = out._datum
    conns = sim.SynapseCollection([datums[i] for i in idx])
    if len(conns) == 0:
        return conns, np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32)
    src = np.asarray(conns.get("source"), dtype=np.int64).reshape(-1)
    w   = np.asarray(conns.get("weight"), dtype=np.float32).reshape(-1)
    return conns, src, tgt[idx], w


def build_ec_lv(
    ca1_pyr,
    ec_lii_pop,           # ECModule.population — EC LII/III
    ca3_sup,              # CA3 SUP NodeCollection — receives feedback
    N_ec_lv   : int   = None,   # defaults to 60% of EC LII size
    K_ca1_lv  : int   = 30,     # CA1 → EC LV in-degree (dense, Köhler 1985)
    K_eclii_lv: int   = 20,     # EC LII → EC LV in-degree (feedforward)
    K_lv_ca3  : int   = 5,      # EC LV → CA3 SUP in-degree (feedback)
    w_ca1_lv  : float = 0.45,   # K=30 -> 13.5 mV volley (0.68x threshold)
    w_eclii_lv: float = 0.8,    # mV  — within-EC feedforward
    w_lv_ca3  : float = 0.6,    # mV  — feedback to CA3 (modest; avoids runaway)
    delay_ca1  : float = 3.0,   # ms  — CA1→EC conduction
    delay_eclii: float = 2.0,   # ms  — within-EC
    delay_ca3  : float = 5.0,   # ms  — EC→CA3 feedback (longer, angular bundle)
    delay_jitter: float = 0.0,  # per-synapse jitter (Phase C); 0 = scalar
    delay_jitter_wcomp: float = 1.0,  # weight scale when jitter>0 (rate matching)
    group_frac: float = 0.0,    # >0: group-cluster CA1->LV, LII->LV, LV->CA3 (RESULTS SS30)
    lii_group_of: object = None,  # EC LII group labels (default: index mod n_groups)
    n_groups  : int   = None,   # CA3 sequence-group count (for the above)
    seed_connect: int = 42,
    ie_shift  : float = 0.0,    # experiment (WORKLOG section 10): added to every cell's I_e
    lii_random: bool = False,   # WORKLOG 67: EC LII -> EC LV uniform random even with group_frac > 0
) -> "ECLVModule":
    """
    Build EC Layer V population and wire it into the hippocampo-cortical loop.

    Network motif
    -------------
    CA1 PYR ──[K=30, w=1.2]──► EC LV ──[K=5, w=0.6]──► CA3 SUP (feedback)
    EC LII  ──[K=20, w=0.8]──► EC LV
    EC LV   ──[K=K_eclv_mpfc]──► mPFC  (wired in build_mpfc)

    EC LV uses Izhikevich layer-5 / intrinsic-burst parameters:
      a=0.02, b=0.2, c=-55.0, d=4.0, I_e=3.0
    This gives low-frequency bursting (~3–8 Hz baseline), matching
    in-vivo recordings of EC LV principal cells during NREM sleep
    (Hahn et al. 2012).

    The EC LV → CA3 feedback uses static_synapse (fast connect).
    Weight is intentionally sub-maximal (0.6 mV) so that feedback
    alone cannot drive CA3 — it only amplifies ongoing replay activity.
    """
    import simbackend as sim, time as _time

    t0 = _time.perf_counter()
    N_lii = len(ec_lii_pop)
    N_lv  = N_ec_lv if N_ec_lv is not None else max(10, int(N_lii * 0.60))
    N_ca1 = len(ca1_pyr)
    N_ca3 = len(ca3_sup)

    print(f"\n  [ECLVModule] Building EC Layer V")
    print(f"  [ECLVModule]   N_lv={N_lv:,}  N_ca1={N_ca1:,}  N_lii={N_lii:,}  N_ca3={N_ca3:,}")

    # Izhikevich layer-5 intrinsic-burst params
    EC_LV = sim.Create("izhikevich", N_lv,
                        params=het_params(dict(a=0.02, b=0.2, c=-55.0, d=4.0,
                                               V_m=-64.7, U_m=-13.0, I_e=3.0),
                                          N_lv, cortex_rng(22)))
    sim.SetStatus(EC_LV, "V_m",
                   cortex_rng(12).normal(-64.7, 4.0, N_lv)
                   .clip(-75, -55).tolist())
    # PERSISTENT excitability spread. V_m heterogeneity above is only a
    # transient -- every initial condition relaxes to the same rest (-70), which
    # is why adding it left EC LII at 87% active. I_e shifts the rest/threshold
    # gap itself (gap = 25*sqrt(0.64 - 0.16*I_e)), so with I_e ~ N(3.0, 1.5) the
    # gap spans ~15-24 mV and a near-threshold volley recruits only the
    # excitable tail.
    sim.SetStatus(EC_LV, "I_e",
                   (cortex_rng(22, 1).normal(3.0, 1.5, len(EC_LV))
                    .clip(0.0, 6.0) + float(ie_shift)).tolist())

    # CA1 → EC LV  (fixed_indegree, static — fast connect)
    # With group_frac > 0 both inputs are group-clustered: CA1 cell i and EC LII
    # cell i belong to group i mod n_groups (their own home groups), EC LV cell j
    # has home group j mod n_groups, and FRAC of its K inputs come from that
    # group. Weights/delays exactly as the uniform branch; only sampling changes.
    def _lv_connect(pre, K, w, d, seed_off, pre_groups=None, grouped=True):
        if group_frac > 0 and grouped:
            grouped_fixed_connect(pre, EC_LV, K, w, d, n_groups, group_frac,
                                  w_cv=0.0, compensate=False,
                                  seed=seed_connect + seed_off,
                                  pre_group_of=(np.arange(len(pre)) % n_groups
                                                if pre_groups is None else pre_groups))
        else:
            sim.Connect(pre, EC_LV,
                         conn_spec={"rule": "fixed_indegree", "indegree": K},
                         syn_spec={"synapse_model": "static_synapse",
                                   "weight": w, "delay": d})
    if group_frac > 0:
        print(f"  [ECLVModule] group clustering: group_frac={group_frac} "
              f"({n_groups} groups, home group = index mod {n_groups})")

    K1 = min(K_ca1_lv, N_ca1)
    t_c = _time.perf_counter()
    _lv_connect(ca1_pyr, K1, float(w_ca1_lv) * (delay_jitter_wcomp if delay_jitter>0 else 1.0),
                jittered_delay(delay_ca1, delay_jitter), 11)
    print(f"  [ECLVModule] CA1→LV: {N_lv*K1:,} synapses in {_time.perf_counter()-t_c:.2f}s")

    # EC LII → EC LV  (within-EC feedforward)
    K2 = min(K_eclii_lv, N_lii)
    t_c = _time.perf_counter()
    _lv_connect(ec_lii_pop, K2, float(w_eclii_lv) * (delay_jitter_wcomp if delay_jitter>0 else 1.0),
                jittered_delay(delay_eclii, delay_jitter), 13, lii_group_of, grouped=not lii_random)
    print(f"  [ECLVModule] ECLII→LV: {N_lv*K2:,} synapses in {_time.perf_counter()-t_c:.2f}s")

    # EC LV → CA3 SUP feedback  (closes the hippocampo-cortical loop)
    K3 = min(K_lv_ca3, N_lv)
    t_c = _time.perf_counter()
    if group_frac > 0:
        # EC LV group j mod n_groups -> CA3 SUP sequence group (contiguous blocks)
        grouped_fixed_connect(EC_LV, ca3_sup, K3, float(w_lv_ca3), float(delay_ca3),
                              n_groups, group_frac, w_cv=0.0, compensate=False,
                              seed=seed_connect + 19,
                              pre_group_of=np.arange(N_lv) % n_groups,
                              post_group_of=np.arange(N_ca3) // (N_ca3 // n_groups))
    else:
        sim.Connect(EC_LV, ca3_sup,
                     conn_spec={"rule": "fixed_indegree", "indegree": K3},
                     syn_spec={"synapse_model": "static_synapse",
                               "weight": float(w_lv_ca3), "delay": float(delay_ca3)})
    print(f"  [ECLVModule] LV→CA3: {N_ca3*K3:,} synapses in {_time.perf_counter()-t_c:.2f}s")

    spk_lv = sim.Create("spike_recorder")
    sim.Connect(EC_LV, spk_lv)

    # Not used (lesion_hippocampus looks the synapses up fresh, WORKLOG §71). Kept only so that runs stay bit-identical
    # with earlier ones: the lookup changes the connection order NEST ends up with, and so every later spike.
    get_conns_between(ca1_pyr, EC_LV)

    print(f"  [ECLVModule] Total build: {_time.perf_counter()-t0:.1f}s")

    return ECLVModule(
        population  = EC_LV,
        spike_rec   = spk_lv,
        N           = N_lv,
        K_ca1_lv    = K1,
        K_eclii_lv  = K2,
        w_init      = w_ca1_lv,
    )


def build_mpfc(
    ec_lv_pop,
    N_mpfc       : int   = None,   # defaults to 20% of EC LV size
    K_eclv_mpfc  : int   = 20,     # EC LV → mPFC in-degree
    # A synchronous EC LV volley must be SUBTHRESHOLD on its own: K=20 x 1.0 =
    # 20 mV was exactly the rest->threshold gap, so every mPFC cell fired ~1.5 ms
    # before feedback inhibition could arbitrate, and no subset could ever be
    # selected. At 0.5 the volley is ~10 mV, so only cells whose V_m
    # heterogeneity or recurrent input carries them over will fire -- the same
    # recipe that makes the DG sparse (pp_weight subthreshold + feedback
    # inhibition + graded V_m).
    # Raised once EC LV became sparse. The volley arithmetic (K x w vs the 20 mV
    # gap) only applies to SYNCHRONOUS arrival; with EC LV at 6.3 Hz and 62%
    # active the ~15 spikes a cell receives are spread over the 120 ms window and
    # each EPSP decays before the next lands, so peak depolarisation is far below
    # K x w. Empirically mPFC sat at 2% active / 0.12 Hz with mpfc_int at 0.00 Hz
    # -- excitation-starved, not inhibition-crushed.
    w_eclv_mpfc  : float = 1.8,    # mV
    delay_lv_mpfc: float = 8.0,    # ms — longer cortico-cortical delay
    delay_jitter : float = 0.0,    # per-synapse jitter (Phase C); 0 = scalar
    delay_jitter_wcomp: float = 1.0,  # weight scale when jitter>0 (rate matching)
    # Lateral inhibition — the same k-winners-take-all motif the DG uses
    # (GC->basket->GC) to turn dense input into a sparse code. Without it every
    # mPFC cell fires on every SWR, so every EC LV->mPFC synapse co-activates
    # and the associative hook potentiates ALL of them uniformly: association
    # without specificity, i.e. no engram (measured final weight std 0.0018).
    # With it, only the most-driven mPFC cells win each replay event, so
    # different replayed patterns recruit different mPFC subsets.
    lateral_inhibition: bool = True,
    # Recurrent EXCITATORY mPFC->mPFC collaterals. Without these the cortex is
    # purely feedforward (EC LV -> mPFC, plus an inhibitory mPFC<->INT loop), so
    # a partial cortical cue can never reactivate the rest of a pattern -- there
    # is nothing to complete it with. CA3 passes the completion test only
    # because of its sup_local collaterals; this is the cortical equivalent, and
    # it is what a hippocampus-independent (remote) memory would have to use.
    recurrent: bool = False,
    # Recurrent excitation must be able to sustain activity with the
    # hippocampus removed (Test 3). At 0.6 the volley is 12 mV against a 20 mV
    # gap -- subthreshold even before inhibition. 0.9 gives 18 mV, near enough
    # that the I_e-excitable tail can carry a reactivation.
    K_rec: int = 20, w_rec: float = 0.9, delay_rec: float = 4.0,
    group_frac: float = 0.0,    # >0: group-cluster EC LV->mPFC (RESULTS SS30)
    n_groups  : int   = None,
    seed_connect: int = 42,
    int_frac     : float = 0.20,   # FS interneurons as a fraction of mPFC
    w_mpfc_ei    : float = 2.5,    # mPFC -> INT   (mirrors w_gc_basket)
    # Rebalanced for the sparse-cortex regime. At -7.0 the feedback volley was
    # 84 mV against 29 mV of total excitation (2.9x), which drove mPFC to 2%
    # active / 0.12 Hz once EC LV became sparse -- ~2 cells, too few to form an
    # assembly. -3.5 gives 42 mV, still dominant but leaving a workable subset.
    w_mpfc_ie    : float = -3.5,   # INT -> mPFC   (mirrors w_basket_gc)
) -> "MPFCModule":
    """
    Build mPFC population receiving EC LV input.

    mPFC uses layer-5 prefrontal parameters (regular spiking, high adaptation):
      a=0.02, b=0.2, c=-65.0, d=8.0
    This gives sparse, burst-resistant firing (~2–5 Hz) matching in-vivo
    mPFC recordings during NREM sleep (Peyrache et al. 2009).

    The EC LV → mPFC weight distribution is the 'cortical engram':
    after repeated hippocampal replay + EC LV consolidation, these weights
    encode the replayed sequence in a hippocampus-independent form.
    """
    import simbackend as sim, time as _time

    t0 = _time.perf_counter()
    N_lv  = len(ec_lv_pop)
    N_pfc = N_mpfc if N_mpfc is not None else max(10, int(N_lv * 0.20))
    K     = min(K_eclv_mpfc, N_lv)

    print(f"\n  [MPFCModule] Building mPFC")
    print(f"  [MPFCModule]   N_mpfc={N_pfc:,}  N_lv={N_lv:,}  K={K}")

    # Izhikevich layer-5 prefrontal: regular spiking, strongly adapting
    MPFC = sim.Create("izhikevich", N_pfc,
                       params=het_params(dict(a=0.02, b=0.2, c=-65.0, d=8.0,
                                              V_m=-65.0, U_m=-13.0, I_e=0.0),
                                         N_pfc, cortex_rng(23)))
    sim.SetStatus(MPFC, "V_m",
                   cortex_rng(13).normal(-65.0, 4.0, N_pfc)
                   .clip(-75, -55).tolist())
    # PERSISTENT excitability spread. V_m heterogeneity above is only a
    # transient -- every initial condition relaxes to the same rest (-70), which
    # is why adding it left EC LII at 87% active. I_e shifts the rest/threshold
    # gap itself (gap = 25*sqrt(0.64 - 0.16*I_e)), so with I_e ~ N(0.0, 1.5) the
    # gap spans ~15-24 mV and a near-threshold volley recruits only the
    # excitable tail.
    sim.SetStatus(MPFC, "I_e",
                   cortex_rng(23, 1).normal(0.0, 1.5, len(MPFC))
                   .clip(-3.0, 3.0).tolist())

    # EC LV → mPFC
    t_c = _time.perf_counter()
    _w_lv_pfc = float(w_eclv_mpfc) * (delay_jitter_wcomp if delay_jitter>0 else 1.0)
    if group_frac > 0:
        # EC LV cell j is in group j mod n_groups; mPFC cell k's home group is
        # k mod n_groups (same scheme as build_ec_lv). Only sampling changes.
        print(f"  [MPFCModule] LV->mPFC group clustering: group_frac={group_frac} "
              f"({n_groups} groups)")
        grouped_fixed_connect(ec_lv_pop, MPFC, K, _w_lv_pfc,
                              jittered_delay(delay_lv_mpfc, delay_jitter),
                              n_groups, group_frac, w_cv=0.0, compensate=False,
                              seed=seed_connect + 17,
                              pre_group_of=np.arange(len(ec_lv_pop)) % n_groups)
    else:
        sim.Connect(ec_lv_pop, MPFC,
                     conn_spec={"rule": "fixed_indegree", "indegree": K},
                     syn_spec={"synapse_model": "static_synapse",
                               "weight": _w_lv_pfc,
                               "delay": jittered_delay(delay_lv_mpfc, delay_jitter)})
    print(f"  [MPFCModule] LV→mPFC: {N_pfc*K:,} synapses in {_time.perf_counter()-t_c:.2f}s")

    # ---- Lateral inhibition: mPFC <-> FS interneurons --------------------
    MPFC_INT, spk_int, N_int = None, None, 0
    if lateral_inhibition:
        N_int = max(10, int(N_pfc * int_frac))
        MPFC_INT = sim.Create("izhikevich", N_int,
                               params=het_params(dict(a=0.10, b=0.2, c=-65.0, d=2.0,
                                                      V_m=-65.0, U_m=-13.0, I_e=0.0),
                                                 N_int, cortex_rng(24)))
        # In-degrees must be SCALE-INVARIANT, like every other in-degree in this
        # model. K_ie was originally N_int//2, which grows with the population:
        # 12 at 1% but 144 at 12%. Because the volley is synchronous, the
        # instantaneous hyperpolarisation is K_ie*|w_mpfc_ie| -- 84 mV at 1%
        # (fine, mPFC 3.6 Hz) but 1008 mV at 12%, which is PATHOLOGICAL for an
        # Izhikevich neuron: driven far enough negative the 0.04*v^2 term
        # dominates and depolarises the cell, so excess inhibition causes
        # runaway firing instead of silence. Measured on an isolated RS cell
        # with no excitation, a periodic synchronous volley alone gives:
        #     84 mV -> 0 Hz,  200 mV -> 0 Hz,  500 mV -> 49 Hz,  1008 mV -> 49 Hz
        # and in the 12% network mPFC saturated at 302 Hz with all 1,440 cells
        # within 3 spikes of each other. Fixed values reproduce the validated
        # 1% configuration at every scale.
        K_ei = max(1, min(50, N_pfc))
        K_ie = max(1, min(12, N_int))
        if K_ie * abs(w_mpfc_ie) > 200.0:
            warnings.warn(
                f"[MPFCModule] synchronous inhibitory amplitude "
                f"K_ie*|w| = {K_ie*abs(w_mpfc_ie):.0f} mV exceeds the ~200 mV "
                f"point where Izhikevich neurons start spiking FROM inhibition "
                f"(quadratic term). Reduce K_ie or w_mpfc_ie.",
                RuntimeWarning, stacklevel=2)
        fixed_connect(MPFC,     MPFC_INT, K_ei, w_mpfc_ei, 1.5, compensate=False)
        fixed_connect(MPFC_INT, MPFC,     K_ie, w_mpfc_ie, 1.5)
        spk_int = sim.Create("spike_recorder")
        sim.Connect(MPFC_INT, spk_int)
        print(f"  [MPFCModule] lateral inhibition: {N_int} FS cells  "
              f"E->I K={K_ei} w={w_mpfc_ei}  I->E K={K_ie} w={w_mpfc_ie}")
    else:
        print("  [MPFCModule] lateral inhibition DISABLED — mPFC will fire as a "
              "whole population (no sparse code, no selective engram)")

    if recurrent:
        Kr = max(1, min(K_rec, N_pfc - 1))
        if group_frac > 0:
            # recurrent assemblies along the same home groups (k mod n_groups),
            # the cortical substrate a post-lesion cue has to complete (G2)
            grouped_fixed_connect(MPFC, MPFC, Kr, w_rec, delay_rec, n_groups, group_frac,
                                  seed=seed_connect + 23,
                                  pre_group_of=np.arange(N_pfc) % n_groups)
        else:
            fixed_connect(MPFC, MPFC, Kr, w_rec, delay_rec)
        print(f"  [MPFCModule] recurrent mPFC->mPFC: K={Kr} w={w_rec} "
              f"delay={delay_rec} ms  (substrate for cortical pattern completion)")

    spk_mpfc = sim.Create("spike_recorder")
    sim.Connect(MPFC, spk_mpfc)
    print(f"  [MPFCModule] Total build: {_time.perf_counter()-t0:.1f}s")

    return MPFCModule(
        population  = MPFC,
        spike_rec   = spk_mpfc,
        N           = N_pfc,
        K_eclv_mpfc = K,
        w_init      = w_eclv_mpfc,
        INT         = MPFC_INT,
        spk_int     = spk_int,
        N_int       = N_int,
    )

# ============================================================================
# Cortical association build-up  (EC LV -> mPFC Hebbian hook)
# ============================================================================
#
# build_mpfc() wires EC LV -> mPFC with static_synapse and nothing ever
# modified those weights, so the "cortical engram" its docstring describes
# could never form: the mPFC was a passive readout. This hook makes the
# association actually build up across SWR epochs.
#
# Rule: replay-gated Hebbian co-activation. In each SWR window, a synapse is
# potentiated when its EC LV source AND its mPFC target both fired -- i.e. the
# cortico-cortical link is strengthened exactly when hippocampal replay drove
# both ends together. Synapses whose post fired without the pre are weakly
# depressed (heterosynaptic competition), which is what makes the final weight
# distribution BIMODAL -- an engram -- rather than uniformly drifting upward.
#
# This is deliberately simpler than the CA1->EC STC hook: no tag/PRP cascade,
# because the cortical association is the SLOW integrator here -- it should
# accumulate gradually over many replay events rather than gate on a
# capture threshold.

@dataclass
class MPFCAssocHook:
    """State for the EC LV -> mPFC associative projection."""
    conns    : object        # nest.SynapseCollection
    w        : np.ndarray    # current weights
    w_init   : float
    pre_idx  : np.ndarray    # source index into EC LV population
    post_idx : np.ndarray    # target index into mPFC population
    n_calls  : int = 0
    history  : list = None


def build_mpfc_assoc_hook(mpfc_module, eclv_module) -> MPFCAssocHook:
    """Cache the EC LV -> mPFC synapses once (same pattern as build_stc_hook)."""
    import simbackend as sim
    t0 = time.perf_counter()
    print("\n  [mPFCAssoc] Fetching EC LV->mPFC synapse collection...")
    # Restrict the collection to EC LV sources. GetConnections(target=mPFC) also
    # returns the INHIBITORY INT->mPFC lateral-inhibition synapses; letting the
    # Hebbian rule touch those would clamp them to w_min on the depression
    # branch, flipping them positive and destroying the lateral inhibition that
    # makes the engram selective in the first place.
    # Source-side query (get_conns_between): the old
    # GetConnections(source=EC_LV, target=mPFC) took 3.7h at 12% for 28,800
    # synapses, plus a target=mPFC scan made only to count the exclusions.
    conns, src, tgt, w = get_conns_between(eclv_module.population,
                                           mpfc_module.population)
    n = len(conns)
    lv_map  = {g: i for i, g in enumerate(eclv_module.population.tolist())}
    pfc_map = {g: i for i, g in enumerate(mpfc_module.population.tolist())}
    pre_idx  = np.array([lv_map.get(g, -1)  for g in src], dtype=np.int32)
    post_idx = np.array([pfc_map.get(g, -1) for g in tgt], dtype=np.int32)
    print(f"  [mPFCAssoc] {n:,} EC LV->mPFC synapses cached in "
          f"{time.perf_counter()-t0:.2f}s (EC LV sources only: lateral "
          f"inhibition excluded by construction)")
    return MPFCAssocHook(conns=conns, w=w, w_init=float(w[0]) if n else 1.0,
                         pre_idx=pre_idx, post_idx=post_idx, history=[])


def build_mpfc_recurrent_hook(mpfc_module) -> MPFCAssocHook:
    """Cache the recurrent mPFC->mPFC synapses so they can learn.

    These are what a hippocampus-independent memory would actually be stored
    IN: after the hippocampus is removed, only intra-cortical weights remain to
    reactivate a pattern from a partial cue. Runs through the same Hebbian rule
    as the feedforward hook by passing mPFC as BOTH pre and post.

    Masking is essential: GetConnections(target=mPFC) also returns EC LV inputs
    and the INHIBITORY INT->mPFC synapses. Letting the depression branch touch
    the inhibitory ones would clamp them to w_min and flip them positive,
    destroying the lateral inhibition (the bug already fixed once for the
    feedforward hook).
    """
    import simbackend as sim
    t0 = time.perf_counter()
    print("\n  [mPFCRec] Fetching recurrent mPFC->mPFC synapses...", flush=True)
    # mPFC -> mPFC only, source-side (get_conns_between): EC LV and the
    # inhibitory INT inputs are excluded by construction, not by gating.
    conns, src, tgt, w = get_conns_between(mpfc_module.population,
                                           mpfc_module.population)
    pfc_ids = np.array(mpfc_module.population.tolist(), dtype=np.int64)
    pfc_map = {int(g): i for i, g in enumerate(pfc_ids)}
    pre_idx  = np.array([pfc_map.get(int(g), -1) for g in src], dtype=np.int32)
    post_idx = np.array([pfc_map.get(int(g), -1) for g in tgt], dtype=np.int32)
    print(f"  [mPFCRec] {len(conns):,} recurrent mPFC->mPFC synapses "
          f"in {time.perf_counter()-t0:.1f}s", flush=True)
    return MPFCAssocHook(conns=conns, w=w,
                         w_init=float(w.mean()) if len(w) else 1.0,
                         pre_idx=pre_idx, post_idx=post_idx, history=[])


def run_mpfc_assoc_hook(hook, eclv_module, mpfc_module,
                        t_swr_start, t_swr_end,
                        A_assoc=0.02, A_hetero=0.004,
                        # w_max caps the volley below threshold: at K=20 a weight
                        # of 2.0 would reach 40 mV and undo the sparsening that
                        # the reduced w_eclv_mpfc buys. 0.8 -> at most ~16 mV.
                        w_max=2.4, w_min=0.05, keep_strong=False):
    """Strengthen EC LV -> mPFC where replay co-activated both ends.

    keep_strong: potentiation never lowers a weight. Without it a co-active
    synapse that starts above w_max (e.g. --w-eclv-mpfc 6) is clamped DOWN to
    w_max, so the "Hebbian" step weakens exactly the synapses replay used.

    Called once per SWR event, after nest.Simulate() for that epoch.
    """
    import simbackend as sim

    def fired(spk_rec, pop):
        ev = sim.GetStatus(spk_rec, "events")[0]
        t  = np.asarray(ev["times"]); s = np.asarray(ev["senders"])
        act = np.unique(s[(t >= t_swr_start) & (t <= t_swr_end)])
        idx = {g: i for i, g in enumerate(pop.tolist())}
        m = np.zeros(len(pop), dtype=bool)
        for g in act:
            i = idx.get(int(g))
            if i is not None:
                m[i] = True
        return m

    pre_fired  = fired(eclv_module.spike_rec, eclv_module.population)
    post_fired = fired(mpfc_module.spike_rec, mpfc_module.population)

    valid = (hook.pre_idx >= 0) & (hook.post_idx >= 0)
    pre_a  = np.zeros(len(hook.w), dtype=bool)
    post_a = np.zeros(len(hook.w), dtype=bool)
    pre_a[valid]  = pre_fired[hook.pre_idx[valid]]
    post_a[valid] = post_fired[hook.post_idx[valid]]

    # `valid` on BOTH branches: the depression branch must never touch a
    # synapse whose source is not EC LV (see build_mpfc_assoc_hook).
    both   = valid & pre_a & post_a    # Hebbian: co-activation -> potentiate
    hetero = valid & post_a & ~pre_a   # post without pre -> weak depression
    pot = np.minimum(hook.w[both] + A_assoc, w_max)
    hook.w[both]   = np.maximum(hook.w[both], pot) if keep_strong else pot
    hook.w[hetero] = np.maximum(hook.w[hetero] - A_hetero, w_min)
    # .tolist() here allocated ~1.5M Python floats per call, 64 calls per run --
    # this, not the (already vectorised) spike lookup, was the dominant cost.
    # NEST accepts a numpy array directly.
    sim.SetStatus(hook.conns, "weight", hook.w)

    hook.n_calls += 1
    # "associated" = potentiated in at least half the replay events so far.
    # Scales with run length, unlike an absolute threshold near w_max, which is
    # unreachable in a short run and reports a misleading 0%.
    thr = hook.w_init + 0.5 * hook.n_calls * A_assoc
    # Selectivity is what distinguishes an ENGRAM from uniform drift: a real
    # engram potentiates a SUBSET, so the weight distribution spreads out. CV
    # near 0 means every synapse moved together -- association without
    # specificity (see the note in build_mpfc_assoc_hook's section header).
    w_cv = float(hook.w.std() / max(hook.w.mean(), 1e-9))
    rec = dict(t_swr_start=float(t_swr_start),
               n_coactive=int(both.sum()), n_hetero=int(hetero.sum()),
               w_mean=float(hook.w.mean()), w_max_seen=float(hook.w.max()),
               w_cv=w_cv,
               n_associated=int((hook.w >= thr).sum()),
               frac_associated=float((hook.w >= thr).mean()))
    hook.history.append(rec)
    return rec


# ============================================================================
# Schaffer STDP  (Phase C step 2 — selecting delay-matched paths)
# ============================================================================
#
# Phase C step 1 showed that delay heterogeneity ALONE does not carry the CA3
# timing code downstream (CA3 separation +0.20, everything cortical within
# +/-0.06, across a +/-60% range of cortical firing rate). That is the expected
# result: in Izhikevich (2006) it is STDP that SELECTS delay-matched paths --
# delays are the substrate, STDP is the mechanism.
#
# This hook applies pair-based STDP to the Schaffer collateral, using each
# synapse's OWN delay:
#
#     dt = (t_post - t_pre) - delay_ij
#
# A synapse is potentiated when its delay MATCHES the pre->post interval, i.e.
# when its spike arrived just in time to help fire the postsynaptic cell. Since
# every CA1 cell has a different random draw of delays, different cells come to
# favour different temporal input patterns -- which is how a timing code gets
# converted into a cell-identity code that downstream rate-based readouts can
# actually see. This is the polychronous-group selection rule.
#
# It is applied at CA3->CA1 rather than at EC LV->mPFC because that is where
# the signal still exists: the timing code is strong in CA3 (+0.20) and already
# gone by CA1 (-0.06), so plasticity further downstream would have nothing to
# learn from.

@dataclass
class SchafferSTDPHook:
    conns    : object
    w        : np.ndarray
    delay    : np.ndarray     # per-synapse delay (ms) — the polychronization term
    pre_g    : np.ndarray
    post_g   : np.ndarray
    w_init   : float
    mask     : np.ndarray = None   # True where source is CA3 SUP (the Schaffer subset)
    n_calls  : int = 0
    history  : list = None


def build_schaffer_stdp_hook(net) -> SchafferSTDPHook:
    """Cache the CA3 SUP -> CA1 synapses, their weights AND their delays."""
    import simbackend as sim
    t0 = time.perf_counter()
    print("\n  [SchafferSTDP] Fetching CA1-incoming synapses...", flush=True)
    # target= ONLY. Passing BOTH source and target makes NEST scan every synapse
    # in the kernel to find matching pairs -- the same trap documented in
    # build_stc_hook, and it did not finish in 10 min here. Scanning CA1's
    # incoming slots is bounded by CA1's in-degree instead. The CA3->CA1 subset
    # is then masked in numpy, and SetStatus writes the full collection back
    # with unchanged values off-mask (the homeostasis hook does the same).
    conns = sim.GetConnections(target=net["PYR"])
    n_all = len(conns)
    w = np.array(sim.GetStatus(conns, "weight"), dtype=np.float32)
    d = np.array(sim.GetStatus(conns, "delay"),  dtype=np.float32)
    pg = np.array(sim.GetStatus(conns, "source"), dtype=np.int64)
    qg = np.array(sim.GetStatus(conns, "target"), dtype=np.int64)
    ca3 = np.array(net["CA3_SUP"].tolist(), dtype=np.int64)
    mask = np.isin(pg, ca3)
    dm = d[mask]
    print(f"  [SchafferSTDP] {n_all:,} CA1-incoming, {int(mask.sum()):,} from CA3 SUP "
          f"in {time.perf_counter()-t0:.1f}s  delay {dm.min():.1f}-{dm.max():.1f} ms "
          f"(the spread STDP selects on)", flush=True)
    return SchafferSTDPHook(conns=conns, w=w, delay=d, pre_g=pg, post_g=qg,
                            mask=mask,
                            w_init=float(w[mask].mean()) if mask.any() else 0.0,
                            history=[])


def run_schaffer_stdp_hook(hook, net, t_start, t_end,
                           A_plus=0.008, A_minus=0.0055, tau=20.0,
                           w_min=0.001, w_max=None):
    """Delay-aware pair STDP over one SWR window."""
    import simbackend as sim
    if w_max is None:
        w_max = 5.0 * max(hook.w_init, 1e-6)

    def last_spike(rec):
        """(gids, last_spike_time) as sorted arrays, for vectorised lookup."""
        ev = sim.GetStatus(rec, "events")[0]
        t = np.asarray(ev["times"]); s = np.asarray(ev["senders"], dtype=np.int64)
        m = (t >= t_start) & (t <= t_end)
        t, s = t[m], s[m]
        if not len(t):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        o = np.argsort(s, kind="stable"); s, t = s[o], t[o]
        uq, idx = np.unique(s, return_index=True)
        ends = np.append(idx[1:], len(s))
        # last spike in the window, matching the STC hook's convention
        vals = np.array([t[st:en].max() for st, en in zip(idx, ends)],
                        dtype=np.float32)
        return uq, vals

    def lookup(gids, vals, want):
        """Vectorised gid -> value; NaN where the gid did not spike.

        Must NOT be a Python dict comprehension over `want`: that is ~1M
        interpreter-level lookups per population per SWR event, which dominated
        the whole run when this hook was first written.
        """
        out = np.full(len(want), np.nan, dtype=np.float32)
        if len(gids):
            pos = np.searchsorted(gids, want)
            pos_c = np.clip(pos, 0, len(gids) - 1)
            hit = gids[pos_c] == want
            out[hit] = vals[pos_c[hit]]
        return out

    pre_g_arr,  pre_v  = last_spike(net["spk_ca3_sup"])
    post_g_arr, post_v = last_spike(net["spk_pyr"])
    if not len(pre_g_arr) or not len(post_g_arr):
        hook.n_calls += 1
        hook.history.append(dict(n_pot=0, n_dep=0, w_mean=float(hook.w.mean()),
                                 w_cv=float(hook.w.std()/max(hook.w.mean(),1e-9))))
        return hook.history[-1]

    tp = lookup(pre_g_arr,  pre_v,  hook.pre_g)
    tq = lookup(post_g_arr, post_v, hook.post_g)
    ok = np.isfinite(tp) & np.isfinite(tq)
    if hook.mask is not None:
        ok &= hook.mask          # only the CA3->CA1 subset is plastic

    dw = np.zeros(len(hook.w), dtype=np.float32)
    # THE polychronization term: subtract each synapse's own conduction delay,
    # so dt is the arrival-vs-firing mismatch, not the raw soma-to-soma interval.
    dt = (tq[ok] - tp[ok]) - hook.delay[ok]
    pot = dt >= 0
    d_ok = np.zeros(ok.sum(), dtype=np.float32)
    d_ok[pot]  =  A_plus  * np.exp(-dt[pot] / tau)
    d_ok[~pot] = -A_minus * np.exp( dt[~pot] / tau)
    dw[ok] = d_ok
    # Only the plastic subset is bounded. Clipping the whole vector (before WORKLOG §71) set every inhibitory input of
    # CA1 PYR (negative weight) to +w_min and capped other excitatory inputs at w_max on the first call.
    _p = hook.mask if hook.mask is not None else slice(None)
    hook.w[_p] = np.clip(hook.w[_p] + dw[_p], w_min, w_max)
    sim.SetStatus(hook.conns, "weight", hook.w.tolist())

    hook.n_calls += 1
    _m = hook.mask if hook.mask is not None else slice(None)
    _wm = hook.w[_m]
    rec = dict(n_pot=int((dw > 0).sum()), n_dep=int((dw < 0).sum()),
               w_mean=float(_wm.mean()),
               w_cv=float(_wm.std() / max(abs(_wm.mean()), 1e-9)))
    hook.history.append(rec)
    return rec


def lesion_hippocampus(net, ec_module, eclv_module, stc=None, mpfc_module=None):
    """Silence hippocampal output to cortex — the systems-consolidation lesion.

    Zeroes CA1 -> EC LII and CA1 -> EC LV. Everything cortical (EC LII, EC LV,
    mPFC, and the consolidated intra-cortical weights) is left intact, so what
    remains is exactly what a "remote" memory would have to run on
    (Frankland & Bontempi 2005: remote memory survives hippocampal lesion).

    The synapses are looked up now, source-side (get_conns_between), never from
    handles cached at build time. WORKLOG §67 amendment / §71: on CPU NEST a
    SynapseCollection holds connection positions, and later Connect calls plus
    the sort at the first Simulate move them, so build-time handles zeroed
    CA1 -> CA1 and CA1 -> basket synapses and left most CA1 -> EC LV on.
    After zeroing, the weights are read back and must be 0.

    NEVER call GetConnections(source=, target=) here: filtering on source makes
    NEST scan the whole kernel connection table (>9 h at 12%).
    """
    import simbackend as sim
    n = 0
    for m in (ec_module, eclv_module):
        if m is None:
            continue
        c, _, _, _ = get_conns_between(net["PYR"], m.population)
        sim.SetStatus(c, "weight", np.zeros(len(c)))
        if np.any(np.asarray(get_conns_between(net["PYR"], m.population)[3]) != 0):
            raise RuntimeError("lesion: CA1 -> cortex weights are not zero")
        n += len(c)
    # stc.w (the STC host mirror) keeps the learned weights on purpose: it is exported as stc/w_final and read as the
    # learned trace. So no STC update may run after the cut (it would write stc.w back); setup_run forbids the one
    # path that did (--cortical-recall with --homeostasis).
    for m in (ec_module, eclv_module):          # feedforward PV pools: all input is from CA1
        pv = getattr(m, "ff_pv", None) if m is not None else None
        if pv is not None:
            c = sim.GetConnections(target=pv)
            sim.SetStatus(c, "weight", np.zeros(len(c)))
            n += len(c)
    if mpfc_module is not None and eclv_module is not None:
        # Optional: also cut EC LV -> mPFC (--lesion-eclv-mpfc).
        c, _, _, _ = get_conns_between(eclv_module.population, mpfc_module.population)
        if len(c):
            sim.SetStatus(c, "weight", np.zeros(len(c)))
            print(f"  [lesion] EC LV->mPFC silenced: {len(c):,} synapses zeroed")
            n += len(c)
    print(f"  [lesion] CA1->cortex silenced: {n:,} synapses zeroed "
          f"(cortex intact, hippocampus disconnected)")
    return n


def cortical_recall_probe(mpfc_module, pattern_cells, cue_frac,
                          t_start, dur_ms=16.0, rate=2600.0, weight=2.5,
                          win_ms=80.0, rng=None):
    """Cue part of a cortical assembly; measure how much of the REST revives.

    Same logic as the CA3 completion probe, applied to mPFC after the
    hippocampus is gone. Returns (cued, uncued) so the caller can score with
    completion_index() once the simulation has run.
    """
    import simbackend as sim
    rng = rng or np.random.default_rng(0)
    cells = np.asarray([int(c) for c in pattern_cells], dtype=np.int64)
    n_cue = max(1, int(round(cue_frac * len(cells))))
    cued = np.sort(rng.choice(cells, size=n_cue, replace=False))
    uncued = np.setdiff1d(cells, cued)
    gens = sim.Create("poisson_generator", len(cued), params={
        "rate": float(rate), "start": float(t_start),
        "stop": float(t_start + dur_ms)})
    sim.Connect(gens, sim.NodeCollection([int(c) for c in cued]),
                 conn_spec="one_to_one",
                 syn_spec={"weight": float(weight), "delay": 1.0})
    return cued, uncued


def pattern_discrimination(net, pops, swr_fwd, swr_rev, epoch_ms, n_epochs):
    """Do different replayed patterns recruit different downstream cells?

    This is the operational definition of an engram in this model. For each
    population it collects the set of cells active during the SWR windows of
    every epoch, groups those sets by which pattern that epoch replayed, and
    reports the Jaccard overlap BETWEEN patterns against the overlap WITHIN a
    pattern (the same pattern replayed in different epochs).

        within  high  and  between  low   -> discriminating representation
        within ~= between                 -> no pattern identity downstream

    Reporting `between` alone is not enough: trial-to-trial variability alone
    could make it low. The within-pattern baseline is the control.
    """
    ep_pat = net.get("epoch_pattern") or [0]
    out = {}
    for label, pop, rec in pops:
        gids = np.asarray(pop.tolist(), dtype=np.int64)
        ev   = sim.GetStatus(rec, "events")[0]
        t    = np.asarray(ev["times"]); s = np.asarray(ev["senders"])
        # active-cell set per epoch (union of that epoch's two SWR windows)
        sets = []
        for ep in range(max(1, n_epochs)):
            t0 = ep * epoch_ms
            m = (((t >= t0 + swr_fwd[0]) & (t <= t0 + swr_fwd[1])) |
                 ((t >= t0 + swr_rev[0]) & (t <= t0 + swr_rev[1])))
            sets.append(set(int(x) for x in np.unique(s[m])))

        def jac(a, b):
            u = len(a | b)
            return (len(a & b) / u) if u else float("nan")

        within, between = [], []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                if not sets[i] and not sets[j]:
                    continue
                (within if ep_pat[i] == ep_pat[j] else between).append(
                    jac(sets[i], sets[j]))
        act = [len(x) / max(len(gids), 1) for x in sets if x]

        # --- TIMING code -------------------------------------------------
        # Identity (which cells fired) and timing (WHEN each cell fired) are
        # different codes and must be measured separately: a successful
        # temporal code is invisible to the set-overlap readout above. Per-cell
        # mean spike time within each epoch's SWR windows, correlated across
        # epochs, within-pattern vs between-pattern.
        # Score each SWR window SEPARATELY and average. Pooling both windows
        # into one per-cell mean mixes two events ~300 ms apart, and that offset
        # dominates the correlation -- it diluted CA3's separation from +0.14 to
        # +0.03 when first implemented that way.
        act_gids = np.unique(s) if len(s) else np.array([], dtype=np.int64)
        tw_in, tw_bt = [], []
        for win in (swr_fwd, swr_rev):
            tprofs = []
            for ep in range(max(1, n_epochs)):
                a_ms, b_ms = ep * epoch_ms + win[0], ep * epoch_ms + win[1]
                v = np.full(len(act_gids), np.nan)
                m = (t >= a_ms) & (t <= b_ms)
                tw, sw = t[m], s[m]
                if len(tw):
                    o = np.argsort(sw, kind="stable"); sw_s, tw_s = sw[o], tw[o]
                    uq, idx = np.unique(sw_s, return_index=True)
                    ends = list(idx[1:]) + [len(sw_s)]
                    for g, st, en in zip(uq, idx, ends):
                        k = np.searchsorted(act_gids, g)
                        if k < len(act_gids) and act_gids[k] == g:
                            # relative to WINDOW onset, so windows are comparable
                            v[k] = tw_s[st:en].mean() - a_ms
                tprofs.append(v)
            for i in range(len(tprofs)):
                for j in range(i + 1, len(tprofs)):
                    x, y = tprofs[i], tprofs[j]
                    ok = np.isfinite(x) & np.isfinite(y)
                    if ok.sum() < 4 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
                        continue
                    c = float(np.corrcoef(x[ok], y[ok])[0, 1])
                    (tw_in if ep_pat[i] == ep_pat[j] else tw_bt).append(c)
        t_within  = float(np.mean(tw_in)) if tw_in else float("nan")
        t_between = float(np.mean(tw_bt)) if tw_bt else float("nan")

        out[label] = dict(
            n_cells=len(gids),
            mean_active_frac=float(np.mean(act)) if act else 0.0,
            within=float(np.mean(within)) if within else float("nan"),
            between=float(np.mean(between)) if between else float("nan"),
            t_within=t_within, t_between=t_between,
            t_separation=t_within - t_between,
        )
        out[label]["separation"] = out[label]["within"] - out[label]["between"]
    return out


def print_pattern_discrimination(disc, n_patterns):
    print(f"\n--- Pattern discrimination ({n_patterns} patterns) ---")
    if n_patterns < 2:
        print("  only 1 pattern stored — selectivity is undefined; "
              "re-run with --n-patterns 2 or more")
        return
    print(f"  {'':12s} {'':>8s} {'-- IDENTITY (which cells) --':>30s}   "
          f"{'-- TIMING (when) --':>26s}")
    print(f"  {'population':12s} {'active':>8s} {'within':>9s} {'between':>9s} "
          f"{'sep':>9s}   {'within':>8s} {'between':>8s} {'sep':>8s}")
    for label, d in disc.items():
        print(f"  {label:12s} {d['mean_active_frac']*100:7.1f}% "
              f"{d['within']:9.3f} {d['between']:9.3f} {d['separation']:9.3f}   "
              f"{d.get('t_within', float('nan')):8.3f} "
              f"{d.get('t_between', float('nan')):8.3f} "
              f"{d.get('t_separation', float('nan')):8.3f}")
    # Where does pattern information survive to? Report the deepest population
    # that still discriminates by EITHER code -- the transmission question.
    def _ok(d, key):
        v = d.get(key, float("nan"))
        return (not np.isnan(v)) and v > 0.10
    deepest_id = [k for k, d in disc.items() if _ok(d, "separation")]
    deepest_t  = [k for k, d in disc.items() if _ok(d, "t_separation")]
    print(f"  discriminates by identity : {', '.join(deepest_id) if deepest_id else 'NONE'}")
    print(f"  discriminates by timing   : {', '.join(deepest_t)  if deepest_t  else 'NONE'}")
    cortical = {"EC LII", "EC LV", "mPFC"}
    if cortical & (set(deepest_id) | set(deepest_t)):
        print("  [OK] pattern information reaches CORTEX — an engram substrate exists.")
    elif deepest_id or deepest_t:
        print("  [FLAG] pattern information exists upstream but DIES before cortex.")
        print("         Transmission, not encoding, is the bottleneck.")
    else:
        print("  [FLAG] no population discriminates the patterns by either code.")


def build_stc_hook(ec_module, w_init_override=None) -> STCHook:
    """
    Initialise the STC hook by fetching the CA1→EC SynapseCollection.

    Fetches exactly the CA1 PYR -> EC LII synapses, source-side
    (get_conns_between). The old GetConnections(target=EC_LII) took 1.0h at
    12% and also returned EC LII's stimulator inputs, which this hook then
    clipped (RESULTS.md SS22) and lesion_hippocampus() zeroed along with CA1.
    Called once after build_ec_lii(), before the first nest.Simulate().
    """
    import simbackend as sim

    t0 = time.perf_counter()
    print("\n  [STCHook] Fetching CA1→EC synapse collection "
          "(one-time scan, reused every epoch)...")

    conns, pre_ids_arr, post_ids_arr, w_arr = get_conns_between(
        ec_module.pre_nc, ec_module.population)
    n_syn = len(conns)
    print(f"  [STCHook] {n_syn:,} CA1->EC synapses found in {time.perf_counter()-t0:.2f}s")

    # Every entry is CA1 -> EC by construction now; the mask is kept so the
    # clip/w_mean code stays explicit about what is plastic.
    plastic = np.ones(n_syn, dtype=bool)
    if w_init_override is not None:
        w_arr[:] = float(w_init_override)

    # Map each synapse to its EC neuron index (0-based) for PRP accumulation
    ec_ids       = np.array(ec_module.population.tolist(), dtype=np.int64)
    ec_id_to_idx = {gid: i for i, gid in enumerate(ec_ids)}
    post_idx     = np.array([ec_id_to_idx[gid] for gid in post_ids_arr], dtype=np.int32)

    return STCHook(
        conns        = conns,
        w            = w_arr,
        w_init       = float(w_arr[plastic].mean()) if plastic.any() else 1.0,
        plastic      = plastic,
        tag          = np.zeros(n_syn, dtype=np.float32),
        tag_time_ms  = np.full(n_syn, -1e9, dtype=np.float32),
        prp_pool     = np.zeros(ec_module.N, dtype=np.float32),
        ltp_done     = np.zeros(n_syn, dtype=bool),
        post_idx     = post_idx,
        pre_ids      = pre_ids_arr,
        post_ids_g   = post_ids_arr,
        ec_gids      = ec_ids,
        struct_count = np.zeros(n_syn, dtype=np.int16),
        struct_done  = np.zeros(n_syn, dtype=bool),
    )


def plant_lv_weights(ca1_pyr, ec_lv, n_groups, n_patterns, ratio, shuffle=False, seed=42):
    """WORKLOG 63 (test only, --lv-plant-ratio): overwrite the CA1 -> EC LV weights with a perfect
    pattern preference. CA1 cell i and EC LV cell j have pattern (index % n_groups) % n_patterns;
    own-pattern inputs get `ratio` times the weight of the others, and each EC LV cell keeps its
    total input weight. shuffle: the control, CA1 pattern labels permuted over cells."""
    import simbackend as sim
    conns, src, tgt, w = get_conns_between(ca1_pyr, ec_lv)
    ca1 = np.arange(len(ca1_pyr)) % n_groups % n_patterns
    if shuffle:
        ca1 = np.random.default_rng(seed + 631).permutation(ca1)
    post = tgt - int(ec_lv.tolist()[0])
    own = ca1[src - int(ca1_pyr.tolist()[0])] == post % n_groups % n_patterns
    new = np.where(own, float(ratio), 1.0)
    n = len(ec_lv)
    w = w.astype(np.float64)
    new *= (np.bincount(post, w, n) / np.maximum(np.bincount(post, new, n), 1e-12))[post]
    sim.SetStatus(conns, "weight", new.tolist())
    back = np.asarray(sim.GetStatus(conns, "weight"), dtype=float).reshape(-1)
    if not np.allclose(back, new, atol=1e-4):
        raise RuntimeError("--lv-plant-ratio: weights did not take effect")
    print(f"  [lv-plant] {len(new):,} synapses, ratio {ratio}, shuffle {shuffle}: own share of input "
          f"weight {new[own].sum() / new.sum():.3f}, mean w {w.mean():.4f} -> {new.mean():.4f}")


def _cov_counts(rec, gids, t0, t1):
    """Spike count per cell of sorted gids in [t0, t1)."""
    import simbackend as sim
    ev = sim.GetStatus(rec, "events")[0]
    t = np.asarray(ev["times"]); sd = np.asarray(ev["senders"], dtype=np.int64)
    sd = sd[(t >= t0) & (t < t1)]
    i = np.searchsorted(gids, sd); ok = (i < len(gids)) & (gids[np.minimum(i, len(gids) - 1)] == sd)
    return np.bincount(i[ok], minlength=len(gids)).astype(np.float64)


def _cov_step(h, x, y, pre_i, post_i, w_init, eta, alpha, w_min_rel, w_max_rel, center):
    """One covariance update on h.w; running means h.cov_mx / h.cov_my.
    center (WORKLOG 50): subtract the population mean deviation of x and of y first, so a
    window in which all cells fire more (common mode) gives no net weight change."""
    if getattr(h, "cov_mx", None) is None:
        h.cov_mx, h.cov_my = x.copy(), y.copy()
    ex = x - h.cov_mx; ey = y - h.cov_my
    if center:
        ex = ex - ex.mean(); ey = ey - ey.mean()
    h.w = np.clip(h.w + eta * w_init * ex[pre_i] * ey[post_i],
                  w_min_rel * w_init, w_max_rel * w_init).astype(h.w.dtype)
    h.cov_mx += alpha * (x - h.cov_mx); h.cov_my += alpha * (y - h.cov_my)


def run_cov_hook(stc: STCHook, mod, t0: float, t1: float, eta: float,
                 alpha: float = 0.1, w_min_rel: float = 0.1, w_max_rel: float = 1.5,
                 center: bool = False, win_pre=None, win_post=None) -> None:
    """WORKLOG 48 (opt-in): covariance rule on one SWR window, in place of STC.
    win_pre / win_post (WORKLOG 67): count pre / post spikes in (a, b) ms after t0 instead of [t0, t1].
    x = CA1 spike count per cell, y = post spike count per cell in [t0, t1].
    dw = eta * w_init * (x - <x>)(y - <y>); <.> = running means over SWR windows
    (start at the first window, update after dw with rate alpha). Clip to [w_min, w_max] x w_init."""
    import simbackend as sim
    if not hasattr(stc, "cov_pre_u"):
        stc.cov_pre_u, stc.cov_pre_i = np.unique(stc.pre_ids, return_inverse=True)
        stc.cov_mx = stc.cov_my = None
    (x0, x1), (y0, y1) = [(t0, t1) if w is None else (t0 + w[0], t0 + w[1]) for w in (win_pre, win_post)]
    x = _cov_counts(mod.ca1_spike_rec, stc.cov_pre_u, x0, x1)
    _post_g = np.sort(stc.ec_gids); y = _cov_counts(mod.spike_rec, _post_g, y0, y1)[np.searchsorted(_post_g, stc.ec_gids)]
    _cov_step(stc, x, y, stc.cov_pre_i, stc.post_idx, stc.w_init, eta, alpha, w_min_rel, w_max_rel, center)
    stc.n_calls += 1
    sim.SetStatus(stc.conns, "weight", stc.w.tolist())


class LIILVHook:
    """WORKLOG 67 (opt-in, --lii-lv-cov-eta): covariance learning on EC LII -> EC LV with the
    hippocampus (CA1 -> EC LV) as the teacher. The synapses are silent (weight 0) until the lesion, so
    EC LV is driven by CA1 alone while the weights are learned; set_arm() then switches them on.
    Relative weights: M = learned; S = wrong teacher, the post counts of the previous event (another
    pattern: with patterns in a cycle, pattern p learns the EC LV response to p - 1); N = no learning (1)."""

    def __init__(self, ec_module, eclv_module):
        self.conns, self.pre, self.post, w = get_conns_between(ec_module.population, eclv_module.population)
        if np.any(w != 0):
            raise RuntimeError("--lii-lv-cov-eta needs --w-eclii-lv 0 (silent direct path)")
        self.pre_g = np.asarray(ec_module.population.tolist(), dtype=np.int64)
        self.post_g = np.asarray(eclv_module.population.tolist(), dtype=np.int64)
        self.pre_i, self.post_i = self.pre - self.pre_g[0], self.post - self.post_g[0]
        self.pre_rec, self.post_rec = ec_module.spike_rec, eclv_module.spike_rec
        self.M, self.S = [types.SimpleNamespace(w=np.ones(len(w)), cov_mx=None, cov_my=None) for _ in range(2)]
        self.prev_y, self.n_calls = None, 0
        self.dose_at, self.dose = {}, {}   # WORKLOG 100: {events: arm name}, {arm name: M weights after that many events}

    def setup_stc(self, eltp_tau, prp_threshold, levels, tag_tau=2000.0):
        """WORKLOG 81 (opt-in, --lii-lv-eltp-tau): STC on the learned weights M. Each covariance step is E-LTP: the
        change of a non-captured synapse decays back to 1 with time constant eltp_tau (ms). Tag = the synapse grew in an
        event where both its pre and post cell fired; it lives tag_tau ms. PRP: each EC LV cell that fires in an event
        gains levels[pattern of the event]. Capture (tag alive and PRP >= prp_threshold; 0 = never) makes the synapse
        permanent: it no longer decays."""
        n = len(self.pre)
        self.eltp_tau, self.prp_thr, self.levels, self.tag_tau = eltp_tau, prp_threshold, levels, tag_tau
        self.M.done, self.M.tag_t = np.zeros(n, dtype=bool), np.full(n, -1e18)
        self.prp, self.t_last, self.cap_hist = np.zeros(len(self.post_g)), None, []

    def decay_to(self, t):
        """WORKLOG 81: E-LTP decay of the non-captured M weights up to time t (ms)."""
        if self.t_last is not None:
            f = np.exp(-max(t - self.t_last, 0.0) / self.eltp_tau)
            nd = ~self.M.done
            self.M.w[nd] = 1.0 + (self.M.w[nd] - 1.0) * f
        self.t_last = t

    def learn(self, t0, win_pre, win_post, eta, pattern=0):
        x = _cov_counts(self.pre_rec, self.pre_g, t0 + win_pre[0], t0 + win_pre[1])
        y = _cov_counts(self.post_rec, self.post_g, t0 + win_post[0], t0 + win_post[1])
        stc = getattr(self, "eltp_tau", 0) > 0
        if stc:
            self.decay_to(t0)
            w_before = self.M.w.copy()
        _cov_step(self.M, x, y, self.pre_i, self.post_i, 1.0, eta, 0.1, 0.1, 1.9, True)
        if stc:
            tag = (self.M.w > w_before) & (x[self.pre_i] > 0) & (y[self.post_i] > 0)
            self.M.tag_t[tag] = t0
            self.prp[y > 0] += self.levels[pattern]
            new = np.zeros(len(tag), dtype=bool)
            if self.prp_thr > 0:
                new = (t0 - self.M.tag_t <= self.tag_tau) & (self.prp[self.post_i] >= self.prp_thr) & ~self.M.done
                self.M.done |= new
            self.cap_hist.append((pattern, int(tag.sum()), int(new.sum()), int(self.M.done.sum())))
        if self.prev_y is not None:
            _cov_step(self.S, x, self.prev_y, self.pre_i, self.post_i, 1.0, eta, 0.1, 0.1, 1.9, True)
        self.prev_y = y
        self.n_calls += 1
        if self.n_calls in self.dose_at:   # WORKLOG 100
            self.dose[self.dose_at[self.n_calls]] = self.M.w.copy()

    RESET_FRAC = 0.05   # WORKLOG 76: share of synapses set back to 1 in arms A and R

    def set_arm(self, arm, w, seed=42):
        import simbackend as sim
        if arm in "AR":
            # WORKLOG 76: A = M with the most-changed synapses (largest |w_M - 1|) set back to 1; R = a random set of the same size
            if not hasattr(self, "reset_A"):
                k = int(round(self.RESET_FRAC * len(self.M.w)))
                self.reset_A = np.sort(np.argsort(-np.abs(self.M.w - 1.0), kind="stable")[:k])
                self.reset_R = np.sort(np.random.default_rng(seed + 76).choice(len(self.M.w), k, replace=False))
            rel = self.M.w.copy()
            rel[self.reset_A if arm == "A" else self.reset_R] = 1.0
        else:
            rel = {"M": self.M.w, "S": self.S.w, "N": np.ones(len(self.pre)), **self.dose}[arm]
        sim.SetStatus(self.conns, "weight", (w * rel).tolist())


LV_POOL_ACTIVE_K = 30   # active CA1 inputs per EC LV cell with --lv-pool-k (build_ec_lv's K_ca1_lv)


def init_lv_pool(stc: STCHook, n_post: int, k_active: int, seed: int = 42) -> None:
    """WORKLOG 54 (opt-in, --lv-pool-k): CA1 -> EC LV is built with a larger candidate pool.
    Each EC LV cell keeps k_active random candidates at the build weight; the rest are
    silent (weight 0), ready to be grown by run_rewire_hook. In-degree stays k_active."""
    import simbackend as sim
    rng = np.random.default_rng(seed + 881)
    w_on = float(np.max(stc.w))
    active = np.zeros(len(stc.w), dtype=bool)
    for j in range(n_post):
        rows = np.flatnonzero(stc.post_idx == j)
        active[rng.choice(rows, size=min(k_active, len(rows)), replace=False)] = True
    stc.lv_active, stc.lv_w_on, stc.lv_k_active = active, w_on, k_active
    stc.w = np.where(active, w_on, 0.0).astype(stc.w.dtype)
    stc.rw_score = np.zeros(len(stc.w))
    stc.rw_history = []
    sim.SetStatus(stc.conns, "weight", stc.w.tolist())
    print(f"  [LVPool] {active.sum():,} of {len(active):,} CA1->EC LV candidates active "
          f"({k_active} per cell, w {w_on:.3f}); the rest silent")


def run_rewire_hook(stc: STCHook, mod, windows, frac: float, alpha: float = 0.1) -> None:
    """WORKLOG 54 (opt-in, --lv-rewire-frac): structural plasticity on CA1 -> EC LV
    (bio-plasticity plan P4). Every candidate synapse, active or silent, accumulates
    score += (x - <x>)(y - <y>) per SWR window (centred CA1 and EC LV spike counts, as
    WORKLOG 50). After the epoch, each EC LV cell swaps up to round(frac * k_active) of its
    lowest-scoring active inputs for its highest-scoring silent candidates, only where the
    candidate scores higher. Weights are on/off (build weight or 0); in-degree is fixed."""
    import simbackend as sim
    if not hasattr(stc, "cov_pre_u"):
        stc.cov_pre_u, stc.cov_pre_i = np.unique(stc.pre_ids, return_inverse=True)
        stc.cov_mx = stc.cov_my = None
    post_g = np.sort(stc.ec_gids)
    for t0, t1 in windows:
        x = _cov_counts(mod.ca1_spike_rec, stc.cov_pre_u, t0, t1)
        y = _cov_counts(mod.spike_rec, post_g, t0, t1)[np.searchsorted(post_g, stc.ec_gids)]
        if stc.cov_mx is None:
            stc.cov_mx, stc.cov_my = x.copy(), y.copy()
        ex, ey = x - stc.cov_mx, y - stc.cov_my
        ex, ey = ex - ex.mean(), ey - ey.mean()
        stc.rw_score += ex[stc.cov_pre_i] * ey[stc.post_idx]
        stc.cov_mx += alpha * (x - stc.cov_mx)
        stc.cov_my += alpha * (y - stc.cov_my)
        stc.n_calls += 1
    n_swap = max(1, int(round(frac * stc.lv_k_active)))
    swapped = 0
    for j in np.unique(stc.post_idx):
        rows = np.flatnonzero(stc.post_idx == j)
        on, off = rows[stc.lv_active[rows]], rows[~stc.lv_active[rows]]
        if len(off) == 0:
            continue
        worst = on[np.argsort(stc.rw_score[on])[:n_swap]]
        best = off[np.argsort(-stc.rw_score[off])[:n_swap]]
        k = int(np.sum(stc.rw_score[best] > stc.rw_score[worst]))
        stc.lv_active[worst[:k]] = False
        stc.lv_active[best[:k]] = True
        swapped += k
    stc.w = np.where(stc.lv_active, stc.lv_w_on, 0.0).astype(stc.w.dtype)
    sim.SetStatus(stc.conns, "weight", stc.w.tolist())
    stc.rw_history.append(swapped)
    print(f"  [LVRewire] epoch {len(stc.rw_history)}: {swapped} inputs swapped "
          f"({swapped / max(len(np.unique(stc.post_idx)), 1):.2f} per EC LV cell)")


def run_mpfc_cov_hook(hook, eclv_module, mpfc_module, t0: float, t1: float, eta: float,
                      alpha: float = 0.1, w_min_rel: float = 0.1, w_max_rel: float = 1.5,
                      center: bool = False) -> None:
    """WORKLOG 51 (opt-in): the WORKLOG 48 covariance rule on EC LV -> mPFC, in place of the
    replay-gated Hebbian rule. x = EC LV, y = mPFC spike counts per cell in one SWR window."""
    import simbackend as sim
    if not hasattr(hook, "cov_lv_g"):
        hook.cov_lv_p = np.asarray(eclv_module.population.tolist(), dtype=np.int64)
        hook.cov_pf_p = np.asarray(mpfc_module.population.tolist(), dtype=np.int64)
        hook.cov_lv_g = np.sort(hook.cov_lv_p); hook.cov_pf_g = np.sort(hook.cov_pf_p)
        hook.cov_mx = hook.cov_my = None
        hook.w = np.asarray(hook.w, dtype=np.float64)
        hook.w_init_arr = hook.w.copy()
    x = _cov_counts(eclv_module.spike_rec, hook.cov_lv_g, t0, t1)[np.searchsorted(hook.cov_lv_g, hook.cov_lv_p)]
    y = _cov_counts(mpfc_module.spike_rec, hook.cov_pf_g, t0, t1)[np.searchsorted(hook.cov_pf_g, hook.cov_pf_p)]
    _cov_step(hook, x, y, hook.pre_idx, hook.post_idx, hook.w_init_arr, eta, alpha, w_min_rel, w_max_rel, center)
    hook.n_calls += 1
    sim.SetStatus(hook.conns, "weight", hook.w)
    w_cv = float(hook.w.std() / max(hook.w.mean(), 1e-9))
    hook.history.append(dict(t_swr_start=float(t0), n_coactive=0, n_hetero=0,
                             w_mean=float(hook.w.mean()), w_max_seen=float(hook.w.max()), w_cv=w_cv,
                             n_associated=0, frac_associated=0.0))


def run_stc_hook(
    stc        : STCHook,
    ec_module,
    t_swr_start : float,
    t_swr_end   : float,
    current_t_ms: float,
    # STDP parameters
    tau_plus    : float = 20.0,   # ms — LTP time constant
    A_plus      : float = 0.01,   # LTP magnitude per coincidence
    A_minus     : float = 0.008,  # LTD magnitude per coincidence
    delay_ms    : float = 3.0,    # CA1→EC axonal delay (ms)
    # Tagging threshold: min |Δw| to set a synaptic tag.
    # A_plus * exp(-dt/tau_plus) > tag_threshold  ⟺  dt < tau_plus * ln(A_plus/tag_threshold)
    # With CA1 at ~10 Hz (v7), coincidences within 120 ms SWR window are far more
    # selective.  Default 0.005 → dt must be within ~28 ms of ideal Δt.
    tag_threshold : float = 0.005,
    # Tag parameters
    tau_tag_ms  : float = 2000.0, # tag decay time constant (sim ms)
    # PRP / L-LTP parameters
    # PRP is now counted in *discrete SWR events* per EC neuron (not Δw sum).
    # One unit is added each time an EC neuron fires during a SWR window.
    # PRP_threshold = minimum number of SWR activations needed to produce PRP
    # and capture tagged synapses to L-LTP.
    PRP_threshold : float = 6.0,  # raised 3→6: with EC now selective (~20-40%
                                   # of neurons per SWR vs 100% before), threshold
                                   # of 6 events produces a gradual staircase
                                   # matching Frey & Morris 1997 consolidation data.
    # RELATIVE to w_init, not absolute. These were 1.5 / 0.1 against a w_init of
    # 1.0; with the cortical weights rescaled to keep volleys subthreshold
    # (w_ca1_ec 1.0 -> 0.30), an absolute ceiling of 1.5 would let consolidation
    # grow the volley back to 3.75x threshold and undo the sparsening within a
    # few epochs -- the same trap already hit with the mPFC assoc hook's w_max.
    w_max_rel     : float = 1.5,  # ceiling as a multiple of w_init
    capture_factor: float = 1.3,  # L-LTP: weight x this on capture
    w_min_rel     : float = 0.1,  # floor as a multiple of w_init
    # Structural plasticity parameters
    struct_threshold : int   = 5,    # L-LTP epochs needed for spine enlargement
                                      # biology: ~3-7 LTP induction events (weeks)
    w_max_struct     : float = 2.0,  # weight ceiling after structural potentiation
                                      # models AMPA-receptor clustering + spine growth
    struct_boost     : float = 0.25, # one-off weight boost at structural capture
    # WORKLOG 24 (path 3): tag only LTP pairings. Default False keeps the old rule,
    # where an LTD pairing also tags and capture then raises the synapse x1.3.
    ltp_tag_only     : bool  = False,
    # WORKLOG 46: competition. True rescales each post cell's plastic inputs after
    # every update so their sum stays at its build-time value. Default off.
    norm_post        : bool  = False,
    # WORKLOG 46: competition at capture. >0 caps L-LTP per post cell at
    # round(frac * n_inputs) synapses; the strongest live tags win. 0 = off.
    capture_topk     : float = 0.0,
    # WORKLOG 72 (opt-in): E-LTP decay. >0: the non-captured part of each plastic weight (w - w_perm) decays with this
    # time constant (ms) between calls; capture makes the whole weight permanent. 0 (default) = old rule, no decay.
    eltp_tau_ms      : float = 0.0,
    # WORKLOG 72 (opt-in): structural step relative to w_init (+struct_boost x w_init, ceiling w_max_struct x w_init),
    # and structural synapses keep that ceiling in later calls. False (default) = old rule (absolute values, and the
    # general 1.5 x w_init clip removes the boost on the next call).
    struct_rel       : bool  = False,
) -> dict:
    """
    Run one STC update cycle after a completed SWR epoch.

    Steps
    -----
    1. Read current CA1 and EC spike times from NEST recorders.
    2. For each CA1→EC synapse, find coincident (pre, post) pairs within
       the SWR window and compute STDP Δw using nearest-neighbour pairing.
       Only synapses where |Δw| ≥ tag_threshold are tagged (prevents
       spurious tagging of temporally distant pairs in high-rate networks).
    3. Decay existing tags, then refresh/set tags for updated synapses.
    4. Accumulate PRP pool per EC neuron: +1 per SWR event the EC neuron fired
       (biologically: PRP synthesis driven by postsynaptic activation, not
       individual synapse weight).
    5. Apply L-LTP capture where PRP ≥ threshold AND tag alive.
    6. Write updated weights back to NEST via SetStatus.
    7. Return a summary dict appended to stc.history.
    """
    import simbackend as sim

    t_hook = time.perf_counter()
    stc.n_calls += 1

    # ---- 1. Read spike times from this SWR window ---------------------------
    # CA1 spikes — read from spike_recorder (neurons have no "events" key)
    ev_ca1    = sim.GetStatus(ec_module.ca1_spike_rec, "events")[0]
    ca1_t_all = np.array(ev_ca1["times"],   dtype=np.float32)
    ca1_s_all = np.array(ev_ca1["senders"], dtype=np.int64)

    # EC spikes
    ev_ec    = sim.GetStatus(ec_module.spike_rec, "events")[0]
    ec_t_all = np.array(ev_ec["times"],   dtype=np.float32)
    ec_s_all = np.array(ev_ec["senders"], dtype=np.int64)

    # Filter to SWR window (with ±delay margin)
    margin   = delay_ms + tau_plus * 3
    ca1_mask = (ca1_t_all >= t_swr_start - margin) & (ca1_t_all <= t_swr_end + margin)
    ec_mask  = (ec_t_all  >= t_swr_start - margin) & (ec_t_all  <= t_swr_end + margin)
    ca1_t = ca1_t_all[ca1_mask];  ca1_s = ca1_s_all[ca1_mask]
    ec_t  = ec_t_all[ec_mask];    ec_s  = ec_s_all[ec_mask]

    # ---- 2. STDP Δw per synapse (vectorised nearest-neighbour) --------------
    # Use GIDs cached at build time — no GetStatus call per epoch
    pre_ids    = stc.pre_ids
    post_ids_g = stc.post_ids_g

    delta_w = np.zeros(len(stc.w), dtype=np.float32)

    # Build lookup: CA1 neuron → last spike time in window
    ca1_last = {}
    for t, s in zip(ca1_t, ca1_s):
        if s not in ca1_last or t > ca1_last[s]:
            ca1_last[s] = float(t)

    # Build lookup: EC neuron → last spike time in window
    ec_last = {}
    for t, s in zip(ec_t, ec_s):
        if s not in ec_last or t > ec_last[s]:
            ec_last[s] = float(t)

    for i, (pre, post) in enumerate(zip(pre_ids, post_ids_g)):
        t_pre  = ca1_last.get(int(pre),  None)
        t_post = ec_last.get(int(post),  None)
        if t_pre is None or t_post is None:
            continue
        # Account for axonal delay: effective pre arrival = t_pre + delay
        dt = (t_post - t_pre) - delay_ms   # >0: LTP,  <0: LTD
        if dt >= 0:
            delta_w[i] = A_plus  * np.exp(-dt / tau_plus)
        else:
            delta_w[i] = -A_minus * np.exp(dt  / tau_plus)   # dt<0 → exp(pos)

    # ---- 3. Tag decay and refresh -------------------------------------------
    dt_since_tag = current_t_ms - stc.tag_time_ms           # ms since tag set
    decay_factor = np.exp(-np.clip(dt_since_tag, 0, 1e6) / tau_tag_ms)
    stc.tag *= decay_factor

    # Set/refresh tag ONLY for synapses with meaningful STDP coincidence.
    # tag_threshold filters out spurious low-amplitude delta_w from
    # temporally distant pairs that happen to both fire in the long SWR window.
    active = ((delta_w >= tag_threshold) if ltp_tag_only
              else (np.abs(delta_w) >= tag_threshold))
    stc.tag[active]         = np.abs(delta_w[active])
    stc.tag_time_ms[active] = current_t_ms

    # ---- 4. PRP pool per EC neuron (event-count model) ----------------------
    # PRP is synthesised in the EC soma when the cell fires during a SWR.
    # Each SWR event in which a given EC neuron fires contributes +1 to its
    # PRP pool — independent of individual synapse weights.
    # This is biologically grounded (Frey & Morris 1997): PRP is a 'neuron-
    # level' signal triggered by strong post-synaptic activation, not a
    # weighted sum of individual EPSP tags.
    if len(ec_s) > 0:
        # Which EC neuron indices fired in this SWR window?
        ec_fired_gids  = np.unique(ec_s)
        fired_syn_mask = np.isin(stc.post_ids_g, ec_fired_gids)
        ec_fired_idx   = np.unique(stc.post_idx[fired_syn_mask])
        stc.prp_pool[ec_fired_idx] += 1.0
    n_ec_fired = int(len(np.unique(ec_s))) if len(ec_s) > 0 else 0

    # ---- 5. E-LTP (immediate) and L-LTP capture (threshold-gated) -----------
    # E-LTP: apply Δw immediately (reversible, will decay without L-LTP)
    _wmax = w_max_rel * stc.w_init
    _wmin = w_min_rel * stc.w_init
    if struct_rel:   # WORKLOG 72: structural synapses keep their own, higher ceiling
        _wmax = np.where(stc.struct_done, w_max_struct * stc.w_init, _wmax)
    if eltp_tau_ms > 0:   # WORKLOG 72: E-LTP decays toward the permanent weight unless captured
        if getattr(stc, "w_perm", None) is None:
            stc.w_perm, stc.eltp_t = stc.w.astype(np.float64).copy(), current_t_ms
        _f = np.exp(-max(current_t_ms - stc.eltp_t, 0.0) / eltp_tau_ms)
        _dec = stc.plastic & ~stc.ltp_done
        stc.w = np.where(_dec, stc.w_perm + (stc.w - stc.w_perm) * _f, stc.w).astype(stc.w.dtype)
        stc.eltp_t = current_t_ms
    # Clip CA1->EC synapses only; stimulator inputs to EC LII (see
    # build_stc_hook) keep their own weight, never tagged or bounded here.
    stc.w = np.where(stc.plastic, np.clip(stc.w + delta_w, _wmin, _wmax), stc.w)

    # L-LTP: capture if PRP sufficient AND tag alive AND not already captured
    tag_alive   = stc.tag > 1e-4
    prp_above   = stc.prp_pool[stc.post_idx] >= PRP_threshold
    new_capture = tag_alive & prp_above & ~stc.ltp_done
    if capture_topk > 0 and new_capture.any():
        _n = len(stc.prp_pool)
        _k = np.rint(capture_topk * np.bincount(stc.post_idx, minlength=_n)).astype(np.int64)
        _left = _k - np.bincount(stc.post_idx[stc.ltp_done], minlength=_n)
        _c = np.flatnonzero(new_capture)
        _o = np.lexsort((-stc.tag[_c], stc.post_idx[_c]))      # by cell, strongest tag first
        _c = _c[_o]; _pc = stc.post_idx[_c]
        _first = np.searchsorted(_pc, _pc, side="left")
        _rank = np.arange(len(_c)) - _first
        new_capture = np.zeros_like(new_capture)
        new_capture[_c[_rank < _left[_pc]]] = True
    if new_capture.any():
        # Permanent weight consolidation: boost by 30% capped at w_max
        stc.w[new_capture] = np.minimum(stc.w[new_capture] * capture_factor,
                                        _wmax[new_capture] if np.ndim(_wmax) else _wmax)
        stc.ltp_done |= new_capture
        if eltp_tau_ms > 0:
            stc.w_perm[new_capture] = stc.w[new_capture]

    # ---- 5b. Structural plasticity — 3rd timescale (spine enlargement) -------
    # After struct_threshold L-LTP epochs a synapse is 'morphologically tagged':
    # the dendritic spine enlarges and AMPA receptors cluster permanently.
    # Model: increment struct_count for ALL currently-L-LTP synapses each call;
    # when count reaches threshold, apply one-off boost and raise w_max to 2.0.
    stc.struct_count[stc.ltp_done] += 1
    new_struct = (stc.struct_count >= struct_threshold) & ~stc.struct_done
    if new_struct.any():
        if struct_rel:
            stc.w[new_struct] = np.minimum(stc.w[new_struct] + struct_boost * stc.w_init,
                                           w_max_struct * stc.w_init)
        else:
            stc.w[new_struct] = np.minimum(
                stc.w[new_struct] + struct_boost, w_max_struct)
        if eltp_tau_ms > 0:
            stc.w_perm[new_struct] = stc.w[new_struct]
        stc.struct_done |= new_struct
    n_struct_new   = int(new_struct.sum())
    n_struct_total = int(stc.struct_done.sum())

    # ---- 5c. Per-cell normalisation (WORKLOG 46, opt-in) --------------------
    if norm_post:   # stc.norm_sum0 = per-cell input sum at build time (set by caller)
        _n = len(stc.prp_pool)
        _sum = np.bincount(stc.post_idx, weights=stc.w, minlength=_n)
        _f = np.divide(stc.norm_sum0, _sum, out=np.ones(_n), where=_sum > 0)
        stc.w = (stc.w * _f[stc.post_idx]).astype(stc.w.dtype)

    # ---- 6. Write weights back to NEST ---------------------------------------
    sim.SetStatus(stc.conns, "weight", stc.w.tolist())

    # ---- 7. Summary ----------------------------------------------------------
    n_active     = int(active.sum())
    n_tagged_syn = int((stc.tag > 1e-4).sum())
    n_ltp_new    = int(new_capture.sum())
    n_ltp_total  = int(stc.ltp_done.sum())
    w_mean       = float(stc.w[stc.plastic].mean())
    w_ltp_mean   = float(stc.w[stc.ltp_done].mean()) if n_ltp_total > 0 else float('nan')
    prp_mean     = float(stc.prp_pool.mean())
    prp_max      = float(stc.prp_pool.max())
    dt_hook      = time.perf_counter() - t_hook

    summary = dict(
        event        = stc.n_calls,
        t_swr_start  = t_swr_start,
        t_swr_end    = t_swr_end,
        n_active_syn = n_active,
        n_tagged_syn = n_tagged_syn,
        n_ec_fired   = n_ec_fired,
        prp_mean     = prp_mean,
        prp_max      = prp_max,
        n_ltp_new    = n_ltp_new,
        n_ltp_total  = n_ltp_total,
        n_struct_new   = n_struct_new,
        n_struct_total = n_struct_total,
        w_mean       = w_mean,
        w_ltp_mean   = w_ltp_mean,
        dt_hook_s    = dt_hook,
    )
    stc.history.append(summary)

    print(f"  [STCHook] event={stc.n_calls:2d}  "
          f"tagged={n_active:,}  EC_fired={n_ec_fired:,}  "
          f"PRP_mean={prp_mean:.2f}/{PRP_threshold:.0f}  "
          f"L-LTP_new={n_ltp_new:,}  L-LTP_total={n_ltp_total:,}  "
          f"STRUCT_new={n_struct_new:,}  STRUCT_total={n_struct_total:,}  "
          f"w_mean={w_mean:.4f}  ({dt_hook:.2f}s)")
    return summary


# ============================================================================
# Phase 4 — Synaptic Homeostasis
# ============================================================================

def build_homeostasis_hook(net, alpha: float = 0.75):
    """
    Phase 4 synaptic homeostasis: downscale CA3 recurrent excitatory weights
    (CA3_SUP → CA3_SUP) by alpha after consolidation completes.

    Schaffer collaterals (CA3_SUP → CA1_PYR, ~345M synapses) are NOT touched.
    Only CA3 recurrent excitatory synapses are downscaled, which is the
    canonical test of EC trace independence per the Synaptic Homeostasis
    Hypothesis (Tononi & Cirelli).

    IMPORTANT — why we use target-only GetConnections:
    Calling nest.GetConnections(source, target) with BOTH filters forces NEST 3.9
    to walk the full ~471M-synapse connectome (>15 h on MN5, hangs the SLURM job).
    Calling nest.GetConnections(target=...) walks only the target's incoming
    slots. CA3_SUP receives ~12.7M synapses (recurrent + INT_SUP + DEEP +
    drives); we then post-filter in Python by source GID and weight sign.
    This is the same trick the STC hook uses for CA1→EC.
    """
    import dataclasses
    import simbackend as sim

    @dataclasses.dataclass
    class HomeoHook:
        alpha:        float
        all_conns:    object       # full incoming collection (target=CA3_SUP)
        exc_mask:     np.ndarray   # bool mask: CA3_SUP→CA3_SUP excitatory
        weights_pre:  np.ndarray
        weights:      np.ndarray
        n_rec_exc:    int

    print("  [homeo] Querying connections incoming to CA3_SUP (target-only filter)...")
    print("  [homeo] (Schaffer collaterals skipped — 345M synapses, infeasible)")
    t0 = time.perf_counter()
    all_conns = sim.GetConnections(target=net["CA3_SUP"])
    n_total   = len(all_conns)
    print(f"  [homeo] CA3_SUP incoming scan: {n_total:,} synapses in {time.perf_counter()-t0:.1f}s")

    # Pull source GIDs and weights via vectorized GetStatus
    t1 = time.perf_counter()
    sources = np.array(sim.GetStatus(all_conns, "source"), dtype=np.int64)
    weights = np.array(sim.GetStatus(all_conns, "weight"), dtype=float)
    print(f"  [homeo] Pulled source GIDs + weights in {time.perf_counter()-t1:.1f}s")

    # Build set of CA3_SUP GIDs once (66k entries) for fast membership test
    ca3_sup_gids = set(net["CA3_SUP"].tolist())

    # Mark synapses whose source is a CA3_SUP neuron, AND excitatory (w>0)
    t2 = time.perf_counter()
    src_in_ca3sup = np.fromiter((s in ca3_sup_gids for s in sources),
                                 dtype=bool, count=n_total)
    exc_mask = src_in_ca3sup & (weights > 0)
    n_rec_exc = int(exc_mask.sum())
    print(f"  [homeo] Filtered CA3_SUP→CA3_SUP excitatory: {n_rec_exc:,} synapses "
          f"({time.perf_counter()-t2:.1f}s)")

    return HomeoHook(
        alpha        = alpha,
        all_conns    = all_conns,
        exc_mask     = exc_mask,
        weights_pre  = weights.copy(),
        weights      = weights,
        n_rec_exc    = n_rec_exc,
    )


def run_homeostasis_hook(homeo):
    """
    Apply multiplicative downscaling to CA3 recurrent excitatory synapses.
    Writes back the full weight vector to the cached SynapseCollection;
    non-excitatory entries retain their original values (no-op write).
    """
    import simbackend as sim

    alpha = homeo.alpha
    t0 = time.perf_counter()

    # Downscale only the masked subset (CA3_SUP→CA3_SUP excitatory)
    homeo.weights[homeo.exc_mask] = np.maximum(
        homeo.weights[homeo.exc_mask] * alpha, 0.01)

    # SetStatus on the full collection — non-excitatory rows write same value
    sim.SetStatus(homeo.all_conns, "weight", homeo.weights.tolist())
    print(f"  [homeo] SetStatus complete in {time.perf_counter()-t0:.1f}s")

    stats = {
        "alpha":              alpha,
        "ca3_w_pre_mean":     float(homeo.weights_pre[homeo.exc_mask].mean()),
        "ca3_w_post_mean":    float(homeo.weights[homeo.exc_mask].mean()),
        "ca3_w_pre_std":      float(homeo.weights_pre[homeo.exc_mask].std()),
        "ca3_w_post_std":     float(homeo.weights[homeo.exc_mask].std()),
        "n_ca3_exc_synapses": homeo.n_rec_exc,
    }
    print(f"  [homeo] CA3 exc:  mean {stats['ca3_w_pre_mean']:.4f} → "
          f"{stats['ca3_w_post_mean']:.4f}  (×{alpha:.2f})  "
          f"[{stats['n_ca3_exc_synapses']:,} synapses]")
    return stats

# ============================================================================
# Replay quality metric
# ============================================================================

def replay_score(spk_times, spk_senders, seq_groups, window_start, window_stop):
    """Spearman rho between sequence-group index and mean spike time.

    IMPORTANT -- score the SWR event window itself, not a padded window.
    Call sites previously used (start-5, stop+30). That +30 ms tail reaches
    past the SWR into the post-event rebound, where the strong forward chain
    (seq_fwd K=20) re-ignites a FORWARD-propagating burst across all groups.
    That rebound is harmless for forward replay (it shares the forward
    ordering) but directly opposes reverse replay, cancelling it: measured on
    the 12% + DG run, rho_rev reads -0.094 with the pad and -0.789 without it,
    while rho_fwd is unchanged (+0.622 vs +0.613). Every archived consolidating
    run shows the same one-sided distortion (e.g. 25%: -0.033 -> -0.512), which
    is why bidirectional replay appeared to be incompatible with consolidation
    when in fact both were present all along.
    """
    try:
        from scipy.stats import spearmanr
    except ImportError:
        return None, None
    mask = (spk_times >= window_start) & (spk_times <= window_stop)
    t_win = spk_times[mask];  s_win = spk_senders[mask]
    gidx, gmean = [], []
    for k, grp in enumerate(seq_groups):
        t_g = t_win[np.isin(s_win, np.array(grp))]
        if len(t_g) > 0:
            gidx.append(k);  gmean.append(float(np.mean(t_g)))
    if len(gidx) < 3:
        return np.nan, np.nan
    from scipy.stats import spearmanr
    return spearmanr(gidx, gmean)


# ============================================================================
# Visualisation
# ============================================================================

def _get_spikes(spk_rec):
    ev = sim.GetStatus(spk_rec, "events")[0]
    return np.array(ev["times"], dtype=float), np.array(ev["senders"], dtype=int)


def _binned_rate(times_ms, n_cells, t_stop, bin_ms):
    edges     = np.arange(0.0, t_stop + bin_ms, bin_ms)
    counts, _ = np.histogram(times_ms, bins=edges)
    return edges[:-1] + bin_ms/2.0, counts / (bin_ms/1e3) / max(int(n_cells), 1)


def plot_bidirectional_replay(net, sim_ms=1000.0, save_prefix="replay"):
    t_sup,  s_sup  = _get_spikes(net["spk_ca3_sup"])
    t_deep, s_deep = _get_spikes(net["spk_ca3_deep"])
    t_ca3i_sup,  _ = _get_spikes(net["spk_ca3_int_sup"])
    t_ca3i_deep, _ = _get_spikes(net["spk_ca3_int_deep"])
    t_ca1p, s_ca1p = _get_spikes(net["spk_pyr"])
    t_ca1b, s_ca1b = _get_spikes(net["spk_ba"])

    seq_groups   = net["ca3_seq_groups"]
    n_groups     = net["n_seq_groups"]
    swr_fwd      = net["swr_fwd"]
    swr_rev      = net["swr_rev"]
    cmap_seq     = plt.cm.viridis
    group_colors = [cmap_seq(k / max(n_groups-1, 1)) for k in range(n_groups)]

    def shade(ax, alpha=0.18):
        ax.axvspan(*swr_fwd, color="steelblue", alpha=alpha, label="SWR-1 fwd")
        ax.axvspan(*swr_rev, color="tomato",    alpha=alpha, label="SWR-2 rev")

    out_paths = []

    # Fig 1: Overview
    fig, axes = plt.subplots(5, 1, figsize=(14, 14), sharex=True)
    fig.suptitle("Bidirectional Replay — Watson et al. 2025 Two-Layer CA3",
                 fontsize=13, fontweight="bold")

    ax = axes[0]
    for k, grp in enumerate(seq_groups):
        m = np.isin(s_sup, np.array(grp))
        ax.scatter(t_sup[m], s_sup[m], s=1.0, color=group_colors[k], rasterized=True)
    shade(ax);  ax.set_ylabel("CA3 SUP ID", fontsize=9)
    ax.set_title("A  CA3 SUPERFICIAL raster  [colour = seq group]", fontsize=9, loc="left")
    sm = ScalarMappable(cmap=cmap_seq, norm=Normalize(0, n_groups-1));  sm.set_array([])
    fig.colorbar(sm, ax=ax, pad=0.01).set_label("Group #", fontsize=8)

    ax = axes[1]
    for k, grp in enumerate(net["ca3_deep_groups"]):
        m = np.isin(s_deep, np.array(grp))
        ax.scatter(t_deep[m], s_deep[m], s=1.5, color=group_colors[k],
                   marker="^", alpha=0.7, rasterized=True)
    shade(ax);  ax.set_ylabel("CA3 DEEP ID", fontsize=9)
    ax.set_title("B  CA3 DEEP raster  [burst-firing, tetrasynaptic output]", fontsize=9, loc="left")

    ax = axes[2]
    ax.scatter(t_ca1p, s_ca1p, s=0.8, color="slategray", rasterized=True)
    shade(ax);  ax.set_ylabel("CA1 PYR ID", fontsize=9)
    ax.set_title("C  CA1 PYR raster", fontsize=9, loc="left")

    ax = axes[3]
    tc, rc_sup  = _binned_rate(t_sup,  len(net["CA3_SUP"]),  sim_ms, 10.0)
    tc, rc_deep = _binned_rate(t_deep, len(net["CA3_DEEP"]), sim_ms, 10.0)
    tc, rc1     = _binned_rate(t_ca1p, len(net["PYR"]),      sim_ms, 10.0)
    ax.plot(tc, rc_sup,  color="darkorange", lw=1.2, label="CA3 SUP")
    ax.plot(tc, rc_deep, color="royalblue",  lw=1.2, label="CA3 DEEP")
    ax.plot(tc, rc1,     color="steelblue",  lw=1.2, alpha=0.7, label="CA1 PYR")
    shade(ax);  ax.legend(fontsize=7, ncol=3);  ax.set_ylabel("Rate (Hz)", fontsize=9)
    ax.set_title("D  Population rates  [10 ms bins]", fontsize=9, loc="left")

    ax = axes[4]
    tf, ri_sup  = _binned_rate(t_ca3i_sup,  len(net["CA3_INT_SUP"]),  sim_ms, 2.0)
    tf, ri_deep = _binned_rate(t_ca3i_deep, len(net["CA3_INT_DEEP"]), sim_ms, 2.0)
    tf, rb      = _binned_rate(t_ca1b,      len(net["BASKET"]),       sim_ms, 2.0)
    ax.plot(tf, ri_sup,  color="firebrick",    lw=0.8, alpha=0.85, label="CA3 INT_SUP")
    ax.plot(tf, ri_deep, color="salmon",       lw=0.8, alpha=0.85, label="CA3 INT_DEEP")
    ax.plot(tf, rb,      color="mediumorchid", lw=0.8, alpha=0.85, label="CA1 Basket")
    shade(ax);  ax.legend(fontsize=7, ncol=3)
    ax.set_xlabel("Time (ms)", fontsize=9);  ax.set_ylabel("Rate (Hz)", fontsize=9)
    ax.set_title("E  Inhibitory rates  [2 ms bins]", fontsize=9, loc="left")
    fig.tight_layout()
    p_path = f"{save_prefix}_fig1_overview.png"
    fig.savefig(p_path, dpi=150);  plt.close(fig);  out_paths.append(p_path)
    print(f"  saved {p_path}")

    # Fig 2: Heatmap
    bin_ms = 5.0
    edges  = np.arange(0.0, sim_ms + bin_ms, bin_ms)
    gs_per = len(seq_groups[0])
    heat   = np.zeros((n_groups, len(edges)-1))
    for k, grp in enumerate(seq_groups):
        m = np.isin(s_sup, np.array(grp))
        counts, _ = np.histogram(t_sup[m], bins=edges)
        heat[k]   = counts / (bin_ms/1e3) / max(gs_per, 1)
    fig, ax = plt.subplots(figsize=(14, 5))
    im = ax.imshow(heat, aspect="auto", origin="lower",
                   extent=[0, sim_ms, -0.5, n_groups-0.5],
                   cmap="inferno", interpolation="nearest")
    fig.colorbar(im, ax=ax, pad=0.02).set_label("Rate (Hz)", fontsize=9)
    ax.axvspan(*swr_fwd, color="white", alpha=0.20, label="SWR-1 fwd")
    ax.axvspan(*swr_rev, color="cyan",  alpha=0.15, label="SWR-2 rev")
    ax.plot([swr_fwd[0], swr_fwd[0]+(swr_fwd[1]-swr_fwd[0])*0.75], [0, n_groups-1],
            "--w", lw=1.8, alpha=0.9, label="Fwd slope")
    ax.plot([swr_rev[0], swr_rev[0]+(swr_rev[1]-swr_rev[0])*0.75], [n_groups-1, 0],
            "--c", lw=1.8, alpha=0.9, label="Rev slope")
    ax.set_xlabel("Time (ms)", fontsize=10);  ax.set_ylabel("Sequence group #", fontsize=10)
    ax.set_title("CA3 SUP Sequence Group Heatmap", fontsize=11)
    ax.legend(fontsize=8, loc="upper right");  fig.tight_layout()
    p_path = f"{save_prefix}_fig2_heatmap.png"
    fig.savefig(p_path, dpi=150);  plt.close(fig);  out_paths.append(p_path)
    print(f"  saved {p_path}")

    return out_paths


# ============================================================================
# Console report
# ============================================================================

def print_report(net, sim_ms, scale_label, ec_module=None, dg_module=None,
                 eclv_module=None, mpfc_module=None):
    print(f"\n{'='*72}")
    print(f"SIMULATION REPORT  [{scale_label}]")
    print(f"{'='*72}")
    for label, pop, spk in [
        ("CA1 PYR",      net["PYR"],         net["spk_pyr"]),
        ("CA1 BASKET",   net["BASKET"],       net["spk_ba"]),
        ("CA1 OLM",      net["OLM"],          net["spk_olm"]),
        ("CA3 SUP",      net["CA3_SUP"],      net["spk_ca3_sup"]),
        ("CA3 DEEP",     net["CA3_DEEP"],     net["spk_ca3_deep"]),
        ("CA3 INT_SUP",  net["CA3_INT_SUP"],  net["spk_ca3_int_sup"]),
        ("CA3 INT_DEEP", net["CA3_INT_DEEP"], net["spk_ca3_int_deep"]),
    ]:
        ev   = sim.GetStatus(spk, "events")[0]
        rate = mean_rate(pop, spk, sim_ms)
        print(f"  {label:20s}: N={len(pop):8,} | {len(ev['times']):10,} spikes | {rate:6.2f} Hz")

    print("\n--- Replay quality (Spearman rho, CA3 SUP) ---")
    t_sup, s_sup = _get_spikes(net["spk_ca3_sup"])
    for label, win, expected_sign in [
        ("SWR-1 forward", net["swr_fwd"], +1),
        ("SWR-2 reverse", net["swr_rev"], -1),
    ]:
        # Score the SWR event window itself — see replay_score docstring for why
        # the old (-5, +30) padding one-sidedly cancelled reverse replay.
        rho, pval = replay_score(t_sup, s_sup, net["ca3_seq_groups"],
                                 win[0], win[1])
        if rho is not None and not np.isnan(rho):
            ok      = (expected_sign > 0 and rho > 0.5) or (expected_sign < 0 and rho < -0.5)
            verdict = "PASS" if ok else "WEAK"
            print(f"  {label:20s}: rho={rho:+.3f}  p={pval:.3f}  [{verdict}]")
        else:
            print(f"  {label:20s}: insufficient spikes or scipy missing")

    print("\n--- DEEP layer following ---")
    t_deep, _ = _get_spikes(net["spk_ca3_deep"])
    for label, (ws, we) in [("SWR-1 fwd", net["swr_fwd"]), ("SWR-2 rev", net["swr_rev"])]:
        n_s = np.sum((t_sup  >= ws) & (t_sup  <= we))
        n_d = np.sum((t_deep >= ws) & (t_deep <= we))
        print(f"  {label}: SUP={n_s:,}  DEEP={n_d:,}  DEEP/SUP ratio={n_d/max(n_s,1):.2f}")

    if dg_module is not None:
        print("\n--- Dentate gyrus (Phase 6.2 — input / pattern separation) ---")
        print("  perforant path : " + ("EC LII -> DG  [LOOP CLOSED: "
              "EC LII->DG->CA3->CA1->EC]" if getattr(dg_module, "ec_driven", False)
              else "Poisson stand-in  [loop OPEN — add --ec-lii to close]"))
        for label, pop_n, spk in [
            ("DG GC",      dg_module.N_gc,      dg_module.spk_gc),
            ("DG MC_LOW",  dg_module.N_mc_low,  dg_module.spk_mc_low),
            ("DG MC_HIGH", dg_module.N_mc_high, dg_module.spk_mc_high),
            ("DG BASKET",  dg_module.N_basket,  dg_module.spk_basket),
        ]:
            ev   = sim.GetStatus(spk, "events")[0]
            rate = len(ev["senders"]) / (max(pop_n, 1) * sim_ms / 1000.0)
            print(f"  {label:20s}: N={pop_n:8,} | {len(ev['times']):10,} spikes | {rate:6.2f} Hz")

        # MC_HIGH should fire less than MC_LOW under equal drive (higher rheobase)
        r_low  = len(sim.GetStatus(dg_module.spk_mc_low,  "events")[0]["senders"]) / max(dg_module.N_mc_low, 1)
        r_high = len(sim.GetStatus(dg_module.spk_mc_high, "events")[0]["senders"]) / max(dg_module.N_mc_high, 1)
        if r_high > 0:
            print(f"  MC_LOW/MC_HIGH spikes-per-cell ratio = {r_low/r_high:.2f} "
                  f"(expect >1: MC_HIGH has the higher rheobase)")
        else:
            print(f"  MC_LOW/MC_HIGH: MC_HIGH silent (0 spikes) vs MC_LOW "
                  f"{r_low:.3f} spikes/cell — consistent with its 4.97x higher "
                  f"rheobase under equal drive")

        print("  Pattern separation (granule sparse coding):")
        overall = dg_pattern_separation_stats(dg_module, sim_ms)
        print(f"    whole run : active {overall['active_fraction']*100:5.2f}% "
              f"({overall['n_active']:,}/{overall['n_gc']:,})  "
              f"mean {overall['mean_rate_hz']:.2f} Hz  [{overall['verdict']}]")
        for label, win in [("SWR-1 fwd", net["swr_fwd"]), ("SWR-2 rev", net["swr_rev"])]:
            w = dg_pattern_separation_stats(dg_module, sim_ms, window=win)
            print(f"    {label:9s} : active {w['active_fraction']*100:5.2f}% "
                  f"({w['n_active']:,} cells)  [{w['verdict']}]")
        print("    (DG hallmark: 2-4% active per pattern; FLAG = feedback "
              "inhibition too weak, needs MN5 tuning of w_basket_gc/pp_weight)")

    if ec_module is not None:
        print("\n--- EC LII/III (cortical target) ---")
        t_ec, _ = _get_spikes(ec_module.spike_rec)
        rate_ec  = len(t_ec) / (ec_module.N * sim_ms / 1000.0)
        print(f"  {'EC LII/III':20s}: N={ec_module.N:8,} | {len(t_ec):10,} spikes | {rate_ec:6.2f} Hz")
        for label, (ws, we) in [("SWR-1 fwd", net["swr_fwd"]), ("SWR-2 rev", net["swr_rev"])]:
            n_ec = np.sum((t_ec >= ws) & (t_ec <= we))
            print(f"  {label}: EC spikes in window = {n_ec:,}")
        print(f"  CA1->EC weights  : deferred — use STC hook (Phase 2)")

    if 'eclv_module' in dir() and eclv_module is not None:
        print("\n--- EC Layer V (Phase 3 — loop closure) ---")
        t_lv, _ = _get_spikes(eclv_module.spike_rec)
        rate_lv  = len(t_lv) / (eclv_module.N * sim_ms / 1000.0)
        print(f"  {'EC LV':20s}: N={eclv_module.N:8,} | {len(t_lv):10,} spikes | {rate_lv:6.2f} Hz")
        for label, (ws, we) in [("SWR-1 fwd", net["swr_fwd"]), ("SWR-2 rev", net["swr_rev"])]:
            n_lv = np.sum((t_lv >= ws) & (t_lv <= we))
            print(f"  {label}: EC LV spikes in window = {n_lv:,}")

    if 'mpfc_module' in dir() and mpfc_module is not None:
        print("\n--- mPFC (Phase 3 — cortical engram endpoint) ---")
        t_pfc, _ = _get_spikes(mpfc_module.spike_rec)
        rate_pfc  = len(t_pfc) / (mpfc_module.N * sim_ms / 1000.0)
        print(f"  {'mPFC':20s}: N={mpfc_module.N:8,} | {len(t_pfc):10,} spikes | {rate_pfc:6.2f} Hz")

    print(f"{'='*72}")


# ============================================================================
# HDF5 export  (offline plotting on any machine — no NEST required)
# ============================================================================

def save_replay_hdf5(net, sim_ms, scale_label, outpath, bin_ms=10.0,
                     ec_module=None, stc_hook=None,
                     eclv_module=None, mpfc_module=None,
                     homeo_stats=None, homeo_results=None, dg_module=None,
                     mpfc_assoc_hook=None, schaffer_hook=None,
                     mpfc_rec_hook=None, stc_lv_hook=None, stc_lv_w0=None):
    """
    Save all simulation results to an HDF5 file for offline plotting.

    Schema
    ------
    /                       — root attrs: metadata
    /times_ms               — bin-centre times [n_bins]
    /stats                  — attrs: spearman rho/pval, mean firing rates
    /ca3_sup/
        spk_times           — raw spike times   (float32, compressed)
        spk_senders         — raw spike senders (int32,   compressed)
        rate                — population-mean rate [n_bins]  (Hz)
        group_ids           — seq-group membership [n_groups, gs]  (int32)
        heatmap             — per-group rate  [n_groups, n_bins]   (float32)
    /ca3_deep/              — same structure (no heatmap)
    /ca3_int_sup/           — spk_times, spk_senders, rate
    /ca3_int_deep/          — spk_times, spk_senders, rate
    /ca1_pyr/               — spk_times, spk_senders, rate
    /ca1_basket/            — spk_times, spk_senders, rate
    /ca1_olm/               — spk_times, spk_senders, rate
    """
    if not _HDF5_AVAILABLE:
        print(">>> [WARNING] h5py not installed — skipping HDF5 export.")
        return

    import h5py
    import datetime

    edges    = np.arange(0.0, sim_ms + bin_ms, bin_ms)
    times_ms = (edges[:-1] + bin_ms / 2.0).astype(np.float32)

    # (h5_group_name, net_population_key, net_spike_recorder_key)
    pop_map = [
        ("ca3_sup",      "CA3_SUP",      "spk_ca3_sup"),
        ("ca3_deep",     "CA3_DEEP",     "spk_ca3_deep"),
        ("ca3_int_sup",  "CA3_INT_SUP",  "spk_ca3_int_sup"),
        ("ca3_int_deep", "CA3_INT_DEEP", "spk_ca3_int_deep"),
        ("ca1_pyr",      "PYR",          "spk_pyr"),
        ("ca1_basket",   "BASKET",       "spk_ba"),
        ("ca1_olm",      "OLM",          "spk_olm"),
    ]

    # -------------------------------------------------------------------------
    # Gather spikes from all MPI ranks to rank 0.
    #
    # In an MPI run each rank owns a disjoint subset of neurons, so
    # nest.GetStatus(spike_recorder, "events") returns ONLY the locally-owned
    # spikes.  Without gathering, every rank would open the same HDF5 file in
    # "w" (truncate) mode and write partial data, corrupting gzip chunks.
    # -------------------------------------------------------------------------
    spk_cache = {}
    for h5_key, pop_key, spk_key in pop_map:
        t_local, s_local = _get_spikes(net[spk_key])
        # _gather_spikes handles the MPI barrier + gather + sort internally.
        # On ranks > 0 it returns empty arrays; those ranks skip file I/O below.
        spk_cache[h5_key] = _gather_spikes(t_local, s_local)

    # Gather EC LII spikes if the module is present
    if ec_module is not None:
        t_local, s_local = _get_spikes(ec_module.spike_rec)
        spk_cache["ec_lii"] = _gather_spikes(t_local, s_local)

    # Gather DG spikes if the module is present (Phase 6.2)
    if dg_module is not None:
        for cache_key, spk_rec in [
            ("dg_gc",      dg_module.spk_gc),
            ("dg_mc_low",  dg_module.spk_mc_low),
            ("dg_mc_high", dg_module.spk_mc_high),
            ("dg_basket",  dg_module.spk_basket),
        ]:
            spk_cache[cache_key] = _gather_spikes(*_get_spikes(spk_rec))

    # Phase 3 (EC LV, mPFC). Gather here, before ranks > 0 return: the gather
    # is collective, so a gather after the return makes rank 0 wait forever.
    if eclv_module is not None:
        spk_cache["ec_lv"] = _gather_spikes(*_get_spikes(eclv_module.spike_rec))
    if mpfc_module is not None:
        spk_cache["mpfc"] = _gather_spikes(*_get_spikes(mpfc_module.spike_rec))
        if getattr(mpfc_module, "INT", None) is not None:
            spk_cache["mpfc_int"] = _gather_spikes(*_get_spikes(mpfc_module.spk_int))

    # Only rank 0 writes the file — all other ranks are done here.
    if _mpi_rank() != 0:
        return

    compress = dict(compression="gzip", compression_opts=4)

    with h5py.File(outpath, "w") as h5:
        # --- root metadata ---------------------------------------------------
        h5.attrs["created_utc"]   = datetime.datetime.utcnow().isoformat()
        h5.attrs["sim_ms"]        = float(sim_ms)
        h5.attrs["dt_ms"]         = float(bin_ms)
        h5.attrs["scale"]         = scale_label
        h5.attrs["n_groups"]      = int(net["n_seq_groups"])
        h5.attrs["swr_fwd_start"] = float(net["swr_fwd"][0])
        h5.attrs["swr_fwd_stop"]  = float(net["swr_fwd"][1])
        h5.attrs["swr_rev_start"] = float(net["swr_rev"][0])
        h5.attrs["swr_rev_stop"]  = float(net["swr_rev"][1])
        # Sleep schedule: which pattern each SWR epoch replayed. Analysis
        # scripts (decode_identity.py) need it: --train-pattern and
        # --novel-pattern-onset make it non-cyclic.
        h5.attrs["epoch_pattern"] = np.asarray(net["epoch_pattern"], dtype=np.int32)
        h5.attrs["n_epochs"]      = int(len(net["epoch_pattern"]))
        h5.attrs["n_patterns"]    = int(net["n_patterns"])
        if net.get("epoch_ms") is not None:
            h5.attrs["epoch_ms"]  = float(net["epoch_ms"])
        h5.attrs["ec_lii_present"] = ec_module is not None
        if ec_module is not None:
            h5.attrs["ec_lii_N"]       = ec_module.N
            h5.attrs["ec_lii_K_ca1"]   = ec_module.K_ca1_ec
            h5.attrs["ec_lii_w_init"]  = ec_module.w_init
        try:
            h5.attrs["nest_version"] = sim.version()
        except Exception:
            pass
        _ri = rhythm_info()
        if _ri["mode"] != "sinusoidal_poisson":   # default runs keep the old attrs exactly
            h5.attrs["rhythm_gen"]        = _ri["mode"]
            h5.attrs["rhythm_horizon_ms"] = float(_ri["horizon_ms"])
            h5.attrs["rhythm_n_spikes"]   = int(_ri["n_spikes"])
            # True = the run went past the pre-computed theta trains, so the
            # last part of the run had no theta drive.
            h5.attrs["rhythm_truncated"]  = bool(
                float(sim.GetKernelStatus("biological_time")) > _ri["horizon_ms"])

        h5.create_dataset("times_ms", data=times_ms)

        # --save-epoch-weights: weight vectors after each epoch (n_epochs, n_syn)
        if net.get("ca1_ec_cov") is not None:   # WORKLOG 146: learned CA1 -> EC LII weights (host mirror)
            _h, _g = net["ca1_ec_cov"], h5.create_group("ca1_ec_cov")
            for _k, _v in (("pre_gid", np.asarray(_h.pre_ids, np.int64)), ("post_gid", np.asarray(_h.post_ids_g, np.int64)),
                           ("w0", np.asarray(_h.w0, np.float32)), ("w", np.asarray(_h.w, np.float32))):
                _g.create_dataset(_k, data=_v)
            _g.attrs["w_init"] = float(_h.w_init)
            for _k, _v in _h.attrs.items():
                _g.attrs[_k] = _v
        if net.get("lii_lv") is not None:   # WORKLOG 67
            _h, _g = net["lii_lv"], h5.create_group("lii_lv")
            for _k, _v in (("pre_gid", _h.pre), ("post_gid", _h.post), ("w_M", _h.M.w.astype(np.float32)),
                           ("w_S", _h.S.w.astype(np.float32)),
                           ("arm_of_epoch", np.asarray(_h.arm_of_epoch, np.int32))):
                _g.create_dataset(_k, data=_v)
            if getattr(_h, "eltp_tau", 0) > 0:   # WORKLOG 81
                _g.create_dataset("ltp_M", data=_h.M.done.astype(np.uint8))
                _g.create_dataset("prp", data=_h.prp.astype(np.float32))
                _g.create_dataset("cap_hist", data=np.asarray(_h.cap_hist, np.int64))   # pattern, tagged, new, total
            if hasattr(_h, "reset_A"):   # WORKLOG 76
                _g.create_dataset("reset_A", data=_h.reset_A)
                _g.create_dataset("reset_R", data=_h.reset_R)
            for _k, _v in net["lii_lv_attrs"].items():
                _g.attrs[_k] = _v
        _ew = net.get("epoch_weights")
        if _ew:
            gw = h5.create_group("epoch_weights")
            for _k, _v in _ew.items():
                if _v:
                    gw.create_dataset(_k, data=np.stack(_v), **compress)
            for _k, _v in (net.get("epoch_weights_pre") or {}).items():
                gw.create_dataset(_k, data=_v, **compress)

        # --ec-memories: which database memory each pattern stands for
        if net.get("ec_codes") is not None:   # WORKLOG 83
            gc_ = h5.create_group("ec_codes")
            for _p, _c in enumerate(net["ec_codes"]):
                gc_.create_dataset(str(_p), data=np.asarray(_c, dtype=np.int32))
        if net.get("ec_cue_data") is not None:   # WORKLOG 85
            gq = h5.create_group("ec_cue_codes")
            gq.create_dataset("label", data=np.asarray(net["ec_cue_data"]["labels"], dtype=np.int32))
            gq.create_dataset("probe_of_epoch", data=np.asarray(net["cue_probe"], dtype=np.int32))
            gq.create_dataset("text", data=net["ec_cue_data"].get("text", [""] * len(net["ec_cue_data"]["labels"])),
                              dtype=h5py.string_dtype("utf-8"))
            for _k, _c in enumerate(net["ec_cue_data"]["codes"]):
                gq.create_dataset(f"code_{_k}", data=np.asarray(_c, dtype=np.int32))
        _em = net.get("ec_memories")
        if _em:
            gm = h5.create_group("ec_memories")
            gm.attrs["source"] = _em["source"]
            gm.attrs["agent"] = _em["agent"]
            _ms = sorted(_em["memories"], key=lambda m: m["slot"])
            gm.create_dataset("slot", data=np.array([m["slot"] for m in _ms], dtype=np.int32))
            _str = h5py.string_dtype("utf-8")
            gm.create_dataset("id", data=[m["id"] for m in _ms], dtype=_str)
            gm.create_dataset("text", data=[m["text"] for m in _ms], dtype=_str)

        # --cue-fracs: cued fraction of EC LII and the cued cells, per epoch
        if net.get("cue_on"):
            gc = h5.create_group("cue")
            gc.create_dataset("frac", data=net["cue_frac"])
            gc.create_dataset("mask", data=net["cue_mask"], **compress)

        # Gate G2: pattern-specific cortical recall after the lesion (SS33)
        _g2 = net.get("g2_recall")
        if _g2 and _g2.get("ok"):
            g2 = h5.create_group("g2_recall")
            for _k in ["order", "t_cues", "responses", "baseline", "cue_recall",
                       "specificity", "own", "assemblies"]:
                g2.create_dataset(_k, data=np.asarray(_g2[_k]))
            if _g2.get("cue_sets") is not None:
                g2.create_dataset("cue_sets", data=np.asarray(_g2["cue_sets"]))
            g2.attrs["specificity_mean"] = _g2["specificity_mean"]
            g2.attrs["p"] = _g2["p"]
            g2.attrs["assembly_size"] = _g2["assembly_size"]
            g2.attrs["n_planted"] = _g2.get("n_planted", 0)

        # --- per-population groups -------------------------------------------
        for h5_key, pop_key, spk_key in pop_map:
            t_spk, s_spk = spk_cache[h5_key]
            n_cells       = int(len(net[pop_key]))

            g = h5.create_group(h5_key)
            g.attrs["n_cells"] = n_cells
            g.attrs["gid_first"] = int(net[pop_key].tolist()[0])  # cell i = gid_first + i
            g.create_dataset("spk_times",   data=t_spk.astype(np.float32), **compress)
            g.create_dataset("spk_senders", data=s_spk.astype(np.int32),   **compress)

            counts, _ = np.histogram(t_spk, bins=edges)
            rate = (counts / (bin_ms / 1e3) / max(n_cells, 1)).astype(np.float32)
            g.create_dataset("rate", data=rate)

        # --- EC LII/III group (optional) -------------------------------------
        if ec_module is not None:
            t_spk, s_spk = spk_cache["ec_lii"]
            g_ec = h5.create_group("ec_lii")
            g_ec.attrs["n_cells"]   = ec_module.N
            g_ec.attrs["gid_first"] = int(ec_module.population.tolist()[0])
            if ec_module.group_of is not None:   # home group per cell (ec_lii_group_labels)
                g_ec.create_dataset("home_group", data=np.asarray(ec_module.group_of, dtype=np.int32))
            g_ec.attrs["K_ca1_ec"]  = ec_module.K_ca1_ec
            g_ec.attrs["w_init"]    = ec_module.w_init
            g_ec.create_dataset("spk_times",   data=t_spk.astype(np.float32), **compress)
            g_ec.create_dataset("spk_senders", data=s_spk.astype(np.int32),   **compress)
            counts, _ = np.histogram(t_spk, bins=edges)
            rate_ec = (counts / (bin_ms / 1e3) / max(ec_module.N, 1)).astype(np.float32)
            g_ec.create_dataset("rate", data=rate_ec)
            g_ec.attrs["w_ca1_ec_note"] = "deferred to Phase 2 STC hook"

        # Phase 3: EC LV
        if eclv_module is not None:
            t_lv, s_lv = spk_cache["ec_lv"]
            g_lv = h5.create_group("ec_lv")
            g_lv.attrs["n_cells"]    = eclv_module.N
            g_lv.attrs["gid_first"]  = int(eclv_module.population.tolist()[0])
            g_lv.attrs["K_ca1_lv"]   = eclv_module.K_ca1_lv
            g_lv.attrs["K_eclii_lv"] = eclv_module.K_eclii_lv
            g_lv.attrs["w_init"]     = eclv_module.w_init
            g_lv.create_dataset("spk_times",   data=t_lv.astype(np.float32), **compress)
            g_lv.create_dataset("spk_senders", data=s_lv.astype(np.int32),   **compress)
            counts_lv, _ = np.histogram(t_lv, bins=edges)
            g_lv.create_dataset("rate",
                data=(counts_lv/(bin_ms/1e3)/max(eclv_module.N,1)).astype(np.float32))
            h5.attrs["ec_lv_present"] = True

        # Phase 3: mPFC
        if mpfc_module is not None:
            t_pfc, s_pfc = spk_cache["mpfc"]
            g_pfc = h5.create_group("mpfc")
            g_pfc.attrs["n_cells"]     = mpfc_module.N
            g_pfc.attrs["gid_first"]   = int(mpfc_module.population.tolist()[0])
            g_pfc.attrs["K_eclv_mpfc"] = mpfc_module.K_eclv_mpfc
            g_pfc.attrs["w_init"]      = mpfc_module.w_init
            g_pfc.create_dataset("spk_times",   data=t_pfc.astype(np.float32), **compress)
            g_pfc.create_dataset("spk_senders", data=s_pfc.astype(np.int32),   **compress)
            counts_pfc, _ = np.histogram(t_pfc, bins=edges)
            g_pfc.create_dataset("rate",
                data=(counts_pfc/(bin_ms/1e3)/max(mpfc_module.N,1)).astype(np.float32))
            h5.attrs["mpfc_present"] = True
            # mPFC interneurons: without these the lateral-inhibition
            # loop is invisible in the output, which is what made the
            # 12% mPFC saturation hard to diagnose from the file alone.
            if getattr(mpfc_module, "INT", None) is not None:
                t_i, s_i = spk_cache["mpfc_int"]
                g_i = h5.create_group("mpfc_int")
                g_i.attrs["n_cells"] = mpfc_module.N_int
                g_i.attrs["gid_first"] = int(mpfc_module.INT.tolist()[0])
                g_i.create_dataset("spk_times",   data=t_i.astype(np.float32), **compress)
                g_i.create_dataset("spk_senders", data=s_i.astype(np.int32),   **compress)
                c_i, _ = np.histogram(t_i, bins=edges)
                g_i.create_dataset("rate",
                    data=(c_i/(bin_ms/1e3)/max(mpfc_module.N_int,1)).astype(np.float32))

        # --- Schaffer STDP weights -------------------------------------------
        # Exported so the CONSOLIDATED TRACE can be compared across runs: train
        # pattern A only vs pattern B only on the same seed, then ask whether the
        # potentiated synapses trace back to that pattern's CA3 cells. Source
        # gids are needed for that attribution, not just the weights.
        if schaffer_hook is not None:
            sg2 = h5.create_group("schaffer_stdp")
            m = schaffer_hook.mask
            sg2.attrs["n_all"]    = int(len(schaffer_hook.w))
            sg2.attrs["n_ca3_ca1"]= int(m.sum())
            sg2.attrs["w_init"]   = float(schaffer_hook.w_init)
            sg2.create_dataset("w_final", data=schaffer_hook.w[m].astype(np.float32), **compress)
            sg2.create_dataset("pre_gid", data=schaffer_hook.pre_g[m].astype(np.int64), **compress)
            sg2.create_dataset("post_gid",data=schaffer_hook.post_g[m].astype(np.int64), **compress)
            sg2.create_dataset("delay",  data=schaffer_hook.delay[m].astype(np.float32), **compress)

        # --- cortical association build-up (EC LV -> mPFC) -------------------
        if mpfc_assoc_hook is not None and mpfc_assoc_hook.history:
            hist = mpfc_assoc_hook.history
            ag = h5.create_group("mpfc_assoc")
            ag.attrs["description"] = (
                "Replay-gated Hebbian build-up of the EC LV->mPFC projection: "
                "co-activation during an SWR potentiates, post-without-pre "
                "weakly depresses. frac_associated is the share of synapses "
                "above the engram threshold.")
            ag.attrs["n_events"] = len(hist)
            ag.attrs["w_init"]   = mpfc_assoc_hook.w_init
            for key, dt in (("n_coactive", np.int32), ("n_hetero", np.int32),
                            ("w_mean", np.float32), ("n_associated", np.int32),
                            ("frac_associated", np.float32),
                            ("w_cv", np.float32),
                            ("t_swr_start", np.float32)):
                ag.create_dataset(key, data=np.array([r[key] for r in hist], dtype=dt))
            ag.create_dataset("w_final", data=mpfc_assoc_hook.w.astype(np.float32),
                              **compress)
            if hasattr(mpfc_assoc_hook, "w_init_arr"):   # WORKLOG 51 covariance rule
                ag.create_dataset("w_init_arr", data=mpfc_assoc_hook.w_init_arr.astype(np.float32), **compress)
                ag.create_dataset("pre_gid", data=mpfc_assoc_hook.cov_lv_p[mpfc_assoc_hook.pre_idx], **compress)
                ag.create_dataset("post_gid", data=mpfc_assoc_hook.cov_pf_p[mpfc_assoc_hook.post_idx], **compress)

        # --- recurrent mPFC->mPFC (what a lesioned cortex must recall ON) ----
        # Kept separate from mpfc_assoc: that group is the FEEDFORWARD
        # EC LV->mPFC projection. Conflating the two led to reading the
        # feedforward weights as evidence about the cortical attractor.
        if mpfc_rec_hook is not None and mpfc_rec_hook.history:
            hist = mpfc_rec_hook.history
            rg = h5.create_group("mpfc_recurrent")
            rg.attrs["description"] = (
                "Replay-gated Hebbian build-up of the RECURRENT mPFC->mPFC "
                "collaterals -- the only substrate left to reactivate a "
                "pattern once the hippocampus is lesioned.")
            rg.attrs["n_events"] = len(hist)
            rg.attrs["w_init"]   = mpfc_rec_hook.w_init
            for key, dt in (("n_coactive", np.int32), ("n_hetero", np.int32),
                            ("w_mean", np.float32), ("n_associated", np.int32),
                            ("frac_associated", np.float32),
                            ("w_cv", np.float32),
                            ("t_swr_start", np.float32)):
                rg.create_dataset(key, data=np.array([r[key] for r in hist], dtype=dt))
            rg.create_dataset("w_final", data=mpfc_rec_hook.w.astype(np.float32),
                              **compress)
            # pre/post indices make per-cell convergence measurable
            if getattr(mpfc_rec_hook, "pre_idx", None) is not None:
                rg.create_dataset("pre_idx", data=mpfc_rec_hook.pre_idx.astype(np.int32), **compress)
                rg.create_dataset("post_idx", data=mpfc_rec_hook.post_idx.astype(np.int32), **compress)

        # --- Dentate gyrus groups (optional, Phase 6.2) ----------------------
        h5.attrs["dg_present"] = dg_module is not None
        if dg_module is not None:
            dg_pops = [
                ("dg_gc",      dg_module.N_gc,      dg_module.GC),
                ("dg_mc_low",  dg_module.N_mc_low,  dg_module.MC_LOW),
                ("dg_mc_high", dg_module.N_mc_high, dg_module.MC_HIGH),
                ("dg_basket",  dg_module.N_basket,  dg_module.BASKET),
            ]
            for cache_key, n_cells, dg_nc in dg_pops:
                t_spk, s_spk = spk_cache[cache_key]
                g_dg = h5.create_group(cache_key)
                g_dg.attrs["n_cells"] = int(n_cells)
                g_dg.attrs["gid_first"] = int(dg_nc.tolist()[0])
                g_dg.create_dataset("spk_times",   data=t_spk.astype(np.float32), **compress)
                g_dg.create_dataset("spk_senders", data=s_spk.astype(np.int32),   **compress)
                counts, _ = np.histogram(t_spk, bins=edges)
                g_dg.create_dataset("rate",
                    data=(counts/(bin_ms/1e3)/max(n_cells,1)).astype(np.float32))
            # Pattern-separation summary — the DG validation metric, so it can
            # be read offline without re-deriving it from the granule rasters.
            h5["dg_gc"].attrs["K_mf_ca3_sup"]  = dg_module.K_mf_sup
            h5["dg_gc"].attrs["K_mf_ca3_deep"] = dg_module.K_mf_deep
            overall = dg_pattern_separation_stats(dg_module, sim_ms, spikes=spk_cache["dg_gc"])
            h5["dg_gc"].attrs["active_fraction"] = overall["active_fraction"]
            h5["dg_gc"].attrs["n_active"]        = overall["n_active"]
            h5["dg_gc"].attrs["sparse_verdict"]  = overall["verdict"]
            for name, win in [("fwd", net["swr_fwd"]), ("rev", net["swr_rev"])]:
                w = dg_pattern_separation_stats(dg_module, sim_ms, window=win, spikes=spk_cache["dg_gc"])
                h5["dg_gc"].attrs[f"active_fraction_{name}"] = w["active_fraction"]

        # --- sequence group membership (CA3 SUP + DEEP) ----------------------
        sup_groups  = net["ca3_sup_groups"]
        deep_groups = net["ca3_deep_groups"]
        n_groups    = int(net["n_seq_groups"])
        gs_sup      = len(sup_groups[0])
        gs_deep     = len(deep_groups[0])

        sup_ids_arr  = np.array(sup_groups,  dtype=np.int32)   # [n_groups, gs_sup]
        deep_ids_arr = np.array(deep_groups, dtype=np.int32)   # [n_groups, gs_deep]
        h5["ca3_sup"].create_dataset("group_ids",  data=sup_ids_arr,  **compress)
        h5["ca3_deep"].create_dataset("group_ids", data=deep_ids_arr, **compress)

        # --- CA3 SUP sequence heatmap  [n_groups × n_bins] -------------------
        t_sup, s_sup = spk_cache["ca3_sup"]
        heat = np.zeros((n_groups, len(times_ms)), dtype=np.float32)
        for k, grp in enumerate(sup_groups):
            m = np.isin(s_sup, np.asarray(grp, dtype=np.int64))
            counts, _ = np.histogram(t_sup[m], bins=edges)
            heat[k] = counts / (bin_ms / 1e3) / max(gs_sup, 1)
        h5["ca3_sup"].create_dataset("heatmap", data=heat, **compress)

        # --- CA3 DEEP sequence heatmap ---------------------------------------
        t_deep, s_deep = spk_cache["ca3_deep"]
        heat_d = np.zeros((n_groups, len(times_ms)), dtype=np.float32)
        for k, grp in enumerate(deep_groups):
            m = np.isin(s_deep, np.asarray(grp, dtype=np.int64))
            counts, _ = np.histogram(t_deep[m], bins=edges)
            heat_d[k] = counts / (bin_ms / 1e3) / max(gs_deep, 1)
        h5["ca3_deep"].create_dataset("heatmap", data=heat_d, **compress)

        # --- replay quality stats --------------------------------------------
        sg = h5.create_group("stats")
        for label_key, win in [("fwd", net["swr_fwd"]), ("rev", net["swr_rev"])]:
            rho, pval = replay_score(t_sup, s_sup, sup_groups, win[0], win[1])
            sg.attrs[f"rho_{label_key}"]  = float(rho)  if (rho  is not None and not np.isnan(rho))  else float("nan")
            sg.attrs[f"pval_{label_key}"] = float(pval) if (pval is not None and not np.isnan(pval)) else float("nan")

        # mean firing rates (scalar per population)
        for h5_key, pop_key, _ in pop_map:
            t_spk, _ = spk_cache[h5_key]
            n_cells   = int(len(net[pop_key]))
            sg.attrs[f"mean_rate_{h5_key}"] = float(len(t_spk) / (n_cells * sim_ms / 1000.0))

        if ec_module is not None:
            t_ec, _ = spk_cache["ec_lii"]
            sg.attrs["mean_rate_ec_lii"] = float(len(t_ec) / (ec_module.N * sim_ms / 1000.0))

        # --- STC consolidation history (Phase 2) -----------------------------
        if stc_lv_hook is not None:
            lg = h5.create_group("stc_lv")
            lg.create_dataset("w_init",   data=np.asarray(stc_lv_w0, dtype=np.float32), **compress)
            lg.create_dataset("w_final",  data=stc_lv_hook.w.astype(np.float32), **compress)
            lg.create_dataset("ltp_mask", data=stc_lv_hook.ltp_done.astype(np.uint8), **compress)
            lg.create_dataset("pre_gid",  data=np.asarray(stc_lv_hook.pre_ids, dtype=np.int64), **compress)
            lg.create_dataset("post_gid", data=np.asarray(stc_lv_hook.post_ids_g, dtype=np.int64), **compress)
            lg.attrs["n_swr_events"] = stc_lv_hook.n_calls
            if getattr(stc_lv_hook, "rw_history", None) is not None:   # WORKLOG 54
                lg.create_dataset("rewire_swaps", data=np.asarray(stc_lv_hook.rw_history, dtype=np.int32))
        if stc_hook is not None and stc_hook.history:
            stc_grp = h5.create_group("stc")
            hist    = stc_hook.history
            stc_grp.create_dataset("event",        data=np.array([h["event"]        for h in hist], dtype=np.int32))
            stc_grp.create_dataset("t_swr_start",  data=np.array([h["t_swr_start"]  for h in hist], dtype=np.float32))
            stc_grp.create_dataset("t_swr_end",    data=np.array([h["t_swr_end"]    for h in hist], dtype=np.float32))
            stc_grp.create_dataset("n_active_syn", data=np.array([h["n_active_syn"] for h in hist], dtype=np.int32))
            stc_grp.create_dataset("n_tagged_syn", data=np.array([h.get("n_tagged_syn", h["n_active_syn"]) for h in hist], dtype=np.int32))
            stc_grp.create_dataset("n_ec_fired",   data=np.array([h.get("n_ec_fired", 0)  for h in hist], dtype=np.int32))
            stc_grp.create_dataset("prp_mean",     data=np.array([h.get("prp_mean", 0.0)  for h in hist], dtype=np.float32))
            stc_grp.create_dataset("prp_max",      data=np.array([h.get("prp_max",  0.0)  for h in hist], dtype=np.float32))
            stc_grp.create_dataset("n_ltp_new",      data=np.array([h["n_ltp_new"]              for h in hist], dtype=np.int32))
            stc_grp.create_dataset("n_ltp_total",    data=np.array([h["n_ltp_total"]            for h in hist], dtype=np.int32))
            stc_grp.create_dataset("n_struct_new",   data=np.array([h.get("n_struct_new",   0)  for h in hist], dtype=np.int32))
            stc_grp.create_dataset("n_struct_total", data=np.array([h.get("n_struct_total", 0)  for h in hist], dtype=np.int32))
            stc_grp.create_dataset("w_mean",       data=np.array([h["w_mean"]       for h in hist], dtype=np.float32))
            stc_grp.create_dataset("w_ltp_mean",   data=np.array([h["w_ltp_mean"]   for h in hist], dtype=np.float32))
            # Final weight distribution + L-LTP mask
            stc_grp.create_dataset("w_final",      data=stc_hook.w.astype(np.float32),           **compress)
            stc_grp.create_dataset("ltp_mask",     data=stc_hook.ltp_done.astype(np.uint8),      **compress)
            # PRP pool + tag snapshots (for tag occupancy map figure)
            stc_grp.create_dataset("prp_pool_final", data=stc_hook.prp_pool.astype(np.float32),  **compress)
            stc_grp.create_dataset("tag_final",    data=stc_hook.tag.astype(np.float32),          **compress)
            # Per-synapse EC neuron index (for tag occupancy grouping)
            stc_grp.create_dataset("post_idx",       data=stc_hook.post_idx.astype(np.int32),         **compress)
            # Source CA1 GID per synapse, for the own-other weight readout (LLM step
            # 3c). Only with --ec-memories, so the default export is unchanged.
            if net.get("ec_memories") is not None:
                stc_grp.create_dataset("pre_gid", data=np.asarray(stc_hook.pre_ids, dtype=np.int64), **compress)
            # Structural plasticity snapshots
            if stc_hook.struct_count is not None:
                stc_grp.create_dataset("struct_count", data=stc_hook.struct_count.astype(np.int16),  **compress)
                stc_grp.create_dataset("struct_done",  data=stc_hook.struct_done.astype(np.uint8),   **compress)
            stc_grp.attrs["n_swr_events"]  = stc_hook.n_calls
            stc_grp.attrs["w_init"]        = ec_module.w_init
            stc_grp.attrs["n_ec_neurons"]  = ec_module.N
            stc_grp.attrs["n_synapses"]    = len(stc_hook.w)
            print(f"  [HDF5] STC history: {stc_hook.n_calls} events, "
                  f"{int(stc_hook.ltp_done.sum()):,} L-LTP synapses")

        # ---- Phase 4: Homeostasis group ------------------------------------
        # Multi-alpha aware: each alpha gets its own subgroup
        # /homeostasis/alpha_050/, /homeostasis/alpha_075/, etc.
        # If single alpha, also flatten into /homeostasis/ root attrs for
        # backward compatibility with existing analysis scripts.
        if homeo_results is None:
            homeo_results = {}
        if homeo_results:
            hg = h5.create_group("homeostasis")
            hg.attrs["description"] = (
                "Phase 4 synaptic homeostasis: multiplicative downscaling of "
                "CA3 recurrent excitatory weights after consolidation. "
                "L-LTP synapses in CA1->EC are NOT modified. "
                "rho_fwd/rev_post_homeo = replay quality during the "
                "verification epoch run immediately after downscaling.")
            hg.attrs["n_alphas"]    = len(homeo_results)
            hg.attrs["alpha_list"]  = np.array(sorted(homeo_results.keys()),
                                                dtype=float)
            hg.attrs["sweep_mode"]  = bool(len(homeo_results) > 1)

            for alpha_val, stats in sorted(homeo_results.items()):
                tag = f"alpha_{int(round(alpha_val * 100)):03d}"   # e.g. "alpha_075"
                sg  = hg.create_group(tag)
                for k, v in stats.items():
                    sg.attrs[k] = float(v)
                print(f"  [HDF5] /homeostasis/{tag}: "
                      f"alpha={stats['alpha']:.2f}  "
                      f"CA3 {stats['ca3_w_pre_mean']:.4f}->"
                      f"{stats['ca3_w_post_mean']:.4f}  "
                      f"rho_fwd={stats.get('rho_fwd_post_homeo', float('nan')):+.3f}")

            # Flatten single-alpha case to root attrs (legacy compatibility)
            if len(homeo_results) == 1:
                only_alpha = list(homeo_results.keys())[0]
                for k, v in homeo_results[only_alpha].items():
                    hg.attrs[k] = float(v)

    print(f">>> Saved HDF5: {outpath}")


# ============================================================================
# Main
# ============================================================================


# ============================================================================
# Command-line entry point, split into steps (see main())
# ============================================================================

def build_parser():
    """All command-line flags. Every capability is opt-in; defaults reproduce the
    validated configuration."""
    parser = argparse.ArgumentParser(
        description="Bidirectional hippocampal replay — Watson et al. 2025 (v4: EC LII module)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
--scale N  accepts any integer from 1 to 100 (percent of full rat hippocampus).

Approximate neuron counts and runtimes on MN5 (single node, 50 OpenMP threads):
  --scale  1   ~   7,700 neurons   ~2-3 min
  --scale  5   ~  38,500 neurons   ~8-12 min
  --scale 12   ~  93,500 neurons   ~25-40 min
  --scale 25   ~ 195,000 neurons   ~1-2 h
  --scale 50   ~ 390,000 neurons   ~3-5 h
  --scale 100  ~ 781,000 neurons   ~8-12 h

n_seq_groups = max(10, round(10 * sqrt(scale))):
  scale 1→10 groups,  4→20,  9→30,  25→50,  100→100

Cortical module:
  --ec-lii   adds EC LII/III (Phase 1 consolidation target).
             CA1→EC projection uses stdp_synapse.  At 10% scale this
             adds ~10k neurons and ~5M STDP synapses (~0.6 GB RAM).

Dentate gyrus (Phase 6.2):
  --dg       replaces the Poisson DG proxy with a real granule/mossy/basket
             circuit driving CA3 via mossy-fibre detonator synapses. Neuron
             params come from the MN5-confirmed f-I calibration. Granule cells
             are large (1.2M ref); use --dg-scale to size DG independently of
             --scale on smaller test runs.
        """,
    )
    parser.add_argument(
        "--scale", type=int, default=1, metavar="PCT",
        help="Network scale as integer percent of full rat hippocampus (1–100, default: 1)")
    parser.add_argument(
        "--sim-ms", type=float, default=1000.0,
        help="Simulation duration in ms (default: 1000)")
    parser.add_argument(
        "--threads", type=int, default=None,
        help="OpenMP threads per MPI rank (overrides auto-selected default)")
    parser.add_argument(
        "--backend", choices=sim.BACKENDS, default="nest",
        help="Simulator backend (simbackend.py). 'nest' = CPU NEST, the reference.")
    parser.add_argument(
        "--ec-lii-ff-inhib", type=float, default=None, metavar="W",
        help="Experiment (WORKLOG section 8): add a feedforward PV pool that gets CA1 "
             "output and inhibits EC LII with weight W (e.g. -0.25). Off by default.")
    parser.add_argument(
        "--no-theta", action="store_true",
        help="Experiment (WORKLOG section 11): no 8 Hz theta drive. Sleep epochs then "
             "have no theta, as in real slow-wave sleep, where SWRs occur.")
    parser.add_argument(
        "--ec-lv-ff-inhib", type=float, default=None, metavar="W",
        help="Experiment (WORKLOG section 10): feedforward PV pool onto EC LV, as "
             "--ec-lii-ff-inhib. Off by default.")
    parser.add_argument(
        "--n-groups", type=int, default=None, metavar="G",
        help="Experiment (WORKLOG section 15): number of CA3 sequence groups "
             "(default: max(10, round(10*sqrt(scale)))). Patterns take groups "
             "p, p+n_patterns, ...; so n_patterns <= G. Population sizes are "
             "rounded to a multiple of G.")
    parser.add_argument(
        "--ca3-drive-scale", type=float, default=1.0, metavar="S",
        help="Experiment (WORKLOG section 14): multiply the constant Poisson inputs to "
             "CA3 (tonic, EC, drive) by S, so SWR replay can stand out. Default 1.")
    parser.add_argument(
        "--swr-bg-gain", type=float, default=None, metavar="G",
        help="Experiment (WORKLOG section 14): give the sharp-wave/ripple background in "
             "EVERY epoch (default: epoch 0 only), with rates x G. Off by default.")
    parser.add_argument(
        "--mpfc-rec-a", type=float, default=0.02, metavar="A",
        help="Experiment (WORKLOG section 15): Hebbian step on mPFC->mPFC recurrent "
             "weights per SWR window (default 0.02; depression is A/5).")
    parser.add_argument(
        "--mpfc-rec-wmax", type=float, default=2.4, metavar="W",
        help="Experiment (WORKLOG section 15): cap on learned mPFC->mPFC weights "
             "(default 2.4).")
    parser.add_argument(
        "--mpfc-w-ei", type=float, default=2.5, metavar="W",
        help="Experiment (WORKLOG section 15): mPFC -> mPFC interneuron weight "
             "(default 2.5). Higher makes lateral inhibition react to mPFC activity.")
    parser.add_argument(
        "--n-mpfc", type=int, default=None, metavar="N",
        help="Experiment (WORKLOG section 15): number of mPFC cells (default: 20%% "
             "of EC LV). Interneurons scale with it.")
    parser.add_argument(
        "--w-eclv-mpfc", type=float, default=1.8, metavar="W",
        help="Experiment (WORKLOG section 14): EC LV -> mPFC weight in mV. Default 1.8 "
             "(set for the old, 73%%-active EC LV).")
    parser.add_argument(
        "--w-eclii-lv", type=float, default=None, metavar="W",
        help="WORKLOG 25: EC LII -> EC LV weight in mV (default: build_ec_lv's 0.8). "
             "At default, a ripple gives an EC LV cell about 1 mV from EC LII.")
    parser.add_argument(
        "--w-ca1-lv", type=float, default=None, metavar="W",
        help="WORKLOG 40: CA1 -> EC LV weight in mV (default: build_ec_lv's 0.45).")
    parser.add_argument(
        "--w-lv-ca3", type=float, default=None, metavar="W",
        help="WORKLOG 42: EC LV -> CA3 SUP feedback weight in mV (default: build_ec_lv's 0.6).")
    parser.add_argument(
        "--eclii-lv-k", type=int, default=None, metavar="K",
        help="WORKLOG 25: EC LII -> EC LV in-degree (default: build_ec_lv's 20).")
    parser.add_argument(
        "--ec-lv-ie-shift", type=float, default=0.0, metavar="X",
        help="Experiment (WORKLOG section 10): add X to every EC LV cell's I_e "
             "(e.g. -1). Default 0.")
    parser.add_argument(
        "--rhythm-gen", choices=["sinusoidal_poisson", "spike_generator"],
        default="sinusoidal_poisson",
        help="Device for theta and ripple drive. 'spike_generator' pre-computes the "
             "same Poisson trains in numpy (NEST GPU has no sinusoidal_poisson_generator). "
             "Not bit-identical to the default; compare across seeds.")
    parser.add_argument(
        "--rhythm-horizon-ms", type=float, default=None, metavar="MS",
        help="With --rhythm-gen spike_generator: end time of the pre-computed theta "
             "trains. Default: sleep epochs + homeostasis epochs + cortical recall "
             "and G2 time + 1000 ms.")
    parser.add_argument(
        "--no-figures", action="store_true",
        help="Skip figure generation — recommended for scale>=12 on HPC")
    parser.add_argument(
        "--out-hdf5", type=str, default=None, metavar="FILE",
        help="Path for the output HDF5 file. "
             "If omitted, written to replay_output_<N>pct/replay_<N>pct.h5")
    # ---- Phase 6.2 dentate gyrus flags --------------------------------------
    parser.add_argument(
        "--dg", action="store_true",
        help="Add a real dentate gyrus (Phase 6.2): granule + two mossy-cell "
             "classes + basket feedback, driving CA3 via mossy-fibre detonator "
             "synapses. Replaces the Poisson DG proxy on CA3 (suppress_dg_drive). "
             "Params from the confirmed f-I calibration.")
    parser.add_argument(
        "--dg-scale", type=int, default=None, metavar="PCT",
        help="DG scale as independent percent of the rat DG reference counts "
             "(1.2M granule cells etc.). Defaults to --scale if omitted.")
    parser.add_argument(
        "--delay-jitter", type=float, default=0.0, metavar="MS",
        help="Per-synapse axonal delay jitter (ms) on the feedforward readout "
             "projections: Schaffer, CA1->EC LII/LV, EC LII->LV, EC LV->mPFC. "
             "0 (default) keeps the original single scalar delay per projection. "
             "Heterogeneous delays are the substrate for a temporal/polychronous "
             "code; the CA3 sequence chain and EC LV->CA3 feedback stay scalar "
             "because those delays are load-bearing for replay itself.")
    parser.add_argument(
        "--delay-jitter-wcomp", type=float, default=1.0, metavar="X",
        help="Weight scale applied to the jittered projections when "
             "--delay-jitter > 0. Spreading arrival times reduces coincident "
             "summation and lowers downstream rates, which confounds any "
             "comparison against the unjittered condition; this restores drive "
             "so the two can be compared at matched firing rates.")
    parser.add_argument(
        "--schaffer-k", type=int, default=None, metavar="K",
        help="Override the CA3->CA1 Schaffer in-degree. Weights are scaled by "
             "K_default/K so mean CA1 drive is preserved. The default (3000, "
             "clamped to CA3 size) gives density 1.0 at small scales -- every "
             "CA1 cell sees all of CA3 -- and makes a plasticity hook on 12M "
             "synapses impractical.")
    parser.add_argument(
        "--schaffer-group-frac", type=float, default=0.0, metavar="FRAC",
        help="Phase 12 (RESULTS.md SS20+): bias each CA1 PYR cell's (reduced, "
             "--schaffer-k) Schaffer sources toward ONE CA3 sequence group "
             "instead of sampling uniformly across all groups. FRAC in [0,1] "
             "is the expected fraction of a cell's in-degree drawn from its "
             "assigned home group (creation index modulo n_seq_groups); the "
             "rest is drawn uniformly from the other groups. Unlike EC LII->"
             "GC's --dg-ec-cluster-sigma, this clusters by GROUP membership, "
             "not neuron index -- CA3's groups are deliberately interleaved "
             "by index (see build_replay_network's `patterns`), so index-"
             "based clustering would not track pattern identity here. "
             "Requires --schaffer-k (meaningless at the default 100%% dense "
             "Schaffer, where every source is included regardless of bias).")
    parser.add_argument(
        "--ca1-ec-group-frac", type=float, default=0.0, metavar="FRAC",
        help="RESULTS.md SS25: group-cluster CA1 PYR -> EC LII the same way "
             "--schaffer-group-frac clusters CA3 -> CA1, so the CA3 group "
             "identity that grouped Schaffer carries into CA1 home groups can "
             "reach EC LII. Each EC LII cell draws FRAC of its --ec-lii-k "
             "inputs from ONE CA1 home group (CA1 cell i belongs to group i "
             "mod n_seq_groups, exactly its Schaffer home group); the rest "
             "uniformly from the other groups. Weights/delays unchanged. "
             "Requires --ec-lii and --schaffer-group-frac (without grouped "
             "Schaffer, CA1 home groups carry nothing to cluster on).")
    parser.add_argument(
        "--mf-group-frac", type=float, default=0.0, metavar="FRAC",
        help="RESULTS.md SS32: group the mossy fibres (DG GC -> CA3 SUP/DEEP) by "
             "pattern -- the storage route in Treves & Rolls' theory. Each granule "
             "cell's pattern is the pattern centre nearest its clustered ring "
             "position (needs --dg-ec-cluster-sigma, i.e. --pattern-source ec-lii); "
             "FRAC of each CA3 cell's mossy inputs come from granule cells of its "
             "sequence group's pattern. Weights/delays/w_cv unchanged.")
    parser.add_argument(
        "--w-mf-sup", type=float, default=None, metavar="W",
        help="WORKLOG 44: mossy-fibre DG GC -> CA3 SUP weight in mV (default: build_dg_module's 2.5).")
    parser.add_argument(
        "--mf-k", type=int, default=0, metavar="K",
        help="Mossy-fibre in-degree onto CA3 SUP (DG GC -> CA3). 0 (default) keeps 15. "
             "Rat CA3 cells get ~46-50 mossy inputs (Amaral et al. 1990; Treves & Rolls "
             "1992). CA3 DEEP is scaled by the same factor (default 8).")
    parser.add_argument(
        "--ec-ca3-k", type=int, default=0, metavar="K",
        help="RESULTS.md SS30: in-degree of a direct EC LII -> CA3 (SUP and DEEP) "
             "perforant path, which exists in biology (~3,600 inputs per rat CA3 "
             "cell; Treves & Rolls 1992) but was absent from the model. 0 (default) "
             "= absent. ~12 matches the biological perforant:recurrent ratio "
             "(~0.3) against CA3 SUP's recurrent in-degree of ~40.")
    parser.add_argument("--ec-ca3-w", type=float, default=0.5, metavar="W",
                        help="EC LII -> CA3 weight (weak, distal: K*w a few mV).")
    parser.add_argument("--ec-ca3-delay", type=float, default=4.0, metavar="MS",
                        help="EC LII -> CA3 delay (ms).")
    parser.add_argument(
        "--ec-ca3-group-frac", type=float, default=0.0, metavar="FRAC",
        help="Group-cluster EC LII -> CA3: FRAC of a CA3 cell's EC inputs come from "
             "EC LII cells with its sequence group's label (ec_lii_group_labels: "
             "index mod n_groups, or place-field-derived under --pattern-source "
             "ec-lii). Requires --ec-ca3-k > 0.")
    parser.add_argument(
        "--cortex-group-frac", type=float, default=0.0, metavar="FRAC",
        help="RESULTS.md SS30: group-cluster the three uniform projections into "
             "cortex -- CA1 PYR->EC LV, EC LII->EC LV and EC LV->mPFC -- by the "
             "same index-mod-n_seq_groups home groups as --schaffer-group-frac / "
             "--ca1-ec-group-frac, so the group code can follow the pattern "
             "into EC LV and mPFC. Also groups EC LV->CA3 feedback (onto the "
             "matching CA3 sequence group) and, with --cortical-recall, the "
             "mPFC recurrent collaterals. FRAC of each target cell's in-degree "
             "comes from its home group; weights/delays unchanged. Requires "
             "--ec-lv and --ca1-ec-group-frac.")
    parser.add_argument(
        "--cortical-recall", action="store_true",
        help="Test 3: consolidate, then LESION the hippocampus (zero CA1->EC), "
             "cue part of the cortical assembly and measure how much of the rest "
             "revives. This is the systems-consolidation test -- remote memory "
             "should survive hippocampal removal. Requires --mpfc; forces "
             "recurrent mPFC collaterals, without which cortex has nothing to "
             "complete a pattern with and the test is a guaranteed null.")
    parser.add_argument(
        "--g2-trials", type=int, default=4, metavar="N",
        help="Gate G2 (with --cortical-recall and --n-patterns > 1): cue trials "
             "PER PATTERN after the lesion. Each costs --g2-iti ms of sim time "
             "(~1250 s wall per sim second at 12%%).")
    parser.add_argument("--g2-iti", type=float, default=250.0, metavar="MS",
                        help="Gate G2: interval between cue trials (ms).")
    parser.add_argument(
        "--random-replay", action="store_true",
        help="Control: each SWR drives the same number of CA3 SUP cells with the "
             "same timing, but the cells are drawn at random (new draw per epoch), "
             "not from the replayed pattern's groups. Default off.")
    parser.add_argument(
        "--g2-assemblies-from", default=None, metavar="H5",
        help="Gate G2: use g2_recall/assemblies from another run's HDF5 (same "
             "seed and network) instead of choosing them from this run's sleep "
             "activity, so conditions are cued on the same cells. Default off.")
    parser.add_argument(
        "--g2-fixed-cue", action="store_true",
        help="Gate G2: cue the same subset of each assembly on every trial "
             "(exported as g2_recall/cue_sets), so a decoder can exclude all "
             "cue cells. Default: a new random subset per trial.")
    parser.add_argument(
        "--plant-trace", type=float, default=0.0, metavar="DW",
        help="Gate G2 positive control (test only): after the G2 assemblies are "
             "chosen and before the first cue, add DW mV to every recurrent "
             "mPFC synapse whose pre and post cells are in the same assembly. "
             "Default 0 (off).")
    parser.add_argument(
        "--save-epoch-weights", action="store_true",
        help="Export the mPFC recurrent and EC LV->mPFC weight vectors after "
             "every epoch (epoch_weights/), indexed like mpfc_recurrent/pre_idx "
             "and post_idx, plus mpfc_rec_pre (before any learning); with --lii-lv-cov-eta also the learned "
             "EC LII -> EC LV weights after each learning epoch (lii_lv_M, indexed like lii_lv/pre_gid). Default: "
             "final weights only.")
    parser.add_argument(
        "--cr-prime-rate", type=float, default=250.0, metavar="HZ",
        help="Tonic Poisson drive to mPFC after the lesion, holding cells near "
             "threshold so recurrent collaterals can propagate. Without it the "
             "test asks cortex to self-ignite from silence. Keep it "
             "subthreshold: the pre-cue baseline must stay ~0.")
    parser.add_argument(
        "--cr-prime-weight", type=float, default=1.5, metavar="W",
        help="Weight of the post-lesion mPFC priming drive.")
    parser.add_argument(
        "--het", type=float, default=0.0, metavar="CV",
        help="Model-wide heterogeneity: sets weight, delay AND neuron-parameter "
             "CV in one go, on EVERY cell and EVERY synapse. Neurons within a "
             "population are otherwise exact copies (only V_m varies, and that "
             "washes out at rest), and every synapse of a projection carries an "
             "identical weight and delay -- which is what creates the synchrony "
             "ceiling of §13. Try 0.2-0.4. Overridden per-channel by the three "
             "flags below.")
    parser.add_argument(
        "--het-wcomp", type=float, default=1.0, metavar="X",
        help="Scale applied to every EXCITATORY weight alongside --het, "
             "restoring the operating point that heterogeneity lowers. Without "
             "it CA1 PYR falls ~4x at cv 0.15. Inhibition is deliberately left "
             "alone: scaling both leaves E/I unchanged and only raises loop "
             "gain, which made CA3 SUP fall further (4.54 -> 3.57 Hz).")
    parser.add_argument(
        "--het-w-cv", type=float, default=None, metavar="CV",
        help="Weight CV on every projection (default: --het).")
    parser.add_argument(
        "--het-delay-cv", type=float, default=None, metavar="CV",
        help="Delay CV on every projection (default: --het).")
    parser.add_argument(
        "--het-neuron-cv", type=float, default=None, metavar="CV",
        help="Per-cell CV on Izhikevich a/b/c/d/I_e (default: --het). The "
             "calibrated value is kept as the mean, so the f-I calibration "
             "(e.g. the 4.97x MC_HIGH/MC_LOW rheobase ratio) is preserved in "
             "expectation.")
    parser.add_argument(
        "--dg-delay-jitter", type=float, default=0.0, metavar="MS",
        help="Per-synapse delay jitter (ms) on the DG pathway incl. the "
             "perforant path and mossy fibres. Spreads the EC volley in time, "
             "lifting the synchrony ceiling that caps w_ec_dg (see §13).")
    parser.add_argument(
        "--dg-neurogenesis", action="store_true",
        help="Phase 8: a new, hyperexcitable, under-inhibited cohort of "
             "granule cells is born each epoch and matures over "
             "--neurogenesis-maturation-epochs. Requires --dg. Population "
             "size only grows (no cell removal -- NEST has no clean mid-run "
             "node deletion).")
    parser.add_argument(
        "--neurogenesis-rate", type=float, default=0.01, metavar="F",
        help="Fraction of the ORIGINAL granule-cell count born as a new "
             "cohort each epoch (default 0.01 = 1%%).")
    parser.add_argument(
        "--neurogenesis-maturation-epochs", type=int, default=4, metavar="M",
        help="Epochs over which a cohort relaxes from young to mature "
             "(excitability, inhibition received, perforant-path gain).")
    parser.add_argument(
        "--neurogenesis-young-ie", type=float, default=4.0, metavar="PA",
        help="I_e offset (pA) at birth -- lowers rheobase, i.e. hyperexcitable. "
             "Relaxes to 0 (mature baseline) over the maturation window.")
    parser.add_argument(
        "--neurogenesis-young-inhib-scale", type=float, default=0.3, metavar="F",
        help="Fraction of the mature basket->GC weight a cohort receives at "
             "birth (0.3 = 70%% less inhibition than a mature cell). Rises "
             "to 1.0 over the maturation window.")
    parser.add_argument(
        "--neurogenesis-young-pp-scale", type=float, default=2.0, metavar="F",
        help="Phase 10: multiplier on the perforant-path (EC LII->GC) LEARNING "
             "RATE (--dg-assoc-a) a cohort has at birth -- enhanced LTP during "
             "the critical period, not a static weight boost. Decays to 1.0 "
             "(mature baseline rate) over the maturation window. Only has an "
             "effect together with --dg-perforant-stdp.")
    parser.add_argument(
        "--dg-perforant-stdp", action="store_true",
        help="Phase 10: Hebbian EC LII->GC learning (co-activation potentiates, "
             "post-without-pre weakly depresses -- same rule as the EC LV->mPFC "
             "association hook). Works standalone with just --dg (every "
             "granule cell learns at the mature baseline rate); combine with "
             "--dg-neurogenesis so young cohorts learn faster "
             "(--neurogenesis-young-pp-scale) while they are still young. "
             "Without this, young vs mature cells cannot differ in a way that "
             "depends on WHICH pattern they were exposed to -- only in "
             "age-indexed intrinsic properties. Requires --dg --ec-lii.")
    parser.add_argument(
        "--dg-assoc-a", type=float, default=0.01, metavar="A",
        help="Phase 10. Mature-baseline Hebbian potentiation per co-activation "
             "event (mpfc_assoc_hook's analogous default is 0.02). Needs "
             "empirical bracketing.")
    parser.add_argument(
        "--dg-assoc-a-hetero", type=float, default=0.002, metavar="A",
        help="Phase 10. Heterosynaptic depression per event when GC fires "
             "without its EC LII partner (mpfc_assoc_hook's analogous default "
             "is 0.004). NOT scaled by cohort age -- enhanced LTP in young "
             "cells is the specific literature claim, not enhanced LTD.")
    parser.add_argument(
        "--dg-assoc-w-max", type=float, default=1.5, metavar="W",
        help="Phase 10. Perforant-path weight ceiling from learning.")
    parser.add_argument(
        "--dg-assoc-w-min", type=float, default=0.05, metavar="W",
        help="Phase 10. Perforant-path weight floor from learning/depression.")
    parser.add_argument(
        "--w-cv", type=float, default=None, metavar="CV",
        help="Coefficient of variation for DG synaptic weights. Unset inherits "
             "--het; an explicit 0 forces scalar DG weights. This defaulted to "
             "0.0 and was passed through to fixed_connect, which shadowed the "
             "global setting -- JOBS H1/H2/H3 all printed cv=0.0 despite "
             "--het 0.30, so no DG synapse ever had weight heterogeneity.")
    parser.add_argument(
        "--w-ec-dg", type=float, default=0.15, metavar="W",
        help="Perforant path EC LII->GC weight. 0.15 is the synchrony-limited "
             "value; raise it together with --dg-delay-jitter.")
    parser.add_argument(
        "--w-ec-dg-basket", type=float, default=0.0, metavar="W",
        help="WORKLOG 135: feedforward inhibition, EC LII -> DG basket cells with weight W (same K and delay as EC LII -> GC). 0 = off (default).")
    parser.add_argument(
        "--pp-residual", type=float, default=0.95, metavar="F",
        help="Scale on the Poisson stand-in for unmodelled cortical drive to "
             "DG. Lowering it raises the pattern-carrying signal share.")
    parser.add_argument(
        "--dg-ec-cluster-sigma", type=float, default=0.0, metavar="SIGMA",
        help="Ring-distance width (same units as --place-field-sigma) of "
             "each granule cell's LOCAL EC LII input pool for the "
             "perforant path. 0 (default) keeps the original K=50 "
             "uniform-random sampling across all of EC LII, which measurably "
             "destroys pattern identity by K=50-sample averaging (RESULTS.md "
             "SS17). >0 biases each GC's 50 sources toward EC LII cells near "
             "its own topographic location (an even tiling by GC creation "
             "index stands in for a medial-lateral anatomical gradient) -- "
             "the bio-plausible assumption that closer axons make closer "
             "dendritic-tree synapses. Verified at 1%% scale, sigma=0.05: "
             "restores a real identity signal (DG mean ring-distance from "
             "the active pattern 0.273 -> 0.236, vs. EC LII's own 0.22 and "
             "a pure-chance null of 0.25) where reducing fan-in alone "
             "(K=1, no clustering) only reached 0.253. Requires --dg "
             "--ec-lii --pattern-source ec-lii (needs the real place-field "
             "centers, not a re-derived copy).")
    parser.add_argument(
        "--mpfc-k-rec", type=int, default=20, metavar="K",
        help="Recurrent mPFC->mPFC in-degree. The default 20 is a hard gate on "
             "Test 3: with N=1440 an uncued assembly cell then receives only "
             "~1.7 inputs from a 124-cell cue, so no weight can ignite it.")
    parser.add_argument(
        "--mpfc-w-rec", type=float, default=0.9, metavar="W",
        help="Recurrent mPFC->mPFC weight (initial; the recurrent hook learns "
             "from here).")
    parser.add_argument(
        "--cr-cue-frac", type=float, default=0.4, metavar="F",
        help="Fraction of the cortical assembly to cue in --cortical-recall.")
    parser.add_argument(
        "--train-pattern", type=int, default=None, metavar="P",
        help="Replay ONLY pattern P (keeping the --n-patterns partition) instead "
             "of alternating. Train A-only and B-only on the same seed to test "
             "whether the consolidated cortical trace is pattern-specific.")
    parser.add_argument(
        "--seed", type=int, default=None, metavar="S",
        help="Master RNG seed. Sets BOTH the NEST kernel RNG (Poisson drive, "
             "connectivity, delay jitter) and the numpy seed (V_m spread, DG "
             "wiring); varying only one leaves runs partially identical. Use to "
             "replicate an effect across independent networks.")
    parser.add_argument(
        "--ca1-ff-scale", type=float, default=1.0, metavar="X",
        help="WORKLOG 142: multiplier on the CA3 -> CA1 basket weights (feedforward inhibition). 1.0 = off (default).")
    parser.add_argument(
        "--ca1-ie-scale", type=float, default=1.0, metavar="X",
        help="WORKLOG 142: multiplier on the CA1 basket -> CA1 PYR weights. 1.0 = off (default).")
    parser.add_argument(
        "--ca1-ei-k", type=int, default=0, metavar="K",
        help="WORKLOG 143: CA1 PYR -> CA1 basket in-degree (feedback inhibition). 0 = default (10).")
    parser.add_argument(
        "--ca1-ei-scale", type=float, default=1.0, metavar="X",
        help="WORKLOG 143: multiplier on the CA1 PYR -> CA1 basket weights. 1.0 = off (default).")
    parser.add_argument(
        "--ca3-rec-scale", type=float, default=1.0, metavar="X",
        help="WORKLOG 137: multiplier on every CA3 -> CA3 weight of the sequence chain. 1.0 = off (default).")
    parser.add_argument(
        "--schaffer-w-scale", type=float, default=1.0, metavar="X",
        help="Static multiplier on the Schaffer weights only. Control for "
             "--schaffer-stdp: STDP raises cortical rates, so a static run at "
             "matched drive separates path SELECTION from raw drive.")
    parser.add_argument(
        "--schaffer-stdp", action="store_true",
        help="Apply delay-aware pair STDP to CA3->CA1 between SWR events "
             "(Phase C step 2). dt = (t_post - t_pre) - delay_ij, so synapses "
             "whose own delay MATCHES the pre->post interval are potentiated. "
             "This is the mechanism that selects delay-matched paths; pair with "
             "--delay-jitter, which supplies the delay spread to select on.")
    parser.add_argument(
        "--n-patterns", type=int, default=1, metavar="P",
        help="Number of DISTINCT replay patterns (default 1). The CA3 sequence "
             "groups are split into P interleaved assemblies, each replayed in "
             "its own epochs. Needed for any engram/selectivity claim: with one "
             "pattern there is nothing to be selective ABOUT.")
    parser.add_argument(
        "--pattern-source", choices=["ca3", "ec-lii", "both"], default="ca3", metavar="SRC",
        help="Where the pattern-defining drive attaches (Phase 7). 'ca3' "
             "(default) is the original replay/consolidation direction: the "
             "trigger/scaffold inject pattern identity straight into CA3 SUP, "
             "modelling an SWR reactivating an already-encoded memory -- every "
             "prior JOB H/Test-3 result used this. 'ec-lii' is the encoding "
             "direction (sensory/cortex -> EC -> DG -> CA3): CA3 gets NO direct "
             "injection at all, and a place-field-tuned drive (see "
             "--place-field-sigma) is wired onto EC LII instead, so CA3's "
             "assembly becomes a CONSEQUENCE of DG's own separation rather than "
             "an externally given label. 'both' (LLM step 3a hybrid) wires both "
             "drives: the ec-lii place-field drive on EC LII and the ca3 "
             "trigger/scaffold on CA3, so the hippocampal pattern comes from the "
             "CA3 drive. Requires --ec-lii.")
    parser.add_argument(
        "--place-field-sigma", type=float, default=0.15, metavar="SIGMA",
        help="Only with --pattern-source ec-lii. Width (ring units, "
             "circumference 1) of each EC LII cell's place-field tuning curve. "
             "Controls how much adjacent patterns overlap -- smaller = more "
             "separated patterns, larger = more overlap. Needs empirical "
             "bracketing like every other DG/EC parameter here.")
    parser.add_argument(
        "--ec-pattern-base-rate", type=float, default=20.0, metavar="HZ",
        help="Only with --pattern-source ec-lii. Poisson floor rate for every "
             "EC LII cell during the pattern-drive window, regardless of "
             "tuning-curve gain. Needs empirical bracketing.")
    parser.add_argument(
        "--ec-pattern-peak-rate", type=float, default=200.0, metavar="HZ",
        help="Only with --pattern-source ec-lii. Additional Poisson rate at "
             "full tuning-curve gain (i.e. at a cell's own field centre). "
             "Needs empirical bracketing.")
    parser.add_argument(
        "--ec-pattern-weight", type=float, default=0.30, metavar="W",
        help="Only with --pattern-source ec-lii. Synaptic weight of the "
             "place-field drive onto EC LII. This is a K=1 (one dedicated "
             "generator per cell) pathway competing against the existing "
             "CA1->EC pathway (K=50, w=0.30) -- raising the rate alone "
             "plateaued (13-14%% active regardless of a 4x rate increase), "
             "so this needs to go well above 0.30 for the pattern signal to "
             "out-compete CA1's 50-fold convergence. Needs bracketing.")
    parser.add_argument(
        "--novel-pattern-onset", type=int, default=None, metavar="EPOCH",
        help="Phase 9 novelty-detection design. Only with --pattern-source "
             "ec-lii and --n-patterns >= 2. Holds back the LAST pattern "
             "index (n_patterns-1) -- it is never shown before this epoch, "
             "so its first-ever presentation can be compared against the "
             "already-familiar earlier patterns AT THE SAME EPOCH (an "
             "oddball/novelty-among-familiar design). After its debut it "
             "resumes cycling normally through all patterns. Unset (default) "
             "= no change, all patterns cycle evenly from epoch 0.")
    parser.add_argument(
        "--ec-codes", default=None, metavar="JSON",
        help="WORKLOG 83 (plan task 4): JSON list, one list of EC LII cell indices per pattern; the pattern drive goes "
             "to these cells instead of a ring location. Needs --pattern-source ec-lii.")
    parser.add_argument(
        "--ec-cue-codes", default=None, metavar="JSON",
        help="WORKLOG 85 (plan task 4, step 6): JSON {codes: [[cells], ...], labels: [fact or -1], text: [...]}. After "
             "--cue-from each block's cue is the next probe code (full drive), and the arms take turns per full pass "
             "over the probes. Needs --ec-codes and --lii-lv-cov-eta.")
    parser.add_argument(
        "--ec-memories", default=None, metavar="JSON",
        help="LLM step 3a, option A. A memory file from llm/nous_export.py: "
             "memory slot s is EC LII pattern s (the place-field drive of "
             "--pattern-source ec-lii). Needs --pattern-source ec-lii and "
             "--n-patterns equal to the file's n_slots. The slots, ids and texts "
             "are saved in the HDF5 group ec_memories. The drive itself is "
             "unchanged. Unset (default) = no change.")
    parser.add_argument(
        "--cue-fracs", default="", metavar="F,F,...",
        help="WORKLOG 64: from epoch --cue-from on, only a random fraction F of the EC LII cells gets "
             "the pattern drive (the rest the base rate), one F per cycle of --n-patterns epochs, in turn. "
             "Needs --pattern-source ec-lii. Saved in the HDF5 group cue. Default: full drive.")
    parser.add_argument(
        "--cue-from", type=int, default=0, metavar="EPOCH",
        help="First epoch of the --cue-fracs test blocks (default 0).")
    parser.add_argument(
        "--cortex-seed", type=int, default=None, metavar="S",
        help="WORKLOG 67: draw the EC LII / EC LV / mPFC cell parameters from S (default: fixed seeds, "
             "so the cortical cells are the same in every --seed).")
    parser.add_argument(
        "--noise-seed", type=int, default=None, metavar="S",
        help="WORKLOG 109: input noise of the replay from S, after the network is built, so the wiring of --seed stays "
             "(a later night of the same network). Default: the noise follows --seed.")
    parser.add_argument(
        "--no-swr-rev", action="store_true",
        help="WORKLOG 67: forward event only (no reverse event drive), so --epoch-ms can be 500.")
    parser.add_argument(
        "--cov-win-pre", default=None, metavar="A,B",
        help="WORKLOG 67: covariance rules onto EC LV count pre spikes A-B ms after the event start "
             "(default: the whole SWR window).")
    parser.add_argument(
        "--cov-win-post", default=None, metavar="A,B",
        help="WORKLOG 67: as --cov-win-pre, for the post (EC LV) spikes.")
    parser.add_argument(
        "--ca3-replay-sets", default=None, metavar="FILE",
        help="WORKLOG 147: JSON {'sets': [[CA3 SUP offsets, best first], ...]} per pattern (analysis/make_night_inputs.py). "
             "Sleep epochs drive these cells instead of the pattern's CA3 groups. Needs --sleep-until.")
    parser.add_argument(
        "--ec-group-by-index", action="store_true",
        help="WORKLOG 148: EC LII group labels = cell index mod n_groups even with --ec-codes, so every grouped EC LII "
             "projection is predictable (g -> g) but not aligned with the facts.")
    parser.add_argument(
        "--ca3-replay-volley", default=None, metavar="DUR,RATE,W",
        help="WORKLOG 147: with --ca3-replay-sets, drive the whole set with one Poisson volley (DUR ms, RATE Hz, weight W) "
             "at the event start, in place of the trigger and the staggered scaffold.")
    parser.add_argument(
        "--ca3-replay-deep", action="store_true",
        help="WORKLOG 147: also drive the fact's selective CA3 DEEP cells (sets_deep of the --ca3-replay-sets file).")
    parser.add_argument(
        "--ca1-ec-weights", default=None, metavar="FILE",
        help="WORKLOG 147: .npz (pre_off, post_off, w) of CA1 -> EC LII weights learned in a wake run (--ca1-ec-cov-eta); "
             "set before the first epoch. The synapse set must match exactly.")
    parser.add_argument(
        "--ca1-ec-weights-norm", action="store_true",
        help="WORKLOG 147: scale the loaded --ca1-ec-weights so their mean equals the build mean (keeps the learned pattern).")
    parser.add_argument(
        "--ca1-ec-cov-eta", type=float, default=0.0, metavar="ETA",
        help="WORKLOG 146: learn CA1 -> EC LII in wake with the covariance rule (run_cov_hook, common mode removed), "
             "on the first --ca1-ec-cov-until epochs. 0 (default) = off.")
    parser.add_argument("--ca1-ec-cov-start", type=float, default=1.0, metavar="X",
                        help="WORKLOG 146: CA1 -> EC LII weights start at X x the build weight (0.1 = the rule's floor: "
                             "the path grows only by learning). Default 1.0.")
    parser.add_argument("--ca1-ec-cov-until", type=int, default=0, metavar="N",
                        help="WORKLOG 146: --ca1-ec-cov-eta learns on epochs 0 .. N-1.")
    parser.add_argument("--ca1-ec-cov-win-pre", default="0,30", metavar="A,B",
                        help="WORKLOG 146: CA1 spike window after the event start (default 0,30: the first CA1 wave).")
    parser.add_argument("--ca1-ec-cov-win-post", default="0,120", metavar="A,B",
                        help="WORKLOG 146: EC LII spike window after the event start (default 0,120).")
    parser.add_argument(
        "--lii-lv-cov-eta", type=float, default=0.0, metavar="ETA",
        help="WORKLOG 67: covariance learning on a random, silent EC LII -> EC LV path (see LIILVHook). "
             "0 (default) = off.")
    parser.add_argument(
        "--lii-lv-eltp-tau", type=float, default=0.0, metavar="MS",
        help="WORKLOG 81: STC on the learned EC LII -> EC LV weights: non-captured changes decay with this time "
             "constant (see LIILVHook.setup_stc). 0 (default) = off.")
    parser.add_argument(
        "--lii-lv-prp-threshold", type=float, default=0.0, metavar="X",
        help="WORKLOG 81: PRP needed for capture on EC LII -> EC LV. 0 (default) = capture blocked.")
    parser.add_argument(
        "--lii-lv-neuromod", default="", metavar="L0,L1,...",
        help="WORKLOG 81: neuromodulator level per pattern; it scales the PRP gain of an event of that pattern. "
             "Default: 1 for every pattern.")
    parser.add_argument(
        "--lii-lv-learn-until", type=int, default=0, metavar="EPOCH",
        help="WORKLOG 67: learn on EC LII -> EC LV in the epochs before this one.")
    parser.add_argument(
        "--sleep-until", type=int, default=0, metavar="EPOCH",
        help="WORKLOG 68: epochs before this one are sleep: no EC LII drive, the CA3 trigger and "
             "scaffold of the epoch's pattern instead. Needs --lii-lv-cov-eta and "
             "--lii-lv-learn-until = this value. 0 (default) = off.")
    parser.add_argument(
        "--sleep-schedule", default=None, metavar="P,P,...",
        help="WORKLOG 103: the pattern replayed in each sleep epoch, one number per epoch before --sleep-until "
             "(default: all patterns in turn). Lets some facts be replayed more than others.")
    parser.add_argument(
        "--sleep-ca1-ec-gain", type=float, default=1.0, metavar="G",
        help="WORKLOG 74: CA1 -> EC LII weights x G in sleep epochs (before --sleep-until), then back. "
             "Needs --sleep-until and no STC hook on CA1 -> EC LII. 1 (default) = off.")
    parser.add_argument(
        "--sleep-ec-lii-rate", type=float, default=0.0, metavar="HZ",
        help="WORKLOG 70: in sleep epochs, a uniform Poisson drive (no pattern information) to every "
             "EC LII cell in the event window(s), weight --ec-pattern-weight. Needs --sleep-until. 0 (default) = off.")
    parser.add_argument(
        "--lesion-at", type=int, default=0, metavar="EPOCH",
        help="WORKLOG 67: cut CA1 -> EC LII / EC LV before this epoch and switch EC LII -> EC LV on.")
    parser.add_argument(
        "--post-lesion-arms", default="", metavar="A:W,...",
        help="WORKLOG 67: arms after the lesion, in turn (each gets one pass over --cue-fracs): "
             "M = learned, N = no learning, S = wrong teacher, A / R = M with the 5%% most-changed / random 5%% synapses "
             "set back to 1 (WORKLOG 76), Dr = M after r rounds of sleep, e.g. D2 (WORKLOG 100); "
             "W = weight in mV at relative weight 1.")
    parser.add_argument(
        "--no-ec-dg-loop", action="store_true",
        help="Keep the EC LII->DG perforant path as a Poisson stand-in even when "
             "--ec-lii is present, leaving the EC->DG->CA3->CA1->EC loop OPEN. "
             "By default --dg + --ec-lii closes it. Use this to reproduce the "
             "pre-loop-closure behaviour or to isolate loop effects.")
    # ---- CA3 pattern-completion probe ---------------------------------------
    parser.add_argument(
        "--pattern-completion", action="store_true",
        help="Run the CA3 auto-association probe INSTEAD of the replay sim: cue "
             "a fraction of one assembly and measure how much of the rest the "
             "recurrent collaterals restore, intact vs sup_local-ablated control. "
             "Ignores STC/homeostasis/cortical flags.")
    parser.add_argument(
        "--pc-cue-fracs", type=str, default="0.1,0.2,0.3,0.5,0.7,1.0", metavar="F1,F2,...",
        help="Comma-separated cue fractions to sweep (default: 0.1..1.0). Each is "
             "cued on a distinct group; needs n_seq_groups >= count+2.")
    parser.add_argument(
        "--pc-cue-weight", type=float, default=2.5, metavar="W",
        help="Synaptic weight of the partial cue (default: 2.5).")
    # ---- Phase 1 cortical flag ----------------------------------------------
    parser.add_argument(
        "--ec-lii", action="store_true",
        help="Add EC LII/III population with static CA1→EC synapses (Phase 1). "
             "STDP weight updates applied by Python STC hook (Phase 2).")
    parser.add_argument(
        "--ec-lii-scale", type=int, default=None, metavar="PCT",
        help="EC LII scale as independent percent of 100k reference neurons. "
             "Defaults to --scale if omitted.")
    parser.add_argument(
        "--ec-lii-k", type=int, default=50, metavar="K",
        help="Target in-degree K for the CA1→EC projection (default: 50).")
    # ---- Phase 2 STC flags --------------------------------------------------
    parser.add_argument(
        "--stc", action="store_true",
        help="Enable Phase 2 STC hook: Python STDP + tag/PRP between SWR epochs. "
             "Requires --ec-lii.")
    parser.add_argument(
        "--stc-ec-lv", action="store_true",
        help="WORKLOG 45: also run the STC hook (same rule and parameters) on CA1 -> EC LV. "
             "Needs --stc --ec-lv. Off by default; --no-stc-hook turns it off too.")
    parser.add_argument(
        "--stc-lv-norm", action="store_true",
        help="WORKLOG 46: with --stc-ec-lv, rescale each EC LV cell's CA1 inputs after every "
             "STC update so their sum stays at its initial value (competition). Default off.")
    parser.add_argument(
        "--stc-lv-topk", type=float, default=0.0, metavar="FRAC",
        help="WORKLOG 46: with --stc-ec-lv, at most round(FRAC x inputs) CA1 synapses per EC LV "
             "cell get L-LTP capture; the strongest live tags win. 0 (default) = off.")
    parser.add_argument(
        "--lv-cov-eta", type=float, default=0.0, metavar="ETA",
        help="WORKLOG 48: with --stc-ec-lv, replace STC on CA1 -> EC LV by a covariance rule "
             "(dw = ETA * w_init * (x-<x>)(y-<y>) per SWR window, spike counts). 0 (default) = off.")
    parser.add_argument(
        "--lv-plant-ratio", type=float, default=0.0, metavar="R",
        help="WORKLOG 63 (test only): set the CA1 -> EC LV weights to a perfect pattern preference "
             "before the run: own-pattern inputs R times the others, total input per cell kept. "
             "Default 0 (off).")
    parser.add_argument(
        "--lv-plant-shuffle", action="store_true",
        help="Control for --lv-plant-ratio: same weights with CA1 pattern labels permuted.")
    parser.add_argument(
        "--lv-pool-k", type=int, default=0, metavar="K",
        help="WORKLOG 54: with --stc-ec-lv, build CA1 -> EC LV with K candidate inputs per "
             "EC LV cell; 30 are active, the rest silent (weight 0). Replaces STC / the "
             "covariance rule on CA1 -> EC LV. 0 (default) = off.")
    parser.add_argument(
        "--lv-rewire-frac", type=float, default=0.0, metavar="F",
        help="WORKLOG 54: with --lv-pool-k, after every epoch swap up to F x 30 of each EC LV "
             "cell's least-correlated active CA1 inputs for its most-correlated silent ones "
             "(structural plasticity, bio-plasticity plan P4). 0 (default) = pool, no rewiring.")
    parser.add_argument(
        "--lv-cov-center", action="store_true",
        help="WORKLOG 50: with --lv-cov-eta, subtract the population mean deviation of the CA1 "
             "and EC LV counts before the product (no common-mode growth). Default off.")
    parser.add_argument(
        "--mpfc-cov-eta", type=float, default=0.0, metavar="ETA",
        help="WORKLOG 51: replace the EC LV -> mPFC Hebbian hook by the covariance rule of "
             "--lv-cov-eta (needs the mPFC assoc hook on). 0 (default) = off.")
    parser.add_argument(
        "--mpfc-cov-center", action="store_true",
        help="WORKLOG 51: --lv-cov-center for the EC LV -> mPFC covariance rule. Default off.")
    parser.add_argument(
        "--no-stc-hook", action="store_true",
        help="Keep the --stc epoch structure but skip the CA1->EC learning hook. "
             "With --no-mpfc-assoc this is the no-plasticity control.")
    parser.add_argument(
        "--n-swr", type=int, default=7, metavar="N",
        help="Number of SWR epochs for multi-epoch consolidation run (default: 7). "
             "Each epoch simulates one forward+reverse SWR pair. "
             "Total sim time = n_swr × epoch_ms.")
    parser.add_argument(
        "--epoch-ms", type=float, default=1000.0, metavar="MS",
        help="Duration of each SWR epoch in ms (default: 1000). "
             "The SWR events are placed at fixed offsets within each epoch.")
    # ---- Phase 3 cortical loop flags ----------------------------------
    parser.add_argument(
        "--ec-lv", action="store_true",
        help="Add EC Layer V population + CA1→LV + ECLII→LV + LV→CA3 feedback "
             "(Phase 3). Requires --ec-lii.")
    parser.add_argument(
        "--mpfc", action="store_true",
        help="Add mPFC population receiving EC LV input (Phase 3 endpoint). "
             "Requires --ec-lv.")
    parser.add_argument(
        "--no-mpfc-lateral-inh", action="store_true",
        help="Disable mPFC lateral inhibition. Without it every mPFC cell fires "
             "on every SWR, so the EC LV->mPFC association is non-selective and "
             "no engram subset forms.")
    parser.add_argument(
        "--hebb-keep-strong", action="store_true",
        help="mPFC Hebbian hooks: potentiation never lowers a weight. Default off "
             "keeps the old rule, which clamps co-active synapses above w_max "
             "down to w_max.")
    parser.add_argument(
        "--lesion-eclv-mpfc", action="store_true",
        help="--cortical-recall: the lesion also zeroes EC LV -> mPFC. The plain "
             "lesion cuts only CA1 -> cortex; EC LV keeps firing on its own "
             "background and drives mPFC before the cue. With this flag mPFC "
             "keeps only its recurrent weights, as the probe assumes.")
    parser.add_argument(
        "--no-mpfc-assoc", action="store_true",
        help="Disable the EC LV->mPFC associative (Hebbian) build-up that forms "
             "the cortical engram. By default --mpfc enables it; without it the "
             "LV->mPFC weights are static and no association ever forms.")
    parser.add_argument(
        "--stc-eltp-tau", type=float, default=0.0, metavar="MS",
        help="WORKLOG 72: E-LTP on CA1 -> EC LII decays with this time constant (ms) unless captured to L-LTP. "
             "0 (default) = no decay (the old rule).")
    parser.add_argument(
        "--stc-struct-rel", action="store_true",
        help="WORKLOG 72: structural step relative to w_init, and structural synapses keep their higher ceiling "
             "(the old rule clips the boost away on the next call). Off by default.")
    parser.add_argument(
        "--stc-capture-factor", type=float, default=1.3, metavar="F",
        help="STC L-LTP: multiply a captured CA1->EC LII weight by F (default 1.3).")
    parser.add_argument(
        "--stc-w-max-rel", type=float, default=1.5, metavar="R",
        help="STC weight ceiling as a multiple of w_init (default 1.5).")
    parser.add_argument(
        "--stc-ltp-tag-only", action="store_true",
        help="WORKLOG 24 (path 3): the STC tag is set only by an LTP pairing "
             "(dw >= tag threshold). Default: |dw|, so an LTD pairing also tags and "
             "L-LTP capture then raises that synapse x1.3.")
    parser.add_argument(
        "--prp-threshold", type=float, default=3.0, metavar="T",
        help="PRP pool threshold for L-LTP capture (default: 3.0 = 3 SWR events). "
             "Set to 999 for Phase 5 falsification experiment (blocks L-LTP while "
             "preserving E-LTP and tagging, isolating replay from consolidation).")
    # ---- Phase 4 homeostasis flags ------------------------------------------
    parser.add_argument(
        "--homeostasis", action="store_true",
        help="Enable Phase 4 synaptic homeostasis: after all SWR epochs, "
             "multiplicatively downscale Schaffer collateral and CA3 recurrent "
             "excitatory weights by --homeo-alpha, then run one verification "
             "epoch to confirm the cortical (EC) trace survives hippocampal "
             "downscaling. Requires --stc.")
    parser.add_argument(
        "--homeo-alpha", type=float, default=0.75, metavar="A",
        help="Downscaling factor for Phase 4 homeostasis (default: 0.75). "
             "Biology: ~0.75 per sleep night (Vyazovskiy et al. 2008). "
             "Applied multiplicatively to all Schaffer and CA3 exc synapses. "
             "L-LTP synapses in CA1->EC are exempt.")
    parser.add_argument(
        "--alpha-sweep", type=str, default=None, metavar="A1,A2,...",
        help="Phase 4 multi-alpha sweep: comma-separated list of alpha values, "
             "e.g. '0.50,0.75,0.90'. Runs ONE consolidation, then loops over "
             "alphas (restore checkpoint -> apply alpha -> run verification "
             "epoch -> record metrics). Saves ~10 hours of compute vs separate "
             "jobs. Overrides --homeo-alpha. Requires --homeostasis --stc.")
    return parser


def setup_run(args, parser, run):
    """Check flag combinations, set global heterogeneity and the rhythm generator,
    and size the network.

    Sets on `run`: cfg (population sizes for --scale), n_threads, total_N,
    n_groups (CA3 sequence groups = pattern slots)."""

    # Model-wide heterogeneity must be set BEFORE any Create/Connect call.
    _pick = lambda v: args.het if v is None else v
    set_heterogeneity(w_cv=_pick(args.het_w_cv),
                      delay_cv=_pick(args.het_delay_cv),
                      neuron_cv=_pick(args.het_neuron_cv),
                      wcomp=args.het_wcomp)

    # Parse alpha sweep into a list of floats; empty list = single-alpha mode
    if args.alpha_sweep is not None:
        try:
            args.alpha_list = [float(a) for a in args.alpha_sweep.split(",") if a.strip()]
        except ValueError:
            parser.error("--alpha-sweep must be comma-separated floats, "
                         f"got '{args.alpha_sweep}'")
        if not args.alpha_list:
            parser.error("--alpha-sweep cannot be empty")
        if not args.homeostasis:
            parser.error("--alpha-sweep requires --homeostasis")
    else:
        args.alpha_list = [args.homeo_alpha] if args.homeostasis else []

    if args.rhythm_gen == "spike_generator":
        _epoch_ms = args.epoch_ms if args.stc else args.sim_ms
        # sleep epochs + homeostasis verification epochs + cortical recall
        # (500 ms) and G2 trials, + 1000 ms margin. The end-of-run check
        # warns if a run still goes past this.
        _horizon = args.rhythm_horizon_ms or (
            _epoch_ms * ((args.n_swr if args.stc else 1)
                         + (len(args.alpha_list) if args.homeostasis else 0))
            + ((500.0 + (args.n_patterns * args.g2_trials + 2) * args.g2_iti)
               if args.cortical_recall else 0.0)
            + 1000.0)
        set_rhythm_generator("spike_generator", horizon_ms=_horizon,
                             seed=(args.seed if args.seed is not None else 42) + 7301)
        print(f">>> Rhythm drive: spike_generator, theta trains pre-computed to {_horizon:.0f} ms")

    if args.stc and not args.ec_lii:
        parser.error("--stc requires --ec-lii")
    if args.ec_lv and not args.ec_lii:
        parser.error("--ec-lv requires --ec-lii")
    if args.mpfc and not args.ec_lv:
        parser.error("--mpfc requires --ec-lv")
    if args.homeostasis and not args.stc:
        parser.error("--homeostasis requires --stc (Phase 2 must be active)")
    if args.pattern_source in ("ec-lii", "both") and not args.ec_lii:
        parser.error("--pattern-source ec-lii/both requires --ec-lii")
    if args.dg_ec_cluster_sigma > 0:
        if not args.dg:
            parser.error("--dg-ec-cluster-sigma requires --dg")
        if not args.ec_lii:
            parser.error("--dg-ec-cluster-sigma requires --ec-lii")
        if args.pattern_source not in ("ec-lii", "both"):
            parser.error("--dg-ec-cluster-sigma requires --pattern-source "
                          "ec-lii (needs the real place-field centers)")
    if args.schaffer_group_frac > 0 and args.schaffer_k is None:
        parser.error("--schaffer-group-frac requires --schaffer-k (meaningless "
                      "at the default 100% dense Schaffer projection)")
    if args.mf_k > 0:
        if not args.dg:
            parser.error("--mf-k requires --dg")
        TARGET_INDEGREE["dg_mf_ca3_deep"] = max(1, round(args.mf_k * TARGET_INDEGREE["dg_mf_ca3_deep"]
                                                         / TARGET_INDEGREE["dg_mf_ca3_sup"]))
        TARGET_INDEGREE["dg_mf_ca3_sup"] = args.mf_k
    if args.mf_group_frac > 0 and args.dg_ec_cluster_sigma <= 0:
        parser.error("--mf-group-frac requires --dg-ec-cluster-sigma (granule cells "
                      "only have a pattern when the perforant path is clustered)")
    if args.ec_ca3_k > 0 and not args.ec_lii:
        parser.error("--ec-ca3-k requires --ec-lii")
    if args.ec_ca3_group_frac > 0 and args.ec_ca3_k <= 0:
        parser.error("--ec-ca3-group-frac requires --ec-ca3-k > 0")
    if args.cortex_group_frac > 0 and not (args.ec_lv and args.ca1_ec_group_frac > 0):
        parser.error("--cortex-group-frac requires --ec-lv and --ca1-ec-group-frac "
                      "(the group code must reach CA1 and EC LII before cortex)")
    if args.ca1_ec_group_frac > 0 and not (args.ec_lii and args.schaffer_group_frac > 0):
        parser.error("--ca1-ec-group-frac requires --ec-lii and "
                      "--schaffer-group-frac (CA1 home groups only carry CA3 "
                      "group identity when Schaffer is grouped)")
    if args.dg_neurogenesis and not args.dg:
        parser.error("--dg-neurogenesis requires --dg")
    if args.dg_neurogenesis and not args.ec_lii:
        parser.error("--dg-neurogenesis requires --ec-lii (perforant-path source "
                      "for new cohorts)")
    if args.novel_pattern_onset is not None:
        if args.pattern_source != "ec-lii":
            parser.error("--novel-pattern-onset requires --pattern-source ec-lii")
        if args.n_patterns < 2:
            parser.error("--novel-pattern-onset requires --n-patterns >= 2 "
                          "(the last pattern index is the one held back)")
    global _CORTEX_SEED
    _CORTEX_SEED = args.cortex_seed
    if args.ca3_replay_sets and not args.sleep_until:
        parser.error("--ca3-replay-sets needs --sleep-until")
    for _f in ("ca1_ec_cov_win_pre", "ca1_ec_cov_win_post"):
        setattr(args, _f, tuple(float(v) for v in getattr(args, _f).split(",")))
    if args.ca1_ec_cov_eta > 0:
        if args.ca1_ec_cov_until <= 0 or not args.ec_lii:
            parser.error("--ca1-ec-cov-eta needs --ec-lii and --ca1-ec-cov-until > 0")
        if (args.stc and not args.no_stc_hook) or args.sleep_ca1_ec_gain != 1.0 or args.stc_ec_lv:
            parser.error("--ca1-ec-cov-eta: CA1 -> EC LII must have no other plasticity or gain (STC hook, --sleep-ca1-ec-gain)")
    for _f in ("cov_win_pre", "cov_win_post"):
        if getattr(args, _f) is not None:
            setattr(args, _f, tuple(float(v) for v in getattr(args, _f).split(",")))
    if args.no_swr_rev and args.pattern_source != "ec-lii":
        parser.error("--no-swr-rev requires --pattern-source ec-lii")
    if args.lii_lv_cov_eta > 0:
        args.arms = [(a.split(":")[0], float(a.split(":")[1])) for a in args.post_lesion_arms.split(",") if a]
        args.n_cue_fracs = max(1, len([f for f in args.cue_fracs.split(",") if f]))
        # WORKLOG 75: the CA1 -> EC LII STC hook may run (it stops at the cut); the CA1 -> EC LV teacher stays fixed.
        if not (args.stc and args.ec_lv and not args.stc_ec_lv and args.no_mpfc_assoc and args.arms
                and all(a in list("MNSAR") or a[:1] == "D" and a[1:].isdigit() for a, _ in args.arms)
                and args.cov_win_pre and args.cov_win_post
                and args.lesion_at >= args.lii_lv_learn_until > 0 and args.cue_from == args.lesion_at
                and not args.cortical_recall):
            parser.error("--lii-lv-cov-eta requires --stc --ec-lv --no-mpfc-assoc, no --stc-ec-lv, "
                         "--cov-win-pre/--cov-win-post, --post-lesion-arms, --lii-lv-learn-until <= "
                         "--lesion-at == --cue-from, and no --cortical-recall")
        if any(a[0] == "D" and (not 1 <= int(a[1:]) <= args.lii_lv_learn_until // args.n_patterns or args.lii_lv_eltp_tau > 0)
               for a, _ in args.arms):
            parser.error("--post-lesion-arms Dr needs 1 <= r <= the number of sleep rounds and no --lii-lv-eltp-tau")
    args.lii_lv_neuromod = ([float(v) for v in args.lii_lv_neuromod.split(",") if v] if args.lii_lv_neuromod
                            else [1.0] * args.n_patterns)
    if (args.lii_lv_eltp_tau > 0 or args.lii_lv_prp_threshold > 0 or len(args.lii_lv_neuromod) != args.n_patterns
            or any(v != 1.0 for v in args.lii_lv_neuromod)):
        if not (args.lii_lv_cov_eta > 0 and args.lii_lv_eltp_tau > 0 and len(args.lii_lv_neuromod) == args.n_patterns):
            parser.error("--lii-lv-prp-threshold / --lii-lv-neuromod need --lii-lv-cov-eta and --lii-lv-eltp-tau, "
                         "and --lii-lv-neuromod needs one level per pattern")
    if args.sleep_until and not (args.pattern_source == "ec-lii" and args.lii_lv_cov_eta > 0
                                 and args.sleep_until == args.lii_lv_learn_until):
        parser.error("--sleep-until requires --pattern-source ec-lii, --lii-lv-cov-eta and "
                     "--lii-lv-learn-until equal to it")
    if args.sleep_schedule is not None:
        args.sleep_schedule = [int(v) for v in args.sleep_schedule.split(",")]
        if len(args.sleep_schedule) != args.sleep_until or not all(0 <= v < args.n_patterns for v in args.sleep_schedule):
            parser.error("--sleep-schedule needs one pattern number per epoch before --sleep-until")
    if args.cortical_recall and args.homeostasis:
        # run_homeostasis runs after run_cortical_recall and rewrites the cached pre-lesion STC weights
        # (stc.w) onto CA1 -> EC LII, which undoes the lesion (and on CPU NEST the handles may be stale).
        parser.error("--cortical-recall and --homeostasis cannot be combined: the homeostasis "
                     "verification epochs rewrite CA1 -> EC weights after the lesion")
    if args.sleep_ca1_ec_gain != 1.0 and not (args.sleep_until and (args.no_stc_hook or not args.stc)):
        parser.error("--sleep-ca1-ec-gain requires --sleep-until and no STC hook (the hook would overwrite the weights)")
    if args.sleep_ec_lii_rate > 0 and not args.sleep_until:
        parser.error("--sleep-ec-lii-rate requires --sleep-until")
    if args.cue_fracs and args.pattern_source not in ("ec-lii", "both"):
        parser.error("--cue-fracs requires --pattern-source ec-lii or both")
    if args.lv_plant_ratio > 0 and not (args.ec_lv and args.ec_lii):
        parser.error("--lv-plant-ratio requires --ec-lv and --ec-lii")
    if args.lv_plant_ratio > 0 and not args.no_stc_hook:
        parser.error("--lv-plant-ratio requires --no-stc-hook (the CA1 -> EC LV hook would overwrite it)")
    if args.lv_plant_shuffle and args.lv_plant_ratio <= 0:
        parser.error("--lv-plant-shuffle requires --lv-plant-ratio")
    if args.lv_pool_k > 0 and not args.stc_ec_lv:
        parser.error("--lv-pool-k requires --stc-ec-lv (the CA1 -> EC LV hook)")
    if 0 < args.lv_pool_k <= LV_POOL_ACTIVE_K:
        parser.error(f"--lv-pool-k must be larger than the {LV_POOL_ACTIVE_K} active inputs")
    if args.lv_rewire_frac > 0 and args.lv_pool_k <= 0:
        parser.error("--lv-rewire-frac requires --lv-pool-k")
    if args.ec_codes is not None:
        import json as _json
        with open(args.ec_codes, encoding="utf-8") as _f:
            args.ec_codes_data = _json.load(_f)
        if args.pattern_source != "ec-lii" or len(args.ec_codes_data) != args.n_patterns:
            parser.error("--ec-codes needs --pattern-source ec-lii and one code per pattern (--n-patterns)")
    if args.ec_cue_codes is not None:
        import json as _json
        with open(args.ec_cue_codes, encoding="utf-8") as _f:
            args.ec_cue_data = _json.load(_f)
        if args.ec_codes is None or args.lii_lv_cov_eta <= 0 or len(args.ec_cue_data["codes"]) != len(
                args.ec_cue_data["labels"]):
            parser.error("--ec-cue-codes needs --ec-codes, --lii-lv-cov-eta and one label per probe code")
    if args.ec_memories is not None:
        if args.pattern_source not in ("ec-lii", "both"):
            parser.error("--ec-memories requires --pattern-source ec-lii or both")
        import json as _json
        with open(args.ec_memories, encoding="utf-8") as _f:
            args.ec_memories_data = _json.load(_f)
        if args.ec_memories_data["n_slots"] != args.n_patterns:
            parser.error(f"--ec-memories has {args.ec_memories_data['n_slots']} "
                          f"slots, --n-patterns is {args.n_patterns}")
    if args.dg_perforant_stdp and not args.dg:
        parser.error("--dg-perforant-stdp requires --dg")
    if args.dg_perforant_stdp and not args.ec_lii:
        parser.error("--dg-perforant-stdp requires --ec-lii (perforant-path source)")
    if args.schaffer_stdp and args.dg_neurogenesis:
        # WORKLOG §71: new cohorts move the cached CA1-incoming synapses; a re-lookup of all of them every epoch is too
        # slow at 12% (1414 s once), so the combination is not supported.
        parser.error("--schaffer-stdp cannot be combined with --dg-neurogenesis")
    if args.dg_perforant_stdp and not args.dg_neurogenesis:
        parser.error("--dg-perforant-stdp requires --dg-neurogenesis: plasticity "
                      "only applies to neurogenesis cohorts (the original GC "
                      "population's cache is computationally infeasible at MN5 "
                      "scale, see build_dg_neurogenesis_hook), so without "
                      "--dg-neurogenesis there is nothing for it to update")

    run.cfg = build_scale_config(args.scale, args.n_groups)

    run.n_threads = (args.threads
                 if args.threads is not None
                 else int(os.environ.get("OMP_NUM_THREADS", run.cfg["n_threads_default"])))

    run.total_N  = sum(run.cfg[k] for k in _REF_100PCT)
    run.n_groups = run.cfg["n_seq_groups"]



def run_pattern_completion_probe(args, parser, run):
    """--pattern-completion only: a self-contained CA3 probe (intact vs ablated
    recurrence). Writes its own HDF5 and exits the process. Does nothing
    otherwise."""
    if args.pattern_completion:
        try:
            cue_fracs = [float(x) for x in args.pc_cue_fracs.split(",") if x.strip()]
        except ValueError:
            parser.error(f"--pc-cue-fracs must be comma-separated floats, "
                         f"got '{args.pc_cue_fracs}'")
        if len(cue_fracs) + 2 > run.n_groups:
            parser.error(f"--pattern-completion needs n_seq_groups >= "
                         f"{len(cue_fracs)+2} for {len(cue_fracs)} cue fractions "
                         f"(scale {args.scale} gives {run.n_groups}); raise --scale "
                         f"or pass fewer --pc-cue-fracs.")
        print(f"\n{'='*72}")
        print(f"  CA3 PATTERN COMPLETION probe  [{run.cfg['label']}]  "
              f"cue_fracs={cue_fracs}  cue_weight={args.pc_cue_weight}")
        print(f"{'='*72}")
        print(">>> Intact network (sup_local recurrence ON)...")
        intact = run_pattern_completion(run.cfg, run.n_threads, cue_fracs,
                                        ablate=False, cue_weight=args.pc_cue_weight,
                                        **({} if args.seed is None else
                                           dict(seed=args.seed, master_seed=args.seed)))
        print(">>> Ablated control (sup_local = 0)...")
        ablated = run_pattern_completion(run.cfg, run.n_threads, cue_fracs,
                                         ablate=True, cue_weight=args.pc_cue_weight,
                                        **({} if args.seed is None else
                                           dict(seed=args.seed, master_seed=args.seed)))
        print_pattern_completion(intact, ablated)

        if _HDF5_AVAILABLE and _mpi_rank() == 0:
            import h5py, datetime
            run.out_dir = f"replay_output_{args.scale}pct"
            os.makedirs(run.out_dir, exist_ok=True)
            pc_path = args.out_hdf5 or os.path.join(run.out_dir, "pattern_completion.h5")
            with h5py.File(pc_path, "w") as h5:
                h5.attrs["created_utc"] = datetime.datetime.utcnow().isoformat()
                h5.attrs["scale"]       = run.cfg["label"]
                h5.attrs["cue_weight"]  = args.pc_cue_weight
                for name, res in [("intact", intact), ("ablated", ablated)]:
                    g = h5.create_group(name)
                    g.create_dataset("cue_frac",   data=np.array([r["cue_frac"] for r in res], dtype=np.float32))
                    g.create_dataset("completion", data=np.array([r["completion"] for r in res], dtype=np.float32))
                    g.create_dataset("completion_baseline", data=np.array([r["completion_baseline"] for r in res], dtype=np.float32))
                    g.create_dataset("cue_recall", data=np.array([r["cue_recall"] for r in res], dtype=np.float32))
                    g.create_dataset("group",      data=np.array([r["group"] for r in res], dtype=np.int32))
            print(f"\n>>> Saved pattern-completion data -> {pc_path}")
        sys.exit(0)



def build_model(args, run):
    """Create every population and projection, then the plasticity hooks.

    Order matters: the hippocampal core first (build_replay_network), then
    EC LII, DG, EC LV and mPFC, and the hooks last, because NEST connection
    handles become invalid after any later Connect().

    Sets on `run`: net (core populations, SWR windows, pattern schedule),
    ec_module, dg_module, eclv_module, mpfc_module, the hooks (stc_hook,
    schaffer_hook, neurogenesis_hook, mpfc_assoc_hook, mpfc_rec_hook), and the
    timing: SIM_MS (one epoch), n_epochs, total_sim_ms, swr_fwd, swr_rev, t_wall."""
    ec_lii_pct = args.ec_lii_scale if args.ec_lii_scale is not None else args.scale
    N_ec_lii   = _round_to_multiple(
        _REF_CORTEX["N_ec_lii"] * ec_lii_pct / 100.0,
        run.n_groups,
    )

    # DG population sizes (Phase 6.2). Scaled by their own pct, rounded like the
    # cortex so hippocampal maths is untouched when --dg is absent.
    dg_pct = args.dg_scale if args.dg_scale is not None else args.scale
    N_dg = {k: _round_to_multiple(v * dg_pct / 100.0, run.n_groups)
            for k, v in _REF_DG.items()}

    # Total simulation time: either single sim_ms OR n_swr × epoch_ms
    run.SIM_MS       = args.sim_ms if not args.stc else args.epoch_ms
    run.n_epochs     = args.n_swr if args.stc else 1
    run.total_sim_ms = run.SIM_MS * run.n_epochs

    print(f"\n{'='*72}")
    print(f"  Watson et al. 2025 — Bidirectional Replay  [v10: Phase 3 EC-LV + mPFC loop]")
    print(f"  Scale    : {run.cfg['label']}")
    print(f"  CA3_SUP  : {run.cfg['N_ca3_sup']:>10,}  CA3_DEEP : {run.cfg['N_ca3_deep']:>8,}")
    print(f"  CA1_PYR  : {run.cfg['N_ca1_pyr']:>10,}  groups   : {run.n_groups:>8,}  "
          f"(CA3_SUP/group = {run.cfg['N_ca3_sup']//run.n_groups})")
    print(f"  Total N  : {run.total_N:>10,}")
    if args.dg:
        print(f"  DG       : GC={N_dg['N_dg_gc']:>9,}  MC_low={N_dg['N_dg_mc_low']:,}  "
              f"MC_high={N_dg['N_dg_mc_high']:,}  BSK={N_dg['N_dg_basket']:,}  "
              f"({dg_pct}% of rat DG)  [--dg]")
    if args.ec_lii:
        print(f"  EC LII   : {N_ec_lii:>10,}  ({ec_lii_pct}% of 100k ref)  "
              f"K={args.ec_lii_k}  [--ec-lii]")
    if args.stc:
        print(f"  STC hook : ENABLED  n_swr={run.n_epochs}  "
              f"epoch={run.SIM_MS:.0f} ms  total={run.total_sim_ms:.0f} ms  [--stc]  "
              f"PRP_threshold={args.prp_threshold}"
              + ("  [PHASE-5 FALSIFICATION: L-LTP blocked]" if args.prp_threshold > 100 else ""))
    if args.ec_lv:
        print(f"  EC LV    : ENABLED  [Phase 3 — closes hippocampo-cortical loop]")
    if args.mpfc:
        print(f"  mPFC     : ENABLED  [Phase 3 — cortical engram endpoint]")
    print(f"  Threads  : {run.n_threads}  |  Sim: {run.total_sim_ms:.0f} ms")
    print(f"  Connect  : fixed_indegree + pairwise_bernoulli (C++, OpenMP)")
    print(f"{'='*72}\n")

    run.t_wall = time.perf_counter()

    print(">>> Building hippocampal network...")
    run.net = build_replay_network(
        N_ca3_sup      = run.cfg["N_ca3_sup"],
        N_ca3_deep     = run.cfg["N_ca3_deep"],
        N_ca3_int_sup  = run.cfg["N_ca3_int_sup"],
        N_ca3_int_deep = run.cfg["N_ca3_int_deep"],
        N_ca1_pyr      = run.cfg["N_ca1_pyr"],
        N_ca1_basket   = run.cfg["N_ca1_basket"],
        N_ca1_olm      = run.cfg["N_ca1_olm"],
        n_seq_groups   = run.cfg["n_seq_groups"],
        n_threads      = run.n_threads,
        suppress_dg_drive = args.dg,   # real DG mossy fibres replace the proxy
        theta_on       = not args.no_theta,
        ca3_drive_scale = args.ca3_drive_scale,
        swr_bg_gain    = args.swr_bg_gain,
        n_patterns     = args.n_patterns,
        train_pattern  = args.train_pattern,
        random_replay  = args.random_replay,
        replay_sets    = (__import__("json").load(open(args.ca3_replay_sets))["sets"] if args.ca3_replay_sets else None),
        replay_sets_deep = (__import__("json").load(open(args.ca3_replay_sets)).get("sets_deep")
                            if args.ca3_replay_sets and args.ca3_replay_deep else None),
        pattern_source = args.pattern_source,
        swr_rev_on     = not args.no_swr_rev,
        ca3_sleep_epochs = args.sleep_until,
        sleep_schedule   = args.sleep_schedule,
        n_epochs       = run.n_epochs,
        epoch_ms       = run.SIM_MS,
        delay_jitter   = args.delay_jitter,
        delay_jitter_wcomp = args.delay_jitter_wcomp,
        schaffer_k     = args.schaffer_k,
        schaffer_w_scale = args.schaffer_w_scale,
        ca3_rec_scale = args.ca3_rec_scale,
        ca1_ff_scale = args.ca1_ff_scale,
        ca1_ie_scale = args.ca1_ie_scale,
        ca1_ei_k = args.ca1_ei_k,
        ca1_ei_scale = args.ca1_ei_scale,
        schaffer_group_frac = args.schaffer_group_frac,
        **({} if args.seed is None else
           dict(master_seed=args.seed, seed_connect=args.seed)),
    )

    # --- Novel pattern held back until an epoch (--novel-pattern-onset) ---
    # Overwrites net["epoch_pattern"] (NOT build_replay_network's internal
    # copy) so pattern_discrimination() -- which reads net["epoch_pattern"]
    # at call time, after the loop finishes -- groups epochs the same way
    # the actual drive was scheduled. Only touches --pattern-source ec-lii:
    # the last pattern index (n_patterns-1) is held back and never shown
    # before epoch args.novel_pattern_onset, so its first-ever presentation
    # can be compared against the already-familiar earlier patterns at that
    # SAME epoch (an oddball/novelty design, not a temporal-tagging one).
    if args.novel_pattern_onset is not None:
        onset  = args.novel_pattern_onset
        n_pat  = args.n_patterns
        novel_schedule = []
        for ep in range(max(1, run.n_epochs)):
            if ep < onset:
                novel_schedule.append(ep % (n_pat - 1))       # familiar only
            elif ep == onset:
                novel_schedule.append(n_pat - 1)               # novel pattern's debut
            else:
                novel_schedule.append((ep - onset - 1) % n_pat)  # resume full cycle
        run.net["epoch_pattern"] = novel_schedule
        print(f">>> Novel-pattern schedule: pattern {n_pat-1} held back until "
              f"epoch {onset}, then cycling normally: {novel_schedule}")

    # --- Memories from the LLM database (--ec-memories): slot s = pattern s ---
    if args.ec_memories is not None:
        run.net["ec_memories"] = args.ec_memories_data
        for _m in args.ec_memories_data["memories"]:
            print(f">>> EC memory: pattern {_m['slot']} = {_m['text'][:70]}")

    # --- EC LII/III (--ec-lii) ---
    # Built BEFORE the DG so its population can supply the perforant path and
    # close the EC->DG->CA3->CA1->EC loop. EC LII itself only needs CA1, which
    # build_replay_network has already created.
    run.ec_module = None
    # Place fields are drawn here, before build_ec_lii, so the EC LII group
    # labels (ec_lii_group_labels) can follow them in --pattern-source ec-lii.
    # They come from an independent numpy RNG (seed + 13), so drawing them
    # earlier than before does not change their values.
    ec_field_centers = None
    if args.pattern_source in ("ec-lii", "both"):
        _pf_rng = np.random.default_rng(
            (args.seed if args.seed is not None else 42) + 13)
        ec_field_centers = assign_place_fields(N_ec_lii, _pf_rng)
    run.ec_code_gain = None
    if args.ec_codes is not None:
        # WORKLOG 83 (plan task 4, step 4): the drive of pattern p = its code cells (gain 1), not a ring location.
        # The hippocampal index stays: a code cell of p gets the ring position p / n_patterns, so the EC LII group
        # labels, the clustered EC LII -> DG path and the mossy-fibre grouping follow the code; a cell in several
        # codes takes one of them at random (WORKLOG 88); other cells keep their random position.
        _P = max(1, run.net["n_patterns"])
        run.ec_code_gain = np.zeros((_P, N_ec_lii))
        for _p in range(_P):
            _c = np.asarray(args.ec_codes_data[_p], dtype=int)
            if len(_c) == 0:   # WORKLOG 109: a free place, no fact stored yet
                continue
            if _c.min() < 0 or _c.max() >= N_ec_lii:
                raise ValueError(f"--ec-codes: pattern {_p} has a cell outside 0..{N_ec_lii - 1}")
            run.ec_code_gain[_p, _c] = 1.0
        _code_rng = np.random.default_rng((args.seed if args.seed is not None else 42) + 88)
        for _i in np.flatnonzero(run.ec_code_gain.any(0)):
            ec_field_centers[_i] = _code_rng.choice(np.flatnonzero(run.ec_code_gain[:, _i])) / _P
        run.net["ec_codes"] = args.ec_codes_data
        if args.ec_cue_codes is not None:
            run.net["ec_cue_data"] = args.ec_cue_data
        print(f">>> EC LII codes (--ec-codes): {_P} patterns, "
              f"{', '.join(str(len(c)) for c in args.ec_codes_data)} cells; ring drive off")
    if args.ec_lii:
        ec_group_of = ec_lii_group_labels(N_ec_lii, run.net["n_seq_groups"],
                                          max(1, run.net["n_patterns"]),
                                          None if args.ec_group_by_index else ec_field_centers)
        if args.ec_group_by_index:   # WORKLOG 148: predictable wiring that knows nothing of the facts
            print(f">>> EC LII group labels by cell index (i mod {run.net['n_seq_groups']}), not by the fact codes")
        print(">>> Building EC LII/III module...")
        run.ec_module = build_ec_lii(
            ca1_pyr       = run.net["PYR"],
            ca1_spike_rec = run.net["spk_pyr"],
            N_ec_lii      = N_ec_lii,
            K_ca1_ec      = args.ec_lii_k,
            delay_jitter  = args.delay_jitter,
            delay_jitter_wcomp = args.delay_jitter_wcomp,
            ca1_ec_group_frac = args.ca1_ec_group_frac,
            n_groups      = run.net["n_seq_groups"],
            seed_connect  = (args.seed if args.seed is not None else 42),
            ec_group_of   = ec_group_of,
        )

    # --- Pattern drive onto EC LII (--pattern-source ec-lii) ---
    # Only runs with --pattern-source ec-lii (validated above to require
    # --ec-lii). This is the counterpart of the CA3 trigger/scaffold inside
    # build_replay_network, just attached to EC LII instead and issued here
    # because EC LII does not exist until build_ec_lii() has run. CA3 never
    # receives any direct pattern-specific injection in this mode -- see
    # build_replay_network's trigger_on/scaffold_on gating.
    if args.pattern_source in ("ec-lii", "both"):
        print(">>> Wiring encoding-direction place-field drive onto EC LII...")
        n_pat = max(1, run.net["n_patterns"])
        cue_fracs = [float(x) for x in args.cue_fracs.split(",")] if args.cue_fracs else []
        cue_rng = np.random.default_rng((args.seed if args.seed is not None else 42) + 641)
        run.net["cue_on"] = bool(cue_fracs)
        run.net["cue_frac"] = np.ones(max(1, run.n_epochs))
        run.net["cue_mask"] = np.ones((max(1, run.n_epochs), N_ec_lii), dtype=np.uint8)
        run.net["cue_probe"] = np.full(max(1, run.n_epochs), -1, dtype=np.int32)
        for ep in range(max(1, run.n_epochs)):
            mask = None
            pat_idx = (run.net["epoch_pattern"][ep] if ep < len(run.net["epoch_pattern"])
                       else ep % n_pat)
            _gain = None if run.ec_code_gain is None else run.ec_code_gain[pat_idx]
            if args.ec_cue_codes is not None and ep >= args.cue_from:
                # WORKLOG 85: after the cut the cue is a probe code (a question), in turn; full drive, no mask
                _k = (ep - args.cue_from) % len(args.ec_cue_data["codes"])
                _gain = np.zeros(N_ec_lii)
                _gain[np.asarray(args.ec_cue_data["codes"][_k], dtype=int)] = 1.0
                run.net["cue_probe"][ep] = _k
            elif cue_fracs and ep >= args.cue_from:
                # one fraction per cycle of n_pat epochs, fractions in turn
                frac = cue_fracs[(ep - args.cue_from) // n_pat % len(cue_fracs)]
                mask = np.zeros(N_ec_lii)
                mask[cue_rng.choice(N_ec_lii, int(round(frac * N_ec_lii)), replace=False)] = 1
                run.net["cue_frac"][ep], run.net["cue_mask"][ep] = frac, mask
            t0_ep = ep * run.SIM_MS
            pattern_center = pat_idx / n_pat
            f_s, r_s = t0_ep + run.net["swr_fwd"][0], t0_ep + run.net["swr_rev"][0]
            f_dur = run.net["swr_fwd"][1] - run.net["swr_fwd"][0]
            r_dur = run.net["swr_rev"][1] - run.net["swr_rev"][0]
            if ep < args.sleep_until:   # WORKLOG 68: sleep epoch, the CA3 scaffold drives the hippocampus instead
                if args.sleep_ec_lii_rate > 0:   # WORKLOG 70: uniform up-state drive, same rate for every cell
                    for _t0, _d in ([(f_s, f_dur)] if args.no_swr_rev else [(f_s, f_dur), (r_s, r_dur)]):
                        make_place_field_drive(
                            run.ec_module.population, ec_field_centers, pattern_center,
                            args.place_field_sigma, _t0, _d, args.sleep_ec_lii_rate, 0.0,
                            weight=args.ec_pattern_weight)
                continue
            make_place_field_drive(
                run.ec_module.population, ec_field_centers, pattern_center,
                args.place_field_sigma, f_s, f_dur,
                args.ec_pattern_base_rate, args.ec_pattern_peak_rate,
                weight=args.ec_pattern_weight, mask=mask, gain=_gain)
            if args.no_swr_rev:
                continue
            make_place_field_drive(
                run.ec_module.population, ec_field_centers, pattern_center,
                args.place_field_sigma, r_s, r_dur,
                args.ec_pattern_base_rate, args.ec_pattern_peak_rate,
                weight=args.ec_pattern_weight, mask=mask, gain=_gain)
        print(f"    {n_pat} pattern(s) as ring locations, sigma="
              f"{args.place_field_sigma}, base={args.ec_pattern_base_rate} Hz, "
              f"peak={args.ec_pattern_peak_rate} Hz  ** "
              + ("CA3 ALSO gets the direct trigger/scaffold (both) **"
                 if args.pattern_source == "both" else
                 "CA3 gets no direct injection in this mode **"))

    # --- Direct EC LII -> CA3 perforant path (--ec-ca3-k, RESULTS.md §30) ---
    # Biology: EC layer II projects to DG AND directly to CA3 (~3,600 inputs per
    # rat CA3 cell vs ~12,000 recurrent and ~46 mossy; Treves & Rolls 1992,
    # Rolls 2007), and is proposed to carry the recall cue. Absent from the
    # model until now. Off unless --ec-ca3-k > 0, so older builds are unchanged.
    if run.ec_module is not None and args.ec_ca3_k > 0:
        G_ = run.net["n_seq_groups"]
        for _tgt, _gs, _name, _off in [(run.net["CA3_SUP"], len(run.net["ca3_sup_groups"][0]), "SUP", 29),
                                       (run.net["CA3_DEEP"], len(run.net["ca3_deep_groups"][0]), "DEEP", 31)]:
            _K = min(args.ec_ca3_k, N_ec_lii)
            t_c = time.perf_counter()
            if args.ec_ca3_group_frac > 0:
                grouped_fixed_connect(
                    run.ec_module.population, _tgt, _K, args.ec_ca3_w, args.ec_ca3_delay,
                    G_, args.ec_ca3_group_frac, w_cv=0.0, compensate=False,
                    seed=(args.seed if args.seed is not None else 42) + _off,
                    pre_group_of=run.ec_module.group_of,
                    post_group_of=np.minimum(np.arange(len(_tgt)) // _gs, G_ - 1))
            else:
                sim.Connect(run.ec_module.population, _tgt,
                             conn_spec={"rule": "fixed_indegree", "indegree": _K},
                             syn_spec={"synapse_model": "static_synapse",
                                       "weight": float(args.ec_ca3_w),
                                       "delay": float(args.ec_ca3_delay)})
            print(f"    EC LII -> CA3 {_name}: K={_K} w={args.ec_ca3_w} "
                  f"delay={args.ec_ca3_delay} ms group_frac={args.ec_ca3_group_frac} "
                  f"({len(_tgt) * _K:,} synapses, {time.perf_counter() - t_c:.1f}s)")


    # --- Dentate gyrus (--dg) ---
    run.dg_module = None
    if args.dg:
        print(">>> Building dentate gyrus module (Phase 6.2)...")
        run.dg_module = build_dg_module(
            ca3_sup   = run.net["CA3_SUP"],
            ca3_deep  = run.net["CA3_DEEP"],
            N_gc      = N_dg["N_dg_gc"],
            N_mc_low  = N_dg["N_dg_mc_low"],
            N_mc_high = N_dg["N_dg_mc_high"],
            N_basket  = N_dg["N_dg_basket"],
            ec_lii    = (run.ec_module.population
                         if (run.ec_module is not None and not args.no_ec_dg_loop)
                         else None),
            w_ec_dg      = args.w_ec_dg,
            w_ec_dg_basket = args.w_ec_dg_basket,
            pp_residual  = args.pp_residual,
            delay_jitter = args.dg_delay_jitter,
            w_cv         = args.w_cv,
            ec_field_centers    = ec_field_centers,
            dg_ec_cluster_sigma = args.dg_ec_cluster_sigma,
            mf_group_frac = args.mf_group_frac,
            **({} if args.w_mf_sup is None else {"w_mf_ca3_sup": args.w_mf_sup}),
            n_seq_groups  = run.net["n_seq_groups"],
            n_patterns    = max(1, run.net["n_patterns"]),
            # follows --seed, so the granule-cell heterogeneity differs between seeds
            seed_connect = (args.seed if args.seed is not None else 42),
        )

    # --- DG neurogenesis (--dg-neurogenesis) ---
    # --dg-perforant-stdp requires --dg-neurogenesis (validated above): Phase
    # 10 plasticity only ever applies to neurogenesis cohorts, so the hook is
    # only needed when neurogenesis itself is on.
    run.neurogenesis_hook = None
    if args.dg_neurogenesis:
        print(">>> Initialising DG neurogenesis hook (Phase 8) / "
              "perforant-path plasticity (Phase 10)...")
        run.neurogenesis_hook = build_dg_neurogenesis_hook(
            run.dg_module, run.ec_module.population, run.net["CA3_SUP"], run.net["CA3_DEEP"],
            maturation_epochs = args.neurogenesis_maturation_epochs,
            young_ie          = args.neurogenesis_young_ie,
            young_inhib_scale = args.neurogenesis_young_inhib_scale,
            young_pp_scale    = args.neurogenesis_young_pp_scale,
            w_ec_dg           = args.w_ec_dg,
            **({} if args.seed is None else dict(seed=args.seed)),
        )

    # --- EC LV and mPFC (--ec-lv, --mpfc) ---
    # Built BEFORE the plasticity hooks: nest.GetConnections() descriptors are
    # invalidated by any later Connect().
    run.eclv_module  = None
    run.mpfc_module  = None
    if args.ec_lv and run.ec_module is not None:
        print(">>> Building EC Layer V module (Phase 3)...")
        run.eclv_module = build_ec_lv(
            ca1_pyr    = run.net["PYR"],
            ec_lii_pop = run.ec_module.population,
            ca3_sup    = run.net["CA3_SUP"],
            delay_jitter = args.delay_jitter,
            delay_jitter_wcomp = args.delay_jitter_wcomp,
            group_frac = args.cortex_group_frac,
            n_groups   = run.net["n_seq_groups"],
            seed_connect = (args.seed if args.seed is not None else 42),
            lii_group_of = run.ec_module.group_of,
            ie_shift   = args.ec_lv_ie_shift,
            lii_random = args.lii_lv_cov_eta > 0,
            **({} if args.w_ca1_lv is None else {"w_ca1_lv": args.w_ca1_lv}),
            **({} if args.w_lv_ca3 is None else {"w_lv_ca3": args.w_lv_ca3}),
            **({} if args.w_eclii_lv is None else {"w_eclii_lv": args.w_eclii_lv}),
            **({} if args.eclii_lv_k is None else {"K_eclii_lv": args.eclii_lv_k}),
            **({} if args.lv_pool_k <= 0 else {"K_ca1_lv": args.lv_pool_k}),
        )
        if args.mpfc:
            print(">>> Building mPFC module (Phase 3)...")
            run.mpfc_module = build_mpfc(
                ec_lv_pop = run.eclv_module.population,
                lateral_inhibition = not args.no_mpfc_lateral_inh,
                recurrent = args.cortical_recall,
                K_rec = args.mpfc_k_rec,
                w_rec = args.mpfc_w_rec,
                delay_jitter = args.delay_jitter,
                delay_jitter_wcomp = args.delay_jitter_wcomp,
                group_frac = args.cortex_group_frac,
                n_groups   = run.net["n_seq_groups"],
                seed_connect = (args.seed if args.seed is not None else 42),
                w_eclv_mpfc = args.w_eclv_mpfc,
                N_mpfc = args.n_mpfc,
                w_mpfc_ei = args.mpfc_w_ei,
            )

    if args.ec_lii_ff_inhib is not None and run.ec_module is not None:
        build_ff_inhibition(run.ec_module, run.net["PYR"], args.ec_lii_ff_inhib,
                            seed=(args.seed if args.seed is not None else 42) + 91)
    if args.ec_lv_ff_inhib is not None and run.eclv_module is not None:
        build_ff_inhibition(run.eclv_module, run.net["PYR"], args.ec_lv_ff_inhib,
                            seed=(args.seed if args.seed is not None else 42) + 92, label="EC LV")

    if args.lv_plant_ratio > 0:
        plant_lv_weights(run.net["PYR"], run.eclv_module.population, run.net["n_seq_groups"],
                         run.net["n_patterns"], args.lv_plant_ratio, args.lv_plant_shuffle,
                         seed=(args.seed if args.seed is not None else 42))

    # --- Plasticity hooks: only after ALL populations are wired ---
    # Schaffer collateral STDP (--schaffer-stdp). Built here, after every Connect: built earlier (before WORKLOG §71) its
    # cached CA1-incoming handles went stale on CPU NEST (1% of targets matched, analysis/check_hooks.py).
    if run.net.get("deferred_sleep_drive"):   # WORKLOG 147: the sleep drive of --ca3-replay-sets, after every module
        _d = run.net["replay_drive"]
        for _grp, _f_s, _r_s in run.net["deferred_sleep_drive"]:
            if args.ca3_replay_volley:   # one short synchronous volley on the whole set, like the wake first wave
                _vd, _vr, _vw = (float(v) for v in args.ca3_replay_volley.split(","))
                make_staggered_replay_drive([sorted(int(i) for g in _grp for i in g)], _f_s, direction="forward",
                                            inter_step_ms=0.0, drive_rate=_vr, drive_dur_ms=_vd, weight=_vw)
                continue
            if _d["trigger_on"]:
                make_replay_trigger(_grp[0], _f_s, trigger_dur_ms=_d["trigger_dur_ms"],
                                    trigger_rate=_d["trigger_rate"], weight=_d["trigger_weight"])
                if _d["swr_rev_on"]:
                    make_replay_trigger(_grp[-1], _r_s, trigger_dur_ms=_d["trigger_dur_ms"],
                                        trigger_rate=_d["trigger_rate"], weight=_d["trigger_weight"])
            if _d["scaffold_on"]:
                make_staggered_replay_drive(_grp, _f_s, direction="forward", inter_step_ms=_d["scaffold_step_ms"],
                                            drive_rate=_d["scaffold_rate"], drive_dur_ms=_d["scaffold_dur_ms"],
                                            weight=_d["scaffold_weight"])
                if _d["swr_rev_on"]:
                    make_staggered_replay_drive(_grp, _r_s, direction="reverse", inter_step_ms=_d["scaffold_step_ms"],
                                                drive_rate=_d["scaffold_rate"], drive_dur_ms=_d["scaffold_dur_ms"],
                                                weight=_d["scaffold_weight"])
        print(f"  [WORKLOG 147] sleep drive of the replay sets created after the model: {len(run.net['deferred_sleep_drive'])} epochs")
    run.schaffer_hook = None
    if args.schaffer_stdp:
        run.schaffer_hook = build_schaffer_stdp_hook(run.net)
    run.stc_hook = None
    if args.stc and run.ec_module is not None and not args.no_stc_hook:
        print(">>> Initialising STC hook (Phase 2)...")
        run.stc_hook = build_stc_hook(run.ec_module)
    run.stc_lv_hook = run.stc_lv_mod = None
    if args.stc_ec_lv and run.stc_hook is not None and run.eclv_module is not None:
        # same hook on CA1 -> EC LV: a view with the fields build/run_stc_hook read
        print(">>> Initialising STC hook on CA1 -> EC LV (--stc-ec-lv)...")
        run.stc_lv_mod = types.SimpleNamespace(
            pre_nc=run.net["PYR"], population=run.eclv_module.population,
            N=run.eclv_module.N, spike_rec=run.eclv_module.spike_rec,
            ca1_spike_rec=run.ec_module.ca1_spike_rec)
        run.stc_lv_hook = build_stc_hook(run.stc_lv_mod)
        if args.lv_pool_k > 0:
            init_lv_pool(run.stc_lv_hook, run.eclv_module.N, LV_POOL_ACTIVE_K,
                         seed=(args.seed if args.seed is not None else 42))
        run.stc_lv_w0 = run.stc_lv_hook.w.copy()
        run.stc_lv_hook.norm_sum0 = np.bincount(
            run.stc_lv_hook.post_idx, weights=run.stc_lv_w0, minlength=run.eclv_module.N)

    if args.ca1_ec_weights:   # WORKLOG 147: CA1 -> EC LII weights from the wake run
        _z = np.load(args.ca1_ec_weights)
        _c, _s, _t, _w = get_conns_between(run.net["PYR"], run.ec_module.population)
        _s = np.asarray(_s, np.int64) - int(run.net["PYR"].tolist()[0])
        _t = np.asarray(_t, np.int64) - int(run.ec_module.population.tolist()[0])
        _on, _of = np.lexsort((_t, _s)), np.lexsort((_z["post_off"], _z["pre_off"]))
        if not (len(_s) == len(_z["pre_off"]) and np.array_equal(_s[_on], _z["pre_off"][_of])
                and np.array_equal(_t[_on], _z["post_off"][_of])):
            raise RuntimeError("--ca1-ec-weights: the CA1 -> EC LII synapses differ from the wake run")
        _new = np.empty(len(_s)); _new[_on] = np.asarray(_z["w"], float)[_of]
        if args.ca1_ec_weights_norm:
            _new *= float(np.mean(_w)) / float(_new.mean())
        sim.SetStatus(_c, "weight", _new.tolist())
        _back = np.asarray(get_conns_between(run.net["PYR"], run.ec_module.population)[3], float)
        if not np.allclose(np.sort(_back), np.sort(_new), atol=1e-4):
            raise RuntimeError("--ca1-ec-weights: weights did not take effect")
        print(f"  [WORKLOG 147] CA1 -> EC LII: {len(_new):,} learned weights set from {args.ca1_ec_weights} "
              f"(mean {_new.mean():.4f}, build mean {np.mean(_w):.4f})")
    run.ca1_ec_hook = None
    if args.ca1_ec_cov_eta > 0:   # WORKLOG 146
        print(">>> Initialising CA1 -> EC LII covariance learning (WORKLOG 146)...")
        run.ca1_ec_hook = run.net["ca1_ec_cov"] = build_stc_hook(run.ec_module)
        run.ca1_ec_hook.w0 = run.ca1_ec_hook.w.copy()
        if args.ca1_ec_cov_start != 1.0:
            run.ca1_ec_hook.w = (run.ca1_ec_hook.w * args.ca1_ec_cov_start).astype(run.ca1_ec_hook.w.dtype)
            sim.SetStatus(run.ca1_ec_hook.conns, "weight", run.ca1_ec_hook.w.tolist())
            print(f"    [CA1->EC cov] weights start at x{args.ca1_ec_cov_start} of the build weight")
        run.ca1_ec_hook.attrs = dict(eta=args.ca1_ec_cov_eta, until=args.ca1_ec_cov_until, start=args.ca1_ec_cov_start,
                                     win_pre=args.ca1_ec_cov_win_pre, win_post=args.ca1_ec_cov_win_post)
    run.lii_lv_hook = None
    if args.lii_lv_cov_eta > 0:
        run.lii_lv_hook = run.net["lii_lv"] = LIILVHook(run.ec_module, run.eclv_module)
        run.lii_lv_hook.arm_of_epoch = []
        run.lii_lv_hook.dose_at = {int(a[1:]) * args.n_patterns: a for a, _ in args.arms if a[0] == "D"}
        if args.lii_lv_eltp_tau > 0:   # WORKLOG 81
            run.lii_lv_hook.setup_stc(args.lii_lv_eltp_tau, args.lii_lv_prp_threshold, args.lii_lv_neuromod)
        run.net["lii_lv_attrs"] = dict(arms=",".join(f"{a}:{w}" for a, w in args.arms),
                                       lesion_at=args.lesion_at, learn_until=args.lii_lv_learn_until,
                                       win_pre=args.cov_win_pre, win_post=args.cov_win_post,
                                       eta=args.lii_lv_cov_eta, swr_rev=not args.no_swr_rev,
                                       sleep_until=args.sleep_until,
                                       sleep_ec_lii_rate=args.sleep_ec_lii_rate,
                                       sleep_ca1_ec_gain=args.sleep_ca1_ec_gain,
                                       eltp_tau=args.lii_lv_eltp_tau, prp_threshold=args.lii_lv_prp_threshold,
                                       neuromod=",".join(str(v) for v in args.lii_lv_neuromod))
        print(f">>> EC LII -> EC LV: {len(run.lii_lv_hook.pre):,} silent plastic synapses")

    run.mpfc_assoc_hook = None
    run.mpfc_rec_hook   = None
    if run.mpfc_module is not None and run.eclv_module is not None and not args.no_mpfc_assoc:
        print(">>> Initialising mPFC association hook...")
        run.mpfc_assoc_hook = build_mpfc_assoc_hook(run.mpfc_module, run.eclv_module)
        if args.cortical_recall:
            # the recurrent collaterals are what a hippocampus-independent
            # memory is actually stored in, so they must learn too
            run.mpfc_rec_hook = build_mpfc_recurrent_hook(run.mpfc_module)
            if args.save_epoch_weights:
                # weights before any learning (epoch_weights/mpfc_rec_pre)
                run.net["epoch_weights_pre"] = {
                    "mpfc_rec_pre": np.asarray(run.mpfc_rec_hook.w, np.float32).copy()}



def run_consolidation(args, run):
    """The "sleep": n_epochs epochs of SWR replay. After each epoch the plasticity
    hooks update weights from the spikes inside the two SWR windows (forward and
    reverse): STC on CA1 -> EC, EC LV -> mPFC and mPFC -> mPFC Hebbian learning,
    and the optional DG and Schaffer rules."""
    run.swr_fwd = run.net["swr_fwd"]
    run.swr_rev = run.net["swr_rev"]

    print(f"\n>>> Simulating {run.n_epochs} epoch(s) × {run.SIM_MS:.0f} ms "
          f"= {run.total_sim_ms:.0f} ms total...")
    t_sim = time.perf_counter()

    dg_residual_rng = (np.random.default_rng((args.seed if args.seed is not None else 42) + 61)
                        if run.dg_module is not None else None)
    if args.noise_seed is not None:
        sim.SetKernelStatus({"rng_seed": args.noise_seed})
    for epoch in range(run.n_epochs):
        epoch_t0 = epoch * run.SIM_MS
        if run.lii_lv_hook is not None:
            # WORKLOG 67: cut CA1 -> cortex at --lesion-at, then test the arms in turn
            _arm = -1
            if epoch >= args.lesion_at:
                if epoch == args.lesion_at:
                    lesion_hippocampus(run.net, run.ec_module, run.eclv_module)
                    if args.lii_lv_eltp_tau > 0:   # WORKLOG 81: E-LTP decays from the last learning event to the cut
                        run.lii_lv_hook.decay_to(epoch_t0)
                _cyc = (epoch - args.lesion_at) // run.net["n_patterns"]
                _arm = _cyc // args.n_cue_fracs % len(args.arms)
                if args.ec_cue_codes is not None:   # WORKLOG 85: every probe once per arm, arms in turn
                    _arm = (epoch - args.lesion_at) // len(args.ec_cue_data["codes"]) % len(args.arms)
                run.lii_lv_hook.set_arm(*args.arms[_arm], seed=args.seed if args.seed is not None else 42)
            run.lii_lv_hook.arm_of_epoch.append(_arm)
        if run.dg_module is not None:
            # new per-cell residual rates every epoch (a fixed draw defeats
            # DG pattern separation; see run_dg_residual_refresh_hook)
            run_dg_residual_refresh_hook(run.dg_module, dg_residual_rng)
        if run.neurogenesis_hook is not None and args.dg_neurogenesis:
            run_dg_neurogenesis_hook(run.neurogenesis_hook, run.dg_module, epoch,
                                     args.neurogenesis_rate)
            refresh_hook_conns(run)   # WORKLOG §71: the new cohort's Connect calls move cached synapses
        if args.sleep_ca1_ec_gain != 1.0 and epoch in (0, args.sleep_until):
            # WORKLOG 74: CA1 -> EC LII x gain during sleep epochs (low acetylcholine), back to the build weights after.
            # Fresh lookup each time (WORKLOG §71); the second lookup must list the same synapses in the same order.
            _c, _s, _t, _w = get_conns_between(run.net["PYR"], run.ec_module.population)
            if epoch == 0:
                run.sleep_gain_ref = (np.asarray(_s), np.asarray(_t), np.asarray(_w, dtype=float))
                sim.SetStatus(_c, "weight", (run.sleep_gain_ref[2] * args.sleep_ca1_ec_gain).tolist())
            else:
                # The lookup order can differ from epoch 0 (seen in the §74 pilot), so match each synapse by
                # (source, target, current weight = build weight x gain) and stop if any synapse does not match.
                _s0, _t0, _w0 = run.sleep_gain_ref
                _s, _t, _w = np.asarray(_s), np.asarray(_t), np.asarray(_w, dtype=float)
                _wg = _w0 * args.sleep_ca1_ec_gain
                _on, _or = np.lexsort((_w, _t, _s)), np.lexsort((_wg, _t0, _s0))
                if not (len(_s) == len(_s0) and np.array_equal(_s[_on], _s0[_or])
                        and np.array_equal(_t[_on], _t0[_or]) and np.allclose(_w[_on], _wg[_or], rtol=1e-9)):
                    raise RuntimeError("--sleep-ca1-ec-gain: CA1 -> EC LII synapses do not match the epoch-0 set")
                _new = np.empty_like(_w)
                _new[_on] = _w0[_or]
                _pos = np.empty_like(_on)
                _pos[_on] = _or   # lookup position now -> lookup position at epoch 0
                print(f"    [sleep gain] {int((_pos != np.arange(len(_pos))).sum()):,} synapses at a new lookup position")
                sim.SetStatus(_c, "weight", _new.tolist())
            print(f"    [sleep gain] epoch {epoch}: CA1 -> EC LII x "
                  f"{args.sleep_ca1_ec_gain if epoch == 0 else 1.0} on {len(_s):,} synapses")
        sim.Simulate(run.SIM_MS)

        if run.ca1_ec_hook is not None and epoch < args.ca1_ec_cov_until:   # WORKLOG 146
            _t0 = epoch_t0 + run.swr_fwd[0]
            run_cov_hook(run.ca1_ec_hook, run.ec_module, _t0, _t0, eta=args.ca1_ec_cov_eta, center=True,
                         win_pre=args.ca1_ec_cov_win_pre, win_post=args.ca1_ec_cov_win_post)
            _h = run.ca1_ec_hook
            print(f"    [CA1->EC cov] epoch {epoch}: w/w_init mean {_h.w.mean() / _h.w_init:.3f}, "
                  f"at floor {(_h.w <= 0.1 * _h.w_init + 1e-9).mean():.3f}, at ceiling {(_h.w >= 1.5 * _h.w_init - 1e-9).mean():.3f}")
        if run.lii_lv_hook is not None and epoch < args.lii_lv_learn_until:
            run.lii_lv_hook.learn(epoch_t0 + run.swr_fwd[0], args.cov_win_pre, args.cov_win_post,
                                  args.lii_lv_cov_eta, pattern=run.net["epoch_pattern"][epoch])

        # DG perforant-path Hebbian learning (--dg-perforant-stdp): only the
        # neurogenesis cohorts learn, young ones faster.
        if run.neurogenesis_hook is not None and args.dg_perforant_stdp:
            for _ws, _we in ((run.swr_fwd[0], run.swr_fwd[1]), (run.swr_rev[0], run.swr_rev[1])):
                run_dg_perforant_plasticity_hook(
                    run.neurogenesis_hook, run.dg_module, run.ec_module,
                    t_swr_start=epoch_t0 + _ws, t_swr_end=epoch_t0 + _we,
                    epoch=epoch,
                    A_assoc=args.dg_assoc_a, A_hetero=args.dg_assoc_a_hetero,
                    w_max=args.dg_assoc_w_max, w_min=args.dg_assoc_w_min,
                )

        if run.stc_hook is not None and not (run.lii_lv_hook is not None and epoch >= args.lesion_at):
            # WORKLOG 75: no STC update after the cut (it would write the learned weights back onto CA1 -> EC LII)
            current_t = epoch_t0 + run.SIM_MS
            run_stc_hook(
                run.stc_hook, run.ec_module,
                t_swr_start   = epoch_t0 + run.swr_fwd[0],
                t_swr_end     = epoch_t0 + run.swr_fwd[1],
                current_t_ms  = current_t,
                PRP_threshold = args.prp_threshold,
                ltp_tag_only  = args.stc_ltp_tag_only,
                capture_factor = args.stc_capture_factor,
                w_max_rel     = args.stc_w_max_rel,
                eltp_tau_ms   = args.stc_eltp_tau,
                struct_rel    = args.stc_struct_rel,
            )
            run_stc_hook(
                run.stc_hook, run.ec_module,
                t_swr_start   = epoch_t0 + run.swr_rev[0],
                t_swr_end     = epoch_t0 + run.swr_rev[1],
                current_t_ms  = current_t,
                PRP_threshold = args.prp_threshold,
                ltp_tag_only  = args.stc_ltp_tag_only,
                capture_factor = args.stc_capture_factor,
                w_max_rel     = args.stc_w_max_rel,
                eltp_tau_ms   = args.stc_eltp_tau,
                struct_rel    = args.stc_struct_rel,
            )

        if run.stc_lv_hook is not None and args.lv_pool_k > 0:
            # WORKLOG 54: with a synapse pool, rewiring is the only CA1 -> EC LV plasticity
            if args.lv_rewire_frac > 0:
                run_rewire_hook(run.stc_lv_hook, run.stc_lv_mod,
                                [(epoch_t0 + run.swr_fwd[0], epoch_t0 + run.swr_fwd[1]),
                                 (epoch_t0 + run.swr_rev[0], epoch_t0 + run.swr_rev[1])],
                                frac=args.lv_rewire_frac)
        elif run.stc_lv_hook is not None and args.lv_cov_eta > 0:
            for _ws, _we in ((run.swr_fwd[0], run.swr_fwd[1]), (run.swr_rev[0], run.swr_rev[1])):
                run_cov_hook(run.stc_lv_hook, run.stc_lv_mod, epoch_t0 + _ws, epoch_t0 + _we,
                             eta=args.lv_cov_eta, w_max_rel=args.stc_w_max_rel,
                             center=args.lv_cov_center, win_pre=args.cov_win_pre,
                             win_post=args.cov_win_post)
        elif run.stc_lv_hook is not None:
            for _ws, _we in ((run.swr_fwd[0], run.swr_fwd[1]), (run.swr_rev[0], run.swr_rev[1])):
                run_stc_hook(
                    run.stc_lv_hook, run.stc_lv_mod,
                    t_swr_start   = epoch_t0 + _ws,
                    t_swr_end     = epoch_t0 + _we,
                    current_t_ms  = epoch_t0 + run.SIM_MS,
                    PRP_threshold = args.prp_threshold,
                    ltp_tag_only  = args.stc_ltp_tag_only,
                    capture_factor = args.stc_capture_factor,
                    w_max_rel     = args.stc_w_max_rel,
                    norm_post     = args.stc_lv_norm,
                    capture_topk  = args.stc_lv_topk,
                )

        if run.schaffer_hook is not None:
            for _ws, _we in ((run.swr_fwd[0], run.swr_fwd[1]), (run.swr_rev[0], run.swr_rev[1])):
                run_schaffer_stdp_hook(run.schaffer_hook, run.net,
                                       epoch_t0 + _ws, epoch_t0 + _we)

        if run.mpfc_rec_hook is not None:
            for _ws, _we in ((run.swr_fwd[0], run.swr_fwd[1]), (run.swr_rev[0], run.swr_rev[1])):
                run_mpfc_assoc_hook(run.mpfc_rec_hook, run.mpfc_module, run.mpfc_module,
                                    t_swr_start=epoch_t0 + _ws,
                                    t_swr_end=epoch_t0 + _we,
                                    A_assoc=args.mpfc_rec_a,
                                    A_hetero=args.mpfc_rec_a / 5.0,
                                    w_max=args.mpfc_rec_wmax,
                                    keep_strong=args.hebb_keep_strong)

        # Cortical association build-up: same two SWR windows, EC LV -> mPFC
        if run.mpfc_assoc_hook is not None and args.mpfc_cov_eta > 0:
            for _ws, _we in ((run.swr_fwd[0], run.swr_fwd[1]), (run.swr_rev[0], run.swr_rev[1])):
                run_mpfc_cov_hook(run.mpfc_assoc_hook, run.eclv_module, run.mpfc_module,
                                  epoch_t0 + _ws, epoch_t0 + _we, eta=args.mpfc_cov_eta,
                                  center=args.mpfc_cov_center)
        elif run.mpfc_assoc_hook is not None:
            for _ws, _we in ((run.swr_fwd[0], run.swr_fwd[1]), (run.swr_rev[0], run.swr_rev[1])):
                run_mpfc_assoc_hook(
                    run.mpfc_assoc_hook, run.eclv_module, run.mpfc_module,
                    t_swr_start = epoch_t0 + _ws,
                    t_swr_end   = epoch_t0 + _we,
                    keep_strong = args.hebb_keep_strong,
                )

        if args.save_epoch_weights:
            _ew = run.net.setdefault("epoch_weights", {"mpfc_rec": [], "eclv_mpfc": []})
            if run.mpfc_rec_hook is not None:
                _ew["mpfc_rec"].append(np.asarray(run.mpfc_rec_hook.w, np.float32).copy())
            if run.mpfc_assoc_hook is not None:
                _ew["eclv_mpfc"].append(np.asarray(run.mpfc_assoc_hook.w, np.float32).copy())
            if run.lii_lv_hook is not None and epoch < args.lii_lv_learn_until:   # plan task 7.1: EC LII -> EC LV, M arm
                _ew.setdefault("lii_lv_M", []).append(np.asarray(run.lii_lv_hook.M.w, np.float32).copy())

        if run.n_epochs > 1:
            print(f"    Epoch {epoch+1}/{run.n_epochs} done "
                  f"({time.perf_counter()-t_sim:.1f}s elapsed)")

    print(f"    Total simulation done in {time.perf_counter()-t_sim:.1f}s")



def run_cortical_recall(args, run):
    """--cortical-recall only: the remote-memory test.

    1. The cortical assembly = mPFC cells active during replay.
    2. Lesion: CA1 -> cortex weights are zeroed.
    3. mPFC is held near threshold by a subthreshold Poisson drive.
    4. A partial cue (--cr-cue-frac) of the assembly; completion is scored.
    5. Gate G2 (n_patterns > 1): does a cue of pattern p reactivate p's assembly
       more than the others?"""
    if args.cortical_recall and run.mpfc_module is not None:
        print(f"\n{'='*72}")
        print("CORTICAL RECALL AFTER HIPPOCAMPAL LESION (Test 3)")
        print(f"{'='*72}")
        _t_all = run.total_sim_ms

        # 1. the cortical assembly = mPFC cells the consolidated pattern drives
        _ev = sim.GetStatus(run.mpfc_module.spike_rec, "events")[0]
        _t, _s = np.asarray(_ev["times"]), np.asarray(_ev["senders"])
        _m = np.zeros(len(_t), dtype=bool)
        for _e in range(run.n_epochs):
            _o = _e * run.SIM_MS
            _m |= (((_t >= _o + run.swr_fwd[0]) & (_t <= _o + run.swr_fwd[1])) |
                   ((_t >= _o + run.swr_rev[0]) & (_t <= _o + run.swr_rev[1])))
        _assembly = np.unique(_s[_m])
        print(f"  cortical assembly: {len(_assembly)}/{run.mpfc_module.N} mPFC cells "
              f"active during replay")
        if len(_assembly) < 8:
            print("  [SKIP] assembly too small to cue and score")
        else:
            # 2. lesion: hippocampal output to cortex is severed
            lesion_hippocampus(run.net, run.ec_module, run.eclv_module, stc=run.stc_hook,
                               mpfc_module=run.mpfc_module if args.lesion_eclv_mpfc else None)
            # 3. tonic priming. After the lesion mPFC has NO input at all -- EC
            # LV is silent, so the only remaining excitation is the recurrent
            # collaterals, which cannot start from nothing. The CA3 completion
            # probe needed exactly this (a sharp-wave-like depolarised state)
            # before it could complete anything; without it the recall test
            # measures whether cortex can self-ignite from silence, which no
            # memory would pass. Subthreshold on its own -- it holds cells near
            # threshold, it does not fire them (verified by the pre-cue
            # baseline, which must stay ~0).
            if args.cr_prime_rate > 0:
                _pg = sim.Create("poisson_generator", run.mpfc_module.N,
                                  params={"rate": float(args.cr_prime_rate)})
                sim.Connect(_pg, run.mpfc_module.population, conn_spec="one_to_one",
                             syn_spec={"weight": float(args.cr_prime_weight),
                                       "delay": 1.0})
                print(f"  [prime] mPFC tonic drive {args.cr_prime_rate:.0f} Hz "
                      f"@ w={args.cr_prime_weight} (subthreshold; baseline check below)")
            # 3. partial cue, well clear of the last replay
            _cue_t = _t_all + 200.0
            _cued, _un = cortical_recall_probe(
                run.mpfc_module, _assembly, args.cr_cue_frac, _cue_t,
                rng=np.random.default_rng(7))
            sim.Simulate(500.0)
            _ev2 = sim.GetStatus(run.mpfc_module.spike_rec, "events")[0]
            _t2, _s2 = np.asarray(_ev2["times"]), np.asarray(_ev2["senders"])
            _r = completion_index(_t2, _s2, _cued, _un, _cue_t, _cue_t + 80.0)
            # baseline: an equal window BEFORE the cue, post-lesion, no stimulus
            _b = completion_index(_t2, _s2, _cued, _un, _t_all + 100.0, _t_all + 180.0)
            print(f"  cue {args.cr_cue_frac*100:.0f}% of assembly "
                  f"({_r['n_cued']} cued, {_r['n_uncued']} to recover)")
            print(f"  cue_recall      {_r['cue_recall']:.3f}   (sanity: cued cells did fire)")
            print(f"  COMPLETION      {_r['completion']:.3f}")
            print(f"  pre-cue baseline{_b['completion']:8.3f}   "
                  f"(post-lesion spontaneous)")
            _net_c = _r['completion'] - _b['completion']
            print(f"  completion above baseline = {_net_c:+.3f}")
            if _net_c > 0.25:
                print("  [OK] cortex reactivates the pattern WITHOUT the hippocampus")
                print("       -> the memory has become hippocampus-independent.")
            else:
                print("  [FLAG] no cortical recall above baseline: the trace exists in")
                print("         weights but cannot reconstruct the pattern on its own.")

            # 4. Gate G2: pattern-specific recall (RESULTS.md SS33). Only
            # meaningful with more than one pattern.
            if run.net["n_patterns"] > 1:
                _g2 = pattern_recall_specificity(
                    run.mpfc_module, run.net["epoch_pattern"], run.n_epochs, run.SIM_MS,
                    [run.swr_fwd, run.swr_rev],
                    t_start=float(sim.GetKernelStatus("biological_time")) + 300.0,
                    n_patterns=run.net["n_patterns"], cue_frac=args.cr_cue_frac,
                    trials_per_pattern=args.g2_trials, iti_ms=args.g2_iti,
                    fixed_cue=args.g2_fixed_cue, plant_dw=args.plant_trace,
                    assemblies_from=args.g2_assemblies_from)
                run.net["g2_recall"] = _g2
                print(f"\n  --- G2: pattern-specific cortical recall after the lesion ---")
                if not _g2["ok"]:
                    print(f"  [SKIP] {_g2['reason']}")
                else:
                    print(f"  assemblies: {run.net['n_patterns']} x {_g2['assembly_size']} mPFC cells "
                          f"(functional, from the consolidation run)")
                    print(f"  cue {args.cr_cue_frac*100:.0f}% of one assembly per trial, "
                          f"{len(_g2['order'])} trials; cue_recall {_g2['cue_recall'].mean():.2f}")
                    for _q in range(run.net["n_patterns"]):
                        _k = _g2["order"] == _q
                        _row = _g2["responses"][_k].mean(0)
                        print(f"  cue pattern {_q}: responses per assembly "
                              + "  ".join(f"{_x:.3f}" for _x in _row))
                    print(f"  pre-cue baseline per assembly "
                          + "  ".join(f"{_x:.3f}" for _x in _g2["baseline"]))
                    print(f"  specificity (own - others) = {_g2['specificity_mean']:+.3f}  "
                          f"perm p = {_g2['p']:.4f}")
                    print("  [PASS] G2" if (_g2["p"] < 0.01 and _g2["specificity_mean"] > 0)
                          else "  [FLAG] G2 not met (needs specificity > 0 at p < 0.01)")
        print(f"{'='*72}")



def run_homeostasis(args, run):
    """--homeostasis only: sleep downscaling of CA3 recurrent weights after
    consolidation, then a verification epoch per alpha.

    Sets on `run`: homeo_results, homeo_stats; extends total_sim_ms."""
    # One alpha (--homeo-alpha) or a sweep (--alpha-sweep): scan the CA3
    # synapses once, checkpoint the consolidated weights, then per alpha
    # restore -> downscale -> one verification epoch.
    run.homeo_results = {}    # alpha (float) -> stats dict
    homeo         = None
    if args.homeostasis and run.stc_hook is not None:
        n_sweep = len(args.alpha_list)
        sweep_label = "alpha-sweep" if n_sweep > 1 else "single-alpha"
        print(f"\n>>> Phase 4: Synaptic homeostasis ({sweep_label}, "
              f"{n_sweep} alpha value(s): {args.alpha_list})")

        # Build hook ONCE: this is the expensive GetConnections(target=CA3_SUP) scan.
        # Use the first alpha as a placeholder; we override it inside the loop.
        homeo = build_homeostasis_hook(run.net, alpha=args.alpha_list[0])

        # Checkpoint: snapshot post-consolidation CA3 recurrent weights so we
        # can restore them between alpha iterations (otherwise alphas compound).
        ca3_weights_checkpoint = homeo.weights.copy()
        print(f"  [homeo] Checkpointed {len(ca3_weights_checkpoint):,} CA3 incoming "
              f"weights for {n_sweep} sweep iteration(s)")

        for sweep_idx, alpha_val in enumerate(args.alpha_list):
            print(f"\n  ---- alpha = {alpha_val:.3f}  "
                  f"({sweep_idx+1}/{n_sweep}) ----")

            # Restore checkpoint before each alpha (idempotent application)
            homeo.weights[:]    = ca3_weights_checkpoint
            homeo.weights_pre[:] = ca3_weights_checkpoint
            homeo.alpha         = alpha_val

            stats = run_homeostasis_hook(homeo)

            # Verification epoch: SIM_MS of additional simulation post-downscaling.
            # Each iteration extends total simulation by SIM_MS; SWR generators
            # already fired during epoch 1, so the verification window picks up
            # CA3 attractor dynamics under the downscaled weights.
            print(f"  [homeo] Running verification epoch ({run.SIM_MS:.0f} ms)...")
            t_verify = time.perf_counter()
            sim.Simulate(run.SIM_MS)

            # Verification epoch global start time = consolidation total + prior verifications
            epoch_t0_verify = (run.n_epochs + sweep_idx) * run.SIM_MS

            # Continue STC bookkeeping (writes are no-ops for already-LLTP synapses)
            run_stc_hook(
                run.stc_hook, run.ec_module,
                t_swr_start   = epoch_t0_verify + run.swr_fwd[0],
                t_swr_end     = epoch_t0_verify + run.swr_fwd[1],
                current_t_ms  = epoch_t0_verify + run.SIM_MS,
                PRP_threshold = args.prp_threshold,
                ltp_tag_only  = args.stc_ltp_tag_only,
                capture_factor = args.stc_capture_factor,
                w_max_rel     = args.stc_w_max_rel,
            )
            run_stc_hook(
                run.stc_hook, run.ec_module,
                t_swr_start   = epoch_t0_verify + run.swr_rev[0],
                t_swr_end     = epoch_t0_verify + run.swr_rev[1],
                current_t_ms  = epoch_t0_verify + run.SIM_MS,
                PRP_threshold = args.prp_threshold,
                ltp_tag_only  = args.stc_ltp_tag_only,
                capture_factor = args.stc_capture_factor,
                w_max_rel     = args.stc_w_max_rel,
            )
            print(f"    Verification epoch done in {time.perf_counter()-t_verify:.1f}s")

            # Measure replay quality on this verification epoch's SWR windows
            from simbackend import GetStatus as _gs
            _ev3 = _gs(run.net["spk_ca3_sup"], "events")[0]
            _t3  = np.array(_ev3["times"],   dtype=float)
            _s3  = np.array(_ev3["senders"], dtype=int)
            _rho_f, _pf = replay_score(_t3, _s3, run.net["ca3_seq_groups"],
                                        epoch_t0_verify + run.swr_fwd[0],
                                        epoch_t0_verify + run.swr_fwd[1])
            _rho_r, _pr = replay_score(_t3, _s3, run.net["ca3_seq_groups"],
                                        epoch_t0_verify + run.swr_rev[0],
                                        epoch_t0_verify + run.swr_rev[1])
            stats["rho_fwd_post_homeo"] = float(_rho_f) if _rho_f is not None else float("nan")
            stats["rho_rev_post_homeo"] = float(_rho_r) if _rho_r is not None else float("nan")
            stats["verification_t0_ms"] = float(epoch_t0_verify)
            stats["verification_t1_ms"] = float(epoch_t0_verify + run.SIM_MS)

            print(f"  [homeo] alpha={alpha_val:.2f}:  "
                  f"rho_fwd={stats['rho_fwd_post_homeo']:+.3f}  "
                  f"rho_rev={stats['rho_rev_post_homeo']:+.3f}  "
                  f"EC L-LTP w_mean={float(run.stc_hook.w[run.stc_hook.plastic].mean()):.4f}")

            run.homeo_results[alpha_val] = stats
            run.total_sim_ms += run.SIM_MS

        run.homeo_stats        = run.homeo_results[args.alpha_list[0]] if n_sweep == 1 else None
        homeo_post_rho_fwd = (run.homeo_stats["rho_fwd_post_homeo"]
                              if run.homeo_stats is not None else None)
        homeo_post_rho_rev = (run.homeo_stats["rho_rev_post_homeo"]
                              if run.homeo_stats is not None else None)
    else:
        run.homeo_stats        = None
        homeo_post_rho_fwd = None
        homeo_post_rho_rev = None



def export_results(args, run):
    """Write the HDF5 file (spikes, rates, per-capability metrics), print the
    pattern-discrimination and consolidation summaries, and draw figures unless
    --no-figures."""
    rank = _mpi_rank()

    # --- HDF5 export ---
    scale_tag = f"{args.scale}pct"
    run.out_dir   = os.path.join(_script_dir, f"replay_output_{scale_tag}")
    if rank == 0:
        os.makedirs(run.out_dir, exist_ok=True)

    hdf5_path = (args.out_hdf5
                 if args.out_hdf5
                 else os.path.join(run.out_dir, f"replay_{scale_tag}.h5"))
    if rank == 0:
        os.makedirs(os.path.dirname(os.path.abspath(hdf5_path)), exist_ok=True)

    _ri = rhythm_info()
    if _ri["mode"] == "spike_generator":
        _t_end = float(sim.GetKernelStatus("biological_time"))
        print(f">>> Rhythm drive: {_ri['n_spikes']:,} pre-computed spikes; "
              f"simulated to {_t_end:.0f} ms, horizon {_ri['horizon_ms']:.0f} ms")
        if _t_end > _ri["horizon_ms"]:
            print(f"!!! WARNING: theta drive stopped at {_ri['horizon_ms']:.0f} ms but the run "
                  f"went to {_t_end:.0f} ms. Re-run with a larger --rhythm-horizon-ms. "
                  f"The HDF5 file gets rhythm_truncated=True.")

    run.net["epoch_ms"] = run.SIM_MS   # length of one sleep epoch, for the HDF5 schedule attrs
    print(f"\n>>> [rank {rank}] Entering HDF5 export...")
    save_replay_hdf5(run.net, run.total_sim_ms, run.cfg["label"], hdf5_path,
                     ec_module=run.ec_module, stc_hook=run.stc_hook,
                     eclv_module=run.eclv_module, mpfc_module=run.mpfc_module,
                     homeo_stats=run.homeo_stats, homeo_results=run.homeo_results,
                     dg_module=run.dg_module, mpfc_assoc_hook=run.mpfc_assoc_hook,
                     mpfc_rec_hook=run.mpfc_rec_hook,
                     schaffer_hook=run.schaffer_hook,
                     stc_lv_hook=run.stc_lv_hook, stc_lv_w0=getattr(run, "stc_lv_w0", None))

    if rank != 0:
        print(f">>> [rank {rank}] Done (non-root rank exiting).")
        raise SystemExit(0)

    if run.schaffer_hook is not None and run.schaffer_hook.history:
        h = run.schaffer_hook.history
        print("\n--- Schaffer STDP (CA3->CA1, delay-aware) ---")
        print(f"  {'event':>6s} {'potentiated':>12s} {'depressed':>10s} "
              f"{'w_mean':>9s} {'w_CV':>8s}")
        for i, r in enumerate(h):
            if i < 2 or i >= len(h) - 2:
                print(f"  {i+1:6d} {r['n_pot']:12,d} {r['n_dep']:10,d} "
                      f"{r['w_mean']:9.4f} {r['w_cv']:8.4f}")
            elif i == 2:
                print(f"  {'...':>6s}")
        print(f"  weight CV {h[0]['w_cv']:.4f} -> {h[-1]['w_cv']:.4f}  "
              f"(rising CV = synapses differentiating, i.e. paths being selected)")

    if args.n_patterns > 1:
        _pops = [("CA3 SUP", run.net["CA3_SUP"], run.net["spk_ca3_sup"]),
                 ("CA1 PYR", run.net["PYR"],     run.net["spk_pyr"])]
        if run.dg_module is not None:
            # DG is the first sparse stage, so the first place a selective
            # (engram-like) code can be measured (RESULTS.md §13)
            _pops.append(("DG GC", run.dg_module.GC, run.dg_module.spk_gc))
        if run.ec_module   is not None:
            _pops.append(("EC LII", run.ec_module.population,   run.ec_module.spike_rec))
        if run.eclv_module is not None:
            _pops.append(("EC LV",  run.eclv_module.population, run.eclv_module.spike_rec))
        if run.mpfc_module is not None:
            _pops.append(("mPFC",   run.mpfc_module.population, run.mpfc_module.spike_rec))
        _disc = pattern_discrimination(run.net, _pops, run.swr_fwd, run.swr_rev,
                                       run.SIM_MS, run.n_epochs)
        print_pattern_discrimination(_disc, args.n_patterns)

    if run.mpfc_assoc_hook is not None and run.mpfc_assoc_hook.history:
        h = run.mpfc_assoc_hook.history
        print(f"\n--- Cortical association build-up (EC LV -> mPFC) ---")
        print(f"  {'event':>6s} {'co-active':>10s} {'w_mean':>8s} {'CV':>8s}")
        for i, r in enumerate(h):
            if i < 3 or i >= len(h) - 3:
                print(f"  {i+1:6d} {r['n_coactive']:10,d} {r['w_mean']:8.4f} "
                      f"{r.get('w_cv', 0.0):8.4f}")
            elif i == 3:
                print(f"  {'...':>6s}")
        cv = h[-1].get('w_cv', 0.0)
        print(f"  weights {h[0]['w_mean']:.4f} -> {h[-1]['w_mean']:.4f} over "
              f"{len(h)} replay events")
        # Weight CV is the honest engram test: an engram potentiates a SUBSET,
        # so the distribution must SPREAD. frac_associated alone is misleading --
        # it compares uniform weights against a moving threshold and can report
        # an apparent fraction even when every synapse is identical.
        if cv < 0.02:
            print(f"  [FLAG] weight CV={cv:.4f} — association is NON-SELECTIVE: every")
            print(f"         LV->mPFC synapse moved together, so no engram subset exists.")
            print(f"         Cause is upstream, not the mPFC: EC LV fires all-or-nothing")
            print(f"         per SWR, so every mPFC cell receives identical drive and")
            print(f"         lateral inhibition has no differences to amplify.")
        else:
            print(f"  [OK] weight CV={cv:.4f} — a distinct subset is potentiated (engram).")

    print_report(run.net, run.total_sim_ms, run.cfg["label"],
                 ec_module=run.ec_module, dg_module=run.dg_module,
                 eclv_module=run.eclv_module, mpfc_module=run.mpfc_module)

    if not args.no_figures:
        print("\n>>> Generating figures...")
        prefix = os.path.join(run.out_dir, f"bidir_replay_{scale_tag}")
        paths  = plot_bidirectional_replay(run.net, sim_ms=run.SIM_MS, save_prefix=prefix)
        print(f">>> Figures saved to: {run.out_dir}/")
        for pp in paths:
            print(f"    {os.path.basename(pp)}")
    else:
        print("\n>>> Figure generation skipped (--no-figures).")
        print(f"    To plot locally, run:")
        print(f"    python plots/replay_plot.py --in {hdf5_path} --save-prefix replay_plots/run1")

    print(f"\n>>> Total wall time: {time.perf_counter()-run.t_wall:.1f}s")
    print(">>> Done.")


# State of the most recent main() call. viewer/export_wiring.py reads the
# rebuilt populations from it after reconstruct_connectivity stops the run.
last_run = None


def main(argv=None):
    """Entry point. The steps share state through `run`, a plain namespace,
    so a long-lived process (the planned memory server) can call build_model()
    once and then run further steps on the same network."""
    parser = build_parser()
    args = parser.parse_args(argv)
    sim.use(args.backend)
    global last_run
    run = last_run = types.SimpleNamespace()
    setup_run(args, parser, run)
    run_pattern_completion_probe(args, parser, run)
    build_model(args, run)
    run_consolidation(args, run)
    run_cortical_recall(args, run)
    run_homeostasis(args, run)
    export_results(args, run)


if __name__ == "__main__":
    main()
