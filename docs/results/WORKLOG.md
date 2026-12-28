# Work log: tinyHippo-llm-gpu (local Mac)

Personal log, on branch `llm-work` (first written on `shim`, which was merged and deleted in
section 15). Machine: Apple M4, 10 cores, 16 GB RAM, macOS.
NEST 3.10.0 (Homebrew), Python 3.15.2, `.venv` with `--system-site-packages`.
The upstream baseline (RESULTS_llm_gpu §1) used an Apple M3 with NEST 3.9.0.

## Goal and path (summary; details in the numbered sections)

One-page overview with the configs that worked: [OVERVIEW.md](OVERVIEW.md).

Goal: a memory enters the hippocampus, is replayed during sleep (SWR), and is written into cortex
(EC LV, mPFC), so that it stays recallable without the hippocampus. Every claim needs a control
(no-plasticity twin or shuffle), a gate fixed before the run, and ≥ 2 seeds. Everything here is at 1%.

1. Setup and reproducibility (§1–§6): local NEST 3.10 runs; a 1-thread digest (S0) proves that each
   new opt-in flag leaves the default model unchanged.
2. Does the pattern reach cortex? (§7–§14): EC LII had no inhibition, EC LV fired without input, CA3
   sat in a constant-drive state. Fixes as opt-in flags; the pattern then reached mPFC on 3 seeds.
3. LLM memory layer and capacity (§15–§16): text memories map to model patterns; capacity at 1% is ≈ 10.
4. Is the cortical trace learned? (§17–§22): with group wiring, identity in cortex comes from the
   wiring, not from learning. With random cortex wiring, sleep STC + mPFC learning gave a weak
   post-lesion recall signal (G2) on 3/4 seeds, but the G2 probe proved unreliable.
5. One memory, hop by hop (§23, §39–§44): with the database memory as the only input, identity passes
   EC LII → DG → CA3 → CA1 → EC LV → mPFC. Final config `m1` passes on 4 seeds (EC LV +0.46,
   mPFC +0.44), but through group wiring, so it is relay, not consolidation.
6. Consolidation with random wiring (§45–§48): sleep plasticity on CA1 → EC LV must create the identity.
   STC saturates (§45); a per-cell capture limit stops saturation but gives no specificity (§46);
   EC LV cells do have a wiring-driven pattern preference that STC ignores (§47); a covariance rule
   writes pattern-specific weights on 3/4 seeds (§48), but its effect on EC LV activity is not
   yet reliable and does not reach mPFC.

---

## 2026-11-10: setup, tests, viewer, first runs

1. Cloned the upstream repo `tinyHippo-llm-gpu`. Made the fork `tinyHippo-llm-gpu-fork`.
   Remotes: `origin` = the fork, `upstream` = the original repo, `private` = a private copy.
2. Made `.venv`. Installed numpy, scipy, pytest, anthropic. Built h5py from source against
   `brew install hdf5`, because no h5py wheel exists for Python 3.15.
   `requirements.txt` was not used: its `numpy<2.0` pin breaks Homebrew NEST.
3. Ran the L0 tests on branch `llm-l0`: 8/8 pass.
4. Built the viewer (`viewer/`, branch `viewer`; committed later in `9b755b2`):
   - `viewer/app.py`: local web server on http://127.0.0.1:8765. Reads run HDF5 files in `out/`.
     Starts new runs (form "New run").
   - `viewer/export_wiring.py`: rebuilds the network with the same flags and saves every
     neuron-to-neuron synapse to `out/<run>_wiring.h5`. The run HDF5 has spikes only, no wiring.
   - `viewer/index.html`: circuit map, Replay panel, spike raster, neuron inspector.
5. Runs (all 1%, full-loop config = the upstream baseline flags, 4 sleep blocks):

   | run | seed | threads | note |
   |---|---|---|---|
   | `run1_1pct` | 202 | 8 | first run, 3 min 20 s |
   | `test_launcher` | 202 | 8 | short "replay + DG" preset test |

---

## 2026-11-11

### 1. Seed 303 run: `run4_seed303`

- Started through the viewer server:
  `POST /api/launch {"name":"run4_seed303","preset":"full-loop","scale":1,"threads":8,"seed":303,"n_swr":4}`.
- Checked `out/run4_seed303.flags.json`: seed = 303.
- Time: about 3 min simulation + 2 min wiring export. 6,004,969 synapses.

Replay score per ripple (Spearman ρ, CA3 SUP, inside the SWR window).
+1 = clean forward order, −1 = clean reverse order.

| run | seed | fwd1 | rev1 | fwd2 | rev2 | fwd3 | rev3 | fwd4 | rev4 |
|---|---|---|---|---|---|---|---|---|---|
| run1_1pct | 202 | +0.81 | −0.65 | +0.42 | +0.28 | −0.26 | −0.55 | +0.56 | −0.14 |
| run4_seed303 | 303 | +0.79 | −0.49 | +0.39 | +0.04 | −0.19 | +0.12 | +0.79 | −0.89 |

Findings:
- Block 1 forward replay is good on both seeds (about +0.8).
- Block 1 reverse is weaker on seed 303 (log: `rho=-0.491 p=0.150 [WEAK]`).
- Blocks 2–4 are not reliable. The simulation log prints only block 1, so the log hides this.
- Cortical recall after the lesion fails on both seeds: "no cortical recall above baseline",
  0 L-LTP synapses. The upstream §1 says this is expected at 1% with 4 blocks.
  (Studied in depth in sections 7 and 18.)
- All of this is 1% and 2 seeds: a pilot, not a result (CLAUDE.md rule).

### 2. S0 reference runs (started 12:46 CET)

Purpose: make the "before" file for the S0 test, and check that 1-thread runs repeat exactly
on this machine (NEST 3.10, not the upstream 3.9).

- Run A: `s0_ref_t1`. Run B: `s0_ref_t1_b`. Both started through the viewer server,
  one after the other (the server allows one run at a time).
- Flags (same as the upstream baseline, but `--threads 1`):

  ```
  --scale 1 --threads 1 --seed 202 --n-swr 4 --ec-lii --ec-lii-k 50 --n-patterns 3
  --schaffer-k 500 --schaffer-group-frac 0.7 --ca1-ec-group-frac 0.7 --cortex-group-frac 0.7
  --cortical-recall --cr-cue-frac 0.4 --cr-prime-rate 120 --cr-prime-weight 1.0
  --dg --dg-scale 1 --het 0.30 --het-wcomp 2.3 --w-ec-dg 0.6 --pp-residual 0.9 --dg-delay-jitter 4.0
  --pattern-source ca3 --stc --epoch-ms 1000 --prp-threshold 14.0 --ec-lv --mpfc
  --no-figures --out-hdf5 out/s0_ref_t1.h5
  ```

  Flag order differs from the upstream script; argparse does not care about order.
  `PYTHONHASHSEED` is not set. Upstream found that it has no effect.
- Comparison tool: the upstream `h5_digest.py` from branch `llm-l0`, copied with
  `git show llm-l0:h5_digest.py` (no branch switch). It hashes all data and attributes except
  `created_utc`.
- The upstream reference digest (M3, NEST 3.9): `1e218550c850e2a3…`. The digest here can differ, because
  NEST 3.10 is a different version. That is not a failure. The test is A = B on this machine.

Result: **PASS. Run A and run B are bit-identical.**

```
2b17274a9c512715c09aeb3466c483ecacba96df8f8d3a0d1a7b1c440b09399e  out/s0_ref_t1.h5
2b17274a9c512715c09aeb3466c483ecacba96df8f8d3a0d1a7b1c440b09399e  out/s0_ref_t1_b.h5
--diff: identical
```

- **S0 reference digest for this machine (NEST 3.10, 1 thread):**
  `2b17274a9c512715c09aeb3466c483ecacba96df8f8d3a0d1a7b1c440b09399e`.
  It differs from the upstream 3.9 digest (`1e218550…`), as expected for a different NEST version.
- Replay in block 1 (both runs): forward ρ = +0.842 (p = 0.002, PASS), reverse ρ = −0.406
  (p = 0.244, WEAK). DG active: 3.57% / 3.33% (target 2–4%, PASS).
- Time: run A 12:46 → 12:49, run B 12:49 → 12:52, wiring export included.
  Simulation wall time 130.8 s with 1 thread. The 8-thread run `run4_seed303` took 179.7 s.
  So on this M4, 1 thread was faster than 8 threads. One measurement each; not checked further.

How to repeat the check after a code change (for S0). Updated: the script is now
`analysis/h5_digest.py`, and the valid reference is `8631eb29…` (`out/s0_fix.h5`, section 6),
not `2b17274a…`:

```bash
.venv/bin/python replay_scaled.py <flags above> --out-hdf5 out/s0_after.h5
.venv/bin/python analysis/h5_digest.py out/s0_fix.h5 out/s0_after.h5
```

Same digest = the change did not alter the model. Different = use `--diff` to see which data changed.

### 3. S0 shim: `simbackend.py` (branch `shim`)

Branch `shim` made from `main` (`4e84158`). Committed on `shim` (later merged; `shim` deleted in section 15).

What changed:

| file | change |
|---|---|
| `simbackend.py` | new, 95 lines. The one place that imports NEST. |
| `tiny.py` | 85 `nest.X` calls → `sim.X`; `import nest` → `import simbackend as sim` |
| `replay_scaled.py` | 189 `nest.X` calls → `sim.X`; 22 local `import nest` and 1 `from nest import` re-routed; new flag `--backend {nest}` (default `nest`) |

Design decisions:
- The shim functions keep the PyNEST names (`sim.Create`, `sim.Connect`, `sim.GetStatus`, ...).
  New names like `create_izh` (migration plan, Phase 1) would mean rewriting each call by hand,
  which puts the random number order at risk. NEST GPU's Python API uses the same names.
- Each shim function looks up the NEST function at call time. `reconstruct_connectivity.py`
  (used by the viewer's wiring export) replaces `nest.Simulate` at runtime and needs this.
- `NodeCollection`, `SynapseCollection`, `random`, `math` are passed through unchanged,
  so `isinstance()` checks and NEST parameter expressions still work.
- Two hand edits: `nest.node_models` → `sim.node_models()`, and
  `_nest.__version__` → `sim.version()`.
- The re-route was done with a script that uses Python's `tokenize`. It changes only code
  tokens, so comments and docstrings that say `nest.Connect` stay as they are.
  (The earlier count of 216 for `replay_scaled.py` included about 26 of these.)

Tests (1 thread, reference flags from section 2):

| test | output | digest | result |
|---|---|---|---|
| after `tiny.py` only | `out/s0_after_tiny.h5` | `2b17274a…399e` | PASS |
| full shim, `--backend nest` | `out/s0_after_shim.h5` | `2b17274a…399e` | PASS |
| wiring export (viewer) | `out/s0_after_shim_wiring.h5` | all 9 datasets equal to `s0_ref_t1_wiring.h5` (6,004,663 synapses) | PASS |

Result: **S0 gate passes. The shim does not change the model.**

Not covered (open items):
- Methods on NEST objects (`pop.get(...)`, `conns.set(...)`, slicing) still go to NEST
  directly. That is up to 55 `.get(`/`.set(` lines (some are plain dict `.get`). S1 must
  check these for NEST GPU.
- Other scripts still import NEST directly: `reconstruct_connectivity.py`,
  `bidirectional_replay*.py`, `nest_dg_ca3_fi_calibration.py`, `check_nest.py`. S0 covers only
  `replay_scaled.py` and `tiny.py`, as the plan says.
- ~~Only one config tested.~~ Closed in section 4.
- Merge risk: the diff touches 298 lines in `replay_scaled.py`/`tiny.py`, so any upstream change
  near a `nest.` call will conflict (decision D0, not raised upstream).

### 4. S0 extra configs: A, B, C

Purpose: test the shim on code paths that the reference config does not run.
Each config = reference flags (section 2) + the extra flags below, 1 thread, seed 202.
"Before" runs used a temporary checkout of `main` (`git worktree`, removed after). "After" runs used `shim`.
All 6 runs ran at the same time, 1 core each.

| config | extra flags | new code it runs | wall time | digest (main = shim) | result |
|---|---|---|---|---|---|
| A | `--homeostasis --schaffer-stdp` | weight downscaling after sleep; CA3→CA1 STDP | 28 min | `010e3cc8…aab5` | PASS |
| B | `--dg-neurogenesis --dg-perforant-stdp` | new DG cells created mid-run (+120 per epoch); EC→DG learning | 22 min | `615e8c72…bc4` | PASS |
| C | `--pattern-completion` | CA3 probe (runs instead of replay), intact vs ablated | 35 s | `05cc4b75…4edd` | PASS |

Result: **the shim is bit-identical on all 4 configs tested** (reference + A, B, C).

Notes:
- Config A: `[SchafferSTDP]` spent 1414 s reading 3,247,605 CA1-incoming synapses with
  `GetConnections`. That is most of the 28 min. This is the CPU cost that decision D1 compares
  against the GPU (Phase 0, connection get/set benchmark). Measured with 6 runs in parallel.
  Section 5 shows that 6 parallel runs are about 10× slower than one run alone, so this
  number is too high. Measure it again alone before using it.
- Config C: auto-association confirmed for 0/5 cue levels, on both `main` and `shim`. This is a
  model result at 1%, not a shim effect. Not checked further.
- First attempt of A and B failed at once (argparse exit 2): zsh passed the flags as one word.
  Re-run with separate words. Not a code problem.

### 5. Generator replacement: `--rhythm-gen spike_generator` (branch `shim`; committed later in `678583c`)

Problem: theta and ripple drive use NEST's `sinusoidal_poisson_generator`. NEST GPU does not have
it. Without a fix, `tiny.py` would catch the error and run **without theta** and with a **flat
ripple**: a silent model change on the GPU.

Fix (code):
- `tiny.py`: new `set_rhythm_generator(mode, horizon_ms, seed)`. In mode `spike_generator`,
  `sinusoidal_poisson_blocks()` computes the same random process in numpy (one Poisson count per
  0.1 ms step, rate = mean + amp·sin(2πft + phase), clipped at 0). `spike_generator` (which NEST
  GPU has) plays the trains back. The default path is unchanged.
- `replay_scaled.py`: new flags `--rhythm-gen {sinusoidal_poisson,spike_generator}` (default
  `sinusoidal_poisson`) and `--rhythm-horizon-ms`. Theta has no stop time, so trains are
  pre-computed to a horizon. Default horizon = sleep epochs + homeostasis epochs + cortical recall
  and G2 time + 1000 ms (9000 ms for the reference flags). A check before the HDF5 export warns if
  the run went past the horizon. New-mode HDF5 files get attrs `rhythm_gen`, `rhythm_horizon_ms`,
  `rhythm_n_spikes`. The random numbers come from their own generator (seed + 7301), so the
  model's other random streams do not change.

Check 1: device match (400 parrot neurons, NEST 3.10):

| drive | NEST device | spike_generator mode | waveform corr | noise floor (NEST vs NEST, other seed) |
|---|---|---|---|---|
| theta 1100±1000 Hz, 8 Hz | 1099.2 Hz | 1100.3 Hz | 0.999 | — |
| ripple 1100±850 Hz, 180 Hz, 300–420 ms | 1110.3 Hz | 1116.3 Hz | 0.992 | 0.992 |

- First version was 1 step (0.1 ms) late. NEST puts spikes at `start <= t < stop`. Fixed to match.

Check 2: default mode is unchanged. Old-device seed 202 = reference digest `2b17274a…399e`. PASS.

Check 3: full model, 3 seeds × 2 modes, reference flags, 1 thread.
Replay ρ per ripple (F = forward, R = reverse, block 1–4), DG % active in the 2 block-1 ripples,
mean rate.

| mode | seed | F1 | R1 | F2 | R2 | F3 | R3 | F4 | R4 | DG % f/r | CA3 SUP Hz | CA1 PYR Hz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old | 202 | +0.84 | −0.41 | −0.04 | −0.06 | +0.01 | −0.55 | +0.53 | −0.43 | 3.57/3.33 | 20.6 | 9.9 |
| old | 303 | +0.72 | −0.60 | +0.20 | −0.53 | +0.25 | −0.03 | +0.54 | −0.24 | 3.53/2.88 | 19.7 | 9.1 |
| old | 404 | +0.54 | −0.42 | +0.09 | −0.18 | +0.39 | +0.03 | +0.49 | −0.15 | 2.83/2.57 | 20.1 | 9.2 |
| new | 202 | +0.55 | −0.74 | −0.09 | −0.22 | −0.10 | −0.31 | +0.65 | −0.98 | 3.48/**7.67** | 20.3 | 10.3 |
| new | 303 | +0.34 | −0.69 | +0.31 | −0.33 | +0.32 | +0.08 | +0.84 | −0.27 | **9.62**/2.94 | 19.9 | 9.6 |
| new | 404 | +0.81 | −0.49 | +0.09 | +0.31 | −0.38 | −0.41 | +0.50 | −0.77 | 3.16/2.46 | 20.2 | 9.7 |

Means: block-1 forward old +0.70, new +0.57. Block-1 reverse old −0.47, new −0.64.

Findings:
- Rates match (CA3 SUP about 20 Hz, CA1 PYR about 9.5 Hz in both modes).
- Replay: the new values are inside the seed-to-seed spread of the old values (block-1 forward
  +0.34 to +0.84). 3 seeds cannot show a small difference, so this is "no sign of a change",
  not "proven equal".
- DG: 2 of 6 new values are above the 2–4% band (7.67%, 9.62%). All 6 old values are in band.
  A sign that DG is very sensitive to the drive, not a fixed shift: the first new seed-202 run
  (horizon 7000 ms, so different theta random numbers) gave 3.48/3.96%. CLAUDE.md says DG is
  chaotic across blocks. **Open: run more seeds before calling this equal.**
- G2 and cortical recall fail in both modes (as before at 1%).

Problems found and fixed:
- First default horizon (epochs + 3000 ms) was too short. Seed 202 ran the G2 probe to 7800 ms;
  theta stopped at 7000 ms. The check printed the warning. Fixed the formula; re-ran seed 202.
- A different horizon changes the shape of the random draws, so the theta trains change too.
  Runs are repeatable only at the same seed **and** the same horizon.

Cost:
- Pre-computed theta spikes per 1% run: 67M (horizon 7000 ms) to 85M (9000 ms).
- One run alone: 201 s in new mode vs 131 s in old mode (+70 s for numpy and the spike_generators).
- At 12% (×12 neurons) this is about 1 billion spikes. Pre-computing everything is likely too big
  for the GPU. Better there: fill the trains one epoch at a time. This needs `SetStatus` of
  `spike_times` after `Simulate`, which Phase 0 must test on NEST GPU.
- 6 runs in parallel took 25–30 min each, about 10× slower than one run alone. Run fewer at a time.

### 6. Code review fixes (branch `shim`)

A code review found 10 problems. All 10 are fixed. The model's spikes and wiring do not change.

| # | file | problem | fix |
|---|---|---|---|
| 1 | `replay_scaled.py` | MPI: EC LV / mPFC spikes were gathered after ranks > 0 returned, so rank 0 waited forever | gather them before the return |
| 2 | `replay_scaled.py`, `decode_identity.py` | the HDF5 had no pattern schedule; the decoder assumed 0,1,2,0,… | new root attrs `epoch_pattern`, `n_epochs`, `n_patterns`, `epoch_ms`; decoder uses them and warns on old files |
| 3 | `decode_identity.py` | `--n-blocks` fixed at 14 (crash for other `--n-swr`) | defaults come from the file |
| 4 | `run.sh` | output name left out flags that change results (N_PATTERNS, HET_WCOMP, DELAY_JITTER, …) | tag every non-default value; default names are unchanged |
| 5 | `run.sh`, `replay_scaled.py` | pattern-completion mode ignored `--seed` | `--seed` is passed and used; name gets `_s<seed>` |
| 6 | `tiny.py` | missing `sinusoidal_poisson_generator` silently ran without theta / with a flat ripple | raise `RuntimeError` that names `--rhythm-gen spike_generator` |
| 7 | `replay_scaled.py` | spike_generator run past its horizon only printed a warning | HDF5 attr `rhythm_truncated` |
| 8 | `viewer/app.py` | ripple windows from `--n-swr` even without `--stc` | use the file's `n_epochs`/`epoch_ms`; without `--stc`, one epoch |
| 9 | `viewer/export_wiring.py` | node-ID check covered only CA3/CA1 | check first ID and size of every population; stop if one is missing |
| 10 | `viewer/app.py` | `run` parameter not checked; any web page could POST a launch | run names must be plain names; POST needs JSON + local Host/Origin; GET needs local Host |

Checks:
- Reference config, 1 thread: `--diff` against `s0_ref_t1.h5` lists only the 4 new attrs.
  **New S0 reference digest: `8631eb295f551caa64c316de052ca3f1235d194f8f80fd895a16c63dec472607`** (`out/s0_fix.h5`).
- Config C without `--seed`: identical to `cfgC_shim.h5`. With `--seed 303`: different, so the seed now works.
  The old config C digest (`05cc4b75…`) was made with `--seed 202` ignored; with the seed it now changes.
- Wiring export: equal to `s0_after_shim_wiring.h5`; with a wrong `--dg-scale` it stops with an error.
- Viewer: cross-site text/plain POST → 403, wrong Host → 403, `../` run name → 400.
- Generator: a missing device raises `RuntimeError`. A spike_generator run past its horizon gets `rhythm_truncated=True`.
- `run.sh` dry runs: N_PATTERNS=2 and 3 now give different names; pattern completion passes `--seed`.

Not tested: a real MPI run (no MPI here). Not fixed: `pattern_recall_specificity` (G2) and the
DG summary stats still read only local recorder events under MPI.

### 7. Does pattern identity survive to cortex? (1%, 14 blocks, 3 seeds)

Config: S0 reference flags with `--n-swr 14 --threads 3`, seeds 202/303/404 (`out/id14_s*.h5`).
Wall time: 18 min, 3 runs in parallel. Scored with `decode_identity.py --n-perm 1000`.

Home-group test (p < 0.01 = significant):

| stage | s202 | s303 | s404 |
|---|---|---|---|
| CA3 SUP | z +0.96, p 0.001 | z +0.76, p 0.001 | z +1.01, p 0.001 |
| CA1 PYR | z +0.40, p 0.002 | z +0.42, p 0.001 | z +0.52, p 0.001 |
| EC LII | z −0.04, p 0.70 | z +0.38, p 0.001 | z +0.10, p 0.16 |
| EC LV | z −0.09, p 0.75 | z +0.12, p 0.001 (5/14 blocks positive) | z −0.00, p 0.16 |
| mPFC | z −0.06, p 0.82 | z +0.04, p 0.23 | z +0.05, p 0.33 |

G1 decoder (chance 0.33): CA1 PYR above chance on all 3 seeds (best 0.71, 0.57, 0.64).
EC LII, EC LV and mPFC are at chance on all seeds.

G2 (recall after lesion): not met on any seed (specificity −0.012, −0.010, 0.000; p ≥ 0.62).
Only one assembly responds, and it is the one that also fires before the cue (spontaneous
firing), so the responses are background, not recall.

Result: **at 1%, identity is lost at the CA1 → EC LII step.** It is strong in CA3 and CA1 on
all seeds, and reaches EC LII on 1 of 3 seeds. RESULTS.md reports that EC LII carries the
code at 12% (two seeds), so 1% is a lower bound. The cortical hops are the open item.

Side note: `decode_identity.py` prints `modulation +inf%` when the off-pattern mean is 0
(s303 mPFC). Cosmetic, not fixed.

### 8. Why EC LII loses the pattern: no inhibition, so the most excitable cells always fire

Data: the 3 runs of section 7 plus their wiring exports. Scripts (local, not committed):
`out/ec_analysis/` (`ec_transfer.py`, `ec_drivers.py`, `ec_readout.py`, `ec_slice.py`).

1. **The pattern is in EC LII's input.** Input per EC LII cell = weight × CA1 spikes that
   arrive in the SWR windows. Same scorer as `decode_identity.py`:

   | seed | input z (p) | input decode | output z (p) | output decode |
   |---|---|---|---|---|
   | 202 | +0.43 (0.002) | 0.71 (p 0.008) | −0.04 (0.68) | 0.14 |
   | 303 | +0.42 (0.002) | 0.71 (p 0.010) | +0.38 (0.002) | 0.21 |
   | 404 | +0.52 (0.002) | 0.86 (p 0.002) | +0.10 (0.17) | 0.50 |

   So the loss happens inside EC LII, not on the CA1→EC wiring.
2. **Which EC LII cells fire is set by their own excitability, not by their input.**
   Spearman(total output, rheobase) = −0.73 / −0.63 / −0.70. Spearman(total output, mean CA1
   input) = +0.06 / +0.05 / +0.04. With `I_e = 0` for all cells, only 1–12% of cells ever fire:
   the CA1 volley is below threshold for a typical cell, so only the excitable tail of the
   `I_e ~ N(0, 1.5)` spread crosses it.
3. **The input changes mostly with the size of the whole burst, not with the pattern.** The
   block-to-block SD of the common input part is 5.0 / 5.4 / 11.2. The own-vs-other pattern
   difference is 1.6 / 1.3 / 1.9. CA1 burst size varies with CV 0.14–0.34.
4. **EC LII has no inhibitory input at all.** The wiring shows only `ca1_pyr` → `ec_lii`
   (50,000 synapses). Nothing can subtract the common burst size or make cells compete.

**Causal test: an EC LII "slice".** The recorded CA1 spikes of each run are replayed into a copy
of EC LII (same cells, same CA1→EC synapses, build-time weights, no STC; 2 s per run).
The slice reproduces the model: s202 36.8% of cells ever active (model 36.8%), z −0.037
(model −0.040). So STC is not the cause.

| variant (all 3 seeds) | active per block | output z | decode |
|---|---|---|---|
| model as is | 10–18% | −0.04 / +0.39 / +0.16 | 0.07 / 0.29 / 0.43 |
| weaker CA1→EC (×0.5–0.9), no inhibition | 1.5–13% | s202 stays ≤ 0; no seed decodes | 0.07–0.43, all n.s. |
| CA1→EC grouping 1.0 alone | 11–19% | +0.08 / +0.55 / +0.30 | n.s. |
| **feedforward PV inhibition, w −0.25** | 1.6–1.8% | **+0.51 / +0.48 / +0.51, all p 0.002** | **0.71 / 0.64 / 0.71, p ≤ 0.024** |
| ff inhibition −0.5 + grouping 1.0 | 2.2–2.5% | +0.60 / +0.46 / +0.59 | 1.00 / 0.57 / 0.71 |
| feedback inhibition (as built) | 9–15% | no change | n.s. |

The control matters: making EC LII equally sparse with weaker excitation does NOT bring the
pattern back. Feedforward inhibition does, on all 3 seeds. It scales with the CA1 burst, so it
removes the common part and EC LII cells compete on relative input.

Feedforward-pool settings in the slice (100 Izhikevich FS cells, CA1→PV K=200 w=0.3, PV→EC K=40)
are a first guess, not tuned. The feedback variant did not reduce activity much, so it was not
a fair test.

Biology: inhibition onto MEC LII stellate cells comes from fast-spiking PV+ interneurons, and
stellate cells interact through them (Couey et al. 2013, cited by later work). Also, CA1 and
subiculum project mainly to EC layer V, and only weakly to LII/III. The model's direct dense
CA1→EC LII projection is a simplification.

Status: slice result only, 1%. Not tested in the full model. A model change belongs in
`tinyHippo` upstream (CLAUDE.md); here it would be an opt-in flag on an experiment branch.

### 9. Feedforward inhibition in the full model (branch `ec-ff-inhibition`)

New opt-in flag `--ec-lii-ff-inhib W` (default off): a pool of N_ec/10 fast-spiking Izhikevich
cells gets CA1 PYR output (K=200, w 0.3, 1 ms) and inhibits EC LII (K=40, weight W, 1 ms).
It is wired with numpy and node-ID arrays, not NEST's RNG, so all other random streams stay the
same. The lesion also zeroes CA1→PV. Default run: digest `8631eb29…`, unchanged.

Runs: section 7 config + `--ec-lii-ff-inhib -0.25`, seeds 202/303/404 (`out/ff_s*.h5`).
Control: the section 7 runs (`out/id14_s*.h5`), same seeds.

| | control z (p) | with inhibition z (p) |
|---|---|---|
| EC LII s202 | −0.04 (0.70) | **+0.52 (0.001)**, 13/14 blocks |
| EC LII s303 | +0.38 (0.001) | **+0.41 (0.001)**, 11/14 |
| EC LII s404 | +0.10 (0.16) | **+0.31 (0.012)**, 8/14 |
| EC LV | −0.09 / +0.12 / −0.00 | −0.00 / +0.04 / +0.00 (all n.s.) |
| mPFC | −0.06 / +0.04 / +0.05 | −0.11 / −0.16 / +0.11 (all n.s.) |

- EC LII home groups now fire +160–190% more in their pattern's blocks (control +0.1–31%).
  EC LII is sparse: 1.7–2.1% active (control 11–19%).
- EC LII decoder: 0.50 / 0.64 (p 0.024) / 0.43. Weak, because the code is very sparse.
- EC LV and mPFC: still no pattern. G2: not met (specificity −0.041, −0.018; s404 skipped).
- Upstream: CA3 and CA1 unchanged. DG active 2.4–4.0% (target 2–4%). Replay over all 42
  ripples: forward ρ +0.352 → +0.331 (paired Wilcoxon p 0.93); reverse ρ −0.320 → −0.239
  (p 0.022). So reverse replay may get slightly weaker. EC LII drives DG, which drives CA3.

Result: **the CA1 → EC LII step is fixed in the full model on 3 seeds.** The loss moves one step
down, to EC LV. EC LV is 71–76% active, gets CA1 (30 inputs per cell) and EC LII (20), and has
no inhibition, the same situation EC LII was in.

1% only, one inhibition weight, pool settings not tuned.

### 10. EC LV: 27% of cells fire with no input, so the input does not matter

Data: the 3 runs with `--ec-lii-ff-inhib -0.25` (`out/ff_s*.h5`) and their wiring exports.
Scripts: `out/ec_analysis/stage_transfer.py`, `lv_slice.py`.

1. **The pattern is in EC LV's input.** From CA1: z +0.44 / +0.43 / +0.57 (p ≤ 0.004),
   decode 0.79 / 0.64 / 0.93. From EC LII: z +0.54 / +0.40 / +0.27, but EC LII is now so
   sparse that its input is about 1% of CA1's (0.4 vs 31 weight × spikes per block).
2. **EC LV output is set almost only by each cell's excitability.** Spearman(output, rheobase)
   = −0.99 on all 3 seeds. Spearman(output, mean input) = +0.01 to +0.05.
3. **Cause: EC LV gets `I_e ~ N(3.0, 1.5)`.** The mean rheobase is then 0.99, and 27% of cells
   have rheobase < 0, so they fire tonically with no input. EC LV fires at 8.3 Hz both inside
   and outside the SWR windows. (EC LII: mean rheobase 3.9, no cell below 0.)

Slice (recorded CA1 + EC LII spikes into a copy of EC LV; reproduces the model: 73.5% active,
8.3 Hz, z −0.007):

| variant | active per block | EC LV z, 3 seeds (all p) | decode |
|---|---|---|---|
| as built | 71–74% | −0.01 / +0.02 / +0.01 (n.s.) | 0.00 / 0.43 / 0.14 |
| `I_e` −2 only | 26–29% | +0.00 / +0.14 / +0.12 (mixed) | n.s. |
| ff inhibition −0.25 only | 43–44% | +0.15 / +0.13 / +0.13 (0.002) | 0.50 / 0.14 / 0.14 |
| **`I_e` −1 + ff −0.25** | 22–23% | **+0.18 / +0.17 / +0.18 (0.002)** | **0.64 (0.006) / 0.64 (0.008) / 0.43** |
| `I_e` −2 + ff −0.25 | 7.5–8% | +0.32 / +0.20 / +0.24 (0.002) | 0.71 (0.004) / 0.29 / 0.36 |

EC LV needs both changes: less tonic drive and feedforward inhibition. The signal stays weaker
than in EC LII, because EC LV's pattern input comes almost only from CA1.

**A deeper issue, found on the way: at 1% there is no CA1 burst during the SWR windows.**
CA1 PYR fires 10.0 Hz inside and 9.6 Hz outside the windows (ff_s202). In the control runs
(id14) it fires even less inside: 9.2 / 8.8 / 9.0 Hz inside vs 9.8 Hz outside. In real SWRs, CA1 pyramidal cells fire several times more than at rest. Here
the pattern is only a +6–12% change on top of a constant 10 Hz drive, so every cortical stage
has to pull a small difference out of a large constant input.

### 11. EC LV fix in the full model; mPFC loses its drive

New opt-in flags (branch `ec-ff-inhibition`): `--ec-lv-ie-shift X` (adds X to every EC LV
cell's I_e, default 0) and `--ec-lv-ff-inhib W` (feedforward PV pool onto EC LV, N_lv/10
cells, same wiring as the EC LII pool). The lesion zeroes CA1 input to both pools.

Runs: section 9 config + `--ec-lv-ie-shift -1 --ec-lv-ff-inhib -0.25`, seeds 202/303/404
(`out/lv_s*.h5`). Control: section 9 runs (`out/ff_s*.h5`).

| stage | control (ff) z | with EC LV fix (lv) z, p |
|---|---|---|
| EC LII | +0.52 / +0.41 / +0.31 | +0.48 / +0.58 / +0.47, all p 0.001 |
| **EC LV** | −0.00 / +0.04 / +0.00 (n.s.) | **+0.15 (0.003) / +0.21 (0.001) / +0.23 (0.001)** |
| mPFC | −0.11 / −0.16 / +0.11 | +0.05 / +0.06 / +0.05 (p 0.06–0.28) |

- EC LV: 21.5–22.7% active (control 71–74%). Decoder 0.43 / 0.36 / 0.57 (p 0.019 on s404).
  The slice predicted z ≈ +0.17–0.18; the full model gives +0.15–0.23.
- **mPFC is now almost silent: 1.5–1.7% active (control 32–39%).** Its only feedforward input
  is EC LV (K=20), and that drive was set for the old 73%-active EC LV. G2 is skipped on all
  seeds ("assembly too small to cue and score").

Result: the pattern now reaches EC LV on 3 seeds. The next step, EC LV → mPFC, needs its drive
re-balanced for a sparse EC LV before mPFC can be tested.

### 12. Why CA1 has no SWR burst: CA3 sits in a high, constant-drive state

Check: CA3 SUP and CA1 PYR rate inside the SWR windows vs outside, per epoch (id14 runs).
There is no burst in any epoch, also not in epoch 0, the only epoch with the SWR background:

- CA3 SUP: 19.1 / 21.7 Hz (epoch 0, inside / outside), then 20–22 / 20 Hz in every epoch.
- CA1 PYR: 10.5 / 10.4 Hz (epoch 0); over all epochs 9.0 Hz inside vs 9.8 Hz outside.

**Test 1: no theta** (new flag `--no-theta`, branch `ec-ff-inhibition`; section 7 config,
3 seeds, `out/nt_s*.h5`). Theta and SWRs do not occur together in real sleep, so theta during
the sleep epochs was a likely cause. Result: no burst either. CA3 SUP fires more without theta
(26 Hz inside and outside, vs 20 Hz), probably because theta also drove the CA3 interneurons.
CA1 10.3–10.6 inside vs 9.8–10.0 Hz outside. Replay over all ripples: forward ρ +0.28–0.30
(control +0.26–0.42), reverse −0.22 to −0.39 (control −0.29 to −0.37). So theta is not the cause.

**Cause: the constant Poisson drive onto CA3 SUP is about 14× larger than the SWR drive.**
Rate × weight per CA3 SUP cell, from `build_replay_network` defaults with `--dg`:

| drive | rate × weight (per cell, per s) | when |
|---|---|---|
| tonic (stands for EC/recurrent background) | 600 Hz × 3.0 = 1800 | always |
| EC → CA3 | 530 Hz × 2.0 = 1060 | always |
| CA3 drive | 400 Hz × 2.0 = 800 | always |
| theta (mean) | 1100 Hz × 0.8 = 880 | always |
| **sharp wave + ripple** | 280 × 0.35 + 1100 × 0.15 = **263** | epoch 0 windows only |

(The tonic and EC weights get the heterogeneity compensation `wcomp_w`, ×2.3 here, so the
constant part is even larger.) The replay trigger and scaffold are strong but brief (16 ms and
4 ms per group) and hit one group at a time.

So CA3 has no quiet baseline: it fires at ~20 Hz with 99.8% of cells active all the time, and
a "ripple" only reorders spike timing. Real CA3/CA1 pyramidal cells fire at about 1 Hz or less
in sleep and several times more during SWRs. Every downstream stage then has to read a small
pattern difference on a large constant input (sections 8–10).

Not tested: lowering the constant CA3/CA1 drive. That changes the whole hippocampal operating
point (DG, replay and STC were all calibrated at this point), so it is a science change for
`tinyHippo`, not a quick flag. (Tested later as an opt-in flag, `--ca3-drive-scale`, section 14.)

### 13. Reverse replay with EC LII inhibition: 7 seeds; inhibition sweep on the slice

Runs: section 7 config, seeds 505/606/707/808 (control `out/id14_s*.h5`, `--ec-lii-ff-inhib -0.25`
`out/ff_s*.h5`), plus seeds 202/303/404 from section 9. `id14_s909` done; `ff_s909` stopped, deleted.

| 7 seeds × 14 blocks (n = 98) | control | inhibition | paired Wilcoxon p |
|---|---|---|---|
| forward ρ | +0.330 | +0.320 | 0.88 |
| reverse ρ | −0.306 | −0.248 | **0.011** |

Reverse is weaker on 6 of 7 seeds (s707 −0.31 → −0.33). Result: **EC LII inhibition weakens
reverse replay a little (about −0.06 ρ); forward is unchanged.** Cause not checked.

Slice sweep (seeds 202/303/404, `ec_slice.py` with `win:`/`kout:` options): the result depends on
total inhibition (weight × PV inputs per cell). Weaker than −0.15 (×40): ≥ 3% active, pattern
weak or lost. −0.25: 1.6–1.8% active, z +0.48–0.51, decode 0.64–0.71 (p ≤ 0.018) on all 3.
−0.35: no better. Weak CA1→PV drive (w 0.15): worse. So −0.25 stays. Sparse code is not the
cause of the weak full-model decoder (0.43–0.64); difference to the slice not checked (STC?).

CA3 tonic drive: added upstream in 18cfbe6 (2026-08-04) on purpose (without it consolidation
failed at 12%). His comment expects CA3 ~7.5 Hz; full-loop runs show ~20 Hz. Asked him; not changed. (He
answered on 2026-11-12; the drive became an opt-in flag in section 14.)

### 14. Lower CA3 drive + stronger EC LV → mPFC: the pattern reaches mPFC on 3 seeds

Upstream guidance (2026-11-12): bio plausibility is not critical, change the drive if needed. Branch `ca3-drive`.

New opt-in flags (defaults keep old behaviour):
- `--ca3-drive-scale S`: multiplies the constant Poisson inputs to CA3 (tonic, EC, drive). Default 1.
- `--swr-bg-gain G`: sharp-wave/ripple background in every epoch (default: epoch 0 only), rates × G,
  via numpy-drawn spike_generator trains. Off by default.
- `--w-eclv-mpfc W`: EC LV → mPFC weight (default 1.8 mV).

Pilot, seed 202, 6 blocks, section 11 config (`lv_s202` flags):
- Drive 1.0 / 0.7 / 0.5 / 0.35: CA3 20.6 / 14.0 / 10.1 / 7.2 Hz, but in-SWR = outside at every
  value (no burst). Pattern z downstream improves at 0.7 and 0.35 (CA1 +0.26 → +0.78 / +0.58,
  EC LV +0.04 → +0.36 / +0.24, mPFC +0.02 → +0.36 / +0.25). Replay at 0.35: +0.40 / −0.45.
- `--swr-bg-gain` 1–3: no burst. Rates in the window go DOWN (ratio 0.4–0.9): the background
  also drives CA3 and CA1 interneurons, and inhibition wins. Not used further.
- Note: 4 full runs at once filled 16 GB RAM (swap 8.3/9.2 GB) and ran ~10× slower. Use 2.
- mPFC weight at drive 0.35: w 3 / 4.5 / 6 / 9 → mPFC active in SWR 16 / 54 / 88 / 100%;
  G2 skipped / +0.024 (p 0.32) / **+0.060 (p 0.020)** / 0.000. w 9 saturates mPFC.

Confirmation, seeds 202/303/404, 14 blocks, `--ca3-drive-scale 0.35 --w-eclv-mpfc 6`
(`out/cx_s*.h5`), against section 11 (`out/lv_s*.h5`, drive 1.0, w 1.8):

| | section 11 | drive 0.35 + w 6 |
|---|---|---|
| CA1 z | +0.48 / +0.62 / +0.67 | +0.60 / +0.75 / +0.58 |
| EC LII z | +0.48 / +0.58 / +0.47 | +0.60 / +0.77 / +0.68 |
| EC LV z | +0.15 / +0.21 / +0.23 | +0.19 / +0.40 / +0.29 (all p ≤ 0.002) |
| EC LV decoder (counts) | 0.43 / 0.36 / 0.57 | **0.86 / 0.93 / 0.71** (p ≤ 0.007) |
| mPFC z | +0.05 / +0.06 / +0.05 (n.s.) | **+0.44 / +0.52 / +0.45** (p ≤ 0.002) |
| mPFC decoder (rate+timing) | 0.21 / 0.43 / 0.43 | 0.86 (p 0.001) / 0.36 / 0.71 (p 0.017) |
| G2 specificity | skipped | −0.002 (p 0.54) / +0.064 (p 0.018) / +0.011 (p 0.29) |
| replay fwd / rev | — | +0.38/−0.39, +0.31/−0.32, +0.48/−0.44 |

CA3 ~9 Hz, CA1 ~6 Hz; still no in-SWR burst (ratio 0.96–1.08).

Result: **pattern identity now reaches mPFC on all 3 seeds** (z and, on 2/3, the decoder).
**G2 is still not met** (needs p < 0.01; best +0.064, p 0.018 on s303). Two changes at once
(drive and mPFC weight), 1% only. w was picked by mPFC activity and G2 on one pilot seed.
Next: what limits G2 (mPFC recurrent learning, cue size), and a 12% check.

S0 check with all new flags off: digest 8631eb29…, same as sections 6–13. Default runs unchanged.

### 15. LLM layer, code structure and repo layout (2026-11-13, branch `llm-work`)

Branch `llm-work` = `ca3-drive` + `llm-l0` (merged clean). The fork now has only `main` and
`llm-work`; `shim`, `ec-ff-inhibition`, `ca3-drive` and `llm-l0` were fully contained and deleted.

LLM layer (`llm/`):
- No-recall threshold, L0 benchmark, tfidf, picked on seeds 0–2, checked on 3–4:

  | threshold | recall@1 (0–2 / 3–4) | false recall (0–2 / 3–4) |
  |---|---|---|
  | 0.0 (old default) | 0.78 / 0.71 | 0.92 / 0.94 |
  | 0.5 | 0.77 / 0.70 | 0.46 / 0.19 |
  | **0.6 (new default)** | 0.64 / 0.61 | 0.12 / 0.06 |
  | 0.7 | 0.47 / 0.38 | 0.00 / 0.00 |

- Bug: the stub tokenizer matched only `[a-z0-9]`, so Russian memories were never found. Fixed.
- The agent paraphrased cues ("кот любимая еда", score 0.3 < 0.6). It now cues with the
  user's own words and retries once. Live check with the API key: "what does my cat eat" found,
  "my dog's name" → "don't remember" (correct), "colour of my car" vs "blue Toyota" not found
  (no shared words; needs embeddings).
- `SlotBank` (joint plan D3-a): each memory takes the lowest free slot; slot s = model pattern s
  (`--n-patterns N --n-groups N`); `CapacityError` when full. Not wired to a model backend yet.

Model code:
- New opt-in flags: `--n-groups`, `--n-mpfc`, `--mpfc-rec-a`, `--mpfc-rec-wmax`, `--mpfc-w-ei`.
- The ~1400-line `__main__` block of `replay_scaled.py` is split into step functions
  (`build_model`, `run_consolidation`, `run_cortical_recall`, …) sharing state on `run`.
  Bit-identical to before on S0 (8631eb29…), `--pattern-completion` and `--homeostasis`.
- Regression found and fixed: `viewer/export_wiring.py` read populations from module globals,
  which moved into `main()`. `main()` now keeps its state on `replay_scaled.last_run`.
  Rebuilt wiring of `s0_fix` matches the old file in all 6.0 M connections.

Repo layout: scripts moved to `analysis/`, `plots/`, `calibration/`, `hpc/`, `legacy/`; docs to
`docs/`; images to `figures/`. 38 doc links rewritten. `check_nest.py` (NEST 2 API) and a stale
copy of `make_paper_figure.py` removed. All 19 scripts/checks ran once on real data after the move.

### 16. Capacity: 3, 10 and 30 memories (1%, seeds 202/303)

Config `cx` (section 14). One CA3 group per memory at 10 and 30 (`--n-patterns N`, and
`--n-groups 30` for 30). Blocks: 14 / 40 / 90 (≈4.7 / 4 / 3 per memory).

Pattern read off without training: in each block, the memory whose home groups fire most
(chance = 1/N):

| layer | 3 (chance 33%) | 10 (chance 10%) | 30 (chance 3%) |
|---|---|---|---|
| CA3 SUP | 100 / 100% | 100 / 100% | 98 / 99% |
| CA1 PYR | 86 / 100% | 75 / 88% | 29 / 31% |
| EC LII | 93 / 100% | 68 / 70% | 8 / 2% |
| EC LV | 64 / 79% | 30 / 38% | 6 / 6% |
| mPFC | 71 / 71% | 52 / 50% | 7 / 4% |

Cells per memory group at 30: EC LII 33, mPFC 3–4. The trained leave-one-block-out decoder
(`decode_identity.py`) agrees at 3 and 10 (EC LII 0.60–0.68, CA1 0.40–0.75 at 10) and is at
chance at 30 everywhere (only 2 training blocks per memory).

Result: **at 1%, ~10 memories reach cortex; 30 stay in the hippocampus** (CA3, CA1). Cortex
has too few cells per memory. For the LLM path at 1%: N ≤ 10, read the slot from CA1 or EC LII.
At 10 memories one group per memory means no sequence, so replay ρ is not defined.

### 17. Remote memory (G2): mPFC recurrent learning has almost nothing to learn from

Each mPFC cell: 20 recurrent inputs at 0.9 mV; Hebbian step 0.02 mV per SWR window.
Co-firing of mPFC pairs inside SWR windows (28 windows per run, ~6 of 120 cells active per
window):

| run | same-pattern pairs | other-pattern pairs | ratio |
|---|---|---|---|
| cx_s202 | 0.58 | 0.19 | 3.1 |
| cx_s303 | 0.65 | 0.19 | 3.5 |
| cx_s404 | 0.57 | 0.23 | 2.5 |

The direction is right (same-pattern pairs co-fire ~3× more), but a pair co-fires < 1 time per
run, so the learned weight change is ~0.01 mV: no assembly forms.

Variants (G2 specificity, own − others; pass = > 0 at p < 0.01):

| variant | seed 202 | 303 | 404 |
|---|---|---|---|
| baseline `cx` | −0.002 (p 0.54) | +0.064 (p 0.018) | +0.011 (p 0.29) |
| A: `--mpfc-k-rec 40 --mpfc-rec-a 0.1 --mpfc-rec-wmax 4` | +0.023 (p 0.21), mPFC fires before the cue | | |
| B: `--mpfc-w-ei 6` | +0.008 (p 0.29) | | |
| A + B | +0.012 (p 0.26) | | |
| `--mpfc-w-rec 3` | +0.030 (p 0.21) | | |
| `--mpfc-rec-a 0.3 --mpfc-rec-wmax 4` | **+0.050 (p 0.005)** | +0.023 (p 0.20) | −0.001 (p 0.55) |
| `--mpfc-rec-a 1.0 --mpfc-rec-wmax 4` | +0.044 (p 0.005), baseline not silent | | |
| `--n-mpfc 360` | −0.009 (p 0.69) | −0.012 (p 0.77) | +0.040 (p 0.0005) |

Result: **G2 not met.** The single-seed passes (rec-a 0.3 on 202, n-mpfc 360 on 404) do not
replicate; with ~13 variants tested, 1–3 chance passes are expected. mPFC 360 also does not
improve the mPFC decoder (0.57 / 0.50 / 0.79 vs 0.86 / 0.36 / 0.71). The limit is the number of
co-firing events, not the weights. Not yet tried: more sleep epochs (more SWR windows); a more
active mPFC during replay.

Open items (superseded by the list at the end of section 18):
- Remote memory (G2): more SWR windows, or more mPFC activity during replay.
- Capacity beyond 10 at 1%: more cortical cells per memory, or overlapping codes (2–3 groups
  per memory).
- `HippoBackend`, recall probe with K repeated cues, state checkpoint: after the above.

### 18. Is the cortical trace learned? No-plasticity control, a Hebbian bug, and G2 again (2026-11-13)

All runs: `cx` config (section 14), 3 memories, 14 blocks, seeds 202/303/404. Two new opt-in flags,
defaults unchanged (with the flags off the code paths are the old ones):
- `--no-stc-hook`: keep the `--stc` epoch structure, skip CA1→EC learning. With `--no-mpfc-assoc`
  this switches off all learning in the `cx` config.
- `--hebb-keep-strong`: in both mPFC Hebbian hooks, potentiation never lowers a weight.

Runs: `np_*` (no learning), `ks_*` (`--hebb-keep-strong`), `kr_*` (+ `--mpfc-rec-a 0.3
--mpfc-rec-wmax 4`), `kd_*` (+ `--mpfc-k-rec 60 --mpfc-w-rec 0.3 --mpfc-rec-a 0.1
--mpfc-rec-wmax 1.4 --g2-trials 12`). Wall time 19–38 min per batch of 3.

**1. Control without learning.** Template readout (chance 33%), cx → np:
CA1 86/100/93 → 71/86/86%, EC LII 93/100/93 → 86/86/100%, EC LV 64/79/64 → 64/79/57%,
mPFC 71/71/79 → 71/79/79%. G2 −0.002/+0.064/+0.011 → +0.070/+0.031/+0.009.
Result: **the identity seen in cortex in sections 14–17 is carried by the built-in group wiring,
not learned.** Learning added nothing measurable.

**2. Bug: the mPFC Hebbian step clamped weights DOWN.** `w = min(w + A, w_max)` with the hook's
`w_max = 2.4`, but section 14 set `--w-eclv-mpfc 6`. Every co-active EC LV→mPFC synapse was cut
from 6 to 2.4 (568/2400 in cx_s202; mean 6.0 → 5.1). Recurrent mPFC weights above 2.4 had the
same problem. With `--hebb-keep-strong` (ks): EC LV→mPFC stays at 6.0, mPFC active cells per SWR
window 6 → 19–23, recurrent own−other weight +0.022/−0.013/+0.036 mV (cx: −0.019/−0.056/−0.010).
G2 +0.052/−0.084/−0.022.

**3. Room to learn (kr).** Recurrent own−other weight **+0.29/+0.25/+0.21 mV on all 3 seeds**
(w0 2.07; 91–141 synapses at w_max). First learned, pattern-specific cortical trace in this
config. G2 −0.021/+0.017/−0.018: the cue gives a global burst, not the own assembly. Expected:
an uncued cell gets ~1.7 inputs from a 10-cell cue at K = 20 (see `--mpfc-k-rec` help), so
+0.29 mV per synapse is ~0.5 mV.

**4. Denser recurrent wiring (kd, K = 60, same total weight).** Own−other +0.044/+0.024/+0.019 mV
(≈ 4% of w0, kr ≈ 14%). G2 +0.014/+0.013/+0.020 (p ≥ 0.18). Pre-cue baseline is 0.5–0.76 of
the assembly on 2 seeds (kr_s303 too: 0.35–0.61): after the lesion the priming drive makes mPFC
fire without a cue, so the G2 test is not valid on those runs. mPFC readout dropped to 64%.

Result: **G2 still not met.** What changed: learning in mPFC now works and is pattern-specific
(kr, 3/3 seeds); before the fix it worked against the pattern. What blocks G2 at 1%: sparse
recurrent input per cue, and a priming state that is often not silent before the cue. Not fixed by learning rate or in-degree alone.

**5. Priming sweep (kr flags + `--g2-trials 12`, seed 303, `pr*_s303`).** `--cr-prime-rate`
120 (kr) / 90 / 60 / 30 Hz: pre-cue baseline 0.35–0.61 / 0.74–0.91 / 0.00–0.22 / 0.16–0.42;
G2 +0.017 / +0.001 / +0.014 / −0.014 (p ≥ 0.22). The baseline does not follow the priming.
Cause: the lesion zeroes only CA1 → cortex. EC LV keeps firing at 2.7 Hz (its own background,
section 10) and drives mPFC through the 6 mV EC LV → mPFC weights, so mPFC fires at ~1.9 Hz
before any cue. That firing carries no pattern and swamps a cue whose learned effect is
~0.5 mV per cell.

Result: **at 1%, G2 cannot be shown with these mechanisms.** The learned trace exists in the
weights (kr, 3/3 seeds), but the recall test cannot read it out: too few recurrent inputs per
cue, plus pattern-free EC LV drive after the lesion.

**6. S0 check after the new flags.** S0 config (1 thread, 4 SWR, seed 202) on `02ff44b` and on
the new code: same digest `8631eb29…`. The flags do not change the model when off. Both differ
from the 11 Nov reference `2b17274a…`; the commits merged since then (fa4b449, 284b86a, …) caused
that, not these flags. Side note: the same config at 3 threads diverged at 3.9 s between old and
new code, which are equivalent, so 3-thread runs are probably not always bit-identical. Not
checked further.

**7. Lesion also cuts EC LV → mPFC (`--lesion-eclv-mpfc`, opt-in).** The probe comment assumes
"EC LV is silent" after the lesion; in this config it is not (item 5). The flag zeroes the 2,400
EC LV → mPFC synapses at the lesion. kr flags + `--g2-trials 12`, `lz_s*`:

| run | pre-cue baseline | G2 own − others | p |
|---|---|---|---|
| lz_s202 (learning) | 0.000 | −0.000 | 0.51 |
| lz_s303 (learning) | 0.000 | +0.025 | 0.001 PASS |
| lz_s404 (learning) | 0.000 | +0.016 | 0.001 PASS |
| lzn_s303 (no plasticity) | 0.000 | +0.033 | 0.0005 PASS |
| lzn_s404 (no plasticity) | 0.000 | +0.010 | 0.039 |

The flag fixes the baseline (0 on every run). But the no-plasticity control passes G2 as well
(s303 even higher), so **the G2 passes come from the built-in group wiring, not from sleep.**
The effect is ~1 extra cell of ~14 uncued per trial. At 1%, G2 cannot tell learned from wired.

Open items:
- Report own−other recurrent weight as the consolidation readout next to G2. G2 alone needs a
  no-plasticity control on every seed (item 7).
- 12%: run `kr` flags (`--hebb-keep-strong --mpfc-rec-a 0.3 --mpfc-rec-wmax 4`). Scale alone
  does **not** remove the 1.7-input limit: inputs per uncued cell = K × (cue size / N), and the
  cue is a fixed fraction of N. At 12% (N 1440, cue 124, K 20) it is still ~1.7. `--mpfc-k-rec`
  must rise at 12% too.
- Lesion: use `--lesion-eclv-mpfc` (item 7); the baseline problem is solved.

### 19. Pre-registration: is mPFC pattern identity after the lesion created by sleep replay? (2026-11-14)

Written before any run of this design. The pilot (below) is a feasibility check, not part of the test.

**Claim.** With random cortical wiring, the identity of a replayed pattern can be decoded from
mPFC after the hippocampal lesion, and this identity is created by SWR replay plus learning,
not by the wiring.

**Fixed config.** Section 18 `lz` flags (1%, 3 patterns, `--threads 3`, `--lesion-eclv-mpfc`,
`--g2-trials 12`, `--cr-cue-frac 0.4`) with `--cortex-group-frac 0` (random CA1→EC LV,
EC LII→EC LV, EC LV→mPFC and mPFC recurrent wiring), plus `--g2-fixed-cue --save-epoch-weights`.
Hippocampal group wiring (Schaffer, CA1→EC LII at 0.7) stays: it carries the pattern to cortex.
Input identity = the CA3 group sequence injected in each SWR (`--pattern-source ca3`;
`ca3_sup/group_ids` and `epoch_pattern` in the HDF5). There is no separate EC LII input
pattern in this mode.

**Design.**
- Learning: on (`--hebb-keep-strong --mpfc-rec-a 0.3 --mpfc-rec-wmax 4`) / off
  (`--no-stc-hook --no-mpfc-assoc`).
- Replay: intact / random. Random = each SWR drives the same number of CA3 cells with the same
  spikes, but the cells are drawn at random, not from the pattern's groups. Needs a new opt-in
  flag (not written yet; this is a model change, so it also goes to upstream `tinyHippo`).
- SWR count: 3, 6, 12, 24 (1, 2, 4, 8 replays per pattern, equal across patterns).
- Capture-blocked arm: learning on, intact replay, 12 SWR, `--prp-threshold 999`.
- 17 cells. Seeds: n = max(10, power-analysis n), same seed list in every cell, so runs pair
  by seed (same wiring).
- Changes from the first draft of this design, decided 2026-11-14: SWR levels {0, 2, 7, 14} replaced
  (0 SWR defines no mPFC assemblies to cue; 2 SWR never replays pattern 2; 7 gives 3/2/2).
  Lesion delay and criterion (d) dropped: the model has no time-dependent process between
  learning and lesion, so a delay can only mean more SWRs.

**Primary readout** (`analysis/decode_postlesion.py`). Per post-lesion cue trial: spike count of
each mPFC cell in [cue, cue + 80 ms], with every cue cell of every pattern removed (so the
decoder cannot read the cue itself). L2 logistic regression, stratified 4-fold CV × 5 repeats,
chance 1/3; null = 1000 label shuffles. Shuffle-corrected MI (bits) from the pooled confusion
matrix. Per seed: Δ = acc(learn on) − acc(learn off), same replay and SWR level. Group level:
mean Δ with a bootstrap 95% CI over seeds (10,000 resamples).

**Secondary readouts.** Recurrent own−other weight (mV). EV/REV (Kudrimoti 1999) on mPFC cell-pair
correlations of 10 ms counts: TASK = consolidation SWR windows, POST = post-lesion trials (cue
cells removed), PRE = the same seed's learning-off run POST (same wiring, no learning).
ICA assemblies (Lopes-dos-Santos 2013: Marchenko–Pastur count, FastICA patterns) from TASK,
activation strength in POST. Secondary readouts do not decide pass/fail.

**Power analysis.** From the pilot paired Δ at 12 SWR: n = ((1.96 + 0.84) · sd(Δ) / mean(Δ))²
(two-sided α 0.05, power 0.8), at least 10. If mean(Δ) ≤ 0 in the pilot, stop and report
instead of scaling.

**Exclusions** (decided now, applied blind to condition). A run is excluded if the G2 probe
skips (assembly < 4 cells) or the pre-cue baseline of any assembly is > 0.05. Excluded runs
are listed, never replaced by a new seed.

**Falsification.** The claim fails if any of these holds:
- (0) At 24 SWR, intact replay: CI of Δ includes 0 or lies below it.
- (a) Learning-off runs (any replay) or learning-on random-replay runs decode above chance:
  the bootstrap CI of the cell's mean accuracy lies above 1/3 in any of these cells.
- (b) Decoding does not rise with SWR count: Spearman ρ between SWR count and per-seed Δ
  (intact replay), bootstrap CI over seeds includes 0 or lies below it.
- (c) The capture-blocked arm keeps the trace: CI of its Δ (vs learning off, 12 SWR) lies
  above 0. Stated prediction: (c) will probably fire, because `--prp-threshold` gates only
  CA1→EC LII capture, while the post-lesion trace lives in mPFC recurrent weights, which learn
  by a Hebbian rule that capture does not gate. A fire is reported as is.

**Pilot (feasibility only).** Random wiring, intact replay, 12 SWR, seeds 202/303, learning on
(`out/idp/L_s*`) and off (`out/idp/N_s*`). Question: can learning create any decodable identity
without built-in cortical groups? Code for the pilot: opt-in `--g2-fixed-cue` (one cue subset per
pattern, exported as `g2_recall/cue_sets`) and `--save-epoch-weights` (`epoch_weights/`).

**Pilot result (2026-11-14).** 4 runs, 21–23 min each, `out/idp/`. All pre-cue baselines 0, no
exclusions. S0 check with both new flags off: digest `8631eb29…`, same as section 18 item 6.

The pre-registered readout is **not valid** and was replaced (fixed before main runs, so the
pre-registration above is superseded on this point):
- A decoder trained and tested on post-lesion trials decodes the cue in the no-learning runs
  (0.56 / 0.78, chance 0.33). A fixed cue drives the same random targets on every trial
  (N_s303: cue 0 fires one cell on 12/12 trials), so it reads "which cue", not "which memory".
- New readout: fit on the sleep SWR windows (one sample per epoch, label = replayed pattern),
  test on the post-lesion trials, all cue cells removed. Null: shuffle the **sleep** labels and
  refit. A trial-label shuffle is wrong with a fixed cue, because trials of one cue are not
  independent. This also makes G2's own p-value invalid under `--g2-fixed-cue`.

| run | responsive trials | decoder acc (null 95%) | p | G2 own−others | own−other w change, epoch 1→12 (mV) |
|---|---|---|---|---|---|
| L_s202 (learning) | 25% | 0.36 (0.44) | 0.40 | +0.026 | +0.31 |
| N_s202 (none) | 44% | 0.38 (0.46) | 0.47 | 0.000 | — |
| L_s303 (learning) | 17% | 0.28 (0.39) | 1.00 | 0.000 | +0.18 |
| N_s303 (none) | 53% | 0.52 (0.63) | 0.28 | +0.006 | — |

1. **No learning effect after the lesion.** All 4 runs decode at chance. Δ (learning − none):
   decoder −0.02 / −0.24, G2 +0.026 / −0.006.
2. **Learning changes weights on both seeds by a similar amount** (+0.31 / +0.18 mV). Use the
   change, not the final value: with `--het 0.30` and only 11–25 synapses inside the assemblies,
   the random starting offset is ±0.15 mV (seen: +0.20 / −0.16 after epoch 1).
3. **Cause: the input to mPFC is not selective.** With random cortical wiring, mPFC fires almost
   the same cells for every pattern during sleep (Jaccard of active sets: same pattern 0.44–0.58,
   different patterns 0.51–0.52). The assemblies (5–7 cells) are picked mostly from noise.
4. **Little to read after the lesion:** only 3–6 non-cue mPFC cells fire, on 17–53% of trials.

Result: at 1% with random cortical wiring the trace fails at the input, not at learning. Stop
rule met (decoder mean Δ ≤ 0): **not scaled.**

### 20. Can G2 detect a cortical trace of the size sleep learning makes? (2026-11-14)

**Pre-registration** (written before any Test A or B run).

Question: the §19 pilot learned +0.18 / +0.31 mV own−other recurrent weight and G2 saw nothing.
Is G2 too weak to see a trace of that size? If so, a G2 null (1% or 12%) says nothing about sleep.

Already done, not repeated: no-learning twins and `--lesion-eclv-mpfc` (§18), cortex-group-frac
0 and 0.7 with learning on/off (§18, §19), sleep-trained decoder (§19).

New opt-in code (S0 digest must stay `8631eb29…` with it off):
- `--plant-trace DW`: after the G2 assemblies are chosen and before the first cue, add DW mV to
  every recurrent mPFC synapse whose pre and post cells are in the same assembly. Test only.
  The weights are read back and checked. Count in `g2_recall` attr `n_planted`.
- `--save-epoch-weights` also saves `epoch_weights/mpfc_rec_pre` (before any learning).

Config: §19 pilot flags (12 SWR, 3 patterns, `--threads 3`), **without** `--g2-fixed-cue`. G2 uses
the default random cue subset per trial, so its trial-shuffle null is the one H17 uses.
The §19 decoder is dropped here: it needs `--g2-fixed-cue`, and a fixed cue breaks G2's null.

- **Test A:** learning off, cortex-group-frac 0, DW ∈ {0, 0.1, 0.3, 0.5, 1.0}, seeds 202/303/404
  (15 runs). Detected = G2 specificity > 0 at p < 0.01 on ≥ 2 of 3 seeds. Output: the smallest
  detected DW, plus mean specificity per DW.
  Validity check: a DW = 0 run with p < 0.01 means the null is too narrow; report it.
  Stop rule: if DW = 0.5 is not detected, skip Test B and report that G2 cannot test the claim.
- **Test B (optional):** cortex-group-frac 0.2 and 0.4 × learning on/off × seeds 202/303/404
  (12 runs). Per seed: Δ = learning − no learning for G2 specificity; own−other weight change
  (final − pre) for learning runs. Bootstrap 95% CI over seeds.

Known caveat: 3-thread runs repeat in mPFC and in sleep (2 identical runs, 0 differences), but
the hippocampus diverges after sleep (~3084 ms), and one earlier smoke run picked different
assemblies (9 vs 4 cells) with the same config; that run could not be rechecked. Seeds, not
reruns, are the unit of replication.

**Result, Test A (15 runs, `out/pt/A_dw*_s*.h5`): G2 detects no planted trace, even 1.0 mV.**

G2 specificity (p), from `g2_recall` attrs. Planted synapse count in brackets.

| DW mV | s202 | s303 | s404 |
|---|---|---|---|
| 0   | +0.0045 (0.23) [0]  | +0.0019 (0.38) [0]  | 0 (1.0) [0] |
| 0.1 | +0.0027 (0.32) [38] | −0.0218 (1.0) [24]  | −0.0042 (1.0) [47] |
| 0.3 | −0.0013 (1.0) [52]  | +0.0019 (0.38) [43] | −0.0046 (1.0) [77] |
| 0.5 | +0.0045 (0.22) [63] | 0 (1.0) [12]        | 0 (1.0) [80] |
| 1.0 | +0.0106 (0.036) [38]| −0.0006 (0.62) [37] | +0.0130 (0.14) [35] |

1. No run reaches p < 0.01, so no DW is detected. The smallest detected DW does not exist in 0–1.0 mV.
2. Validity check passes: no DW = 0 run has p < 0.01.
3. Stop rule met (0.5 mV not detected). Test B not run.
4. Conclusion: at 1%, G2 cannot see a recurrent mPFC trace 3–5× larger than the one §19 learning
   made. A G2 null at 1% therefore says nothing about sleep consolidation.
5. Side finding: assembly size changes between runs of the same seed (s303: 5–10 cells; s404: 9–12)
   although the assemblies are chosen before the plant. This matches the §20 caveat on 3-thread runs.
   Small assemblies (5 cells, 12 planted synapses) give G2 even less to read.

Not tested: whether G2 detects a trace at 12% (more recurrent inputs per cell), or with a larger DW.

### 21. LLM step 3a: memories from the Nous database as EC LII spikes (2026-11-18)

Task: (3a) show database memories as spike sequences in EC, (3b) run consolidation,
(3c) read the consolidated associations from EC. Option A first: a memory takes one model slot
(`SlotBank`), slot s = pattern s; the text does not shape the spikes.

New code (S0 digest with the flag off: `8631eb29…`, unchanged):
- `llm/nous_export.py`: read-only export of active facts (oldest first, category `rule` skipped)
  from the Nous eval database (`nous_mab_wp`, over Tailscale), with slots. Output in `out/nous/`
  (not committed: it holds database text). Agent `mab-eval-prod_memory-8f18622a`, 3 facts:
  0 "Glenn L. Martin Company was founded by Glenn L. Martin", 1 "Ian Marter died in the city of
  London", 2 "Katniss Everdeen was created by Suzanne Collins".
- `--ec-memories FILE` (opt-in, needs `--pattern-source ec-lii`, n_slots = `--n-patterns`): saves
  slot/id/text in HDF5 group `ec_memories`. The EC LII drive itself is the existing place-field drive.
- `plots/plot_ec_memories.py`: EC LII raster per memory, cells sorted by home memory.

Config: §18 `kr` flags (cx + learning) with `--pattern-source ec-lii --place-field-sigma 0.15
--ec-pattern-base-rate 20 --ec-pattern-peak-rate 800 --ec-pattern-weight 1.5
--dg-ec-cluster-sigma 0.05` (the upstream JOB H8 values), 12 SWR. `em3` = no extra routing; `emr` = +
JOB H16 routing (`--mf-group-frac 0.7 --ec-ca3-k 12 --ec-ca3-w 1.0 --ec-ca3-group-frac 0.7`).

| run | EC LII z (decoder) | CA3 SUP z | CA1 z | EC LV z (decoder) | mPFC z |
|---|---|---|---|---|---|
| em3_s202 | +1.41 (1.00, p 0.0005) | +0.07 (p 0.16) | −0.05 | +0.07 (0.00) | −0.09 |
| emr_s202 | +1.41 (1.00, p 0.0005) | +0.09 (p 0.24) | +0.13 (p 0.20) | −0.03 (0.08) | −0.21 |
| emr_s303 | +1.37 (1.00, p 0.0005) | +0.18 (p 0.07) | +0.12 (p 0.27) | +0.10 (0.58, p 0.02) | −0.06 |

Result: **3a works at the input**: each memory drives its own EC LII band (raster
`out/em/em3_s202_raster.png`). **It does not reach the hippocampus**: CA3 stays at chance, so
nothing downstream can be consolidated. This repeats upstream RESULTS.md §31; the §32 routing
(CA3 z +0.42 there) gives only +0.09/+0.18 here. Not checked: why weaker than §32 (12 vs 14
blocks, `--ca3-drive-scale 0.35`, the cx cortex flags). 3b/3c not run: with CA3 at chance they
would only measure the wiring.

**Hybrid (`--pattern-source both`, new choice).** Both drives at once: the ec-lii place-field
drive on EC LII (the database memory, 3a) and the ca3 trigger/scaffold on CA3. So the
hippocampal pattern comes from the CA3 drive, not from the EC input (EC → CA3 fails at 1%,
above). 3b/3c therefore test consolidation of an already-encoded memory, not encoding.
Control `hyoff`: the same run with `--ec-pattern-weight 0` (EC drive off). Same flags as `em3`
otherwise, without `--dg-ec-cluster-sigma`. S0 with the new code: `8631eb29…`, unchanged.

| run | CA3 z | CA1 z (dec) | EC LII z (dec) | EC LV z (dec) | mPFC z (dec) | G2 (p) |
|---|---|---|---|---|---|---|
| hy_s202 | +1.10 | +0.73 (0.75) | +1.39 (1.00) | +0.44 (0.67) | +0.52 (0.58) | +0.008 (0.011) |
| hy_s303 | +1.07 | +0.49 (0.75) | +1.36 (1.00) | +0.42 (0.92) | +0.41 (0.92) | 0.000 (1.0) |
| hyoff_s202 | +1.07 | +0.81 (0.75) | +0.80 (1.00) | +0.46 (0.83) | +0.60 (0.75) | +0.100 (0.0005) |
| hyoff_s303 | +1.05 | +0.55 (0.50) | +0.46 (0.67) | +0.21 (0.42) | +0.34 (0.67) | +0.012 (0.04) |

z: all p ≤ 0.0005. Decoder = rate+timing accuracy, chance 0.33.

Result: **in the hybrid, the database memories reach CA3, CA1, EC LV and mPFC on both seeds.**
As expected, this comes from the CA3 drive: with the EC drive off, every stage still carries
the memory. The EC input adds identity mainly in EC LII itself (z +1.39/+1.36 vs +0.80/+0.46)
and, on s303 only, in EC LV (+0.42 vs +0.21). G2 passes only on `hyoff_s202`, without EC input,
so G2 says nothing about the EC input (and §20: G2 cannot see a trace at 1%).
Not done: 3c (associations read from EC after the lesion, against a no-learning twin).

**3c: is the memory in EC learned? (hybrid, learning vs no-learning twin).** `hyL` = the hybrid
flags (`out/em/hy.base`), rerun so the file has the new `stc/pre_gid`; `hyN` = the same plus
`--no-stc-hook --no-mpfc-assoc` (no plasticity anywhere). Seeds 202 and 303. New readout
`analysis/ec_weight_readout.py`: the learned CA1 → EC LII weight change, own memory minus other
memories (pre label = CA1 index % G, post label = EC LII `home_group`; null = permute the EC home
labels, 2000 times). `stc/pre_gid` is saved only with `--ec-memories`; S0 `8631eb29…`, unchanged.

| run | EC LII z (dec) | EC LV z (dec) | mPFC z (dec) | G2 (p) | CA1→EC LII own−other Δw (p) |
|---|---|---|---|---|---|
| hyL_s202 | +1.39 (1.00) | +0.45 (0.83) | +0.36 (0.83) | +0.043 (0.0005) | +0.0011 mV (0.17) |
| hyN_s202 | +1.38 (1.00) | +0.41 (0.83) | +0.49 (1.00) | +0.031 (0.0005) | 0 (no learning) |
| hyL_s303 | +1.36 (1.00) | +0.46 (0.92) | +0.43 (1.00) | +0.015 (0.004) | +0.0015 mV (0.066) |
| hyN_s303 | +1.37 (1.00) | +0.40 (1.00) | +0.49 (0.83) | +0.009 (0.016) | 0 (no learning) |

z: all p ≤ 0.0005. Decoder = rate+timing accuracy, chance 0.33. Mean CA1 → EC LII Δw is
+0.004 mV on w_init 0.30 (about 1.4%); L-LTP fraction own 0.019/0.014 vs other 0.021/0.013.

Result: **no learned association in EC at 1%.** Learning and no-learning twins are equal in EC
LII, EC LV and mPFC (differences ≤ 0.13 z, both directions). The learned CA1 → EC LII weights
change by about 1% and are not memory-specific (p 0.17 and 0.07). So the memory identity seen
in EC comes from the drive and the group wiring, not from consolidation (as WORKLOG §18).
G2 passes in the no-learning twin `hyN_s202` (p 0.0005): G2 here also measures wiring.
Not checked: a post-lesion recall probe in EC itself (the probe cues mPFC only); 12%.

## 22. Sleep learning in cortex and post-lesion recall (old §22–§31, §33, §34; 2026-11-18 to 11-20)

Merged on 2026-11-21. Old § numbers stay valid as labels; the full per-step text (configs, gates,
predictions written before each run) is in git at commit `37eb03f`. New sections
start at §39.

Question: does sleep (STC tag-and-capture on CA1 → EC LII, plus mPFC Hebbian learning) write
memory-specific traces into cortex when the wiring gives cortex no identity, and do those traces
give recall after the hippocampus is cut (G2, `--lesion-eclv-mpfc`)?
Mode: hybrid, cortex wiring random (`rw.base` = `hy.base` + `--ca1-ec-group-frac 0
--cortex-group-frac 0`). Learning vs twin (`--no-stc-hook --no-mpfc-assoc`). Seeds 202 / 303,
plus 404 / 505 in old §28. 1% only.

| old § | change tested | key result | gate | prediction |
|---|---|---|---|---|
| 22 | random cortex wiring | own−other Δw −0.2 / −0.5 µV (p 0.69 / 0.97); EC LV, mPFC at chance | FAIL | right |
| 23 | sparse, selective CA1: `--schaffer-w-scale 0.5 --schaffer-k 264 --schaffer-group-frac 1.0` | CA1 own/other 1.13 → 2.26; Δw +0.47 / +0.42 µV (p 0.0005 / 0.0125); L-LTP own = other (0.007) | FAIL (s303 p 0.0125) | partly |
| 24 | `--stc-ltp-tag-only --prp-threshold 6` | capture specific (own 0.038 / 0.030 > other 0.031 / 0.017); Δw +1.2 / +2.3 µV | specific PASS, size (≥ 4 µV) FAIL | partly |
| 25 | EC LII → EC LV: `--eclii-lv-k 60 --w-eclii-lv W` (s202) | default: EC LV not ripple-locked (EC LII volley ≈ 1 mV vs 15–24 mV gap). W 1.6: EC LV decoder 1.00. W 2.4: mPFC decoder 0.83 (mPFC 43% active) | PASS from W 1.6 | wrong, good direction |
| 26 | learning vs twin, G2 primary, W 1.6 / 2.4 | W 2.4: G2 +0.018 (p 0.0055) / +0.036 (0.0005), twins ≈ 0. W 1.6: p 0.03 | PASS at W 2.4 | wrong (predicted fail) |
| 27 | split twins: A = mPFC learns only, B = STC only | A +0.013 / −0.003, B +0.005 / +0.006: neither passes alone | — | wrong |
| 28 | seeds 404, 505 (4 × full / A / B / twin) | full passes 3/4, > twin 4/4; interaction I mean +0.021, CI [+0.006, +0.036] | replication 1/2; interaction PASS (weak) | 1 right, 2 wrong |
| 29 | interaction = more cortical co-firing? | full > A in EC LV / mPFC activity on 2/4 seeds | candidate rejected | — |
| 30 | G2 plant test (0.3 / 1.0 mV); gain check at W 2.0 | plants detected on 1 of 2 seeds, not monotonic; W 2.0: mPFC ≤ 0.35, G2 passes 1/2 | G2 unreliable; gain 1/2 | partly |
| 31 | dose: 6 / 12 / 24 SWR | no rise in weights or G2; s202 at 6 SWR best G2 (+0.061) with no L-LTP possible | FAIL both | 1 wrong, 2 right |
| 33 | fixed G2 assemblies (`--g2-assemblies-from`); `--random-replay` | I ≈ 0 (+0.006 / −0.001); A ≈ full on s202; full passes s202 only; random replay G2 ≈ 0 on both seeds while mPFC still learns | A FAIL (1/2); "replay needed" PASS | A right, B wrong |
| 34 | larger trace: `--stc-capture-factor 2.0 / 3.0` | Δw +7.1 / +7.2 and +12.1 / +8.3 µV (p 0.0005); G2 not better | size PASS | right |

Findings:
1. **CA1 → EC LII learning becomes memory-specific** with a selective CA1 (old §23), LTP-only tags and
   PRP threshold 6 (old §24). Its size can be raised to ≥ 4 µV (old §34, capture factor 2.0).
2. **EC LV and mPFC carry identity only with a strong EC LII → EC LV input** (W ≥ 1.6, K 60; old §25).
   That sleep identity is relayed, not learned: decoders are equal in learning and twin (old §26).
3. **Post-lesion recall comes from mPFC learning, not from STC** (old §33). The STC × mPFC interaction
   (old §28) came from the choice of assemblies. Recall needs real replay: random CA3 replay removes it.
4. **G2 is a noisy test.** Plants of the learned size are detected on 1 of 2 seeds (old §30). Full
   learning passes on 3/4 seeds (old §28) and 1/2 with fixed cells (old §33). No dose effect (old §31).
5. Claim 1 (blocking capture removes consolidation) is not supported here: with fixed assemblies, STC
   off (A) gives the same recall as full on s202 (old §33).

Open: a less noisy recall readout, or more seeds per condition; everything is a 1% pilot.
Config (W 2.4): `rw.base` + `--schaffer-w-scale 0.5 --schaffer-k 264 --schaffer-group-frac 1.0
--stc-ltp-tag-only --prp-threshold 6 --eclii-lv-k 60 --w-eclii-lv 2.4`. Frozen code `65bb32d`
(old §30, 31, 34) and `b386d9d` (old §33). New opt-in flags: `--stc-ltp-tag-only`, `--w-eclii-lv`,
`--eclii-lv-k`, `--plant-trace`, `--g2-assemblies-from`, `--random-replay`. S0 after each: `8631eb29…`.

## 23. The EC LII memory route, hop by hop (old §32, §35–§38; 2026-11-20 to 11-21)

Question: in EC LII mode (`--pattern-source ec-lii`: the database memory is the only pattern input),
does the memory travel EC LII → DG → CA3 → CA1 → EC LV with anatomical wiring?
Readout: `decode_identity.py` home-group z, block-label shuffle p. DG: scratch `dgid.py` (each GC gets
the pattern of the nearest ring centre, as the mossy-fibre grouping does). Rates in SWR windows
(300–420, 600–720 ms per block). Gate per hop: z ≥ +0.40 with p < 0.01 on ≥ 2 seeds, plus rate
validity. Code `6553b6b` (frozen `../thl-run`; new flag `--mf-k`, S0 `8631eb29…`). Base `out/em/em.base`.

| hop | best config | z per seed (202 / 303 / 404) | status |
|---|---|---|---|
| EC LII → DG | any | DG +1.27 to +1.41, 6–7% active | carried |
| DG → CA3 | `sD` | +0.41 / +0.51 / +0.47 | pass 3/3 |
| CA3 → CA1 | `c3` | 12 blocks +0.47 / +0.75 / +0.23; 24 blocks +0.55 / +0.62 / +0.30 | p < 0.01 on 3/3; size on 2/3 |
| CA1 → EC LV | runs in progress (step C) | `c3L` +0.08 / +0.16 / +0.07 | open |

**A. EC LII → CA3 (old §32, §35, §36).** CA3 SUP z (p ≤ 0.01 unless shown):

| arm | change vs `em.base` | CA3 z | note |
|---|---|---|---|
| `emr` | routing R = `--mf-group-frac 0.7 --ec-ca3-k 12 --ec-ca3-w 1.0 --ec-ca3-group-frac 0.7` | +0.09 (p 0.24) | reference |
| `rt1` / `rt3` | R or frac 1.0, + drive 1.0 | +0.13 / +0.11 (p ≈ 0.02) | drive scale is not the cause |
| `rt2` | routing frac 1.0 | +0.27 (p 0.04) | |
| `rt4` | R + `--ec-ca3-k 40 --ec-ca3-w 2.0` | +0.69 / +0.66 | passes, but not anatomical; CA1 +0.12 / +0.14 |
| `dg1` / `dg2` | R-like + `--mf-k 46` (frac 1.0 / 0.7) | +0.32 (p 0.004) / +0.23 (p 0.03) | |
| `dg3` | dg1 + `--ca3-drive-scale 0.2` | +0.44 / +0.37 / +0.38 | 1 of 2 seeds |
| `sA` | dg3 + `--mf-k 50` | +0.49 / +0.36 | FAIL |
| `sB` | dg3 + drive 0.1 | +0.53 / +0.42 | VOID: CA1 1.8 / 1.5 Hz; CA1 z +0.42 / +0.60 |
| `sC` | dg3 + `--pp-residual 0.7` | +0.31 / +0.30 (p 0.015) | DG drops to 4% |
| **`sD`** | dg3 + `--dg-ec-cluster-sigma 0.03` | **+0.41 / +0.51 / +0.47** | PASS; > dg3 on 2 of 3 seeds, mean gain +0.06 |

- DG carries the memory in every arm. It is lost on DG → CA3: the model's mossy in-degree is 15,
  rat 46–50 (RESULTS.md, Amaral et al. 1990; not checked in the source). With 6% GC active a CA3 cell
  gets about 1 mossy spike per window.
- The biological mossy in-degree (46) plus less non-specific CA3 drive carries it into CA3.
- No lever raised DG own z (+1.23 to +1.41). CA1 stays at chance with `sD` (+0.21 / +0.14 / +0.11).

**B. CA3 → CA1 (old §37).** Base `sD`. Seeds 202 / 303:

| arm | change | CA3 z | CA1 z (p) | CA1 Hz | gate |
|---|---|---|---|---|---|
| `c1` | `--schaffer-group-frac 1.0` | +0.37 / +0.44 | +0.21 (0.04) / +0.10 (0.30) | 3.4 / 2.8 | fail |
| `c2` | `--schaffer-k 264 --schaffer-group-frac 1.0` | +0.43 / +0.50 | +0.19 (0.10) / +0.32 (0.017) | 3.8 / 2.9 | fail |
| **`c3`** | `--ca3-drive-scale 0.1 --schaffer-w-scale 1.5` | +0.85 / +0.64 | **+0.47 (0.001) / +0.75 (0.0005)** | 3.9 / 3.9 | pass |
| `c4` | `--ca3-drive-scale 0.15` | +0.47 / +0.51 | +0.13 / +0.14 (0.21) | 2.4 / 2.1 | fail |

Then `c3` on seed 404: CA3 +0.38, CA1 +0.23 (p 0.011): fail. With 24 blocks (`c3L`, gate on all 3
seeds), z [95% interval over blocks]:

| seed | CA3 z | CA1 z | CA1 first / last 12 blocks |
|---|---|---|---|
| 202 | +0.80 [+0.63, +0.97] | +0.55 [+0.36, +0.73] | +0.53 / +0.57 |
| 303 | +0.59 [+0.37, +0.81] | +0.62 [+0.42, +0.81] | +0.75 / +0.48 |
| 404 | +0.50 [+0.33, +0.66] | +0.30 [+0.10, +0.50] | +0.23 / +0.36 |

All p 0.0005. Predictions held, except c3 on s404 at 12 blocks.
- CA1 noise comes from the CA3 background drive, not from foreign Schaffer inputs (c1, c2 fail).
- **CA1 carries the memory on 3 of 3 seeds** (24 blocks); the +0.40 size holds on 2 of 3.
- Seed-404 diagnosis (scratch `diag404*.py`, `mfchk.py`): input is equal on all seeds (EC LII,
  DG). CA3 reaches fewer of its home groups on s404 (z > +0.5 in 3/10 vs 9/10 and 6/10). CA3 → CA1
  transfer is the same on all seeds (block × group r +0.39 to +0.49). Which home groups win changes
  during sleep (half-to-half r +0.13 / +0.72 / +0.48), so the cause is at least partly competition
  between home groups, not the wiring draw. A group-level mossy map is not expected to help; not coded.
- Caveats: CA3 SUP fires only 1.3–1.6 Hz in SWR windows, low for a ripple. DG is 6–7% active (target
  2–4%). 1%, 3 threads.
- `c3` config: `em.base` + `--ec-ca3-k 12 --ec-ca3-w 1.0 --ec-ca3-group-frac 0.7 --mf-group-frac 1.0
  --mf-k 46 --dg-ec-cluster-sigma 0.03 --ca3-drive-scale 0.1 --schaffer-w-scale 1.5`.

**C. CA1 → EC LV (old §38, pre-registered 2026-11-21 before the runs; runs in progress).**
On `c3L` EC LV home z is +0.08 / +0.16 / +0.07 (p 0.0005), mPFC +0.07 / −0.05 / +0.03. EC LV fires
2.5 Hz in SWR windows and 3.6 Hz overall, so SWRs do not drive it: its intrinsic I_e (N(3.0, 1.5) − 1)
dominates (as in old §25). Wiring (`build_ec_lv`): CA1 → LV K 30 w 0.45, EC LII → LV K 20 w 0.8, both
with `--cortex-group-frac 0.7`; CA1-driven FF inhibition −0.25.
Risk: EC LII (z +1.4, the pattern input) can give EC LV identity without CA1. Superficial → deep EC
input is sparse in rat (not checked in a primary source), so cutting it is a fair control.
12 blocks, seeds 202 and 303. Arms (`c3` flags +):
- `e1`: `--cortex-group-frac 1.0`.
- `e2`: `--ec-lv-ie-shift -2` (less background, the lever that worked for CA3 and CA1).
- `e3`: `--w-eclii-lv 0` (control: CA1 is the only feedforward input to EC LV).
- `e4`: `--ec-lv-ie-shift -2 --cortex-group-frac 1.0`.
Gate: EC LV home z ≥ +0.40 with p < 0.01 on both seeds, and CA1 PYR keeps p < 0.01.
Validity (else void): EC LV 1–20 Hz in SWR windows; CA1 2–20 Hz.
Attribution: a pass counts as CA1 → EC only if it holds with `--w-eclii-lv 0`; that run comes next.
Prediction: e1 +0.15, e2 +0.20, e3 +0.05, e4 +0.30. All fail; e4 is closest.

**Result (step C).** EC LV / mPFC home z (p); rates in SWR windows / whole run. `c3` = the 12-block base.

| arm | EC LV z (p) | mPFC z (p) | CA1 z (p) | EC LV Hz | valid | gate |
|---|---|---|---|---|---|---|
| `c3` (base) | +0.11 (0.001) / +0.22 (0.0005) | +0.02 / +0.08 | +0.47 / +0.75 | 2.5 / 2.4 (all 4.9 / 4.7) | yes | fail |
| `e1` frac 1.0 | +0.16 (0.001) / +0.32 (0.0005) | +0.06 / +0.17 (0.003) | +0.37 / +0.82 | 2.5 / 2.6 | yes | fail |
| `e2` ie −2 | +0.17 (0.014) / +0.18 (0.017) | +0.01 / +0.12 | +0.25 (0.04) / +0.74 | **0.6 / 0.7** | **no** | void |
| `e3` no EC LII → LV | **−0.01 (0.29) / +0.09 (0.007)** | +0.01 / +0.11 | +0.51 / +0.68 | 2.3 / 2.5 | yes | fail |
| `e4` e1 + e2 | +0.31 (0.0005) / +0.44 (0.0005) | +0.11 / +0.28 (0.0035) | +0.50 / +0.66 | **0.7 / 0.6** | **no** | void |

- No arm passes. Prediction held: all fail, e4 closest (+0.31 / +0.44, but void: EC LV < 1 Hz).
- **Key finding (e3): in `c3`, EC LV identity comes from EC LII, not from CA1.** Without EC LII → LV,
  EC LV falls to −0.01 / +0.09 while CA1 still carries the memory (+0.51 / +0.68). CA1 → EC LV (K 30,
  w 0.45, CA1-driven FF inhibition −0.25) passes almost nothing.
- SWR windows lower EC LV (2.5 vs 4.9 Hz whole run): CA1 activity drives net inhibition onto EC LV.
- Less intrinsic drive (e2, e4) makes EC LV more selective but nearly silent.
- Status: CA1 → EC LV is the loss point. Untested levers: weaker CA1-driven FF inhibition
  (`--ec-lv-ff-inhib`, exists), a stronger CA1 → EC LV synapse (no flag yet). Each needs the e3 control.

## §39. Weaker CA1-driven FF inhibition onto EC LV (pre-registered 2026-11-21, before the runs)

Question: does CA1 → EC LV carry identity when the CA1-driven PV inhibition onto EC LV is removed?
§23 C found that SWR windows lower EC LV (2.5 vs 4.9 Hz) and that EC LV identity comes from EC LII.
`--ec-lv-ff-inhib 0` keeps the PV pool (numpy wiring, noise streams unchanged) with zero weight.
12 blocks, seeds 202 and 303, frozen code `6553b6b`. Arms (`c3` flags +):
- `f1`: `--ec-lv-ff-inhib 0`.
- `f2`: `f1` + `--w-eclii-lv 0` (control: CA1 is the only feedforward input).
- `f3`: `f1` + `--ec-lv-ie-shift -2 --cortex-group-frac 1.0` (`e4` without FF inhibition).
- `f4`: `f3` + `--w-eclii-lv 0` (control).
Gate (CA1 → EC LV claim): a control arm (`f2` or `f4`) has EC LV home z ≥ +0.40 with p < 0.01 on
both seeds, and CA1 PYR keeps p < 0.01. `f1` and `f3` only show the full-input effect.
Validity (else void): EC LV 1–20 Hz in SWR windows; CA1 2–20 Hz.
Prediction: EC LV SWR rate rises above the whole-run rate. z: f1 +0.20, f2 +0.05, f3 +0.40,
f4 +0.10. Controls fail: the CA1 → EC LV synapse (K 30, w 0.45) is too weak alone.

**Result (§39).** Home z (p), seeds 202 / 303. EC LV Hz: SWR windows vs same-length windows outside.

| arm | EC LV z (p) | mPFC z | CA1 z (p) | EC LV Hz | valid | gate |
|---|---|---|---|---|---|---|
| `f1` FF 0 | +0.09 (0.006) / +0.20 (0.0005) | +0.04 / +0.11 | +0.46 / +0.63 | 3.0 vs 3.1 / 2.9 vs 2.9 | yes | — |
| `f2` f1, no EC LII → LV | +0.04 (0.046) / +0.08 (0.008) | −0.05 / +0.08 | +0.34 (0.007) / +0.58 | 3.1 / 2.8 | yes | fail |
| `f3` f1 + ie −2 + frac 1.0 | +0.30 (0.008) / +0.28 (0.001) | +0.10 / −0.00 | +0.42 (0.010) / +0.49 | 1.1 / 1.0 | yes | — |
| `f4` f3, no EC LII → LV | +0.18 (0.027) / +0.29 (0.0015) | +0.06 / +0.11 | +0.41 / +0.64 | 1.0 / **0.9** | s303 **no** | fail |

- No control arm passes. Prediction: f1, f2 and f3 near the predicted values; f4 above (+0.18 / +0.29 vs +0.10).
- FF inhibition caused the SWR-window drop in EC LV: without it, SWR and outside rates are equal
  (3.0 vs 3.1 Hz). CA1 bursts still add no net EC LV firing. The predicted rise did not occur.
- With the default background (f1, f2), removing FF inhibition does not help: f2 ≈ e3.
- **First CA1 → EC LV signal: f4 (no EC LII input) +0.18 / +0.29 vs e3 −0.01 / +0.09.** f3 ≈ f4, so in
  this setting EC LV identity comes from CA1, not EC LII. Below gate size, and EC LV is at the 1 Hz floor.
- Open: `e4` + `--w-eclii-lv 0` (FF on) is not run, so the f4 gain is not yet attributed to FF removal
  vs to ie −2 + frac 1.0. Next lever: a stronger CA1 → EC LV synapse, to lift both z and rate.

## §40. Stronger CA1 → EC LV synapse (pre-registered 2026-11-21, before the runs)

Question: does a stronger CA1 → EC LV synapse lift EC LV identity from CA1 to the gate?
New opt-in flag `--w-ca1-lv` (default None = `build_ec_lv`'s 0.45). S0 digest `8631eb29…` unchanged.
Base = `f4` from §39 (`c3` + `--ec-lv-ff-inhib 0 --ec-lv-ie-shift -2 --cortex-group-frac 1.0
--w-eclii-lv 0`). EC LII → LV is off in every arm, so any EC LV identity comes from CA1.
At w 0.45, K 30 gives a 13.5 mV volley (0.68× threshold). 12 blocks, seeds 202 and 303. Arms:
- `g1`: `--w-ca1-lv 0.9` (2×).
- `g2`: `--w-ca1-lv 1.35` (3×).
Gate: EC LV home z ≥ +0.40 with p < 0.01 on both seeds, and CA1 PYR keeps p < 0.01.
Validity (else void): EC LV 1–20 Hz in SWR windows; CA1 2–20 Hz.
Prediction: EC LV SWR rate rises to 2–4 Hz (g1) and 4–8 Hz (g2). z g1 +0.30, g2 +0.30: CA1 home-group
modulation (10–20%) limits what EC LV can inherit. Both fail on size.

**Result (§40).** Home z (p), seeds 202 / 303. EC LII → LV off in all arms. Frozen code `730b2ea`.

| arm | EC LV z (p) | CA1 z (p) | mPFC z (p) | EC LV Hz (SWR) | valid | gate |
|---|---|---|---|---|---|---|
| `f4` (w 0.45, §39) | +0.18 (0.027) / +0.29 (0.0015) | +0.41 / +0.64 | +0.06 / +0.11 | 1.0 / 0.9 | s303 no | fail |
| `g1` w 0.9 | +0.13 (0.14) / **+0.50 (0.0005)** | **+0.15 (0.14)** / +0.64 | +0.24 (0.017) / +0.29 (0.009) | 2.5 / 1.8 | yes | fail (s202 CA1) |
| `g2` w 1.35 | **+0.35 (0.006)** / **+0.52 (0.0015)** | +0.42 (0.005) / +0.71 | +0.28 (0.016) / +0.43 (0.011) | 3.6 / 3.2 | yes | fail (s202 size) |

- No arm passes. Closest: `g2`, which passes on s303 and misses the size on s202 (+0.35 vs +0.40, p 0.006).
- **CA1 → EC LV now carries identity with EC LII input cut.** EC LV z is 0.73–0.89× the CA1 z in g2
  and g1 s303; at w 0.45 (f4) it was 0.44×. The hop is no longer the main loss; CA1 on s202 is.
- g1 s202: CA1 itself lost identity (+0.15, p 0.14), so EC LV had nothing to inherit. Cause not checked
  (EC LV → CA3 feedback, or 3-thread noise on the weak seed).
- mPFC follows: +0.28 / +0.43 in g2, p 0.016 / 0.011, just above the p gate.
- Prediction: z higher than +0.30 on s303; g2 rate lower than predicted (3.6 / 3.2 vs 4–8 Hz).
- EC LV SWR rate ≈ outside rate in g2: identity comes from which cells fire, not from a SWR burst.
- Next: g2 on more seeds or 24 blocks, to see whether s202 is noise or a weak seed (as s404 in §23 B).

## §41. `g2` at 24 blocks (pre-registered 2026-11-22, before the runs)

Question: is the s202 miss in §40 `g2` (EC LV +0.35 vs gate +0.40) noise or a real seed effect?
`g2L` = `g2` + `--n-swr 24`, seeds 202 and 303, frozen code `730b2ea`. Scored with 95% CI over blocks.
Gate: EC LV home z ≥ +0.40 with p < 0.01 on both seeds, and CA1 PYR keeps p < 0.01.
Validity (else void): EC LV 1–20 Hz in SWR windows; CA1 2–20 Hz.
Prediction: s202 +0.35 (CI includes +0.40), s303 +0.50. s202 misses again; the gate stays unmet.

**Result (§41).** Home z [95% CI over 24 blocks] (p), first / second half.

| seed | CA1 z | EC LV z | mPFC z | EC LV / CA1 | EC LV Hz | gate |
|---|---|---|---|---|---|---|
| 202 | +0.40 [+0.17, +0.64] (0.001) | **+0.30 [+0.08, +0.53]** (0.0005), +0.35 / +0.26 | +0.22 (0.0055) | 0.75 | 3.4 | fail |
| 303 | +0.59 [+0.41, +0.77] (0.0005) | +0.43 [+0.21, +0.65] (0.0005), +0.52 / +0.35 | +0.27 (0.0105) | 0.73 | 3.4 | pass |

- Gate fails: s202 +0.30 < +0.40 (all p < 0.01). Prediction held (s202 miss, s303 pass).
- The s202 miss repeats at 12 and 24 blocks (+0.35, +0.30), so it is likely a seed effect, not
  block noise. Both CIs still include +0.40; 2 seeds cannot separate the seeds statistically.
- The hop ratio is stable: EC LV ≈ 0.74 × CA1 on both seeds. EC LV reaches +0.40 only if CA1 ≥ ~+0.54.
  So the limit is now CA1 identity on s202, not CA1 → EC LV. (Corrected in §42: s202 is not weak in `c3L`.)
- s303 decays in the second half (CA1 +0.71 → +0.47, EC LV +0.52 → +0.35, mPFC +0.43 → +0.11). s202 does not.
- mPFC: +0.22 / +0.27, p 0.0055 / 0.0105. First mPFC signal with EC LII input cut, below gate size.

## §42. Does EC LV → CA3 feedback weaken s202? (pre-registered 2026-11-22, before the runs)

Correction to §41: s202 is not a weak seed in `c3L` (CA3 +0.80, CA1 +0.55). Only in `g2L` does it drop
(CA3 +0.58, CA1 +0.40), while s303 stays (CA3 +0.59 → +0.63, CA1 +0.62 → +0.59).
Hypothesis: in `g2` EC LV is more active and fully group-wired, and its feedback to CA3 SUP
(K 5, w 0.6, `--cortex-group-frac 1.0`) disturbs the CA3 code on s202.
New opt-in flag `--w-lv-ca3` (default None = 0.6). S0 digest `8631eb29…` unchanged. Weight 0 keeps the wiring draw (same RNG).
Arm `h1` = `g2L` + `--w-lv-ca3 0`, 24 blocks, seeds 202 and 303. Diagnostic: it cuts the loop back to CA3.
Gate: EC LV home z ≥ +0.40 with p < 0.01 on both seeds, and CA1 PYR keeps p < 0.01.
Feedback is the cause if s202 CA3 returns to ≥ +0.75 and CA1 to ≥ +0.50. Caveat: any config change
reshuffles 3-thread runs, so a change on one seed pair is weak evidence.
Prediction: s202 CA3 +0.70, CA1 +0.50, EC LV +0.37 (miss); s303 about unchanged.

**Result (§42).** `h1` = `g2L` + `--w-lv-ca3 0`. Home z [95% CI over 24 blocks] (p), first / second half.

| seed | CA3 z | CA1 z | EC LV z | mPFC z | gate |
|---|---|---|---|---|---|
| 202 | +0.60 [+0.42, +0.77] | +0.35 (0.0035), +0.19 / +0.52 | **+0.29 [+0.06, +0.52] (0.0125)**, +0.07 / +0.51 | +0.19 (0.025) | fail |
| 303 | +0.61 [+0.39, +0.82] | +0.56 (0.0005), +0.83 / +0.29 | +0.53 [+0.36, +0.71] (0.0005), +0.85 / +0.22 | +0.40 (0.0005) | pass |

- Hypothesis rejected: without feedback, s202 CA3 stays +0.60 (test needed ≥ +0.75), CA1 +0.35. Prediction failed.
- With the feedback cut, the CA3/CA1 network is close to `c3L` (EC LV changes cannot reach it). Yet s202
  CA3 is +0.60 here and +0.80 in `c3L`. So the s202 CA3 value moves by ~0.2 between near-equivalent
  configs: config/3-thread variability, not a mechanism found on this seed.
- Within-run halves swing a lot (s202 EC LV +0.07 → +0.51; s303 +0.85 → +0.22). One seed pair with a
  per-seed size gate is not a stable test at this noise level.
- EC LV / CA1 ratio 0.82 / 0.95: the CA1 → EC LV hop stays efficient without the loop.
- Next: treat seed as the unit. Run `g2L` on more seeds with a gate fixed before the runs.

## §43. `g2L` on 4 seeds, seed as the unit (pre-registered 2026-11-22, before the runs)

Config `g2L` (§41), 24 blocks, code `f31b369` (flags off = `730b2ea` behaviour). Seeds 202 and 303 are
from §41 (EC LV +0.30 / +0.43, already known); new seeds 404 and 505.
Gate (fixed now, before 404 and 505):
1. EC LV home z p < 0.01 on ≥ 3 of 4 seeds, with CA1 PYR p < 0.01 on the same seeds.
2. Mean EC LV z over 4 seeds ≥ +0.40, and the 95% t-interval over seeds (df 3) excludes 0.
Validity (else that seed is void): EC LV 1–20 Hz in SWR windows; CA1 2–20 Hz.
Prediction: 404 +0.30, 505 +0.40; mean +0.36. Part 1 passes, part 2 fails on size.

**Result (§43).** Home z over 24 blocks (p). Mean over seeds with 95% t-interval (df 3).

| seed | CA3 z | CA1 z (p) | EC LV z (p) | mPFC z (p) | EC LV / CA1 | part 1 |
|---|---|---|---|---|---|---|
| 202 | +0.58 | +0.40 (0.001) | +0.30 (0.0005) | +0.22 (0.0055) | 0.75 | yes |
| 303 | +0.63 | +0.59 (0.0005) | +0.43 (0.0005) | +0.27 (0.0105) | 0.73 | yes |
| 404 | +0.50 | +0.38 (0.0005) | +0.26 (0.0015) | +0.26 (0.003) | 0.67 | yes |
| 505 | +0.34 | **+0.17 (0.055)** | +0.16 (0.027) | +0.13 (0.064) | 0.93 | no |
| **mean** | +0.51 [+0.31, +0.72] | +0.39 [+0.11, +0.66] | **+0.29 [+0.10, +0.47]** | +0.22 [+0.12, +0.32] | 0.77 | 3/4 |

- Part 1 passes (3/4 seeds). Part 2 fails: mean EC LV +0.29 < +0.40; the interval excludes 0.
- Verdict: CA1 → EC LV carries identity reliably across seeds (mean +0.29, interval > 0), below the size gate.
  Prediction: part 1 pass, part 2 fail held; mean lower than predicted (+0.29 vs +0.36), 505 weaker.
- The loss is spread along the chain: CA3 +0.51 → CA1 +0.39 (0.75×) → EC LV +0.29 (0.75×) → mPFC +0.22.
  No single hop is the bottleneck now; each costs about a quarter.
- Seeds that are weak in CA3 (505) are weak downstream: the spread starts at CA3.
- mPFC has a small, seed-reliable signal (+0.22 [+0.12, +0.32]), with p < 0.01 on 2/4 seeds.

## §44. Stronger mossy fibres onto CA3 SUP (pre-registered 2026-11-22, before the runs)

Question: does a stronger mossy-fibre synapse raise CA3 identity on all seeds, and with it EC LV?
§43: CA3 +0.51 mean, and each hop keeps ~0.75; EC LV needs CA3 ≈ +0.70. CA3 home groups compete
(§23 B), and the mossy input is ~1 spike per window at K 46, w 2.5. A code note says w ≥ 6 over-drove
CA3 at K 15; at K 46 total mossy drive is already 3×, so the step is 1.5×.
New opt-in flag `--w-mf-sup` (default None = 2.5; CA3 DEEP unchanged). S0 digest `8631eb29…` unchanged.
Arm `m1` = `g2L` + `--w-mf-sup 3.75`, 24 blocks, seeds 202, 303, 404, 505; paired with §43 `g2L`.
Gate: as §43 (EC LV p < 0.01 with CA1 p < 0.01 on ≥ 3/4 seeds; mean EC LV ≥ +0.40, t-interval
excludes 0). Mechanism check: CA3 gain (m1 − g2L) > 0 on ≥ 3/4 seeds, mean gain t-interval excludes 0.
Validity (else that seed is void): CA3 SUP ≤ 20 Hz, CA1 2–20 Hz, EC LV 1–20 Hz in SWR windows.
Prediction: CA3 mean +0.62 (gain +0.11), EC LV +0.33. Mechanism check passes; gate fails on size.

**Result (§44).** Home z over 24 blocks (all p ≤ 0.002). Paired with §43 `g2L` on the same seed.
Scorer: `analysis/score_chain.py` (reproduces §43 `g2L_s505`).

| seed | CA3 z (gain) | CA1 z (gain) | EC LV z (gain) | mPFC z (gain) | CA3 Hz |
|---|---|---|---|---|---|
| 202 | +0.93 (+0.35) | +0.55 (+0.14) | +0.53 (+0.23) | +0.49 (+0.27) | 2.1 |
| 303 | +0.88 (+0.24) | +0.57 (−0.02) | +0.51 (+0.08) | +0.52 (+0.25) | 1.7 |
| 404 | +0.75 (+0.24) | +0.44 (+0.06) | +0.39 (+0.13) | +0.35 (+0.09) | 1.8 |
| 505 | +0.80 (+0.46) | +0.48 (+0.31) | +0.41 (+0.26) | +0.40 (+0.22) | 2.0 |
| **mean [95% t, df 3]** | **+0.84 [+0.71, +0.96]** | +0.51 [+0.41, +0.61] | **+0.46 [+0.35, +0.57]** | +0.44 [+0.32, +0.56] | |
| mean gain | +0.33 [+0.16, +0.49] | +0.13 [−0.10, +0.35] | +0.17 [+0.04, +0.31] | +0.22 [+0.08, +0.36] | |

- **Gate PASS.** Part 1: EC LV and CA1 p < 0.01 on 4/4 seeds. Part 2: mean EC LV +0.46 ≥ +0.40, interval > 0.
  Mechanism check PASS: CA3 gain > 0 on 4/4, interval > 0. All rates valid (CA3 1.7–2.1, CA1 3.7–4.8,
  EC LV 3.4–4.2 Hz). Prediction wrong in size: CA3 +0.84 vs +0.62 predicted, EC LV +0.46 vs +0.33.
- First config where the memory reaches EC LV and mPFC (+0.44, p 0.0005 on 4/4) from CA1 alone, on 4 seeds.
- The CA3 gain is clear; the CA1 gain is not (interval includes 0). The CA1 → EC LV hop now keeps ~0.9×.
- Limits: 1% and 3 threads. Seeds 202 / 303 were used to choose the route (§35–§42); 404 / 505 are
  less used, but fresh seeds are the clean replication. Identity here is carried by group wiring
  (`--cortex-group-frac 1.0`), so this is a relay result, not consolidation. EC LII → EC LV is cut
  (`--w-eclii-lv 0`), EC LV FF inhibition is off and EC LV I_e −2: a test config, not the default loop.
  s303 still decays in the second half (EC LV +0.84 → +0.17).
- Config `m1`: `em.base` + `--ec-ca3-k 12 --ec-ca3-w 1.0 --ec-ca3-group-frac 0.7 --mf-group-frac 1.0
  --mf-k 46 --dg-ec-cluster-sigma 0.03 --ca3-drive-scale 0.1 --schaffer-w-scale 1.5 --ec-lv-ff-inhib 0
  --ec-lv-ie-shift -2 --cortex-group-frac 1.0 --w-eclii-lv 0 --w-ca1-lv 1.35 --w-mf-sup 3.75 --n-swr 24`.
  Code `8634abd`.

## §45. Consolidation: sleep STC on CA1 → EC LV with random cortical wiring (pre-registered 2026-11-22, before the runs)

Question: with cortical wiring that gives no identity, does sleep plasticity write a memory-specific
trace into EC LV (and mPFC), above a no-plasticity twin?
New opt-in flag `--stc-ec-lv` (code `6508a63`): the existing STC hook (same rule and parameters) also runs on
CA1 → EC LV; weights exported as `stc_lv`. `--no-stc-hook` turns it off. S0 digest `8631eb29…` unchanged.
Smoke test (2 blocks): 18,000 plastic synapses, weights change.
Config `L` = `m1` (§44) with `--cortex-group-frac 0 --ca1-ec-group-frac 0` (random CA1 → EC, EC → mPFC)
+ `--stc-ec-lv --stc-ltp-tag-only --prp-threshold 6 --stc-capture-factor 2.0` (§22 settings).
Twin `N` = `L` + `--no-stc-hook --no-mpfc-assoc`. 24 blocks, seeds 202, 303, 404, 505 (8 runs).
Readout check before the runs: label-free activity measures (population r within vs between pattern,
cross-validated preferred pattern) are too weak at EC LV rates (~0.7 spikes per cell per block): on
`m1_s202` they give z +1.8 / xval +0.22 (p 0.12), where wiring-informed group z is +0.53 (p 0.0005).
So the primary readouts use the learned weights. Scorer `analysis/score_cons.py` (written before scoring).
Primary 1 (synaptic): for each EC LV cell, mean Δw of its CA1 inputs per CA1 pattern (CA1 home group
mod 3); statistic = mean across cells of the variance across patterns; null = CA1 pattern labels
shuffled across CA1 cells. Pass: p < 0.01 on ≥ 3/4 seeds.
Primary 2 (functional): label each EC LV cell by its max-Δw pattern from `L`; group z of EC LV with
those labels, second half (blocks 12–23), in `L` and in `N` (same seed, same cells). Pass: L − N > 0
on ≥ 3/4 seeds and the paired mean t-interval (df 3) excludes 0.
Secondary: mPFC LOO decoder L vs N; EC LII STC specificity.
Validity (else that seed is void): CA3 ≤ 20 Hz, CA1 2–20 Hz, EC LV 1–20 Hz in SWR windows.
Prediction: primary 1 passes (Hebbian learning on a pattern-structured CA1); primary 2 gain +0.05,
interval includes 0: fail. mPFC L ≈ N.

### §45 result (2026-11-22): FAIL on both primaries

All 8 runs finished; all seeds valid (SWR windows: CA3 1.7–2.0 Hz, CA1 3.9–5.0 Hz, EC LV 3.1–6.0 Hz).

| seed | spec z | spec p | LTP frac | mean Δw | EC LV dw-label z 2nd half L / N | L − N |
|---|---|---|---|---|---|---|
| 202 | +2.8 | 0.015 | 0.977 | +0.657 | −0.074 / −0.108 | +0.034 |
| 303 | +1.3 | 0.083 | 0.995 | +0.670 | −0.228 / +0.057 | −0.285 |
| 404 | +0.6 | 0.262 | 0.978 | +0.657 | +0.154 / −0.355 | +0.509 |
| 505 | +0.7 | 0.181 | 0.979 | +0.659 | −0.040 / −0.060 | +0.020 |

- Primary 1: p < 0.01 on 0/4 seeds. FAIL (prediction was pass: wrong).
- Primary 2: L − N > 0 on 3/4 seeds, but mean +0.07, 95% t-interval [−0.45, +0.59]. FAIL (as predicted).
- Secondary: mPFC LOO L − N = −0.13 (L 0.12–0.29, N 0.25–0.54; chance 0.33 for 3 patterns). No gain.
  EC LII STC specificity was not computed.
- Wiring-group z (score_chain): EC LV and mPFC ≈ 0 in L and N, as expected with random wiring.
  Upstream identity is intact (CA3 +0.6–0.9, CA1 +0.3–0.6).
- Cause (from the weights): 98–99% of CA1 → EC LV synapses get LTP, all by about the same +0.66.
  The rule potentiates almost every active synapse. It has no competition, so it writes gain, not pattern.
  EC LV rate rises 4 → 5.5 Hz in L.
- Next candidate (not run): add competition to the STC rule on this pathway (for example per-cell weight
  normalization, or LTD for synapses that are active but untagged), then repeat §45 unchanged.

## §46. Consolidation: §45 with competition at capture (top-k per cell) (pre-registered 2026-11-22, before the runs)

Why: in §45, 98% of CA1 → EC LV synapses got L-LTP, and 67% of them ended exactly at the cap
(1.5 × w_init; s202). The trace was flat. Per-cell normalisation (`--stc-lv-norm`, `70bb3a7`) was
built but not run: it only rescales each cell's inputs, so it cannot make a flat trace specific.
New opt-in flag `--stc-lv-topk FRAC` (code `c9cf5b5`): per EC LV cell, at most round(FRAC × inputs)
synapses get capture over the whole run; among the candidates, the strongest live tags win.
S0 digest `8631eb29…` unchanged. Smoke test (6 blocks, FRAC 0.2): LTP 15%, per-cell max 20%.
Config `L46` = `L45` + `--stc-lv-topk 0.2`. Seeds 202, 303, 404, 505.
Twin: the §45 twins `N45_s*` are reused. They are the same config: with `--no-stc-hook` the new flag
does nothing.
Readouts, gates, validity: exactly as §45 (scorer `analysis/score_cons.py`, unchanged).
Primary 1: specificity p < 0.01 on ≥ 3/4 seeds. Primary 2: dw-label EC LV z, second half, L − N > 0
on ≥ 3/4 seeds and paired t-interval (df 3) excludes 0.
Prediction (uncertain): primary 1 passes on 2/4 seeds (fail); primary 2 fails.

### §46 result (2026-11-22): FAIL on both primaries

All 4 runs valid (SWR windows: CA3 1.7–2.0 Hz, CA1 3.7–4.9 Hz, EC LV 3.6–4.7 Hz). Twins `N45_s*`.

| seed | LTP frac | mean Δw | spec z | spec p | dw-label z 2nd half L / N | L − N |
|---|---|---|---|---|---|---|
| 202 | 0.191 | +0.216 | +1.1 | 0.118 | −0.005 / +0.091 | −0.096 |
| 303 | 0.194 | +0.212 | +0.8 | 0.212 | −0.043 / +0.184 | −0.227 |
| 404 | 0.186 | +0.191 | +1.1 | 0.138 | +0.033 / −0.046 | +0.079 |
| 505 | 0.196 | +0.227 | +1.2 | 0.106 | −0.256 / −0.089 | −0.167 |

- Primary 1: p < 0.01 on 0/4 seeds. FAIL (prediction 2/4: wrong, worse).
- Primary 2: L − N > 0 on 1/4; mean −0.10, 95% t-interval [−0.31, +0.11]. FAIL (as predicted).
- mPFC LOO: L 0.25–0.38, N 0.25–0.54. No gain.
- Top-k worked as built: capture fell from 98% to 19%, EC LV rate stayed at the twin level (no gain effect).
- Exploratory (not pre-registered): spec z is positive on all 4 seeds (+0.8 to +1.2); Stouffer z +2.1,
  p 0.018. At most a very small pattern bias in the weights.
- Interpretation (hypothesis, not tested): the competition is among the inputs of one cell. It picks
  the inputs with the best spike timing, not inputs of one pattern. With random CA1 → EC LV wiring an
  EC LV cell has no pattern preference to start from, and nothing makes different cells pick different
  patterns. Competitive learning usually also needs competition between cells (for example k-winners
  inhibition in EC LV during replay).
- Cheap check before any new rule: in the twins `N45_s*`, are EC LV cells pattern-selective at all
  (cross-validated preferred pattern)? If not, a per-cell Hebbian rule has nothing to amplify.

## §47. Diagnostic: do EC LV cells have a pattern preference in the twins? (2026-11-22, exploratory, no new runs)

Not pre-registered; analysis of existing files only (`N45_s*`, wiring from `L45_s*`, same seed and build).
1. Label-free readouts (`out/em/score_sel.py`) have no power here. Positive control fails: CA1, which has
   group z +0.3–0.6, gives xval p < 0.01 on 1/4 seeds. EC LV: 0/4. This says nothing about EC LV.
2. Wiring-based labels (`analysis/score_bias.py`): each EC LV cell has 30 random CA1 inputs; its top
   pattern gets 0.44 of the input weight (1/3 if even). EC LV group z with these labels, second half,
   label-shuffle null:

   | seed | 202 | 303 | 404 | 505 |
   |---|---|---|---|---|
   | z | +0.66 | +0.20 | +0.42 | +0.22 |
   | p | 0.007 | 0.12 | 0.021 | 0.14 |

   All 4 positive, mean +0.38. EC LV cells do follow the chance bias of their wiring. The §46 hypothesis
   ("no preference to start from") is wrong. ("drive" labels, w × CA1 rate, are biased toward the pattern
   with the highest CA1 rate; ignore them.)
3. The STC rule does not follow that preference. Per cell, the pattern with max Δw matches the wiring
   preference on 25–35% (L45) and 32–37% (L46) of cells; chance 33%. Mean Δw of inputs from the preferred
   pattern vs the others: L46 +0.006 higher on average (+0.21 vs +0.21).
- Conclusion: the bottleneck is the rule, not the input. The STC rule is a correlation rule: it
  potentiates any CA1 input active before an EC LV spike in the SWR window. Most CA1 cells fire in
  every SWR, so mean co-activity dominates and the pattern covariance is lost.
- Candidate next rule (not built): a covariance rule (Δw ∝ (pre − ⟨pre⟩)(post − ⟨post⟩) over SWR
  events, or LTD for pre spikes without a post spike), on CA1 → EC LV, same §45 gates.

## §48. Consolidation: covariance rule on CA1 → EC LV (pre-registered 2026-11-23, before the runs)

Why: §47 showed EC LV cells have a wiring-driven pattern preference, but the STC rule (a correlation
rule) does not follow it.
New opt-in flag `--lv-cov-eta ETA` (code `775d649`): on CA1 → EC LV, the STC hook is replaced by
Δw = ETA × w_init × (x − ⟨x⟩)(y − ⟨y⟩) per SWR window (fwd and rev), x and y = spike counts of the
CA1 and EC LV cell in the window, ⟨·⟩ = running means (start at the first window, rate 0.1).
Clip [0.1, 1.5] × w_init. EC LII STC and mPFC assoc are unchanged.
S0 digest `8631eb29…` unchanged. Smoke test (6 blocks, ETA 0.1): 92% of synapses change,
relative Δw mean +0.09, SD 0.13, 0.5% at the cap.
Config `L48` = `L45` + `--lv-cov-eta 0.1` (ETA fixed here, no tuning). Seeds 202, 303, 404, 505.
Twins `N45_s*` reused (with `--no-stc-hook` the hook is not built, so the flag does nothing).
Primary 1 and 2, secondary and validity: exactly as §45 (`analysis/score_cons.py`).
Added secondary (from §47, `analysis/score_bias.py` logic): per cell, does the max-Δw pattern match the
wiring preference? Report the agreement (chance 1/3) and mean Δw preferred minus other.
Prediction (uncertain): agreement > 1/3 on 4/4 seeds; primary 1 passes on 2/4 (fail); primary 2 fails.

### §48 result (2026-11-23): primary 1 PASS, primary 2 FAIL

All 4 runs valid (SWR windows: CA3 1.7–2.0 Hz, CA1 3.6–5.4 Hz, EC LV 3.3–5.1 Hz). Twins `N45_s*`.
Wall time 27 min per run; the machine slept overnight, so the batch took 9 h.

| seed | spec z | spec p | rel Δw mean / SD | at cap | dw-label z 2nd half L / N | L − N | agree (1/3) |
|---|---|---|---|---|---|---|---|
| 202 | +7.6 | 0.001 | +0.16 / 0.21 | 4% | +0.373 / −0.008 | +0.381 | 0.30 |
| 303 | +2.0 | 0.030 | +0.14 / 0.19 | 4% | −0.185 / +0.011 | −0.196 | 0.35 |
| 404 | +5.2 | 0.001 | +0.18 / 0.17 | 4% | +0.068 / −0.059 | +0.127 | 0.38 |
| 505 | +3.7 | 0.001 | +0.30 / 0.18 | 8% | +0.143 / −0.059 | +0.202 | 0.38 |

(p 0.001 is the floor of the 1000-shuffle null.)
- Primary 1 (synaptic specificity): p < 0.01 on 3/4 seeds. PASS. First rule in §45–§48 that writes
  pattern-structured weights. Prediction (2/4) wrong, in the good direction.
- Primary 2 (functional): L − N > 0 on 3/4 seeds, but mean +0.13, 95% t-interval [−0.26, +0.51]. FAIL
  (as predicted). s202 is large (+0.38); s303 goes the other way.
- Secondary: mPFC LOO L 0.17–0.42 vs N 0.25–0.54, no gain. Agreement of the max-Δw pattern with the
  wiring preference: 0.30–0.38, above 1/3 on 3/4 seeds but small (prediction 4/4: wrong). Mean Δw of
  preferred-pattern inputs minus others: −0.002 to +0.019. So the rule learns a pattern per cell, but
  mostly not the one the wiring predicts. EC LII STC specificity not computed.
- Wiring-group z (score_chain): EC LV and mPFC ≈ 0, as expected with random wiring.
- Side effect: mean Δw is positive (+0.14 to +0.30 × w_init). Common SWR-strength fluctuations make
  all pre and post counts covary, so part of the change is a non-specific gain.
- Status: the synaptic trace exists; its effect on EC LV activity is not reliable at 4 seeds, and it
  does not reach mPFC. Open levers (not tested): more seeds for primary 2; remove the common-mode
  term (subtract the population-mean deviation); a learning rule on EC LV → mPFC.

## §48r. Replication of §48 primary 1 on fresh seeds (pre-registered 2026-11-23, before the runs)

Question: does the covariance rule write pattern-specific CA1 → EC LV weights on seeds never used
in this project? Config `L48` exactly (`hpc/flags/L48.flags`, code `775d649` behaviour; frozen
worktree at the current commit). Seeds 606, 707, 808, 909. Learning arm only: primary 1 is computed
from the learned weights of one run, so no twin is needed. Primary 2 is not tested here.
Readout: `analysis/score_cons.py` synaptic specificity (1000 CA1-label shuffles), unchanged.
Gate: p < 0.01 on ≥ 3/4 seeds. Validity as §45 (CA3 ≤ 20 Hz, CA1 2–20 Hz, EC LV 1–20 Hz; `analysis/score_chain.py`).
Prediction: passes on 3/4 seeds.

### §48r result (2026-11-23): PASS, 4/4 fresh seeds

Seeds 808 and 909 were first stopped after 3 min (the disk was needed), then rerun in full from a
copy of the repo on the main disk (same code `fd446da`). All 4 seeds valid.

| seed | spec z | spec p | mean Δw / w_init | CA3 / CA1 / EC LV Hz |
|---|---|---|---|---|
| 606 | +3.6 | 0.001 | +0.36 | 2.2 / 4.9 / 5.6 |
| 707 | +6.8 | 0.001 | +0.12 | 2.0 / 4.2 / 3.9 |
| 808 | +3.4 | 0.001 | +0.27 | 1.9 / 4.3 / 4.6 |
| 909 | +2.8 | 0.004 | +0.19 | 1.9 / 3.9 / 3.6 |

(p 0.001 is the floor of the 1000-shuffle null.)
- Gate (p < 0.01 on ≥ 3/4 seeds): PASS, 4/4. Prediction (3/4): wrong, in the good direction.
- With §48: the covariance rule gives pattern-specific CA1 → EC LV weights on 7 of 8 seeds
  (only s303 in §48 misses, p 0.03). Primary 2 (effect on EC LV activity) was not tested here.

## §49. Before 12%: functional effect on 8 seeds, and scaling 1% → 2% (pre-registered 2026-11-23, before the runs)

**A. Does the learned CA1 → EC LV trace change EC LV activity? (§48 primary 2 with 8 seeds)**
Pairs: `L48_s{202,303,404,505}` vs `N45_s*` (§48), plus `L48_s{606,707,808,909}` (§48r) vs new twins
`N48_s*` = `hpc/flags/L48.flags` + `--no-stc-hook --no-mpfc-assoc` (with the hook off this equals `N45`).
Readout: `analysis/score_cons.py`, EC LV dw-label z, second half (blocks 12–23), L − N per seed.
Not blind: the 4 §48 pairs are known (mean +0.13, 3/4 positive).
Gate: L − N > 0 on ≥ 6/8 seeds and the paired t-interval (df 7) excludes 0.
Secondary: Wilcoxon signed-rank p (one-sided, L > N); mPFC LOO L − N.
Prediction: 6/8 positive, interval includes 0: FAIL.

**B. Scaling.** `L48` seed 202 at `--scale 1` and `--scale 2`, `--threads 3`, run side by side
(`/usr/bin/time -l`: wall time and peak memory). From the two points, estimate 12% time and memory
assuming linear growth in cell count (in-degrees are fixed). This is an estimate for the MN5 job
limits (20 h wall, 50 cores), not a result. The 12% estimate is checked by the first MN5 run.
Code: frozen worktree `fd446da`.

### §49 result (2026-11-23)

**A. Functional effect, 8 seeds: FAIL (as predicted).**

| seed | twin | L 2nd half | N 2nd half | L − N | mPFC LOO L − N |
|---|---|---|---|---|---|
| 202 | N45 | +0.373 | −0.008 | +0.381 | −0.33 |
| 303 | N45 | −0.185 | +0.011 | −0.196 | −0.08 |
| 404 | N45 | +0.068 | −0.059 | +0.127 | +0.04 |
| 505 | N45 | +0.143 | −0.059 | +0.202 | +0.09 |
| 606 | N48 | +0.088 | +0.090 | −0.002 | +0.13 |
| 707 | N48 | +0.036 | +0.000 | +0.036 | +0.42 |
| 808 | N48 | +0.160 | −0.024 | +0.184 | −0.04 |
| 909 | N48 | +0.062 | −0.056 | +0.118 | −0.21 |

- L − N: mean +0.106, 95% t [−0.035, +0.247]; positive on 6/8. The interval includes 0, so the gate fails.
- Secondary: Wilcoxon one-sided p 0.074; one-sided t p 0.059. mPFC LOO L − N mean +0.002.
- Reading: the direction is consistent, but the effect is small at 1%. It does not reach mPFC.
  The synaptic trace (primary 1) passes on 7/8 seeds; its effect on EC LV activity is not shown.

**B. Scaling 1% → 2% (seed 202, 3 threads, both runs at the same time).**

| scale | wall | CPU (user) | peak RSS | HDF5 |
|---|---|---|---|---|
| 1% | 1454 s | 3863 s | 2.19 GB | 4.7 MB |
| 2% | 2737 s | 7588 s | 4.37 GB | 12.2 MB |

- Ratio 2%/1%: wall 1.88, memory 2.00. Growth is close to linear in cell count.
- Linear estimate for 12% (not a result): CPU about 12 × 3.8 ks ≈ 46 ks ≈ 13 CPU-h;
  wall about 4.3 h at 3 M4 threads; peak memory about 26 GB.
- On MN5 with 50 cores the wall time depends on NEST thread scaling and on the
  single-thread Python hooks. Even with no speed-up over 3 threads and slower cores (0.7×),
  the estimate is about 6 h, inside the 20 h limit. Memory per node on MN5 GPP is not checked here.
- The 2% run has 2.6× the HDF5 size; at 12% about 90 MB per run.

## §50. Covariance rule without common mode (pre-registered 2026-11-23, before the runs)

**Question.** In §48 every CA1 → EC LV weight grows (mean Δw +0.14 to +0.49 × w₀), because all
cells fire more in a strong SWR window. Does removing this common mode make the trace change
EC LV activity (§49 primary 2 FAIL, +0.11 [−0.04, +0.25])?

**Rule.** `--lv-cov-center`: before the product, subtract the population mean of the deviations,
x' = (x−⟨x⟩) − mean over CA1 cells, y' = (y−⟨y⟩) − mean over EC LV cells. Rest as §48 (η 0.1, α 0.1, clip [0.1, 1.5] × w₀).
**Runs.** `C50_s{202..909}` = `hpc/flags/L48.flags` + `--lv-cov-center`, 8 seeds. Twins: `N45_s{202..505}`, `N48_s{606..909}` (§49).
**Readout.** `analysis/score_cons.py C50 N`.
- Primary 1 (specific weights): spec p < 0.01 on ≥ 6/8 seeds.
- Primary 2 (functional): EC LV dw-label z, second half, C − N > 0 on ≥ 6/8 and the paired t-interval (df 7) excludes 0.
- Secondary: mean Δw near 0; C − L48 on the same seed (paired, 8 seeds); mPFC LOO.
**Prediction.** Primary 1 PASS. Primary 2 FAIL: the common mode raises all cells, and a pattern
label z does not depend on a uniform gain.

## §51. Covariance rule on EC LV → mPFC (pre-registered 2026-11-23, before the runs)

**Question.** The trace stops at EC LV (§48–§49). With the same rule on EC LV → mPFC during
sleep, do pattern-specific weights form in mPFC, and does mPFC activity follow them?

**Rule.** `--mpfc-cov-eta 0.1`: the §48 rule replaces the replay-gated Hebbian hook on EC LV → mPFC
(x = EC LV, y = mPFC spike counts per SWR window; w₀ per synapse; clip [0.1, 1.5] × w₀).
**Runs.** `M51_s{202..909}` = `hpc/flags/L48.flags` + `--mpfc-cov-eta 0.1 --mpfc-cov-center` (CA1 → EC LV rule as §48, not centred), 8 seeds. Twins as §50.
Why centred: a 2-epoch smoke run (seed 202) without centring gave mean Δw/w₀ +0.087 with almost every synapse up (mean |Δw| 0.54 vs mean Δw 0.52, w₀ 6); at that rate the weights reach the 1.5 × w₀ cap in about 12 epochs, as STC did in §45.
**Readout.** `analysis/score_mpfc.py M51 N` (new).
- Primary 1: EC LV cells labelled by preferred pattern (activity in M51, all blocks). Spec of
  mPFC inputs by label, null = labels shuffled (1000). Pass: p < 0.01 on ≥ 6/8 seeds.
- Primary 2: mPFC dw-label z, second half, M − N > 0 on ≥ 6/8 and t-interval excludes 0.
- Secondary: mPFC LOO M − N; `score_cons.py` on M51 (the EC LV result must stay as in §48).
**Limit.** EC LV cells have a pattern preference from random wiring (§47). Primary 1 can pass
from that alone; it shows that the rule follows EC LV activity, not that CA1 learning caused it.
**Prediction.** Primary 1 PASS. Primary 2 FAIL at 1%.

Code for §50–§51: new commit; S0 digest `8631eb29…` unchanged (`out/em/s0_after13.h5`); run from the frozen worktree.

### §50 result (2026-11-23): primary 1 FAIL (5/8), primary 2 PASS (borderline)

| seed | spec z (p) | mean Δw | C 2nd half | N 2nd half | C − N | C − L48 |
|---|---|---|---|---|---|---|
| 202 | +8.6 (0.001) | +0.037 | +0.177 | −0.073 | +0.250 | −0.196 |
| 303 | +2.5 (0.011) | +0.025 | −0.001 | +0.011 | −0.012 | +0.184 |
| 404 | +8.2 (0.001) | +0.029 | +0.209 | −0.078 | +0.287 | +0.141 |
| 505 | +2.0 (0.023) | +0.030 | +0.015 | −0.030 | +0.045 | −0.128 |
| 606 | +7.4 (0.001) | +0.034 | +0.077 | −0.008 | +0.085 | −0.011 |
| 707 | +2.2 (0.015) | +0.034 | +0.242 | +0.036 | +0.206 | +0.206 |
| 808 | +5.7 (0.001) | +0.040 | +0.021 | +0.078 | −0.057 | −0.139 |
| 909 | +3.0 (0.006) | +0.034 | +0.150 | +0.005 | +0.145 | +0.088 |

- Primary 1: p < 0.01 on 5/8 (gate 6/8): FAIL. Spec z is positive on 8/8; the 3 misses have p 0.011–0.023.
- Centring works as built: mean Δw +0.03 (L48: +0.16 to +0.49).
- Primary 2: C − N mean +0.119 [+0.015, +0.223], positive 6/8, Wilcoxon one-sided p 0.027: PASS.
- But C − L48 (same seed) is +0.018 [−0.114, +0.151], 4/8. Centring does not change the functional
  effect. §49 (L48) gave +0.106 [−0.035, +0.247] against the same twins. Reading: the covariance trace
  has a small effect on EC LV activity (about +0.11 z) in both variants; §50 passes and §49 fails by
  noise around that size. This is not evidence that the common mode was the problem (the §48 guess was wrong).
- mPFC LOO C − N +0.06 [−0.09, +0.21]: no effect in mPFC.

### §51 result (2026-11-23): primary 1 FAIL (5/8), primary 2 FAIL

| seed | mPFC spec z (p) | mean Δw/w₀ | M 2nd half | N 2nd half | M − N | LOO M − N |
|---|---|---|---|---|---|---|
| 202 | +4.0 (0.003) | +0.044 | +0.242 | −0.025 | +0.267 | −0.21 |
| 303 | +11.8 (0.001) | +0.035 | +0.182 | +0.012 | +0.170 | +0.17 |
| 404 | +4.4 (0.001) | +0.033 | +0.180 | +0.364 | −0.184 | +0.04 |
| 505 | +1.0 (0.152) | +0.038 | +0.037 | +0.092 | −0.055 | −0.08 |
| 606 | +8.9 (0.001) | +0.043 | −0.005 | −0.045 | +0.040 | +0.04 |
| 707 | +0.2 (0.395) | +0.041 | +0.226 | +0.066 | +0.160 | +0.29 |
| 808 | −0.6 (0.735) | +0.048 | +0.295 | +0.144 | +0.151 | +0.05 |
| 909 | +3.5 (0.004) | +0.039 | +0.268 | +0.235 | +0.033 | −0.12 |

- Primary 1: p < 0.01 on 5/8: FAIL. Seeds 505, 707, 808 show no structure by EC LV label.
- Primary 2: M − N mean +0.073 [−0.048, +0.193], 6/8 positive, Wilcoxon p 0.156: FAIL. LOO +0.02.
- Mean Δw/w₀ stays +0.03 to +0.05 with centring: the lower clip (0.1 × w₀) is not reached, so the
  rest comes from the covariance itself; not checked further.
- EC LV in M51 (`score_cons.py`): spec p < 0.01 on 6/8 (303 0.010, 909 0.013), as in §48.
- Reading: the rule writes EC LV-label structure into EC LV → mPFC on 5/8 seeds, but mPFC
  activity does not follow it reliably at 1%. Consolidation into mPFC is not shown.

## §52. Pilot: 6 database memories in `m1` (pre-registered 2026-11-24, before the runs)

**Question.** Do the `m1` flags run with 6 memories, and does each memory still travel
EC LII → … → mPFC? This prepares a later load test at 12%; it is a pilot, not a claim.
**Input.** `out/nous/mem6.json`: the first 6 active facts of the same agent (slots 0–2 = `mem3.json`),
database IDs removed (original kept locally). Read-only export, `llm/nous_export.py --n 6`.
**Runs.** `P52_s202`, `P52_s303` = `hpc/flags/m1.flags` + `--n-patterns 6 --ec-memories out/nous/mem6.json --n-swr 48`
(48 blocks = 8 per memory, as 24 blocks give with 3). Code `50a1b9b` (frozen worktree).
**Limit.** At 1% there are 10 groups, so pattern = group mod 6 gives 2 groups to patterns 0–3 and 1 group to 4–5.
**Readout.** `analysis/score_chain.py`: home-group z and permutation p per stage (CA3, CA1, EC LV, mPFC), firing rates.
**Pass (pilot).** Both runs finish; mPFC z p < 0.01 on 2/2 seeds.
**Prediction.** Runs finish; z per stage lower than `m1` with 3 memories (§44: mPFC +0.44); mPFC p < 0.01 on 2/2.

### §52 result (2026-11-24): PASS (pilot)

Both runs finish (no errors). `score_chain.py`, home-group z [95% CI], permutation p:

| stage | s202 | s303 |
|---|---|---|
| CA3 SUP | +1.29 [+1.05, +1.54], p 0.0005 | +1.07 [+0.82, +1.32], p 0.0005 |
| CA1 PYR | +0.78 [+0.51, +1.04], p 0.0005 | +0.78 [+0.55, +1.02], p 0.0005 |
| EC LV | +0.63 [+0.33, +0.93], p 0.0005 | +0.62 [+0.34, +0.90], p 0.0005 |
| mPFC | +0.47 [+0.19, +0.74], p 0.0005 | +0.66 [+0.37, +0.95], p 0.0005 |

- mPFC p < 0.01 on 2/2: PASS.
- Per memory (mean z over its 8 blocks), all 6 memories positive in EC LV and mPFC on both seeds:
  mPFC s202 +0.10 / +0.31 / +0.32 / +1.21 / +0.69 / +0.16; s303 +0.51 / +0.07 / +0.99 / +0.77 / +1.12 / +0.52.
  The weakest are memories 0 and 1 (s202) and 1 (s303), not the one-group memories 4–5.
- LOO decoder, 6 classes (chance 0.17): EC LV 0.29 / 0.25, mPFC 0.27 / 0.35.
- The prediction "z lower than with 3 memories" cannot be checked this way: the z is normalised
  over the P pattern means, so its scale changes with P. Compare loads with the decoder or with
  a P-free readout, not with this z.
- Cost: wall 3853 / 3827 s, CPU 10.6 ks (2.7× the 24-block 1% run, §49 B), peak RSS 2.0–2.4 GB.
  Linear estimate for 12% with 6 memories and 48 blocks: about 35 CPU-h per job (not a result).

## §53. Dose test: does a stronger covariance rule make the CA1 → EC LV trace functional? (pre-registered 2026-11-29, before the runs)

**Question.** In §48–§51 the learned weights are pattern-specific, but EC LV and mPFC activity
barely follow them, and the LLM recall readout is at chance with learning (8 seeds, M51: mPFC
0.31, EC LV 0.32, twins 0.29 / 0.35, chance 0.33). New measure, `analysis/score_contrast.py`:
each EC LV cell has 30 CA1 inputs (about 10 per pattern). The learned weight contrast
(own pattern − other, relative) is small, +0.06 → +0.13 in `C50` (η 0.1, centred), about the size
of the contrast that random sampling of 10 inputs gives before learning (±0.04). The CA1 input
contrast the rule can use is +0.02 to +0.17. Is the limit the learning strength or the input?

**Runs.** `D53e03_s{202,303}`, `D53e10_s{202,303}` = `hpc/flags/L48.flags` + `--lv-cov-center`
+ `--lv-cov-eta 0.3` / `1.0` (the rest as `C50`, η 0.1). Twins: `N45_s202`, `N45_s303`. 1%, Mac, 3 threads.
**Readout.** `score_contrast.py` (weight contrast after, mean w, CA1 contrast, recall EC LV / mPFC)
and `score_cons.py D N` (spec p; EC LV dw-label z second half, D − N).
**Reading, fixed before the runs.**
- Weight contrast rises with η and functional D − N rises with it: the rule was too weak.
- Weight contrast rises but D − N and recall stay as at η 0.1: the limit is the input
  (10 random inputs per pattern, CA1 contrast ≤ 0.17), so a weight rule alone cannot do it;
  the next step is structural (bio-plasticity plan P4, rewiring) or a stronger CA1 code.
- Weight contrast does not rise (clip at [0.1, 1.5] × w₀ or saturation): report, no claim.
**Limit.** 2 seeds, 1%: a pilot that chooses the next step, not a result.

### §53 result (2026-11-29): weight contrast rises with η, function does not: the limit is the input

| run | η | weight contrast before → after | mean w | CA1 contrast | spec z (p) | EC LV z 2nd half, D − N | recall EC LV / mPFC |
|---|---|---|---|---|---|---|---|
| C50_s202 | 0.1 | +0.057 → +0.130 | 1.387 | +0.165 | +8.6 (0.001) | +0.250 | 0.29 / 0.46 |
| D53e03_s202 | 0.3 | +0.058 → +0.236 | 1.358 | +0.144 | +9.4 (0.001) | +0.171 | 0.21 / 0.21 |
| D53e10_s202 | 1.0 | +0.020 → +0.270 | 1.172 | +0.129 | +6.8 (0.001) | −0.072 | 0.42 / 0.38 |
| C50_s303 | 0.1 | +0.041 → +0.092 | 1.375 | +0.097 | +2.5 (0.011) | −0.012 | 0.29 / 0.33 |
| D53e03_s303 | 0.3 | +0.002 → +0.130 | 1.368 | +0.110 | +3.4 (0.003) | 0.000 | 0.25 / 0.12 |
| D53e10_s303 | 1.0 | −0.006 → +0.235 | 1.180 | +0.078 | +6.8 (0.001) | −0.094 | 0.25 / 0.25 |

Twins `N45_s202/303`; recall chance 0.33.

- The learned weight contrast rises with η on both seeds (×2 to ×2.6 from η 0.1 to 1.0), and the
  synaptic specificity stays significant.
- The functional effect does not rise: D − N falls on both seeds (s202 +0.25 → −0.07) and recall stays
  at or below chance. By the reading fixed before the runs: **the limit is the input, not the rule's
  strength.**
- Rough size check (not a test): the pattern-specific part of an EC LV cell's CA1 drive is about
  weight contrast × CA1 contrast, ≈ 0.27 × 0.13 ≈ 3.5% at η 1.0. CA1 PYR runs near saturation
  (CLAUDE.md), so its pattern contrast is only +0.08 to +0.17, and a weight rule on 30 random inputs
  cannot make more of it.
- At η 1.0 the mean weight falls (1.35 → 1.17): with centring, the clip at 0.1 × w₀ is reached by
  many synapses; part of the loss of function may come from that. Not checked further.
- Next step (2 seeds, pilot): not more weight learning. Either a stronger CA1 pattern code (less
  saturation), or structural rewiring of CA1 → EC LV (bio-plasticity plan P4), so that an EC LV
  cell can collect inputs of one pattern instead of reweighting 10 random ones.

## §54. Structural rewiring of CA1 → EC LV during sleep (bio-plasticity plan P4) (pre-registered 2026-11-29, before the runs)

**Question.** §53: reweighting 30 random CA1 inputs per EC LV cell cannot make the trace
functional; the limit is the input. Can an EC LV cell instead *choose* its inputs: drop the
least-correlated ones and grow the most-correlated candidates, so that its 30 inputs come from
one CA1 pattern?

**Mechanism (new, opt-in).** `--lv-pool-k 120`: CA1 → EC LV is built with 120 random candidates
per EC LV cell (about 40 per pattern); 30 are active at the build weight, 90 silent (weight 0), so the
network starts with the same in-degree and weight as `L48`. `--lv-rewire-frac 0.1`: every candidate,
active or silent, accumulates score += (x − ⟨x⟩)(y − ⟨y⟩) per SWR window (centred CA1 and EC LV
counts, as §50); after each epoch each EC LV cell swaps up to 3 lowest-score active inputs for its
3 highest-score silent candidates (only where the candidate scores higher). In-degree stays 30,
weights are on/off. With the pool, STC and the covariance rule on CA1 → EC LV are off. Silent
synapses instead of Connect/Disconnect, so it also runs on NEST GPU (no Connect after the build).
S0 digest with both flags off: `8631eb29…` (unchanged). Smoke run (3 epochs): 3.0 swaps per cell per epoch.

**Runs.** `R54_s{202,303}` = `hpc/flags/L48.flags` + `--lv-pool-k 120 --lv-rewire-frac 0.1`;
twins `P54_s{202,303}` = the same with `--lv-rewire-frac 0` (pool, random 30 active, no CA1 → EC LV
plasticity). The mPFC hook is the `L48` default in both arms. 1%, 24 blocks, Mac.
**Readout.** `score_cons.py R P` (EC LV dw-label z second half, R − P; spec p), `score_contrast.py`
(recall EC LV / mPFC, LOO table), and input purity: fraction of each EC LV cell's active inputs from
its preferred CA1 pattern (preferred = pattern of its block-wise maximum EC LV activity, not from dw).
**Pass (pilot, fixed before the runs).** On both seeds: R − P > 0 for EC LV dw-label z, and EC LV
recall in R above both P and chance (0.33). Weight-based contrast is not a criterion here: its
preferred pattern is chosen from dw, which makes it circular for an on/off rule.
**Limit.** 2 seeds, 1%: a pilot.

### §54 result (2026-11-29): FAIL by the pre-registered rule (1/2 seeds), but the largest functional effect so far

| | s202 | s303 |
|---|---|---|
| input purity, strong-preference half: build → end (R) | 0.388 → 0.451 | 0.329 → 0.373 |
| input purity, all cells: build → end (R) | 0.381 → 0.409 | 0.334 → 0.371 |
| input purity, twin P (no rewiring) | 0.355 | 0.376 |
| spec z (p), R vs P | +17.3 (0.001) | +10.3 (0.001) |
| EC LV dw-label z 2nd half: R / P / R − P | +0.566 / +0.056 / **+0.510** | +0.064 / −0.014 / +0.078 |
| recall EC LV: R / P (chance 0.33) | **0.38** / 0.17 | 0.25 / 0.25 |
| recall mPFC: R / P | 0.33 / 0.29 | 0.33 / 0.12 |
| swaps in 24 epochs (max 43,200) | 35,240 | 37,101 |

- Pass rule: R − P > 0 on both seeds (yes: +0.51, +0.08) **and** EC LV recall above P and chance on both
  seeds (s202 yes, s303 no). **FAIL, 1/2.**
- s202: R − P = +0.51 is about twice the best covariance result on the same seed (`C50` +0.25,
  `M51` +0.38) and recall rises from 0.17 to 0.38. s303: purity rises above chance (0.37) but less than
  in s202, and the activity effect is small.
- Rewiring churns: about 1,500 of the 1,800 possible swaps happen in every epoch, so most inputs are
  replaced many times. The score accumulates every window without decay, so early noise stays in it.
- mPFC is unchanged (its hook is the `L48` default in both arms): the trace does not go past EC LV.
- Next (pilot): fewer swaps per epoch (`--lv-rewire-frac 0.03`) and more seeds, before any 12% run.

## §55. NEST GPU backend (S1): the model runs on NEST GPU; cortex readouts not yet equivalent (2026-11-29)

Machine: the shared GPU box `tinyhippo-gpu` (RTX 4060 Ti 16 GB, Docker, NEST GPU 2.0.0 project fork, branch `tinyhippo`,
Tailscale). Its CPU is not used. Work copy `~/th-work` (the clone of the upstream repo is untouched).

**Code.** `simbackend_nestgpu.py` (new), `simbackend.use("nestgpu")` swaps it in; `--backend nestgpu`.
Model code unchanged. S0 digest on CPU after the change: `8631eb29…`. It hides six NEST GPU limits
(module docstring): no sinusoidal generator and no working start/stop (rates written per piece,
1 ms pieces while a sine drive is on); no Create/Connect after the build (mid-run cues use 3 spare
generators per population, wired with weight 0); no `pairwise_bernoulli` and no GetConnections before
the build (all connections drawn in numpy, host registry); spikes recorded for all neurons and drained;
no kernel reset.
**Bug found in NEST GPU (limit 6):** a Poisson input whose delay is longer than the `Simulate` piece is
lost (delay 1.5 ms in 1 ms pieces: 80% lost; 3 ms: ~100%); spikes between neurons are not affected
(`gpu_spike/drive_equiv.py`, `chunk_rule.py` in the session). Fix: every generator connection runs with a
1-step delay and the generator's schedule is shifted by (delay − 1 step). Before the fix CA1 PYR was 1.45 Hz
against 4.36 Hz on CPU; after it, all 21 drive tests and all population rates match (1%, 3 seeds).

**Equivalence, 1%, 24 blocks** (GPU vs CPU, same seeds and flags):

| run | GPU | CPU |
|---|---|---|
| M51/N48 s202: CA1 → EC LV spec z | +7.8 (0.001) | +7.6 (0.001) |
| M51/N48 s303: CA1 → EC LV spec z | +6.0 (0.001) | +2.4 (0.010) |
| M51/N48 s202 / s303: EC LV → mPFC spec z | +0.8 / +1.9 | +4.0 / +11.8 |
| m1 s202: CA3 / CA1 / EC LV / mPFC z | +0.93 / +0.50 / +0.29 / +0.29 | +0.93 / +0.55 / +0.53 / +0.49 |
| m1 s303: CA3 / CA1 / EC LV / mPFC z | +0.70 / +0.45 / +0.43 / +0.27 | +0.88 / +0.57 / +0.51 / +0.52 |

- Hippocampus and the CA1 → EC LV learning result match. **mPFC identity is weaker on GPU on all 4 runs**
  (m1 z +0.27 to +0.29 against +0.35 to +0.52 on 4 CPU seeds). Weight writes are exact
  (`gpu_spike/weight_map_check.py`: 189,240 mapped synapses, max |GPU − host| 0). Cause not found.
  **D2 (joint plan) is not passed: do not use GPU runs for cortex claims.**
- Pitfall: G2 is skipped on CPU in 7/16 runs (assemblies too small) and ran on GPU; then the HDF5 holds
  9 s more spikes and whole-run Hz look 38% higher. Compare rates per second, not whole-run means.
- Speed at 1%: GPU 1,611–1,645 s per 24-block run against 1,357 s on the Mac (3 threads). 12% not measured.

## §56. LLM ↔ model, v1: `llm/backends/tinyhippo.py` (2026-11-29)

Chosen design ("slots + text"): `remember` → slot (`SlotBank`) → the memory's EC LII band
(`--ec-memories`); `sleep(n)` → `replay_scaled.py` with `hpc/flags/m1.flags`, all memories, n rounds of one
block per slot (each sleep reruns the whole night from the start); `recall(cue)` → TF-IDF picks the cued
slot q, the model answers: row q of the LOO decoder table on mPFC (fraction of q's blocks decoded as p).
Before the first sleep recall is empty. Agent: `python -m llm.agent --backend tinyhippo`.
Tests: `tests/test_tinyhippo.py` (synthetic HDF5, no simulation); 14/14 pass.
End to end on the Mac (3 facts of `mem3.json`, `sleep(8)` = 24 blocks, 799 s): table diag 1.00 / 0.88 / 0.50,
identical to the CPU `m1_s202` file. "Capital of France?" → nothing.
Recall table from existing CPU runs (mean diagonal, chance 0.33): `m1` mPFC 0.71–0.79 (3 seeds);
`M51` (learning, random cortex wiring) mPFC 0.31, EC LV 0.32 against twins 0.29 / 0.35 (8 seeds).
So v1 recall works only through the `m1` group wiring; with learning instead of wiring it is at chance
(§53, §54).

## §57. Slower rewiring of CA1 → EC LV: 1 swap per cell per epoch, 4 seeds (pre-registered 2026-11-29, before the runs)

**Question.** §54: rewiring at 3 swaps per cell per epoch churns (about 1,500 of 1,800 possible
swaps every epoch) and passes on 1 of 2 seeds. Does a slower rate (`--lv-rewire-frac 0.03`, which
gives `round(0.03 × 30)` = 1 swap per cell per epoch) keep the s202 effect and make it replicate?
Only the swap rate changes; the score rule, the pool (120) and the flags are as in §54.

**Runs.** `R57_s{202,303,404,505}` = `hpc/flags/L48.flags` + `--lv-pool-k 120 --lv-rewire-frac 0.03`.
Twins: `P54_s{202,303}` (same config with `--lv-rewire-frac 0`, reused) and new `P57_s{404,505}`.
1%, 24 blocks, Mac.
**Readout.** As §54: `score_cons.py R P` (EC LV dw-label z, second half, R − P), `score_contrast.py`
(recall EC LV / mPFC), `score_rewire.py` (input purity, swaps).
**Pass (pilot, fixed before the runs).** On at least 3 of 4 seeds: R − P > 0 for EC LV dw-label z,
**and** EC LV recall in R above both P and chance (0.33). Descriptive only: swaps per epoch, purity.
**Limit.** 1%, 4 seeds: a pilot.

## §58. Is NEST GPU equivalent to NEST CPU per stage, and where does it first diverge? (pre-registered 2026-11-29, before the new runs)

**Question.** §55 compared 2 GPU runs against single CPU numbers. In `m1` s202 the gap is already at
EC LV (+0.29 against +0.53), not only at mPFC. Which is the first stage where GPU leaves the CPU
seed spread, and is the gap larger than seed noise?

**Runs.** `m1` (`hpc/flags/m1.flags` + `--seed S`), 1%, 24 blocks, seeds 202, 303, 404, 505, 606, 707.
CPU: Mac, NEST 3.10 (202–505 exist from §44/§55; 606 and 707 new). GPU: `tinyhippo-gpu`, `--backend nestgpu`
(202, 303 exist from §55; 404–707 new). One GPU run at a time.
**Readout.** Per stage (CA3 SUP, CA1 PYR, EC LV, mPFC): identity z from `analysis/score_chain.py`.
Unit = seed pair. d = z_GPU − z_CPU per pair; mean d with a bootstrap 95% CI over the 6 pairs (10,000
resamples); two-sided sign test over the 6 pairs. Margin Δ = SD of the 6 CPU z values of that stage.
**Rules (fixed before the runs).**
- A stage is *equivalent* if the 95% CI of mean d lies inside ±Δ.
- A stage is *not equivalent* if the CI lies wholly outside 0 and |mean d| > Δ, or the sign test
  gives 6/6 same sign. Otherwise *undecided*.
- First divergent stage = the earliest stage, in the order CA3 → CA1 → EC LV → mPFC, that is not equivalent.
- Descriptive (no pass rule): per-window CA1 and EC LV group contrast, GPU against CPU (KS test).
**Next, conditional.** If EC LV or mPFC is not equivalent: an open-loop test with identical recorded
CA1 spikes into the cortex on both backends, pre-registered separately. Also measured: GPU memory after
Create, Connect and Calibrate at 12%.
**Limit.** 1% only; NEST 3.10 (Mac) against NEST GPU 2.0; the backends use different RNG streams,
so pairs share the seed but not the random draws.

### §57 result (2026-11-29): FAIL (recall 0/4 seeds); slower rewiring does not help

| | s202 | s303 | s404 | s505 |
|---|---|---|---|---|
| EC LV dw-label z 2nd half: R / P / R − P | +0.212 / +0.087 / +0.125 | +0.214 / −0.270 / +0.484 | +0.029 / +0.045 / −0.016 | +0.092 / +0.017 / +0.075 |
| recall EC LV: R / P (chance 0.33) | 0.33 / 0.17 | 0.29 / 0.25 | 0.12 / 0.29 | 0.29 / 0.25 |
| recall mPFC: R / P | 0.29 / 0.29 | 0.33 / 0.12 | 0.29 / 0.17 | 0.38 / 0.21 |
| purity, strong half, build → end (R) | 0.316 → 0.345 | 0.347 → 0.380 | 0.372 → 0.447 | 0.317 → 0.357 |
| spec z (p), R vs P | +19.5 (0.001) | +1.0 (0.17) | +11.9 (0.001) | +12.2 (0.001) |
| swaps (max 14,400) | 14,349 | 14,394 | 14,393 | 14,395 |

- Pass rule: R − P > 0 on ≥ 3/4 seeds (yes, 3/4) **and** EC LV recall above P and chance on ≥ 3/4 seeds
  (0/4: no R recall is above 0.33). **FAIL.**
- The slower rate does not reduce churn: almost every cell makes its 1 swap in every epoch (14,349–14,395
  of 14,400). The "swap only if the candidate scores higher" test almost never blocks a swap, so the
  accumulated covariance score does not separate inputs well enough.
- On s202 the effect is smaller than at 3 swaps/epoch (§54: R − P +0.51, recall 0.38; here +0.13, 0.33).
  Purity rises on every seed (+0.03 to +0.08) but stays near chance, and it does not reach recall.
- Reading: structural rewiring with this score (§54, §57) raises weight-based specificity, but not a
  decodable EC LV trace. Do not take the rewiring line to 12% in this form.

### §58 result (2026-11-29): no stage is shown different, and no stage is shown equivalent; GPU memory leak found and fixed

`analysis/score_equiv.py`, 6 seed pairs (CPU `out/em/m1_s*.h5`, GPU `out/em/gpu/m1_s*.h5`):

| stage | CPU z (mean ± SD) | GPU z | mean d [95% CI] | margin | sign | verdict |
|---|---|---|---|---|---|---|
| CA3 SUP | +0.867 ± 0.081 | +0.802 ± 0.090 | −0.065 [−0.128, +0.011] | 0.081 | 5/6 (p 0.22) | undecided |
| CA1 PYR | +0.548 ± 0.083 | +0.484 ± 0.058 | −0.064 [−0.114, −0.018] | 0.083 | 5/6 (p 0.22) | undecided |
| EC LV | +0.463 ± 0.086 | +0.447 ± 0.117 | −0.017 [−0.127, +0.083] | 0.086 | 3/6 (p 1.00) | undecided |
| mPFC | +0.429 ± 0.093 | +0.348 ± 0.113 | −0.081 [−0.193, +0.037] | 0.093 | 4/6 (p 0.69) | undecided |

d per pair (202, 303, 404, 505, 606, 707): CA3 −0.00 −0.17 +0.09 −0.11 −0.12 −0.09; CA1 −0.05 −0.12 −0.05 +0.01 −0.16 −0.01;
EC LV −0.25 −0.07 +0.11 −0.07 +0.04 +0.14; mPFC −0.20 −0.25 +0.06 −0.21 −0.02 +0.13.
Per-block group contrast, KS GPU vs CPU: p 0.34 / 0.42 / 0.34 / 0.07 (CA3 / CA1 / EC LV / mPFC).

- By the pre-registered rules: no stage is *not equivalent*, and none is *equivalent*: all four are
  undecided. 6 pairs are too few to show equivalence within ±1 CPU SD (the CIs are about ±0.06–0.11 wide).
- §55's "mPFC weaker on all 4 runs" does not hold on 6 pairs: mPFC is higher on GPU on 2 of 6
  (s404 +0.06, s707 +0.13). The EC LV gap of s202 (−0.25) is the largest single pair, not the rule.
- One possible systematic shift: CA3 and CA1 are lower on GPU on 5/6 pairs, by about 0.065 (about 0.8 CPU SD);
  the CA1 CI excludes 0. Not explained. It does not grow along the chain.
- The open-loop cortex test was conditional on EC LV or mPFC being *not equivalent*: not triggered.
- Use: compare GPU arms only with GPU controls (same backend, same seed); do not mix CPU and GPU arms
  in one comparison. D2 stays open; about 15–20 pairs would be needed to decide equivalence at this margin.

**GPU memory at 12% (`gpu_spike/mem_phases.py`, M51 config, 2 blocks).** The build uses about 2.5 GB
(Create +0.3, Connect +0.6, ActivateRecSpikeTimes +1.1, Calibrate +0.6). The 99.6% peak of the first 12%
test came later, at the first weight read of the plasticity hook: NEST GPU `getConnections`
(`connect.h`, `ConnectionTemplate::getConnections`) allocates 3 × n_src × n_tgt × 8 B of scratch and
does not free it when the query finds no connections. The backend merged source runs across gaps
(`gap=100_000`), so empty queries of up to 2.4 GB each leaked. Fix in `simbackend_nestgpu.py`: exact
source runs (no empty queries; counted in `stats["empty_conn_queries"]`) and 20 M pairs per query (480 MB).
After the fix: peak 3.7 GB (was 16.0 GB), 0 empty queries, wall 194 s (was 169 s), and the HDF5 is
bit-identical (`ea2edf9f…`, same seed, before and after). The NEST GPU bug is in the project fork of NEST GPU: report it there.

## §59. 12% on NEST GPU: M51 against its no-plasticity twin N48, seed 202 (pre-registered 2026-11-29, before the runs)

**Question.** The first 12% run of the consolidation pair (§51). Does the 1% result hold at 12%: an
EC LV trace from CA1 learning, and is there any mPFC effect? GPU against GPU only (§58 rule).
**Runs.** `hpc/flags/L48.flags --scale 12 --backend nestgpu --seed 202`: `M51g12_s202` with
`--mpfc-cov-eta 0.1 --mpfc-cov-center`; `N48g12_s202` with `--no-stc-hook --no-mpfc-assoc`. 24 blocks.
Same commands as the MN5 jobs (`hpc/MN5.md` step 5), so the MN5 CPU runs can be compared later.
**Readout.** `score_cons.py M N` (CA1 → EC LV spec z and p; EC LV dw-label z 2nd half, M − N);
`score_mpfc.py M N` (EC LV → mPFC spec z and p; mPFC dw-label z 2nd half, M − N); `score_contrast.py`
(LOO recall EC LV and mPFC).
**Expected (from 1%, §48/§51, not a pass rule).** CA1 → EC LV spec p < 0.01; EC LV M − N > 0;
mPFC spec p < 0.01; mPFC M − N about 0 (§51 primary 2 failed at 1%).
**Limit.** One seed: a pilot. The 12% result counts only after a second seed and the MN5 CPU runs.

### §59 result (2026-11-29): the first 12% consolidation pair runs on the GPU; EC LV and mPFC learning effects at 12%, but no decodable recall

Fix needed first: the full run stopped at once with `Maximum number of local nodes 1048576 exceeded`
(`make_place_field_drive` creates new generators per EC cell every block; the default NEST GPU 12-byte
connection key has 20 node bits). Backend fix: `conn_struct_type` 1 (16-byte connections, 32-bit node
index). The 12% 2-block run stays bit-identical (`ea2edf9f…`), +0.26 GB.

Runs: M51 2,066 s (peak GPU 4.7 GB, host RSS 3.1 GB), N48 1,991 s (6.4 GB, 2.8 GB); about 60 s per block.

| | M51 (learning) | N48 (twin) | M − N |
|---|---|---|---|
| CA1 → EC LV spec z (p) | +52.6 (0.001) | | |
| EC LV dw-label z, 2nd half | +0.834 | +0.533 | **+0.301** |
| EC LV → mPFC spec z (p) | +6.9 (0.001) | | |
| mPFC dw-label z, 2nd half | +0.407 | +0.117 | **+0.290** |
| LOO recall EC LV / mPFC (chance 0.33) | 0.25 / 0.25 | 0.25 / 0.17 | |
| home-group z CA3 / CA1 / EC LV / mPFC | +0.92 / +0.72 / +0.05 / +0.03 | +1.00 / +0.82 / +0.03 / −0.01 | |

- Against the expectations fixed before the runs: CA1 → EC LV spec p < 0.01 (yes), EC LV M − N > 0 (yes),
  mPFC spec p < 0.01 (yes), mPFC M − N about 0 (no: +0.29, near the 1% s202 value +0.27 of §51).
- At 1% (§51, CPU) s202 had mPFC spec z +4.0 and M − N +0.267; at 12% (GPU) +6.9 and +0.290. Same
  direction and size; the backends differ, so this is not a 12% replication of the CPU number (§58 rule).
- The learning effects do not give recall: LOO decoding is at or below chance in both stages and both
  arms. The dw-label readout uses the learned weights' labels; the LOO decoder does not, and it fails.
- Home-group z at EC LV and mPFC is about 0 in both arms (no cortex group wiring in `L48`), as expected.
- Limit: one seed. Next: seed 303 on the GPU (about 70 min for the pair); the MN5 CPU runs of the same
  commands give the backend comparison.

## §60. Night batch at 12% on NEST GPU: consolidation on 3 seeds, the relay `m1`, and 6 memories (pre-registered 2026-11-29, before the runs)

G2 on the §59 pair (from the logs, no new run): specificity M51 +0.003 (perm p 0.077), N48 −0.002
(p 0.996); G2 not met in either arm. `decode_postlesion.py` does not apply (no `--g2-fixed-cue`).

**Runs** (one at a time on `tinyhippo-gpu`, `--scale 12 --backend nestgpu`, 24 blocks unless stated):
A. `M51g12_s303`, `N48g12_s303` (as §59). B. `m1g12_s202`, `m1g12_s303` (`hpc/flags/m1.flags`, as §44).
C. `P52g12_s202` (`m1.flags --n-patterns 6 --ec-memories out/nous/mem6.json --n-swr 48`, as §52).
D. `M51g12_s404`, `N48g12_s404`. All arms are GPU; no comparison with CPU numbers (§58).
**Readout.** A, D (with §59 s202): `score_cons.py`, `score_mpfc.py` (M − N of EC LV and mPFC dw-label z,
2nd half; spec p), LOO recall (`decode_table`). B, C: `score_chain.py` (home-group z, permutation p per
stage) and the LOO table on mPFC (`decode_table`, the recall used by the LLM backend, §56).
**Pass rules (fixed before the runs).**
- Consolidation (A, D, §59): EC LV M − N > 0 and mPFC M − N > 0 on 3/3 seeds, and CA1 → EC LV spec
  p < 0.01 on 3/3. Recall (separate): M51 LOO recall on EC LV or mPFC > 0.33 on ≥ 2/3 seeds.
- Relay at 12% (B): mPFC home-group z p < 0.01 on 2/2 seeds; mPFC LOO recall > 0.33 on 2/2.
- 6 memories at 12% (C, one seed, pilot): mPFC p < 0.01 and mPFC LOO recall > 1/6.
**Prediction.** Consolidation PASS on M − N, FAIL on recall (as §59). Relay PASS on both. C PASS.
**Limit.** GPU only; 2–3 seeds; NEST GPU equivalence not shown (§58).

## §61. Recall decoder v2: cross-validated cell selection (pre-registered 2026-11-29, before any v2 number is computed)

**Question.** The LOO decoder of the LLM backend (`decode_table`, §56) gives recall at or below chance in
every learning run at 12% (§59, §60 A: 0.12–0.25, chance 0.33) although the weight readouts are positive.
It uses all cells (7,203 EC LV, 1,440 mPFC at 12%); the learned signal is in a few. Is the trace readable
from activity when the decoder selects cells inside each training fold?
**Decoder v2 (fixed now).** Features: per-block SWR-window spike counts per cell (as `decode_table`).
Leave one block out. Inside the training blocks only: one-way ANOVA F per cell across patterns; keep the
top k = 10% of cells; z-score each kept cell with the training mean and SD; nearest centroid by
correlation. Null: block labels permuted across blocks (1,000 permutations, the whole procedure repeated
each time); p = (#null ≥ real + 1) / 1,001. Code: `analysis/decode_v2.py` (new).
**Data (all exist).** 1%: `M51_s{202..909}` with twins `N45_s{202..505}`, `N48_s{606..909}`; positive
control `m1_s{202..707}` (group wiring, old recall 0.71–0.79 on mPFC, §56). 12% GPU: `M51g12`/`N48g12`
s202, s303 (and s404 from §60 D when it exists).
**Rules.**
- Validity: on `m1` (1%) v2 mPFC recall > chance with p < 0.05 on ≥ 5/6 seeds. If this fails, v2 is not used.
- Recall from learning (1%): M51 EC LV or mPFC v2 recall > chance with p < 0.05 on ≥ 6/8 seeds,
  **and** M − N > 0 on ≥ 6/8 seeds for the same stage.
- 12%: descriptive (2–3 seeds); the same two numbers per seed.
**Prediction.** Validity PASS. Learning: FAIL at 1% (§51: mPFC LOO M − N +0.02).

## §62. Capacity at 12%: 12 memories in `m1`, with the current and a narrower place-field width (pre-registered 2026-11-29, before the runs)

**Question.** At 12% CA3 has 35 sequence groups (10 at 1%), so 12 patterns get about 3 groups each. The EC LII
drive puts the P patterns on a ring 1/P apart with tuning width `--place-field-sigma` 0.15; at P = 12 the
spacing (0.083) is much smaller than the width. Is the limit the groups or the input overlap?
**Runs** (GPU, 12%, seed 202, `hpc/flags/m1.flags --n-patterns 12 --n-swr 72`, 6 blocks per memory; no
`--ec-memories`, the texts do not shape the spikes):
`Q62a_s202` (sigma 0.15, the current flags) and `Q62b_s202` (`--place-field-sigma 0.04`: the P = 3 ratio of
width to spacing, 0.45, kept at P = 12). Reference: `P52g12_s202` (6 memories, §60 C).
**Readout.** `score_chain.py` (home-group z, permutation p per stage); per memory: mPFC z mean over its blocks;
mPFC LOO recall (`decode_table`) and v2 recall (§61) against chance 1/12.
**Pass (pilot, one seed).** Per run: mPFC p < 0.01, and the number of memories with per-memory mPFC z > 0
is ≥ 10/12. Comparison a vs b is descriptive.
**Prediction.** a: mPFC p < 0.01 but fewer than 10/12 memories positive. b: ≥ 10/12.

### §61 result (2026-11-30): decoder v2 FAILS validity; not used

`analysis/decode_v2.py --perm 1000` (full table: `out/em/gpu/v2_scores.txt`; v1 = `decode_table` beside it in `v1_scores.txt`).
(One smoke number, m1 s202 with 50 permutations, was seen before the full run; the rules were not changed.)

- Validity on `m1` (1%): v2 mPFC p < 0.05 on 1/6 seeds (s303 0.67, p 0.003); gate ≥ 5/6: **FAIL**. v2 is not used.
  v1 on the same runs: mPFC 0.79 / 0.71 / 0.71 / 0.54 / 0.67 / 0.38. Selecting 10% of cells loses the
  group-wiring signal, which is spread over many cells.
- Learning rule (not evaluated, v2 invalid): M51 v2 p < 0.05 on 1/8 (mPFC s808).
- A pattern in both decoders: some runs decode far **below** chance (M51g12 s303: v2 0.08 / 0.08, v1 0.17 / 0.12;
  M51 s808 EC LV 0.08 / 0.04; N48 s707 EC LV 0.08 / 0.12). Below-chance LOO with patterns in a fixed cycle
  (0, 1, 2, 0, …) is what slow drift gives: a block is closer to its time neighbours, which are other patterns.
  This is a hypothesis; test it with a drift-free decoder (night report).

### §60 result (2026-11-30): consolidation PASS by the rule but the readout is circular; recall FAIL; relay and 6 memories PASS

12% on NEST GPU. Details, corrections and the side experiments (W, X, Y, §62): `docs/results/NIGHT_2026-11-30.md`.

| | s202 (§59) | s303 | s404 |
|---|---|---|---|
| CA1 → EC LV spec z (p) | +52.6 (0.001) | +60.9 (0.001) | +24.6 (0.001) |
| EC LV dw-label z 2nd half, M − N | +0.301 | +0.102 | +0.154 |
| mPFC dw-label z 2nd half, M − N (registered) | +0.290 | +0.436 | +0.632 |
| mPFC, same, held-out labels | +0.037 | +0.018 | +0.188 |
| LOO recall M51 EC LV / mPFC (chance 0.33) | 0.25 / 0.25 | 0.17 / 0.12 | 0.38 / 0.33 |
| LOO recall N48 EC LV / mPFC | 0.25 / 0.17 | 0.17 / 0.25 | 0.38 / 0.21 |

- Consolidation rule (M − N > 0 on 3/3 for EC LV and mPFC, spec p < 0.01 on 3/3): **PASS as registered**.
- **But the M − N readout is circular:** labels come from dw over all 24 blocks and are tested on blocks 12–23 of
  the same run; the twin has no such fit. With labels from blocks 0–11 (mPFC only; `score_heldout.py`, post hoc,
  defined before computing) the 12% mean drops from +0.453 to +0.081. The PASS does not show that
  learning changes cortical activity. §45–§59 values of this readout carry the same bias.
- Recall rule (M51 > 0.33 on ≥ 2/3 seeds): **FAIL** (s404 only, EC LV 0.38, equal to its twin).
- Relay `m1` 12% (B): **PASS**, mPFC z +0.830 / +0.562 (p 0.0005), recall 0.88 / 0.67. Wiring recall, no twin.
- 6 memories (C): **PASS** (one seed), mPFC z +1.095, recall 0.71 (chance 0.17). Wiring recall.

### §62 result (2026-11-30): 12 memories at 12%, one seed: both widths pass the rule, recall 0.38 (0.15) and 0.10 (0.04), chance 0.08

48 blocks instead of 72 (amended before any result). 12/12 memories with mPFC z > 0 in both. Q62a skipped G2. The prediction
(width 0.15 fails at 12 memories) was wrong: the narrower width is worse. Not a clean load comparison (4 blocks per memory).

## §63. Ceiling test: do perfect CA1 → EC LV weights on random wiring give EC LV recall at 12%? (pre-registered 2026-11-30, before the runs)

**Why (exploratory, existing files, `analysis/score_contrast_lv.py`).** Contrast = own − other pattern, % of mean.
At 12% CA1 has the same contrast in the learning runs (+11 to +16%) as in `m1` (+11 to +17%), where recall works. The linear
drive onto EC LV is +1.5 to +2.3% with initial and +1.6 to +2.6% with learned weights (own share of input weight 0.43 in
both; labels are the argmax, so 0.43 is above 1/3 by construction); with perfect weights on the same random inputs
it is +10 to +14%. `m1` EC LV spikes: +23% / +37%. So the §53 reading "the limit is the input" is doubtful: the rule
does not raise the own share. This section tests it in the simulation.
**Change.** `--lv-plant-ratio 19` (new, off by default, S0 digest unchanged): own-pattern CA1 inputs get 19 times the
weight of the others, each EC LV cell keeps its total input weight (own weights are then about 2.7 × w_init, above
the plasticity bound: this is a ceiling, not a learnable state). Control S: same, CA1 pattern labels permuted (`--lv-plant-shuffle`).
**Runs.** `L48.flags --scale 12 --backend nestgpu --no-stc-hook --no-mpfc-assoc` + plant; `O63`, `S63`, seeds 202, 303, 404.
No plasticity in either arm. mPFC stays randomly wired, so it is descriptive.
**Readout.** `score_plant.py`: EC LV LOO recall (the v1 decoder), 2000 label permutations.
**Pass (all).** (1) O EC LV recall ≥ 0.50 with p < 0.01 on ≥ 2/3 seeds; (2) O > S on 3/3; (3) O EC LV 1–20 Hz in SWR windows.
Reference: `m1` 12% EC LV recall 0.83 / 0.54 (p 0.014 for s303). FAIL = no CA1 → EC LV weight rule can work in this network;
that learning line is closed. PASS = a ceiling exists; go to option B (teacher). If PASS, also ratio 3.5 (own share about 0.63,
within the plasticity bounds), descriptive, to set the target for B.
**Prediction.** PASS; EC LV contrast +20 to +35%.
**Amendment (2026-11-30, before any §63 result).** Offline (surrogate CA1, perfect noiseless teacher, the §50 covariance rule at
`w_max` 1.9): after 12 training blocks the own share is 0.36, after 96 about 0.45–0.48 (seeds 202/303) and 0.44 (404), after 192
about 0.47–0.52. A CA1 cell's pattern preference has a split-half r of only 0.06–0.12 over 12 blocks, so a share of 0.6 is not
reachable this way. If §63 passes, the dose arm is ratio 2 (own share 0.50) in addition to 3.5, seeds as the main arms: it
tells whether what B can reach is enough. Dose rule: share 0.50 gives EC LV recall ≥ 0.50 with p < 0.01 on ≥ 2/3 seeds → build B with
96+ blocks; else B with weights alone on 30 inputs is not worth building.

### §63 result (2026-11-30): PASS, a ceiling exists: perfect CA1 → EC LV weights on random wiring give EC LV recall at 12%

| | s202 O / S | s303 O / S | s404 O / S |
|---|---|---|---|
| EC LV recall (chance 0.33) | **0.62** / 0.50 | **0.83** / 0.33 | 0.46 / 0.29 |
| EC LV permutation p | 0.0005 / 0.0075 | 0.0005 / 0.165 | 0.0195 / 0.221 |
| EC LV contrast | +24.3% / 0.0% | +28.1% / 0.0% | +12.6% / +0.3% |
| CA1 recall | 0.67 / 0.83 | 1.00 / 0.83 | 0.46 / 0.46 |
| EC LV Hz | 4.4 / 4.4 | 4.5 / 4.3 | 5.0 / 4.6 |
| mPFC recall (descriptive) | 0.50 / 0.17 | 0.75 / 0.21 | 0.25 / 0.17 |

- Rule: (1) O ≥ 0.50 with p < 0.01 on ≥ 2/3: yes (202, 303); (2) O > S on 3/3: yes; (3) rate: yes. **PASS.** The prediction
  (contrast +20 to +35%) held on 2/3 seeds; s404 (weakest CA1) has +12.6%.
- S is not at chance on s202 (0.50, p 0.0075): the same skewed weights with permuted labels give some recall, so O − S on that
  seed is only +0.12 (3 blocks of 24). The margin on s303 (+0.50) and s404 (+0.17) is larger. With 3 seeds and no
  test on O − S, (2) is weak.
- O and S runs share the seed, but activity is chaotic, so CA1 recall differs between arms; the O − S comparison is not
  matched on CA1.
- §53 "the limit is the input" is not supported: with the same CA1 input a better weight pattern gives recall.
- This is a planted ceiling (own weights 2.7 × w_init, above the plasticity bound), not learning.
- Process note: the S63_s303 ssh connection dropped (19:13), and the chain hit the 2 h limit. The box jobs finished; none was rerun.

### §63 offline calculations (exploratory, 2026-11-30, existing files; `analysis/offline_teacher_real.py`, `offline_teacher.py`)

Not pre-registered, linear drive, no spiking simulation. Held-out = blocks 12–23, trained on 0–11.
- Real CA1 spikes, perfect teacher (post rate 4 in own blocks, 0 in others; η 0.1 / 0.3 / 1.0): own share 0.37–0.42 (chance 0.33),
  held-out drive contrast +0.5 to +2.2%. The rule with the cell's own spikes gives +1.2 to +3.0%, but its labels are
  the argmax over the learned weights, so the two numbers are not comparable.
- Best case on the same 12 blocks (batch average, top 10 of 30 inputs at 1.9, no forgetting): share 0.47 / 0.51 / 0.44, held-out +3.8 / +3.8 / +1.5%
  (seeds 202 / 303 / 404).
- Why: a CA1 cell's pattern preference has split-half r 0.11 / 0.12 / 0.06 (12 blocks each); its best pattern equals its home-group
  pattern on 0.57 / 0.57 / 0.50 of cells (chance 0.33, in-sample over 24 blocks). Population recall of CA1 is high (0.67–0.83) because it
  averages many cells; one EC LV cell sees 30.
- Surrogate CA1 (measured home-group gains plus Gaussian residuals), perfect teacher, best η: share 0.45–0.48 after 96 blocks on 202 / 303 (0.44 on 404), 0.51–0.52
  after 192 (0.47 on 404). The surrogate ignores slow drift and cell-to-cell correlations, so it is likely optimistic.
- The analysis behind "the rule barely changes the share (0.43 → 0.43)" labels EC LV cells by argmax, which sets 0.43 above 1/3 by construction.
- Consequence: the limit on learning is CA1 reliability per cell and block count, not CA1 population contrast (which equals `m1`).
  Not tested: whether CA1 reliability can be raised.

### §63 dose result (2026-11-30): own share 0.50 FAILS on 2 seeds; B (teacher + weights) is not built

EC LV recall at ratio 2: s202 0.38 (p 0.21, contrast +9.8%), s303 0.38 (p 0.21, +10.0%). The dose rule needs ≥ 0.50 with p < 0.01 on
≥ 2/3 seeds, so it fails whatever s404 gives. s404 (finished later): 0.29 (p 0.44, +3.7%): 0/3. What fails is 24 blocks of LOO decoding at this contrast, not proof that nothing is there.
The 3.5 arm (share 0.63) was not run: B cannot reach that share by the offline estimate, and the result would not change the decision.

## §64. Recall from a partial cue at 12% (`m1` wiring) (pre-registered 2026-11-30, before the 12% runs)

**Question.** (C1) Does a cue given to only a fraction of EC LII bring the right memory to mPFC? (C2) Does the network
reactivate EC LII cells that were not cued (pattern completion), which a lookup of the cue cannot do?
**What it is not.** The identity comes from the `m1` group wiring; nothing is learned (plasticity off), and recall of a
memory's slot cannot beat a lookup of the same cue. C2 is the only part in which the model adds information.
**Change.** `--cue-fracs`, `--cue-from` (off by default, S0 digest unchanged): from epoch 24 a random fraction of all EC LII cells, new
per epoch, gets the pattern drive; the others keep the base rate.
**Runs.** `m1.flags --scale 12 --backend nestgpu --no-stc-hook --no-mpfc-assoc --n-swr 72 --cue-from 24 --cue-fracs 0.5,0.25,0.1,0
--g2-trials 1`, `C64`, seeds 202, 303, 404. 24 full-cue blocks (decoder training), then 48 cue blocks, 12 per fraction, interleaved.
G2 is cut to 1 trial per pattern: not part of this question. Plasticity off is a change from the `m1` flags, to test fixed wiring.
**Readout.** `analysis/score_cue.py`: nearest centroid trained on the 24 full-cue blocks, tested on the cue blocks; p by permuting test labels.
**Pass.** C1: mPFC recall on fractions 0.5 and 0.25 pooled (24 blocks) ≥ 0.50 with p < 0.01 on ≥ 2/3 seeds.
C2: `ec_lii uncued` on the same blocks, p < 0.01 on ≥ 2/3 seeds. Validity: f 0 (no cue) mPFC p > 0.05 on ≥ 2/3 seeds.
EC LII itself is the input reference (expected 1.00 for any f > 0).
**Limit on C2.** Uncued cells can also be reached directly through CA1 → EC LII group wiring (0.7), so C2 means "the wired loop
fills in the rest", not learned completion. A pass still needs the twin with `--ca1-ec-group-frac 0` before any claim.
**Prediction.** C1 pass at 0.5, partial at 0.25, chance at 0.1; C2 undecided.

## §65. Offline: how good must CA1 be for learning to reach recall? (exploratory, 2026-11-30, no new runs; `analysis/offline_reliability.py`)

Surrogate CA1 (measured home-group gains and residual SD of `N48g12`, calibrated: split-half r 0.12 / 0.13 / 0.06 against the measured
0.11 / 0.12 / 0.06), perfect teacher, covariance rule, best η of four per cell of the table (picked in-sample, so slightly optimistic).
Drive contrast is predicted as CA1 contrast × (1.5 × own share − 0.5); CA1 contrast 15.5 / 16.3 / 11.1%.

| seed | CA1 | split-half r | own share at 24 / 96 / 192 blocks | drive contrast at 24 / 96 / 192 blocks (%) |
|---|---|---|---|---|
| 202 | as is | 0.12 | 0.41 / 0.48 / 0.51 | 1.8 / 3.4 / 4.1 |
| 202 | noise × 0.5 | 0.35 | 0.45 / 0.57 / 0.62 | 2.7 / 5.5 / 6.7 |
| 202 | contrast × 2 | 0.36 | 0.48 / 0.57 / 0.62 | 6.8 / 11.0 / 13.3 |
| 202 | contrast × 3 | 0.56 | 0.54 / 0.63 / 0.68 | 14.4 / 20.7 / 24.2 |
| 303 | contrast × 2 | 0.38 | 0.49 / 0.58 / 0.63 | 7.7 / 12.1 / 14.5 |
| 404 | contrast × 2 | 0.22 | 0.44 / 0.52 / 0.56 | 3.6 / 6.2 / 7.5 |
| 404 | contrast × 3 | 0.38 | 0.49 / 0.58 / 0.62 | 7.8 / 12.3 / 14.3 |

Reference (§63, planted weights): drive contrast about 4% (share 0.50) gives recall 0.38 / 0.38 / 0.29 (all fail); 9.6% (s404, share 0.90) gives 0.46
(p 0.02); 13.5–14% (s202, s303) gives 0.62 / 0.83. So the target is roughly ≥ 13% (3 points per level, a rough line).
- Raising CA1 contrast helps twice (better labels and a larger drive per share); lowering noise helps once. Noise × 0.25 does not reach
  13% on any seed even at 192 blocks.
- Noise has little room: the CA1 residual variance per cell and block is 0.42–0.47 (Poisson: 1.2), sub-Poisson already; 80% of cells fire
  in every block; only 6–10% of the residual is common mode.
- So learning on random wiring needs CA1 contrast of about 2–3 times the present 11–16%, plus 24 (× 3) to 192 (× 2) blocks and a teacher. This re-opens
  "raise CA1 contrast" as a lever for **learning** (it is not needed for the `m1` relay, whose wiring share is near 1).
- Possible source: old §23 (selective CA1, `--schaffer-w-scale 0.5 --schaffer-k 264 --schaffer-group-frac 1.0`, hybrid mode) had own/other 2.26 against 1.13.
  Not tested in EC LII mode with the `c3` drive setting.
- Not a simulation: a linear drive, a perfect teacher, EC LV threshold and feedback ignored.

### §64 result (2026-12-01): FAIL on both; a partial cue loses information in the network, and nothing is filled in

`m1` wiring, 12% GPU, plasticity off, chance 0.33. Fractions 0.5 and 0.25 pooled (24 blocks) unless stated.

| | s202 | s303 | s404 |
|---|---|---|---|
| C1 mPFC recall (p) | 0.62 (0.0036) | 0.58 (0.0105) | 0.50 (0.070) |
| C2 EC LII uncued cells recall (p) | 0.42 (0.19) | 0.54 (0.015) | 0.42 (0.24) |
| mPFC at f 0.5 / 0.25 / 0.1 / 0 | 0.67 / 0.58 / 0.25 / 0.17 | 0.75 / 0.42 / 0.25 / 0.25 | 0.67 / 0.33 / 0.25 / 0.50 |
| EC LV, pooled | 0.67 | 0.58 | 0.46 |
| CA1, pooled | 0.62 | 0.62 | 0.58 |
| mPFC full cue, LOO, 24 blocks (reference) | 0.79 | 0.88 | 0.71 |
| EC LII input, any f > 0 | 1.00 | 1.00 | 1.00 |

- **C1: FAIL** (1/3 seeds; needs 2). s303 misses the p threshold by 0.0005 (p 0.0105, 200,000 permutations); the threshold is not moved.
  **C2: FAIL** (0/3). Validity holds (f 0 mPFC p > 0.05 on 3/3).
- Descriptive: at f 0.5 mPFC recall is 0.67–0.75 on all three seeds (p 0.023 / 0.001 / 0.021); at f 0.1 it is 0.25 on 3/3, while EC LII
  itself is decoded at 1.00. The network passes a strong partial cue and degrades it; it does not restore a weak one.
- The input decoder is the natural baseline for the LLM: a lookup on the cue beats the model at every fraction tested.
- C2 hint on s303 (p 0.015) and on s404 at f 0.5 (0.67, p 0.019): not significant under the rule, and the CA1 → EC LII group wiring
  (0.7) could produce it without memory. The registered twin (`--ca1-ec-group-frac 0`) was not run, because C2 failed.
- Predictions: C1 at 0.5 as predicted, 0.25 partial, 0.1 at chance; the pooled test was still too small for a pass on s404.
- 12 test blocks per fraction give wide intervals; a fail here means "not shown", not "absent".
- Process: each job about 1 h 45 min; the local 2 h limit stopped the wait on s202 (the box job finished; not rerun).

## §66. Can CA1 contrast be raised ×2 at 1%? (pre-registered 2026-12-01, before the runs)

Question from §65: learning on CA1 → EC LV needs CA1 contrast about twice the present 12% value (15.5 / 16.3 / 11.1%, mean 14.3%) with
the per-cell reliability that goes with it. Score: `analysis/score_ca1_contrast.py`. No plasticity, random cortical wiring, 24 blocks,
Mac 1%, seeds 202 and 303. Base = `N45` flags (`L48` minus the covariance rule, `--no-stc-hook --no-mpfc-assoc`) with `--g2-trials 1`.

Known before the runs (existing files): CA3 SUP contrast is 13–20% at 1% and 10–15% at 12%; CA3 DEEP 4–8%; CA1 2–17% at 1% (`N45`,
4 seeds). At 1% the home-group share of the Schaffer input is 0.53 of the sources (the group has 264 cells, K 500), at 12% it is 0.70.
So purity gains at 1% overstate what 12% can gain, and the target is absolute, not relative to the 1% base.

Arms (change from base):
- `k1`: `--schaffer-k 264 --schaffer-group-frac 1.0` (pure wiring)
- `k2`: k1 + `--schaffer-w-scale 1.0` (weaker, sparser CA1; direction of old §23)
- `k3`: k1 + `--ca3-drive-scale 0.05` (less CA3 background)
- `k4`: k1 + `--ca3-drive-scale 0.05 --schaffer-w-scale 2.0` (as `c3`: less background, stronger Schaffer)

An arm **passes** if, on both seeds: CA1 contrast ≥ 28.6% (2 × the 12% mean), CA1 split-half r ≥ 0.36 (the §65 value at ×2, seed 202)
and CA1 spikes per cell per block ≥ 0.5 (about half of the base, so a silent CA1 does not pass).
If an arm passes: repeat it at 12% on the GPU, 3 seeds, before any learning run. If none passes: CA1 → EC LV learning on random wiring
is closed for these levers. 1% is a pilot; a fail is not a proof for all levers.
Prediction: k1 reaches about 20–25% (purity only), k4 is best; no arm passes both seeds (about 70% sure).

### §66 result (2026-12-01): FAIL, 0/4 arms (contrast passes in k2 and k3, reliability passes in none)

Seeds 202 / 303, 24 blocks, 1%, one machine. Thresholds: contrast ≥ 28.6%, r ≥ 0.36, spikes ≥ 0.5.

| arm | CA3 SUP contrast (spikes) | CA1 contrast % | CA1 r | CA1 spikes | result |
|---|---|---|---|---|---|
| base `N45` | 19.9 / 18.4 (0.47 / 0.40) | 12.6 / 9.7 | 0.06 / 0.00 | 1.07 / 1.02 | reference |
| k1 pure wiring | 14.8 / 19.4 (0.47 / 0.43) | 16.3 / 26.2 | 0.10 / 0.19 | 1.11 / 1.19 | fail |
| k2 + Schaffer 1.0 | 14.5 / 15.9 (0.45 / 0.40) | 32.3 / 43.2 | 0.13 / 0.22 | 0.55 / 0.56 | fail (r) |
| k3 + CA3 drive 0.05 | 27.5 / 29.0 (0.24 / 0.20) | 34.9 / 37.4 | 0.25 / 0.23 | 0.90 / 0.79 | fail (r) |
| k4 + drive 0.05, Schaffer 2.0 | 27.7 / 29.9 (0.26 / 0.21) | 18.0 / 21.6 | 0.15 / 0.19 | 1.37 / 1.19 | fail |

- By the registered rule CA1 → EC LV learning on random wiring is **closed for these levers**; no 12% run follows. The r threshold was set
  before the runs and is not moved.
- The contrast itself is not stuck: k3 gives 2.5 × the 12% mean with CA1 still firing 0.8–0.9 spikes. The prediction was wrong for k2
  and k3 on contrast (and k4 is not the best arm), right on "no arm passes both seeds".
- Exploratory (`analysis/offline_arms66.py`; §65 method, perfect teacher, 1% wiring of `L48`, best η in-sample): predicted drive contrast
  at 24 / 96 / 192 blocks: k3 6.6 / 10.5 / 12.6% (s202), 7.3 / 11.9 / 14.0% (s303); k2 at 192: 8.6 / 13.7%; base 2.7 / 1.5%.
  So k3 is near the 13% line only with 192 blocks and a perfect teacher. The surrogate r (0.31 / 0.32) is above the measured 0.25 / 0.23,
  so these values are optimistic.
- Not tested: k3 at 12%, seeds 404 and others, replay quality (CA3 SUP fires half as much: 0.20–0.24 spikes per block), a real teacher.

## §67. Hippocampus-taught learning on EC LII → EC LV, tested after CA1 is cut (pre-registered 2026-12-01, before the runs)

**Why (exploratory, existing files, offline; scripts in `out/deeper_2026-12-01/`, not in git).**
(1) The memory reaches CA1 as one volley 20–40 ms after the drive starts: contrast +92 / +87 / +65% there (12%, `N48g12`), +15 / +16 / +11% in
the 2 × 120 ms windows that the rules and scorers use. The reverse event carries no CA1 pattern (split-half r within ±0.05 on 15/15 runs).
(2) The lesion cuts CA1 → EC LII / EC LV (and EC LV → mPFC with `--lesion-eclv-mpfc`), and `m1` / `L48` set EC LII → EC LV to 0. So better
CA1 → EC LV weights (§45–§66) can reach a post-lesion test only through the mPFC recurrent synapses.
(3) A linear test on `C64` spikes: the centred covariance rule on a random EC LII → EC LV path, teacher = CA1-driven EC LV spikes (30–50 ms), 12
events, cue = 25–50% of EC LII without CA1: match to the EC LV pattern 1.00 / 1.00 / 1.00 (no learning 0.37–0.42, wrong teacher 0.00).
(4) Not independent so far: EC LII / EC LV / mPFC cells come from fixed RNG seeds (EC LV per-cell rate r 0.98 between seeds), and all "12%"
runs had a 1% DG (`--dg-scale 1` in the flag files).

**Question.** After learning with the hippocampus as teacher, with CA1 cut, does a partial EC LII cue reinstate in EC LV the pattern that the hippocampus
evoked, more than without learning (N) and more than with a wrong teacher (S)? This is not replay: EC LII mode gives the memory from outside.

**Change (opt-in, S0 digest unchanged).** `--lii-lv-cov-eta`, `--lii-lv-learn-until`, `--lesion-at`, `--post-lesion-arms`, `--cov-win-pre/post`,
`--no-swr-rev`, `--cortex-seed`. The EC LII → EC LV synapses (K 200, uniform random, also with grouped cortex) are silent (weight 0) until
the cut, while the rule tracks their weights. So EC LV is driven by CA1 alone during learning, the template holds no EC LII projection, and the three arms
share one learning phase; after the cut they are tested in turn in the same run. This is a simplification: a real synapse transmits while it learns.
Wrong teacher: pattern p learns the EC LV response to pattern p − 1 (the previous event).
**Config** `hpc/flags/p67.flags`: `m1` without cortical recall, Hebbian and STC learning; forward event only, 500 ms blocks (same theta phase as before);
η 0.1; pre window 0–120 ms, post window 30–50 ms; `--dg-scale` follows `--scale`; `--cortex-seed` = `--seed`. mPFC has no recurrent synapses here.
Blocks: 0–23 learning, 24–35 template (no learning, CA1 intact), cut at 36, then cue blocks: per arm 3 × (f 0.5, 0.25, 0), 3 patterns each.
**Weight W** (mV at relative weight 1): pilot on seeds 202 / 303 with arms N:0, N:1, N:2, N:3, N:4 (36 + 45 blocks). By rate only: the smallest W with EC LV
at f 0.5 ≥ 2 Hz, ≥ 2 × the N:0 rate and ≤ 20 Hz on both seeds; if none, the largest W ≤ 20 Hz. Then frozen. M and S are not run in the pilot.
**Test** (1%, Mac): seeds 606, 707, 808, 909, 1010, 1111, 1212, 1313, arms M:W, N:W, S:W, 117 blocks. (606–909 were among the 1% files read for (1), in
another configuration; the windows were not chosen on them.)
**Readout** `analysis/score_reinstate.py` (written before the runs): template = EC LV count 30–50 ms in blocks 24–35; test = EC LV count 0–120 ms, minus the
mean over the blocks of the same arm and fraction; nearest template by correlation; f 0.5 + 0.25 pooled (18 blocks per arm and seed). Chance 0.33.
**Pass (all).** M − N ≥ 0.20 and M − S ≥ 0.20 (mean over 8 seeds), each with exact one-sided sign-flip p < 0.01.
**The claim is wrong if** M ≤ N; or S recalls the true label as well as M; or S does not match the shifted label better than N does (sign-flip p ≥ 0.05); or f 0
in M is above chance (72 blocks pooled, binomial p < 0.01).
**Valid only if** teacher LOO (EC LV 30–50 ms, blocks 0–35) ≥ 0.6, EC LII cue decode ≥ 0.9 at f 0.5, and EC LV 0.5–20 Hz in M and N at f 0.5, each on ≥ 6/8 seeds.
**Stop** if M − N < 0.10: no tuning, report. **If it passes:** the same at 12% on the GPU, same seeds and arms.
Prediction: pass (65%); M 0.7, N 0.33, S 0.15 on the true label; mPFC (descriptive) follows EC LV through its group wiring.

### §67 amendment (2026-12-01, before any run with learning was scored): the pilot is void, the lesion function was wrong on CPU NEST

- Pilot 1 (N arms only, rates only): EC LV fired 3 Hz after the cut with W = 0, locked to CA1 (r +0.85 at 6 ms, as before the cut). Cause: `lesion_hippocampus`
  uses the CA1 → EC LV handles cached in `build_ec_lv`; later `Connect` calls move the synapses, so the handles are stale. Direct check (seed 202): after the
  lesion 15,425 of 18,000 CA1 → EC LV synapses are intact, and 3,425 CA1 → CA1 and 160 CA1 → basket synapses are 0 instead. CA1 → EC LII (fresh lookup) is cut.
- Reach: CPU NEST only. Old G2 runs on the Mac (`m1_s303`, `lz_s303`, `cx_s303`, `rwL_s202`): CA1 → EC LV correlation +0.46 to +0.89 after the "lesion". GPU runs
  (`m1g12`, `M51g12`, `m1` GPU): 0.00, the cut works. So §18 item 5 ("EC LV keeps firing on its own background after the lesion") is wrong: CA1 drove it. Runs with
  `--lesion-eclv-mpfc` still isolate mPFC (that lookup is fresh). The upstream code has the same cache (H17 and Test 3 not checked on MN5).
- Fix for §67 only: `fresh=True` (new lookup, and an error if a weight is not 0). The default path and the S0 digest are unchanged; a default fix is an upstream decision.
- Pilot 2 = the same rule, seeds and arms with the working cut. Nothing else changes.

### §67 pilot 2 (2026-12-01): W = 4 mV frozen before the test runs

EC LV Hz (0–120 ms) at f 0.5 / 0.25 / 0, N arms, seeds 202 and 303; after the cut CA1(t) → EC LV correlation −0.02 (before +0.79).

| W | s202 | s303 |
|---|---|---|
| 0 | 0.28 / 0.27 / 0.28 | 0.42 / 0.34 / 0.43 |
| 1 | 0.46 / 0.40 / 0.31 | 0.62 / 0.45 / 0.43 |
| 2 | 1.07 / 0.62 / 0.31 | 1.25 / 0.77 / 0.38 |
| 3 | 2.08 / 1.03 / 0.35 | 1.91 / 1.20 / 0.44 |
| 4 | 3.48 / 1.59 / 0.45 | 2.55 / 1.98 / 0.41 |

The rule (≥ 2 Hz, ≥ 2 × W 0, ≤ 20 Hz, both seeds) gives W = 4 (W 3 misses 2 Hz on s303). Test arms: `M:4,N:4,S:4`.
EC LV is cut-off clean without input (about 0.3–0.4 Hz); f 0 stays at that level.

### §67 result at 1% (2026-12-01): PASS, all registered rules

EC LV match to the hippocampal template after the cut, f 0.5 + 0.25 pooled (18 blocks per arm and seed), chance 0.33.

| seed | teacher LOO | M | N | S true label | S shifted label | mPFC M / N / S (descriptive) |
|---|---|---|---|---|---|---|
| 606 | 0.81 | 0.89 | 0.28 | 0.06 | 0.89 | 0.78 / 0.39 / 0.28 |
| 707 | 0.75 | 0.72 | 0.22 | 0.00 | 1.00 | 0.72 / 0.39 / 0.11 |
| 808 | 0.58 | 0.72 | 0.22 | 0.11 | 0.50 | 0.78 / 0.28 / 0.22 |
| 909 | 0.83 | 1.00 | 0.39 | 0.00 | 0.94 | 0.94 / 0.33 / 0.00 |
| 1010 | 0.86 | 0.72 | 0.56 | 0.11 | 0.67 | 0.72 / 0.44 / 0.06 |
| 1111 | 0.61 | 0.39 | 0.17 | 0.28 | 0.56 | 0.50 / 0.33 / 0.33 |
| 1212 | 0.53 | 0.72 | 0.50 | 0.11 | 0.78 | 0.39 / 0.28 / 0.28 |
| 1313 | 0.81 | 0.94 | 0.39 | 0.00 | 0.94 | 0.94 / 0.22 / 0.17 |
| **mean** | | **0.76** | 0.34 | 0.08 | 0.79 | 0.72 / 0.33 / 0.18 |

- M − N +0.424 [+0.292, +0.535], 8/8, sign-flip p 0.0039 (the minimum for 8 pairs). M − S +0.681 [+0.486, +0.847], 8/8, p 0.0039.
- Wrong-teacher rules: S matches the shifted label better than N (+0.38, 8/8, p 0.0039) and not the true one. M at f 0: 23/72 (p 0.64).
- Validity: teacher ≥ 0.6 on 6/8 (needs 6; 808 and 1212 below), EC LII decode 1.00 on 8/8, rates 2.6–3.8 Hz on 8/8. The prediction (M 0.7, N 0.33, S 0.15) held.
- Robustness (post hoc): f 0.5 only M 0.86 / N 0.32; f 0.25 only 0.67 / 0.36 (p 0.016); test window 0–60 ms 0.76 / 0.39. **Weaker without subtracting the mean
  over the test blocks: 0.49 / 0.35 (p 0.06)**: fixed per-cell excitability is a large part of the raw vector, so the decoder needs that label-free baseline.
- What it shows: with CA1 cut, EC LV answers a partial EC LII cue with the pattern the hippocampus had taught, and with the wrong one if the teacher was wrong. First
  learning effect in this fork with a control that fails in a specific way, and the first that survives the cut.
- What it does not show: replay (EC LII mode gives the memory from outside), sleep, storage in the hippocampus, or a gain over a lookup (the EC LII cue itself decodes at
  1.00). The teacher pattern comes from `m1` group wiring; the direct path is silent while it learns; mPFC follows through its group wiring. 1% only.
- Process: seed 1212 was stopped by the 2 h background limit at 56.0 of 58.5 s without an output file and rerun in full, before any seed was scored.

### §67 amendment 2 (2026-12-01, before any 12% run was scored): step C uses a 1% DG

A true 12% DG (143,990 granule cells, the first time in this fork) runs away on NEST GPU: 5.8 M "maximum number of recorded spike times" messages in 2 blocks, host memory
12.3 GB (guard). The same 2-block run with `--dg-scale 1` is normal (GC 0.2–0.3 Hz, CA3 1.7 Hz, CA1 4.6–6.5 Hz, peak GPU 5.3 GB, host 2.8 GB). Not checked: CPU, and the
cause (candidates: 140 basket inputs × 7 mV onto each granule cell, or the backend). So the 12% test runs with `--dg-scale 1`, as every earlier 12% run in this fork
did; it is "12% with a 1% DG", and a true 12% remains open. Everything else as registered (W 4, same seeds, arms, readout, rules).

### §67 result at 12% (NEST GPU, 1% DG; 2026-12-02): PASS, all registered rules

Same seeds, arms (`M:4,N:4,S:4`), readout and rules as at 1%; `--dg-scale 1` (amendment 2). Each run: 117/117 blocks, 0 recorder overflows, cut of
1,200,340 CA1 → cortex synapses, 64–72 min, peak GPU 6.8–7.2 GB, host 3.8–4.2 GB.

| seed | teacher LOO | M | N | S true label | S shifted label | M f 0 | mPFC M / N / S (descriptive) |
|---|---|---|---|---|---|---|---|
| 606 | 0.86 | 1.00 | 0.44 | 0.00 | 1.00 | 0.22 | 1.00 / 0.33 / 0.00 |
| 707 | 0.94 | 1.00 | 0.17 | 0.00 | 1.00 | 0.78 | 1.00 / 0.28 / 0.00 |
| 808 | 0.81 | 1.00 | 0.33 | 0.00 | 1.00 | 0.56 | 1.00 / 0.33 / 0.00 |
| 909 | 0.94 | 1.00 | 0.44 | 0.00 | 1.00 | 0.22 | 1.00 / 0.22 / 0.00 |
| 1010 | 0.97 | 1.00 | 0.50 | 0.00 | 1.00 | 0.44 | 0.89 / 0.39 / 0.00 |
| 1111 | 0.92 | 1.00 | 0.22 | 0.00 | 1.00 | 0.44 | 1.00 / 0.44 / 0.00 |
| 1212 | 0.94 | 1.00 | 0.44 | 0.00 | 1.00 | 0.33 | 1.00 / 0.44 / 0.00 |
| 1313 | 0.83 | 1.00 | 0.44 | 0.00 | 1.00 | 0.56 | 1.00 / 0.22 / 0.00 |
| **mean** | | **1.00** | 0.38 | 0.00 | 1.00 | 0.44 | 0.99 / 0.33 / 0.00 |

- M − N +0.625 [+0.549, +0.708], 8/8, sign-flip p 0.0039. M − S +1.000, 8/8, p 0.0039. S shifted − N shifted +0.632, p 0.0039.
- M at f 0: 32/72, binomial p 0.032. Not above the registered p < 0.01 line, but higher than at 1% (23/72). With no cue the learned path still leans to the right
  pattern more often than chance; a likely cause is the EC LII base rate (20 Hz) that the cue mask leaves on, not checked.
- Validity: teacher ≥ 0.6 on 8/8, EC LII decode 1.00 on 8/8, EC LV 2.7–3.1 Hz on 8/8.
- Robustness (post hoc): without the test-mean subtraction M 0.81 / N 0.34 (p 0.0039; at 1% this failed); f 0.5 only 1.00 / 0.39; f 0.25 only 1.00 / 0.36;
  test window 0–60 ms 1.00 / 0.34.
- Same limits as at 1%: not replay, a silent path while it learns, teacher from `m1` group wiring, no gain over a lookup (EC LII decodes at 1.00), 1% DG.
- Process: the Mac slept twice (19:26, 20:19); the box kept running. Full files are copied only for 606 (slow link, about 16 KB/s); for the other seeds only the
  groups the scorer reads were copied (`out/em/p67_fetch.py`, byte ranges; identical datasets on 606). Full files and md5 sums stay in `~/th-work/out/em` on the box.
  The GPU was idle 21:46–22:20 because the first script waited for the copy.

## §68. Step D: the same test, but learning only from sleep events driven through CA3 (pre-registered 2026-12-02, before the test runs)

**Why.** §67 passed at 1%, but the teacher came from EC LII drive ("wake"): the memory entered from outside in every learning block. Step D asks whether
the same learning works when, during learning, EC LII gets no drive and only the hippocampus is active.
**Change (opt-in, S0 digest checked).** `--sleep-until N`: in blocks < N the EC LII place-field drive is off, and CA3 gets the trigger and staggered scaffold
of the block's pattern (the CA3-mode drive, forward event only). EC LII then fires only through CA1 → EC LII. The EC LII → EC LV rule learns in these
blocks only (`--lii-lv-learn-until` = N), with EC LII spikes as pre and CA1-driven EC LV spikes (30–50 ms) as post, as in §67.
**Words.** "Sleep event" = a CA3 sequence forced by the scaffold, as in the upstream CA3 mode. It is not self-generated replay, and nothing is learned in the
hippocampus in wake (the CA3 patterns are wired). Pattern p has the same groups in CA3, CA1 and EC LII (g mod 3 = p), so sleep and wake share labels.
**Config** = §67 (`hpc/flags/p67.flags`, W 4 frozen, arms `M:4,N:4,S:4`) plus `--sleep-until 24 --lii-lv-learn-until 24`. Blocks 0–23 sleep (learning),
24–35 wake (EC LII drive, template, no learning), cut at 36, then the §67 cue blocks. 117 blocks. 1%, Mac, seeds 606 … 1313.
**Pilot** (seed 202, not a test seed): only to check that it runs and to report the sleep numbers. No parameter changes after it, whatever it shows.
**Readout** `analysis/score_reinstate.py`, as §67. One change, written before the runs: the EC LII reference for the cue decode comes from the wake
blocks 24–35 (in sleep blocks EC LII is not driven). Descriptive, per seed: sleep teacher LOO (EC LV 30–50 ms, blocks 0–23), EC LII reinstated in sleep
(decode of sleep EC LII against the wake reference), CA3 SUP ρ per sleep block (the pattern's groups in drive order, forward window).
**Pass, wrong-if, valid-if, stop:** the §67 rules unchanged (M − N ≥ 0.20 and M − S ≥ 0.20, each sign-flip p < 0.01; S rules; M f 0; teacher LOO on blocks
0–35, EC LII decode ≥ 0.9, EC LV 0.5–20 Hz on ≥ 6/8). Added validity: sleep teacher LOO ≥ 0.6 and median sleep ρ ≥ 0.5, each on ≥ 6/8 seeds.
If the sleep validity fails, the result is "no usable sleep events in this config", not a test of learning.
**Not run without a new decision:** the 12% GPU version.
Prediction: pass (50%). Main risk: with `--ca3-drive-scale 0.1` the scaffold may drive CA1 less than EC LII does, so the sleep teacher is weak.

## §69. H17 and its no-plasticity twin on the GPU (pre-registered 2026-12-02, before the runs)

**Why.** The upstream JOB H17 (`RESULTS.md` of the upstream science repo, branch `main` §34, seed 202, MN5) passed G2 (specificity +0.035, p 0.0005) but has no no-plasticity control; §18 and
NIGHT_2026-11-30 showed that group wiring alone can pass G1/G2 readouts.
**Runs** (NEST GPU, 12%, one at a time): H17 = the exact flags of `run.sh` of the upstream science repo, branch `main` JOB H17 CA3 mode (dry-run of the script), that is the S0 flag set with
`--scale 12 --dg-scale 12 --n-swr 28 --cortical-recall`; twin = the same plus `--no-stc-hook --no-mpfc-assoc` (STC on CA1 → EC, EC LV → mPFC and
mPFC → mPFC learning off; the mPFC recurrent synapses stay, static). Seeds 202 and 303. The GPU cut works (§67 amendment), so the lesion bug does not apply.
**DG.** A true 12% DG ran away on NEST GPU in the §67 config (amendment 2). If the first H17 run shows the same (recorder overflow messages or the 12 GB guard),
all four runs use `--dg-scale 1`, and this is reported as a deviation from H17.
**Readout:** G2 specificity and its permutation p from the run's own G2 block (`g2_recall`), G1 with `analysis/decode_identity.py --n-blocks 28`, replay ρ.
**Rules (2 seeds, so descriptive, no group test).** The learning claim for G2 holds only if on both seeds H17 specificity > twin and H17 p < 0.01 and twin
p ≥ 0.05. **G2 is (at least partly) wiring** if the twin has p < 0.01 on either seed. Same logic for G1 in mPFC and EC LV.
Prediction: the twin passes G2 on at least one seed (60%), because the mPFC recurrent and EC LV → mPFC synapses are grouped.

### §68 pilot (2026-12-02, seed 202, before the test runs; nothing changed after it)

S0 digest after the change: `8631eb29…` (unchanged). Sleep: teacher LOO 0.96, EC LII reinstated 0.96, CA3 ρ median +1.00 (24/24 blocks ≥ 0.5). Caveat found
here: at 1% a pattern has only 3 CA3 groups, so ρ can only be ±1 or ±0.5; it shows the order of the sweep, not its quality. After the cut: M 0.61, N 0.39,
S 0.17 (shifted 0.67), M f 0 0.44, EC LV 3.4–3.6 Hz; mPFC 0.61 / 0.22 / 0.11. One seed, not a test seed.

### §69 amendment (2026-12-02, before any H17 run finished): generator pool on NEST GPU

The first H17 run stopped at the build: NEST GPU "Number of neuron groups larger than limit". The backend makes one NEST GPU node group per `Create`, and CA3
mode makes about 24 generator `Create` calls per block (trigger + scaffold), 672 in 28 blocks; EC LII mode makes about 1. Fix (opt-in, default unchanged):
`TINYHIPPO_GPU_GEN_POOL=N` puts generators into shared groups of N rate-0 `poisson_generator` nodes. Not bit-identical (node ids move, so random streams
change). Check, 1% `p67` config without learning, 6 blocks, seeds 202 / 303 / 404, spike counts pool on vs off: CA3 SUP +0 / +2 / −6%, CA1 +5 / −5 / −0%,
EC LV +9 / −17 / −8%, mPFC +11 / −20 / −7%, DG −2 / +6 / −10%: no consistent direction. All four H17 runs use `TINYHIPPO_GPU_GEN_POOL=1000000`.
The true 12% DG did not run away in CA3 mode (0 overflow messages, blocks 1–2 normal), so the H17 runs keep `--dg-scale 12`.

### §68 result at 1% (2026-12-02): FAIL on the primary rule (M − N), the wrong-teacher rules pass

EC LV match to the hippocampal (wake) template after the cut, f 0.5 + 0.25 pooled, chance 0.33. Sleep columns are descriptive.

| seed | teacher LOO | sleep teacher | EC LII reinstated in sleep | M | N | S true label | S shifted label | mPFC M / N / S |
|---|---|---|---|---|---|---|---|---|
| 606 | 0.94 | 1.00 | 1.00 | 0.61 | 0.56 | 0.28 | 0.67 | 0.83 / 0.28 / 0.28 |
| 707 | 0.81 | 1.00 | 1.00 | 0.61 | 0.44 | 0.17 | 0.50 | 0.78 / 0.50 / 0.06 |
| 808 | 0.83 | 1.00 | 0.92 | 0.56 | 0.33 | 0.22 | 0.67 | 0.72 / 0.44 / 0.17 |
| 909 | 0.89 | 1.00 | 0.96 | 0.72 | 0.33 | 0.11 | 0.72 | 0.72 / 0.28 / 0.11 |
| 1010 | 0.92 | 1.00 | 1.00 | 0.89 | 0.56 | 0.33 | 0.56 | 0.56 / 0.33 / 0.17 |
| 1111 | 0.83 | 1.00 | 1.00 | 0.44 | 0.44 | 0.17 | 0.50 | 0.61 / 0.44 / 0.67 |
| 1212 | 0.75 | 1.00 | 0.96 | 0.28 | 0.33 | 0.22 | 0.39 | 0.61 / 0.28 / 0.11 |
| 1313 | 0.81 | 1.00 | 1.00 | 0.56 | 0.33 | 0.11 | 0.61 | 0.50 / 0.33 / 0.28 |
| **mean** | | | | **0.58** | 0.42 | 0.20 | 0.58 | 0.67 / 0.36 / 0.23 |

- **M − N +0.167 [+0.063, +0.271], 6/8, sign-flip p 0.023: below the registered 0.20 and p < 0.01. FAIL.** Not the stop case (≥ 0.10).
- M − S +0.382 [+0.264, +0.493], 8/8, p 0.0039 (passes). S shifted − N shifted +0.319, 7/8, p 0.0078 (passes). M f 0: 25/72, p 0.44 (passes).
- Validity: teacher ≥ 0.6 on 8/8, EC LII decode 1.00 on 8/8, EC LV 2.7–3.8 Hz on 8/8; sleep teacher 1.00 and EC LII reinstated ≥ 0.92 on 8/8; CA3 ρ +1.00 in
  all 192 sleep blocks (coarse at 1%: 3 groups per pattern).
- Robustness (post hoc): no test-mean subtraction M 0.40 / N 0.33 (p 0.06); f 0.5 only +0.19 (p 0.043); f 0.25 only +0.14 (p 0.016); 0–60 ms +0.16 (p 0.039).
- Reading: learning from sleep events moves the EC LII → EC LV weights in the right direction (the wrong teacher reliably moves them in the wrong direction),
  but the effect on the wake cue is about 40% of the §67 effect at 1% (+0.17 against +0.42). The sleep events themselves are clean (teacher 1.00, EC LII 0.92–1.00).
  Untested guess for the gap: in sleep EC LII fires through the grouped CA1 → EC LII path, in wake through place fields, so the EC LII cells that learn in sleep
  overlap only in part with the cells the wake cue drives. One test would be the overlap of the two EC LII vectors per pattern (offline, existing files).
- Per the pre-registration, the 12% version does not run without a separate decision.
- Overlap check (exploratory, after the result, existing files): EC LII per-pattern mean vectors, sleep blocks 0–23 against wake blocks 24–35, 8 seeds. Same-pattern
  r 0.33–0.54 (other patterns −0.21 to −0.26); top-50-cell overlap 0.24–0.54; cells with > 0.5 spikes per event 13–28 in sleep against 59–74 in wake; EC LII mean
  0.2–0.3 Hz in sleep against 0.7–0.8 Hz in wake. So the sleep events reach the right EC LII cells, but only about a third as many and at a quarter of the rate,
  which fits the guess above. Not a test; no change made.

### §69 CPU pilot at 1% (registered 2026-12-02, before the runs; the GPU box is offline since 04:35)

Not a replacement for §69 at 12%. Same flags as §69, but `--scale 1 --dg-scale 1 --threads 3` on CPU NEST, plus the new opt-in flag `--lesion-fresh`: the
G2 cut of `--cortical-recall` uses the fresh lookup of the §67 amendment. Without it, the CPU cut leaves most CA1 → EC LV synapses on, and G2 is invalid.
Default path unchanged (S0 digest checked). Seeds 202 and 303, H17 and twin, CPU runs compared only with CPU runs. Same readout and rules as §69; at 1% the
result is a pilot only.

## §70. Step D again: uniform up-state drive to EC LII in sleep (pre-registered 2026-12-02, before any run)

**Why.** §68 failed on M − N (+0.17, needed 0.20). The overlap check found that sleep events reach the right EC LII cells, but about a third as many as the
wake cue, at about a quarter of the rate. Guess: EC LII is too far below threshold in sleep for the grouped CA1 input to recruit most of the pattern's cells.
In slow-wave sleep, cortex is in depolarised up-states during ripples (Sirota et al. 2003, Battaglia et al. 2004). Model of that: in each sleep event window,
every EC LII cell gets the same Poisson drive (`--sleep-ec-lii-rate HZ`, weight `--ec-pattern-weight` 1.5). The drive has no pattern information, so the
pattern still comes only from CA1. Default 0 = off.
**Pilot (seed 202, not a test seed), level choice blind to the result:** levels 20 Hz (the wake base rate), 60 Hz and 120 Hz, `--n-swr 36` (no blocks after
the cut, so no M / N / S readout exists). Readout: `out/em/p70_overlap.py` and the scorer's sleep line. Choose the lowest level with sleep active cells
≥ 0.5 × wake active cells, EC LII reinstated in sleep ≥ 0.9, and same-pattern sleep-vs-wake r ≥ 0.5. If no level meets all three, stop and report.
**Test:** §68 flags plus the chosen level, the same 8 seeds, the same scorer and the same rules (M − N ≥ 0.20 and M − S ≥ 0.20, each sign-flip p < 0.01;
S shifted − N shifted p < 0.01; M f 0 p ≥ 0.01; validity as §67). Stop case: M − N < 0.10.
Prediction: pass, 35%. Risk: the uniform drive adds noise to the covariance rule; then M − N falls below §68.

### §69 CPU pilot at 1%: result (2026-12-02). No G2 and no cortical G1 in H17 or the twin, so learning and wiring cannot be told apart at 1%

S0 digest after `--lesion-fresh` and after `--sleep-ec-lii-rate`: `8631eb29…` both times (unchanged). The cut zeroed 68,000 CA1 → cortex synapses in all four runs.

| run | seed | G2 specificity | G2 perm p | replay ρ fwd / rev | EC LV z (p) | mPFC z (p) | CA1 counts decode |
|---|---|---|---|---|---|---|---|
| H17 | 202 | −0.005 | 0.74 | +0.42 / −0.21 | −0.049 (0.56) | +0.053 (0.10) | 0.75 (p 0.0005) |
| twin | 202 | −0.004 | 0.76 | +0.42 / −0.21 | +0.007 (0.076) | −0.012 (0.48) | not kept |
| H17 | 303 | −0.001 | 0.51 | +0.79 / −0.71 | +0.023 (0.012) | +0.059 (0.033) | 0.75 (p 0.0005) |
| twin | 303 | −0.021 | 1.00 | +0.79 / −0.71 | −0.004 (0.11) | +0.028 (0.25) | 0.64 (p 0.0005) |

- §69 rules applied to the pilot: learning claim not met (H17 p ≥ 0.01 on both seeds); "G2 is wiring" not met (twin p ≥ 0.05 on both seeds).
- The pattern code is present in CA3 (z +0.73 to +1.02) and CA1 (counts decode 0.64–0.79, p 0.0005) and EC LII (z +0.16 to +0.23, p ≤ 0.004) on all runs,
  but not in EC LV or mPFC (no G1 p < 0.01). The upstream H17 at 12% passed G2 (+0.035, p 0.0005); scale, the fixed cut and the seed are not separated here.
- 1% only, CPU only; it does not replace §69 at 12%.

### §70 pilot (2026-12-02, seed 202, 36 blocks): no level meets the rule, so §70 stops without a test

| level | active EC LII cells sleep / wake (> 0.5 spikes per event) | rule ≥ 0.5 × wake | reinstated in sleep | same-pattern r | top-50 overlap | spikes / cell / event sleep / wake |
|---|---|---|---|---|---|---|
| 0 Hz (§68 pilot) | 21 / 71 | — | 0.96 | 0.50–0.65 | 0.44–0.48 | 0.025 / 0.092 |
| 20 Hz | 21 / 65 | fail | 1.00 | 0.46–0.65 | 0.34–0.44 | 0.028 / 0.089 |
| 60 Hz | 28 / 68 | fail | 1.00 | 0.54–0.62 | 0.44–0.48 | 0.037 / 0.092 |
| 120 Hz | 31 / 65 | fail (needs 33) | 0.96 | 0.54–0.72 | 0.38–0.50 | 0.041 / 0.090 |

- Per the pre-registration: no level meets all three conditions, so no test runs and no level is tuned further.
- Reading: a uniform drive up to 120 Hz × 1.5 mV raises sleep EC LII activity by about 60% (0.025 → 0.041 spikes per cell per event), still under half of
  wake. The pattern stays clean (reinstated 0.96–1.00, r ≥ 0.54 at 60 and 120 Hz). The gap is not only the EC LII threshold: CA1 → EC LII input in sleep
  carries less than the wake place-field drive (peak 800 Hz). Untested options: a stronger CA1 → EC LII gain in sleep (low acetylcholine, Hasselmo 1999),
  or more sleep blocks. Both need a new pre-registration and a decision.

### Code fixes after the Gemini review (2026-12-02; S0 digest `8631eb29…` unchanged)

- `--cortical-recall` with `--homeostasis` is now a parser error: `run_homeostasis` runs after the cut and `run_stc_hook` writes the cached pre-cut
  `stc.w` back onto CA1 → EC LII, which undoes the cut.
- `--dg-neurogenesis` checked directly (S0 flags, 3 blocks, 3 cohorts): the cached STC handles still match their source and target GIDs (50,000 of 50,000).
  No block needed.
- `analysis/decode_identity.py` and `analysis/score_chain.py` read the SWR windows from the file (`wins_for`); with 500 ms blocks only the forward window is
  used. Before, `score_chain` Hz with 500 ms blocks counted 100–220 ms of the next block. Results on 1000 ms files unchanged.
- `dg_pattern_separation_stats` for the HDF5 attrs uses the spikes gathered from all MPI ranks (before: rank 0 only, divided by the full N).

## §71. Code audit (2026-12-02): cached synapse handles, STC rule, readouts

Full report: [AUDIT_2026-12-02.md](AUDIT_2026-12-02.md). Tool: `analysis/check_hooks.py` (checks every cached synapse handle
against NEST after a run). Fixed, S0 digest `8631eb29…` unchanged:
- Lesion: always a fresh lookup (the build-time CA1 → EC LV handles were stale in the §67 config: 0.13% of targets matched).
- Schaffer STDP: clip only the CA3 → CA1 subset (before: every CA1 inhibitory weight became +0.001); hook built after all
  wiring (before: 1% of targets matched). `--schaffer-stdp` with `--dg-neurogenesis` is a parser error.
- DG neurogenesis: cohort synapses looked up again before each write (before: 0.7–1.2% of targets matched for older cohorts);
  after each new cohort every learning hook re-looks-up its synapses (`refresh_hook_conns`; before: mPFC hooks 0% matched).
Not fixed, decision needed (changes S0): E-LTP never decays; the structural step is clipped away on the next call.
Affected claims: RESULTS §9 (Schaffer STDP, negative), neurogenesis Phase 8 / 10 (negative), §3 "replay ⊥ consolidation"
(the L-LTP count is 0 by definition with capture blocked; weights still change), the structural timescale.

## §72. Is "replay ⊥ consolidation" real once E-LTP decays? (pre-registered 2026-12-02, before any run)

**Why (plain words).** The STC rule should work like this: replay makes a temporary change (E-LTP) that fades unless
it is captured (L-LTP). In the code nothing fades (§71, finding 4), so blocking capture (`--prp-threshold 999`) only sets
a counter to 0; the weights change anyway. RESULTS §3's dissociation therefore was not tested. New opt-in flags:
`--stc-eltp-tau MS` (the uncaptured part of each CA1 → EC LII weight decays toward its permanent value) and
`--stc-struct-rel` (structural step relative to w_init, not clipped away). Defaults unchanged (S0 checked).
**Runs** (1%, S0 flags with `--n-swr 24 --threads 3`, seeds 202 and 303): A0 capture on, no decay; A1 capture blocked
(999), no decay; B0 capture on, `--stc-eltp-tau 2000` (= the tag time constant); B1 blocked, same decay.
**Readout.** Lasting change L = mean over plastic CA1 → EC LII synapses of |w_perm − w_init| / w_init (decay arms; w_perm
= the permanent part) or |w − w_init| / w_init (no-decay arms, where every change is permanent). Replay: median per-block
ρ on the block's own pattern groups (`analysis/replay_all_blocks.py`).
**Rules.** Dissociation holds if, on both seeds, L(B1) ≤ 0.2 × L(B0) and the replay medians of B0 and B1 differ by ≤ 0.1.
Descriptive: L(A1) / L(A0), predicted 0.7–1.0 (the old test does not dissociate weights).
Prediction: dissociation holds with decay (70%).

## §73. Schaffer STDP again, with the fixed hook (pre-registered 2026-12-02, before any run)

**Why.** RESULTS §9 found that delay-aware Schaffer STDP does not carry the pattern code to cortex, but that test ran with
the broken hook (§71, finding 2: STDP on the wrong synapses and no CA1 inhibition). The open problem here is the same: the code
reaches CA1 but not EC LV / mPFC.
**Runs** (1%, seeds 202 / 303 / 404): control = §72 A0 (S0 flags, `--n-swr 24`); STDP = the same plus `--schaffer-stdp`.
**Readout:** `analysis/score_chain.py` home-group z and p for CA1, EC LV, mPFC; replay per block.
**Rule (pilot, 3 seeds):** STDP helps if EC LV or mPFC z is higher with STDP than in the control on 3/3 seeds and the STDP
arm has p < 0.01 on ≥ 2 seeds for that stage. Validity: CA1 rate within 0.5–2 × control. Prediction: does not help (65%).

## §74. Step D, third try: stronger CA1 → EC LII in sleep (pre-registered 2026-12-02, before any run)

**Why (plain words).** In §68 the sleep events reach the right EC LII cells, but only about a third as many as in wake.
§70 showed that making EC LII easier to fire (uniform drive) does not fix it. So the weak part is the input itself:
CA1 → EC LII during sleep. Biology: in slow-wave sleep acetylcholine is low, and the hippocampal output to cortex is
stronger than in wake (Hasselmo 1999). Model: new opt-in flag `--sleep-ca1-ec-gain G`: CA1 → EC LII weights × G in the
sleep blocks (before `--sleep-until`), then back to the build weights (fresh lookups, WORKLOG §71). Default 1 = off.
**Pilot (seed 202, 36 blocks, no blocks after the cut, so no M / N / S readout exists):** G = 1.5, 2, 3. Readout
`out/em/p70_overlap.py`. Choose the lowest G with sleep active cells ≥ 0.5 × wake, EC LII reinstated in sleep ≥ 0.9,
same-pattern r ≥ 0.5, and sleep spikes per cell per event ≤ 1.5 × wake (no runaway). If none: stop and report.
**Test:** §68 flags plus the chosen G, the same 8 seeds, scorer and rules as §68. Stop case: M − N < 0.10.
Prediction: a level passes the pilot (60%); the test passes (40%).

### §72 result (2026-12-02): PASS by the rules, but the weight rule is true by construction

| Seed | L A0 (no decay) | L A1 (no decay, blocked) | L B0 (decay) | L B1 (decay, blocked) | Replay median fwd / rev, B0 vs B1 |
|---|---|---|---|---|---|
| 202 | 0.129 | 0.090 | 0.110 | 0.000 | +1.0 / −1.0 vs +1.0 / −1.0 |
| 303 | 0.107 | 0.099 | 0.103 | 0.000 | +1.0 / −0.9 vs +1.0 / −1.0 |

- Rules: L(B1) / L(B0) = 0 on both seeds (≤ 0.2); replay median difference 0.00 and 0.10 (≤ 0.1). PASS.
- **The weight rule cannot fail.** With decay and no capture, every change fades by the rule's definition, so L(B1) = 0
  always. This is the same kind of empty test as RESULTS §3, moved one step. What the runs do show: (1) blocking capture
  does not change replay; (2) with decay, capture keeps 85–97% of the no-decay change (B0 / A0); (3) without decay, blocking
  capture keeps 69–92% of the change (A1 / A0, predicted 0.7–1.0), so the old §3 test did not separate the weights.
  A real dissociation test needs a readout that can fail: a cortical memory readout after the cut, with B0 vs B1.
- **Readout change after the runs (disclosed).** The pre-registered L for decay arms used `w_perm`. For captured synapses
  `w_perm` stores the weight before the ceiling clip (mean 0.65 with ceiling 0.45) and the model never reads it again.
  The scorer now uses the settled weight: `w` for captured synapses, `w_perm` for the others. Pre-registered metric:
  L(B0) 0.256 / 0.259, L(B1) 0 / 0; the verdict is the same.
- Scorer `analysis/score_p72.py`; runs `out/em/p72_*`. Decay stays opt-in: it is not a default until a readout that can
  fail shows it matters.

### §73 result (2026-12-02): FAIL, Schaffer STDP does not move the code to EC LV or mPFC (as run)

| Seed | CA1 z ctrl / STDP | EC LV z ctrl / STDP (p STDP) | mPFC z ctrl / STDP (p STDP) | CA1 Hz ctrl / STDP |
|---|---|---|---|---|
| 202 | +0.43 / +0.34 | −0.04 / −0.09 (0.71) | +0.02 / +0.02 (0.16) | 8.9 / 9.0 |
| 303 | +0.43 / +0.51 | −0.04 / +0.00 (0.076) | −0.01 / −0.01 (0.40) | 10.0 / 9.6 |
| 404 | +0.54 / +0.45 | −0.05 / +0.03 (0.0085) | −0.11 / +0.04 (0.061) | 9.2 / 8.5 |

- EC LV higher with STDP on 2/3 seeds, p < 0.01 on 1/3. mPFC higher on 1/3, p < 0.01 on 0/3. FAIL. Valid: CA1 rate
  within 0.5–2 × control on all seeds; CA1 inhibition now intact (§71 fix).
- **Limit of this test (found after the runs).** The run log shows Schaffer delays `3.0–3.0 ms`: the S0 flags have no
  `--delay-jitter`, so the delay-aware rule had no delay spread to select on; it acted as plain pair STDP on timing.
  RESULTS §9 used 4 ms jitter. So §73 tests "Schaffer STDP at S0 flags", not the polychronous delay-selection idea. That
  idea is still untested on fixed code; a valid repeat adds `--delay-jitter 4` (the upstream jobs: `DELAY_JITTER=4.0`, `hpc/run.sh` header) with the matched
  no-STDP control at the same jitter.

### §74 pilot result (2026-12-02): no level passes, stop; no test

| G | sleep active / wake | reinstated | same-pattern r | spikes per cell per event, sleep / wake |
|---|---|---|---|---|
| 1.5 | 165 / 72 | 1.00 | 0.47–0.68 | 0.181 / 0.092 (2.0×) |
| 2 | 287 / 69 | 0.96 | 0.48–0.57 | 0.345 / 0.092 (3.8×) |
| 3 | 829 / 71 | 0.88 | 0.43–0.55 | 1.070 / 0.092 (11.6×) |

- Every level fails the no-runaway rule (≤ 1.5 × wake) and the r ≥ 0.5 rule (lowest pattern below 0.5). By the
  pre-registration: stop, no 8-seed test. At G = 1 (§68/§70) sleep had about a third of the wake cells, so the useful
  range, if any, lies between 1 and 1.5; it is steep (G 1.5 already gives 2.3 × the wake cells).
- Code fix during the pilot: at the restore, the fresh CA1 → EC LII lookup came back in a different order (G 1.5 and 2
  stopped at the order check; G 3 did not). The restore now matches each synapse by (source, target, weight = build
  weight × G) and stops if any does not match. Default path untouched; S0 `8631eb29…` checked on the gain code
  (`out/s0_p74.h5`). G 1.5 and 2 were rerun with the fix; G 3 ran with the old code and its order matched, so it is valid.

## §74b. Step D, gain between 1 and 1.5 (pre-registered 2026-12-02, after the §74 pilot, before these runs)

Same pilot as §74 (seed 202, 36 blocks, `out/em/p70_overlap.py`, the same four rules) at G = 1.2 and 1.3. This is a
second pilot chosen after seeing §74, so it counts as a new step. **No test is run from it without a separate decision.**
Prediction: G 1.2 passes the pilot (40%).

### §74b pilot result (2026-12-02): G 1.3 passes the pilot

| G | sleep active / wake | reinstated | same-pattern r | spikes per cell per event, sleep / wake |
|---|---|---|---|---|
| 1.2 | 44 / 67 | 0.96 | **0.48**–0.68 | 0.054 / 0.088 (0.6×) |
| 1.3 | 79 / 69 | 0.96 | 0.52–0.66 | 0.098 / 0.089 (1.1×) |

G 1.2 fails r ≥ 0.5 (lowest pattern 0.48); G 1.3 passes all four rules. One seed. The 8-seed test waits for a
separate decision, as pre-registered. The restore matched all 50,000 synapses on both runs (33,300 and 50,000 at a new
lookup position).

## §73b. Schaffer STDP with delay spread (pre-registered 2026-12-02, after §73, before these runs)

**Why.** §73 ran without `--delay-jitter`, so the delay-aware rule had nothing to select on. This repeats it as upstream ran
it: `--delay-jitter 4` (his jobs: `DELAY_JITTER=4.0`), no weight compensation.
**Runs** (1%, seeds 202 / 303 / 404): control = S0 flags, `--n-swr 24 --threads 3 --delay-jitter 4`; STDP = the same
plus `--schaffer-stdp`. **Readout and rule:** as §73 (`analysis/score_chain.py`; EC LV or mPFC z higher with STDP on 3/3
seeds and STDP p < 0.01 on ≥ 2 seeds; valid if CA1 rate within 0.5–2 × control). Prediction: does not help (65%).

### §69 result at 12% GPU (2026-12-02): G2 and G1 in H17 come (at least partly) from the wiring

Current code (box copy = commit `a36296d` `replay_scaled.py`), NEST GPU, `TINYHIPPO_GPU_GEN_POOL=1000000`, true 12% DG (no
recorder overflow, so no `--dg-scale 1` deviation). Runs `h17b_s*`, `tw17b_s*` on the box; scorer inputs copied with
`out/em/fetch_g1.py`. The new-code H17 s202 repeats the pre-audit box run `h17g12_s202` (G2 +0.029, p 0.0005 both).

| Seed | G2 H17 | G2 twin | EC LV home z H17 / twin | mPFC home z H17 / twin | mPFC G1 counts acc H17 / twin |
|---|---|---|---|---|---|
| 202 | +0.029, p 0.0005 | **+0.026, p 0.0005** | +0.33 / +0.32 | +0.17 / +0.22 | 0.46 (p 0.12) / 0.61 (p 0.012) |
| 303 | +0.011, p 0.064 | −0.007, p 0.92 | +0.32 / +0.30 | +0.17 / +0.17 | 0.68 / 0.64 |

- **G2:** the twin (no STC, no mPFC learning) passes G2 on seed 202, so by the rule G2 is at least partly wiring. The
  learning claim fails twice: twin p < 0.05 on 202, and H17 p ≥ 0.01 on 303.
- **G1:** EC LV and mPFC carry the code in both arms with p ≤ 0.012, and the twin is as strong as H17 (EC LV z within
  0.02, mPFC twin ≥ H17 on 202). By the rule, the cortical G1 code is wiring (`--cortex-group-frac 0.7`), as at 1% (§18).
- Deviation: `decode_identity.py --n-perm 500` (smallest p 0.002), not 2000, to fit the night. No verdict depends on it.
- Conclusion for RESULTS §34 (the upstream H17 PASS): the PASS is real as a measurement, but the no-plasticity twin reproduces it;
  it is not evidence of consolidation.

### §73b result (2026-12-03): FAIL, delay-aware Schaffer STDP does not move the code to EC LV or mPFC

| Seed | CA1 z ctrl / STDP | EC LV z ctrl / STDP (p STDP) | mPFC z ctrl / STDP (p STDP) | CA1 Hz ctrl / STDP |
|---|---|---|---|---|
| 202 | +0.30 / +0.45 | −0.04 / −0.07 (0.56) | +0.00 / +0.03 (0.14) | 7.9 / 7.7 |
| 303 | +0.60 / +0.48 | +0.02 / −0.00 (0.019) | +0.05 / −0.03 (0.28) | 8.0 / 7.7 |
| 404 | +0.50 / +0.57 | −0.05 / −0.01 (0.020) | +0.05 / +0.03 (0.034) | 8.0 / 8.1 |

Delays 0.5–7.0 ms (log), so the rule had a spread to select on. EC LV higher with STDP on 1/3, mPFC on 1/3; STDP p < 0.01
on 0/3 for both. Valid (CA1 rate within 0.5–2 ×). With the fixed hook, intact CA1 inhibition and the upstream jitter, the RESULTS
§9 negative result now stands on valid code.

**§74b test started (2026-12-03):** G = 1.3, §68 flags, seeds 606 … 1313, scorer and rules as §68 / §74.

### §74b test result at 1% (2026-12-03): PASS, all §68 rules

EC LV match to the wake template after the cut, f 0.5 + 0.25 pooled, chance 0.33. G = 1.3 in sleep blocks 0–23.

| seed | teacher LOO | sleep teacher | EC LII reinstated in sleep | M | N | S true | S shifted | mPFC M / N / S |
|---|---|---|---|---|---|---|---|---|
| 606 | 0.83 | 1.00 | 0.96 | 0.67 | 0.67 | 0.44 | 0.44 | 0.72 / 0.17 / 0.28 |
| 707 | 0.83 | 1.00 | 1.00 | 0.89 | 0.22 | 0.11 | 0.56 | 0.56 / 0.44 / 0.06 |
| 808 | 0.89 | 0.92 | 0.83 | 0.61 | 0.44 | 0.17 | 0.78 | 0.78 / 0.61 / 0.22 |
| 909 | 0.92 | 1.00 | 0.96 | 0.89 | 0.39 | 0.17 | 0.78 | 0.61 / 0.28 / 0.06 |
| 1010 | 0.78 | 1.00 | 1.00 | 0.56 | 0.50 | 0.22 | 0.56 | 0.44 / 0.28 / 0.33 |
| 1111 | 0.86 | 1.00 | 1.00 | 0.67 | 0.44 | 0.39 | 0.44 | 0.67 / 0.83 / 0.33 |
| 1212 | 0.89 | 1.00 | 1.00 | 0.72 | 0.56 | 0.39 | 0.33 | 0.67 / 0.39 / 0.39 |
| 1313 | 0.81 | 1.00 | 1.00 | 0.44 | 0.22 | 0.11 | 0.67 | 0.50 / 0.50 / 0.17 |
| **mean** | | | | **0.68** | 0.43 | 0.25 | 0.57 | 0.62 / 0.44 / 0.23 |

- **M − N +0.250 [+0.118, +0.403], 7/8, sign-flip p 0.0078: PASS** (≥ 0.20, p < 0.01). §68 without gain: +0.167, p 0.023.
- M − S +0.431 [+0.306, +0.576], 8/8, p 0.0039 (pass). S shifted − N shifted +0.285, 8/8, p 0.0039 (pass). M f 0: 21/72,
  p 0.81 (pass: no recall without a cue).
- Validity: teacher LOO 0.78–0.92 (≥ 0.6, 8/8); EC LII cue decode 1.00 (8/8); EC LV 2.7–4.1 Hz (8/8); sleep teacher
  0.92–1.00 and median sleep CA3 ρ +1.00 (8/8). Restore matched all 50,000 synapses on every seed.
- **Limits.** (1) G = 1.3 was picked by a second pilot after §74 failed (disclosed in §74b before the runs); the
  test seeds were not used in either pilot. (2) p 0.0078 is close to the 0.01 line; one seed (606) shows no effect.
  (3) 1% only; the rule for a claim is 12% on ≥ 2 seeds. mPFC is descriptive: M − N +0.18, 6/8.
- Reading: with CA1 → EC LII × 1.3 in sleep, learning only from hippocampal sleep events gives a cortical (EC LV) memory
  that the wake cue recalls after the cut, about 60% of the wake-taught §67 effect at 1% (+0.25 against +0.42).

## §74c. §74b at 12% on NEST GPU (pre-registered 2026-12-03, before any run)

**Runs:** the §74b test config (§68 flags, `--sleep-ca1-ec-gain 1.3`) at `--scale 12 --dg-scale 1` (1% DG, as §67 at 12%,
amendment 2), NEST GPU, seeds 606 and 707, one at a time. G stays 1.3: no new pilot at 12%.
**Readout:** `analysis/score_reinstate.py` as §68 / §74b on the groups copied with `out/em/p67_fetch.py`; sleep numbers
(active cells, reinstated, spikes per cell per event) with `out/em/p70_overlap.py`, descriptive.
**Rules (2 seeds, so descriptive; no sign-flip test is possible).** Replicates if on both seeds M − N ≥ 0.20 and
M − S ≥ 0.20, with the §68 validity rules (teacher LOO ≥ 0.6, EC LII decode ≥ 0.9, EC LV 0.5–20 Hz, sleep teacher ≥ 0.6).
Invalid if sleep EC LII spikes per cell per event > 1.5 × wake (runaway on GPU). Fails if M − N < 0.10 on either seed.
Prediction: replicates (55%); at 12% the wake-taught §67 effect was larger than at 1%.

### §74c result at 12% (NEST GPU, 1% DG; 2026-12-03): replicates on both seeds

| seed | teacher LOO | sleep teacher | M | N | S true | S shifted | mPFC M / N / S | sleep / wake EC LII spikes per cell per event |
|---|---|---|---|---|---|---|---|---|
| 606 | 1.00 | 1.00 | 1.00 | 0.56 | 0.00 | 1.00 | 1.00 / 0.44 / 0.00 | 0.114 / 0.103 (1.1×) |
| 707 | 1.00 | 1.00 | 0.94 | 0.44 | 0.00 | 1.00 | 0.83 / 0.44 / 0.06 | 0.106 / 0.096 (1.1×) |

- M − N +0.44 and +0.50 (rule ≥ 0.20 on both); M − S +1.00 and +0.94. Valid: EC LII decode 1.00, EC LV 2.8–3.0 Hz, no
  runaway. **Replicates.** Each run: 117/117 blocks, 0 recorder overflows, 600,250 CA1 → EC LII synapses × 1.3 and back
  (restore matched all), cut of 1,200,340 synapses, 38 min, peak GPU 7.3 GB.
- Descriptive: in sleep 1217–1277 EC LII cells are active against 855–907 in wake, but the overlap with the wake cells is
  low (same-pattern r 0.41–0.49, top-50 overlap 0.00–0.14). The cortex still learns the right mapping.
- Not measured: CA3 sleep ρ (the CA3 group was not copied over the slow link; not in the §74c rules).
- Setting not in the pre-registration: `TINYHIPPO_GPU_GEN_POOL=1000000` (needed for CA3-mode drive on GPU, §69). Same for
  both seeds; the comparison is within each run (M / N / S arms).
- Effect size: M − N +0.47 at 12% against +0.25 at 1%; the wake-taught §67 gave +0.63 at 12%.
- Status of step D: learning from hippocampal sleep events alone passes at 1% (8 seeds, p 0.0078) and replicates at 12%
  (2 seeds), with CA1 → EC LII × 1.3 in sleep. Limits as §67: teacher from `m1` group wiring, 1% DG at 12%.

### §74c extension (registered 2026-12-03, after the 606 / 707 result, before these runs)

**Runs:** the same §74c config and script (`out/em/p74_g12_run.sh SEED`, `TINYHIPPO_GPU_GEN_POOL=1000000`), seeds 808
and 909, one at a time. Nothing else changes.
**Rules:** the §74c rules on each new seed. With 4 seeds, also an exact sign-flip test of M − N over the 4 seeds
(smallest possible p = 1/16 = 0.0625, so it cannot reach 0.01; descriptive). The §74c verdict stands as written whatever
these seeds show; if either new seed fails (M − N < 0.10), the 12% status becomes "mixed, 2 of 4".
Prediction: both replicate (75%).

## §75. Does capture on CA1 → EC LII change the memory after the cut? (pre-registered 2026-12-03, before any run)

**Why.** §72 showed that the weight rule for "replay ⊥ consolidation" cannot fail. Every memory test that passed (§67, §74b,
§74c) ran with `--no-stc-hook`, so STC was off and the memory formed without capture. This test turns STC on in the sleep
design, where EC LII fires only through CA1 → EC LII, and asks if capture changes what the cortex learns.
**Code (opt-in).** `--lii-lv-cov-eta` no longer requires `--no-stc-hook` (it forbids `--stc-ec-lv`, so the CA1 → EC LV
teacher stays fixed). The STC hook stops at the cut (no write onto the cut synapses). Inert when `--lii-lv-cov-eta` is 0,
so S0 is unchanged by construction. `analysis/check_hooks.py` on this config (seed 202, 4 blocks): STC handles match
50,000 / 50,000, weight mirror = NEST.
**Config** = §68 (`hpc/flags/p67.flags` without `--no-stc-hook`, `--sleep-until 24 --lii-lv-learn-until 24
--post-lesion-arms M:4,N:4,S:4`, no gain) plus `--stc-eltp-tau 2000` in both arms. Arm C: capture on (`--prp-threshold 3`,
the default). Arm B: capture blocked (`--prp-threshold 999`). 1%, Mac, 2 runs at a time.
**Pilot** (seed 202, not a test seed, C and B): mechanics only, M / N / S not scored. Stop without a test if any of:
a run fails; the cut readback is not 0; arm C has no capture; arm B has any capture; sleep EC LII spikes per cell per
event > 1.5 × wake in either arm; L(C) < 0.02, where L = mean |w − w_init| / w_init over CA1 → EC LII at the cut
(STC then moves the weights too little to matter; §72 had 0.10–0.13).
**Test** (seeds 606 … 1313, as §74b): readout `analysis/score_reinstate.py` as §68 / §74b, validity as §68.
Primary: D = (M − N)_C − (M − N)_B per seed; exact sign-flip test over 8 seeds.
- Capture helps memory: mean D ≥ 0.10 and p < 0.01.
- Capture hurts memory: mean D ≤ −0.10 and p < 0.01.
- No effect shown: otherwise; "no effect, bounded" if the 95% bootstrap CI of mean D lies inside ±0.15.
Descriptive: M − N per arm against the §68 runs (STC off, same seeds), L per arm, capture counts.
Prediction: no effect shown (60%); capture helps (35%).

### §75 pilot (2026-12-03, seed 202): passes every stop rule, the test starts

| arm | runs to end | cut readback | captured synapses | L at the cut | sleep / wake EC LII spikes per cell per event | active EC LII cells sleep / wake |
|---|---|---|---|---|---|---|
| C (capture) | yes, 48 min | 0 (100,000 zeroed) | 6,025 of 50,000 | 0.059 | 0.033 / 0.099 (0.33×) | 24 / 77 |
| B (blocked) | yes, 49 min | 0 | 0 | 0.001 | 0.026 / 0.094 (0.28×) | 20 / 73 |

- L(C) 0.059 ≥ 0.02; no runaway. M / N / S not scored. Mean CA1 → EC LII weight at the end of sleep (block 23):
  0.313 in C, 0.300 in B, so capture raises it by about 4% (the §74b gain was 30%).
- Note: sleep drive to EC LII stays weak in both arms (as §68 without gain), so a large effect is not expected.

### §74c extension result (2026-12-03, seeds 808 and 909): both replicate; 4 of 4 seeds at 12%

| seed | teacher LOO | sleep teacher | M | N | S true | S shifted | mPFC M / N / S | sleep / wake EC LII spikes per cell per event |
|---|---|---|---|---|---|---|---|---|
| 808 | 1.00 | 1.00 | 1.00 | 0.28 | 0.00 | 1.00 | 0.94 / 0.28 / 0.00 | 0.108 / 0.100 (1.1×) |
| 909 | 0.94 | 1.00 | 1.00 | 0.33 | 0.00 | 1.00 | 0.94 / 0.28 / 0.00 | 0.109 / 0.099 (1.1×) |

- M − N +0.72 and +0.67; M − S +1.00 on both. Valid: EC LII decode 1.00, EC LV 2.7–3.0 Hz, no runaway, 0 recorder
  overflows, 117/117 blocks, gain restore matched all 600,250 synapses. **Both replicate.**
- 4 seeds (606, 707, 808, 909): M − N mean +0.58 [+0.47, +0.69], positive 4/4, sign-flip p 0.0625 (the smallest possible
  with 4 seeds); M − S +0.99, 4/4. 12% status: replicates on 4 of 4 seeds.
- Descriptive, as 606 / 707: sleep EC LII cells 1237–1274 against 877–895 in wake, low overlap with the wake cells
  (same-pattern r 0.41–0.46, top-50 0.02–0.12).
- Interruption: the box dropped off the network at 18:02 during the 808 run; the run itself finished on the box. 909 ran
  after it came back (21:13–21:49).

### §75 result (2026-12-04, 1%, 8 seeds): no effect of capture on memory shown; not bounded either

| seed | M − N, C (capture) | M − N, B (blocked) | D = C − B | M − N, §68 (STC off) | L C / B | captured (C) |
|---|---|---|---|---|---|---|
| 606 | +0.39 | −0.06 | +0.44 | +0.06 | 0.069 / 0.001 | 7,026 |
| 707 | +0.11 | +0.28 | −0.17 | +0.17 | 0.054 / 0.001 | 5,578 |
| 808 | +0.06 | +0.06 | 0.00 | +0.22 | 0.046 / 0.001 | 4,817 |
| 909 | +0.50 | +0.33 | +0.17 | +0.39 | 0.057 / 0.001 | 5,839 |
| 1010 | +0.28 | +0.06 | +0.22 | +0.33 | 0.056 / 0.001 | 5,749 |
| 1111 | +0.39 | +0.17 | +0.22 | 0.00 | 0.074 / 0.001 | 7,600 |
| 1212 | −0.06 | +0.11 | −0.17 | −0.06 | 0.051 / 0.001 | 5,141 |
| 1313 | +0.33 | +0.22 | +0.11 | +0.22 | 0.067 / 0.001 | 6,861 |

- **Primary:** mean D +0.104 [−0.028, +0.236], positive 5/8, sign-flip p 0.117. The mean passes 0.10, but p ≥ 0.01, so
  **"capture helps memory" is not shown**. The CI is not inside ±0.15, so "no effect" is not bounded either: the test
  cannot tell a small benefit (about +0.1) from none with 8 seeds.
- Valid on 8/8 in both arms: teacher LOO 0.78–0.97, sleep teacher 0.92–1.00, EC LII decode 1.00, EC LV 2.7–4.1 Hz. Cut
  readback 0 in every run (100,000 synapses). No runaway: sleep EC LII spikes per cell per event 0.2–0.45 × wake.
- Descriptive: M − N in C +0.25 (7/8, p 0.012), in B +0.15 (7/8, p 0.016), in §68 (STC off, same seeds) +0.17 (6/8,
  p 0.023); §68 reproduces its earlier result. Capture makes sleep EC LII a little more active (20–36 active cells
  against 15–28 in B; spikes per cell per event +10–45%) and raises L from 0.001 to 0.046–0.074; this goes the same way as
  the ×1.3 gain of §74b but is smaller.
- Meaning: in this model the memory after the cut does not need capture (§67, §74b pass with STC off), and turning
  capture on gives at most a small benefit that 8 seeds cannot confirm. RESULTS §3 ("consolidation needs capture")
  still has no readout that supports it.
- Scorer `analysis/score_p75.py`; runs `out/em/p75_{C,B}_s*.h5`.

### Decision after §75 (2026-12-04): STC is not pursued further

- The memory after the cut does not need STC: §67, §74b and §74c (4/4 seeds at 12%) pass with the hook off. §75 shows
  at most a small benefit of capture (D +0.10, p 0.12). Confirming +0.10 would need about 36 seeds and would not change
  the main result, so no more STC runs.
- The STC code stays (opt-in, inert by default). Whether claim 1 / RESULTS §3 should name in-cortex learning
  (EC LII → EC LV) as the consolidation mechanism, with STC as an untested detail, is an upstream decision.

## §76. Is the learned trace necessary? Reset the most-changed EC LII → EC LV synapses (pre-registered 2026-12-04, before any run)

**Why.** Engram criteria (Josselyn & Tonegawa 2020): sparse, persistent and specific are shown for the cortical memory
(§67, §74b, §74c); "necessary" was never tested (RESULTS §13). In this model the learned trace is the EC LII → EC LV
weight change. EC LV has no recurrent synapses and mPFC gets input only from EC LV (group wiring in `p67.flags`), so a
test that silences EC LV cells would measure the wiring, not the memory. This test removes the trace itself.
**Look at weights only (before this registration, no ablation run).** In the eight §74b files, the 5% of synapses with the
largest |w_M − 1| hold 76–92% of the summed squared change; 7–19% of synapses have |w_M − 1| > 0.1. So the trace is sparse,
and 5% is the cut-off.
**Code (opt-in, S0 unchanged by construction).** Two new arms for `--post-lesion-arms`: **A** = M with the 5% of synapses
with the largest |w_M − 1| set back to 1 (the no-learning value); **R** = M with a random 5% set back to 1 (RNG seed + 76).
Same count in A and R. The index sets go to the HDF5 (`lii_lv/reset_A`, `lii_lv/reset_R`).
**Config** = the §74b test: `hpc/flags/p67.flags --sleep-until 24 --lii-lv-learn-until 24 --sleep-ca1-ec-gain 1.3`,
arms `M:4,N:4,A:4,R:4`, `--n-swr 144` (36 + 4 arms × 27 cue blocks), seeds 606 … 1313, `--cortex-seed` = seed, 1%, Mac,
2 runs at a time. S is left out (shown in §67 / §74b). No pilot: arms A and R only change weights after the cut.
**Readout** `analysis/score_reinstate.py` (unchanged) through `analysis/score_p76.py`: accuracy on f 0.5 + 0.25 pooled.
**Primary:** R − A per seed, exact one-sided sign-flip test over 8 seeds.
- Trace necessary: mean R − A ≥ 0.20 and p < 0.01.
- Trace not necessary at 5%: mean R − A < 0.10.
- Partial: otherwise.
**Valid only if** M − N ≥ 0.20 with p < 0.01 (the §74b result repeats on these runs), plus the §68 validity rules (teacher
LOO ≥ 0.6, EC LII decode ≥ 0.9, EC LV 0.5–20 Hz, each on ≥ 6/8 seeds).
**Descriptive:** M − R (expected ≈ 0), A − N (does any memory stay in the other 95%), mPFC per arm, f 0 per arm.
Prediction: trace necessary (70%); A close to N (A − N < 0.10, 55%).

## §77. Why does a true 12% DG run away on NEST GPU in EC LII mode? (diagnosis, exploratory, 2026-12-04)

**Why.** Every "12%" result in this fork uses a 1% DG (`--dg-scale 1`, §67 amendment 2): a 143,990-cell DG gave 5.8 M
"maximum number of recorded spike times" messages in 2 blocks on NEST GPU. CA3 mode at 12% with `--dg-scale 12` did not
(§69). The cause was not checked. This is a diagnosis: no claim about memory, no pass rule.
**Steps** (`hpc/flags/p67.flags`, 2 blocks, seed 202, no change to the model):
1. GPU, `--scale 1 --dg-scale 12`: is the DG size alone enough?
2. GPU, `--scale 12 --dg-scale 12`: repeat the failure and record rates per population and per 50 ms.
3. CPU (Mac, after §76), the step that fails on GPU at the smallest size: backend or model?
**Read-outs:** overflow message count; rate per population (GC, DG basket, mossy cells, CA3 SUP, CA1, EC LII) per 50 ms;
the share of GC spikes from the top 1% of cells (a few stuck cells against a population-wide burst).

### §77 result (2026-12-04, GPU box, seed 202, 1 block of 500 ms unless stated)

| run | DG GC cells | overflow messages | GC Hz | CA1 PYR Hz | EC LV Hz |
|---|---|---|---|---|---|
| `--scale 1 --dg-scale 12` (2 blocks) | 144,000 | 0 | 0.24 | | |
| `--scale 12 --dg-scale 3` | 36,015 | 0 | 0.14 | 4.8 | 3.9 |
| `--scale 12 --dg-scale 6` | 71,995 | 0 | 0.14 | 4.8 | 0.7 |
| `--scale 12 --dg-scale 9` | 108,010 | 0 | 0.12 | 4.8 | 3.7 |
| `--scale 12 --dg-scale 10` | 120,015 | 0 | 0.12 | 4.9 | 4.2 |
| `--scale 12 --dg-scale 11` | 131,985 | 0 | 0.13 | 4.8 | 3.8 |
| `--scale 12 --dg-scale 12` | 143,990 | 5.8 M (2 blocks) | 676 | 1,220 | 4,529 |
| same, `TINYHIPPO_GPU_GEN_POOL=1000000` | 143,990 | 3.0 M | 675 | 1,219 | 4,528 |

- **A cliff, not a slope.** Rates are flat from DG 3 to DG 11, then every population fires at hundreds to thousands of Hz
  at DG 12. A model gain problem would grow with the DG size; this jumps between two sizes.
- **DG is not first.** Spikes per 1 ms (DG 12): EC LII and EC LV rise at 10–11 ms (EC LV 98 → 1,379 Hz by 14 ms) while
  CA1 PYR is at 0–4 Hz and DG GC at 0.3–0.5 Hz. DG GC follows at 15 ms, CA3 at 15–16 ms, CA1 at 19 ms. Nothing upstream
  of EC drives the first burst, so the DG size does not act through the DG → CA3 → CA1 → EC loop.
- The overflowing GPU nodes are EC LII (4,616), EC LV (4,898), mPFC, mPFC FS and the two PV groups; none in DG (`[nestgpu]
  neuron ids` lines map GPU indexes to populations; printed by the backend from now on).
- The generator pool (different node layout) does not change it. DG size alone (`--scale 1 --dg-scale 12`) does not cause it.
- **Reading (not proven):** a size limit in NEST GPU or in this backend, crossed between DG 11 and DG 12 at 12%, that
  corrupts the input of the cortical populations. It is not a DG dynamics problem. The CPU check (step 3) is not possible at
  12% on the Mac (about 26 GB, §49 B); it needs MN5 or a weight read-back on the GPU.
- **Practical:** `--dg-scale 11` (92% of the true 12% DG) runs normally on the GPU. It can replace `--dg-scale 1` in the 12%
  runs now, while the cause stays open.

## §74d. §74c with a 92% DG (`--dg-scale 11`) at 12% on NEST GPU (pre-registered 2026-12-04, before any run)

**Why.** Every 12% result so far used a 1% DG. §77 shows `--dg-scale 11` runs normally on the GPU (DG 12 hits a size limit).
**Runs:** the §74c config and rules, only `--dg-scale 11` in place of `--dg-scale 1`; seeds 606 and 707, one at a time
(`out/em/p74_g12d11_run.sh SEED`). §76 part 2 (silencing EC LV cells) is dropped: with no EC LV recurrence
and grouped EC LV → mPFC wiring its outcome is set by the wiring.
**Rules:** as §74c on each seed (M − N ≥ 0.20 and M − S ≥ 0.20, validity, runaway). Fails if M − N < 0.10 on either seed.
Prediction: replicates on both (70%).

### §74d result (2026-12-04, seed 606): stopped by a backend check, no score

- The run stopped at block 24, when the sleep gain is undone: `connection map: host and GPU connections differ`
  (`simbackend_nestgpu._map_rows`). Before the first `Simulate` the gain is written to the host registry only, so block 24
  is the first time CA1 → EC LII is looked up on the GPU. The GPU returns the same number of synapses onto EC LII, but their
  (source, target, delay) do not match what the host asked for.
- At DG 1 (§74c) the same check passed on all 600,250 synapses on 4 seeds. At DG 11 it fails. So the network on the GPU
  already differs from the requested one at DG 11, although its rates look normal (§77). This fits the §77 reading: a size
  limit in NEST GPU or the backend; DG 12 is where it becomes visible as a runaway.
- Consequence: `--dg-scale 11` is **not** a valid replacement (the §77 "practical" line is withdrawn). §74c (DG 1) is not
  affected as far as checked: its CA1 → EC LII map matched exactly. Other projections in §74c were not compared.
- Stopped here (priority: the LLM connection). Open: find the size at which host and GPU first differ.

## §74e. Is ×1.3 a point or a band? The §74b test at G 1.2 and 1.4 (pre-registered 2026-12-04, before any run)

**Why.** G 1.3 was chosen by activity rules on seed 202 (§74b pilot), and the activity curve is steep (sleep / wake EC LII
cells: G 1.0 about 0.3×, 1.2 0.6×, 1.3 1.1×, 1.5 2.3×). The memory result could depend on the exact value.
**Runs:** the §74b test config and seeds (606 … 1313), only `--sleep-ca1-ec-gain 1.2` and `1.4`; arms `M:4,N:4,S:4`; 1%, Mac.
Script `out/em/p74e_run.sh G SEED`. Readout `analysis/score_reinstate.py`, rules and validity as §68 / §74b, per G.
**Rules per G:** passes if M − N ≥ 0.20 and M − S ≥ 0.20 with p < 0.01 (8 seeds). Invalid at that G if sleep EC LII spikes
per cell per event > 1.5 × wake on ≥ 3/8 seeds (runaway; `out/em/p70_overlap.py`).
- **Band:** both G pass (with §74b at 1.3). **Narrow:** only one of them passes. **Point:** neither passes.
Prediction: 1.4 passes (55%), 1.2 passes (40%).

## §78. LLM ↔ model, v2: recall from the cortex after the cut (2026-12-04)

`llm/backends/tinyhippo.py` `TinyHippoCortexBackend` (`--backend tinyhippo-cortex`). `sleep(n)` runs the §74b schedule:
n rounds of sleep (CA1 → EC LII × 1.3, EC LII → EC LV learns), 4 awake rounds (template), the cut, 9 rounds of partial cues
(f 0.5 / 0.25 / 0), arm M only. `recall(cue)`: TF-IDF picks slot q (as v1); the answer is row q of the post-cut EC LV match
table (f 0.5 + 0.25, 6 blocks per memory). Unit test `tests/test_tinyhippo.py` (schedule = §74b); 4/4 pass.
End to end on the Mac (`out/em/v2_e2e.py`, 3 facts of `mem3.json`, seed 202, `sleep(8)` = 63 blocks, 1,542 s):

| cued memory | answer m0 / m1 / m2 |
|---|---|
| m0 (Glenn L. Martin) | **0.83** / 0.17 / 0 |
| m1 (Ian Marter) | 0.50 / **0.50** / 0 |
| m2 (Katniss Everdeen) | 0 / 0.17 / **0.83** |

"Capital of France?" → nothing (no text match). Mean diagonal 0.72 (chance 0.33), in line with arm M of §74b.
Limits: one seed (202, the pilot seed); 6 blocks per row; the model never sees the question text (the text picks the slot,
the model reports how cleanly the cortex holds that slot); on a tie (m1) the lower slot is listed first.

### §76 and §74e amendment (2026-12-04 13:05, before any §76 or §74e run is scored; to free the Mac)

- **§76 moves to NEST GPU at 1%**, all 8 seeds (606 … 1313), same flags plus `TINYHIPPO_GPU_GEN_POOL=1000000` (CA3-mode
  sleep on GPU, §69). The Mac runs `p76_s606` (finished) and `p76_s707`, `p76_s808` (stopped) are not scored, so the test
  does not mix backends. Runs `p76g_s*` on the box, 2 at a time; scored on the box with `analysis/score_p76.py`.
- **§74e moves to NEST GPU at 12%** (1% DG, as §74c), seeds 606, 707, 808, 909, G 1.2 and 1.4, one run at a time.
  Comparison: §74c (G 1.3, same seeds, same backend). With 4 seeds no p < 0.01 is possible, so the rules become the §74c
  rules per seed: a G "works" if M − N ≥ 0.20 and M − S ≥ 0.20 on ≥ 3/4 seeds and M − N ≥ 0.10 on all 4; invalid if sleep
  EC LII spikes per cell per event > 1.5 × wake on ≥ 2/4 seeds. Band / narrow / point as registered.

### §76 and §74e results (2026-12-04, NEST GPU; queue ended 20:45)

**§76 (1%, 8 seeds, `out/em/p76g_score.txt`).** Primary R − A +0.104 [−0.049, +0.243], 6/8 positive, sign-flip p 0.129
→ **partial** (between 0.10 and 0.20, p not < 0.01). Valid: M − N +0.236, 7/8, p 0.0078; teacher LOO ≥ 0.6 8/8,
EC LII decode 8/8, EC LV Hz in range 8/8. Descriptive: M − R +0.056 (p 0.24), A − N +0.076 (p 0.20); mPFC R − A +0.167,
7/8, p 0.016. Reading: resetting the top 5% of changed synapses lowers recall more than a random 5%, but the effect is
not strong enough for "necessary"; A stays above N, so the trace is spread wider than the top 5%. Prediction (necessary,
70%) wrong; A − N < 0.10 (55%) right.

**§74e (12%, 1% DG, seeds 606/707/808/909, `out/em/p74e_score.txt`).** Per seed M − N / M − S:
G 1.2: +0.66/+0.94, +0.61/+0.89, +0.67/+1.00, +0.67/+1.00. G 1.4: +0.44/+0.94, +0.72/+1.00, +0.83/+0.94, +0.61/+1.00.
Both G meet M − N ≥ 0.20 and M − S ≥ 0.20 on 4/4 seeds. Runaway check: sleep / wake EC LII spikes per cell per event
0.094–0.096 / 0.097–0.101 at 1.2 and 0.121–0.125 / 0.098–0.101 (about 1.25×) at 1.4: below 1.5× on 4/4, valid.
With §74c (1.3, M − N +0.58): **band**. Both predictions (1.4 passes 55%, 1.2 passes 40%) right.

### §78 extension: 6 facts at 12% on NEST GPU (2026-12-04, seed 202, `out/em/v2_e2e.py 202 out/nous/mem6.json --backend nestgpu --scale 12 --dg-scale 1`)

`sleep(8)` = 126 blocks, 2,461 s. Diagonal per fact 0.67 / 0.67 / 0.67 / 0.83 / 0.67 / 0.50, mean 0.67 (chance 0.17);
every fact is ranked first for its own cue (m5 Macbeth: 0.50 against m0 0.33). Errors go mostly to neighbours on the
input ring (m0 ↔ m5, m4 → m5, m1 ↔ m2 ↔ m3), as the overlap of the place-field bands predicts. "Capital of France?" → nothing.
One seed, 6 blocks per row: a demonstration, not a test.

### §78 capacity: 10, 15, 20 facts at 12% on NEST GPU (pre-registered 2026-12-05 00:45, before any run)

**Why.** This section tests how many memories the v2 cortex path holds. **What limits it (checked in code):** each pattern p gets
the cell groups p, p + N, … of `n_seq_groups` = 35 at 12% (`build_scale_config`), so N ≤ 35; at N = 20 patterns 0–14 get
2 groups and 15–19 get 1. EC LII place fields keep σ 0.15 on a ring of length 1, so neighbour centres are 0.10 apart at
N = 10 and 0.05 at N = 20: the input overlap grows with N. The model sees only the slot index; facts 11–20 are synthetic
text (`out/nous/mem15.json`, `mem20.json`). Runs: `out/em/v2_e2e.py 202 out/nous/memN.json --backend nestgpu --scale 12
--dg-scale 1`, one at a time (peak GPU about 7.5 GB), order 10, 20, 15; blocks = 21·N.
**Readout (descriptive, one seed):** mean diagonal against chance 1/N, and how many facts are ranked first for their own cue.
Prediction: N = 10 mean ≥ 0.40 and ≥ 8/10 ranked first (60%); N = 20 mean < 0.30 with most errors on ring neighbours (65%).
**Addition (00:55, before any capacity run is read): narrow input fields at N = 20.** EC LII cells belong to the pattern
whose centre is nearest (`ec_lii_home_groups`), a band 1/N = 0.05 wide, and that is the set the CA1 teacher drives in sleep.
The wake cue keeps σ 0.15, so at N = 20 it drives about ±3 neighbour bands as strongly as the own band. One extra run after
the queue: N = 20 with `--place-field-sigma 0.03` (TAG `_s03`), same seed. Compare with N = 20 at σ 0.15.
Prediction: mean diagonal higher at σ 0.03 by ≥ 0.10 (55%); risk: fewer active EC LII cells give EC LV too little drive.

### §78 speed (2026-12-05 01:30): where the v2 sleep time goes

`sleep(8)` at 12% GPU = 21·N blocks × about 17.5 s (6 facts: 126 blocks, 2,234 s simulate + about 60 s build + export).
The time per block is the same in sleep, template and test (17.3 / 17.8 / 18.1 s), so no hook dominates. cProfile of a
short 1% GPU run (GPU shared with the capacity run, timings high): 88% in `nestgpu.Simulate`, about 500 calls per 500 ms
block, because theta (sinusoidal drive, absent in NEST GPU) is written as 1 ms rate pieces. A bare NEST GPU bench gives
0.2–1.5 ms overhead per call, so the pieces alone do not explain 17 s; a clean profile needs a free GPU.
**Change now (readout only, no model change):** `TinyHippoCortexBackend` runs `--cue-fracs 0.5,0.25` and 6 test rounds
instead of 9; `cortex_table` never read the 0% rounds. Blocks 21·N → 18·N (−14%). Not on the box yet (capacity queue uses
the old schedule).

### §78 capacity results (2026-12-05, NEST GPU 12%, seed 202, 6 test blocks per row)

| N | mean diagonal | chance | own fact ranked first | run time |
|---|---|---|---|---|
| 10 | 0.63 | 0.10 | 6/10 (+1 tie) | 4,567 s |
| 15 | 0.14 | 0.07 | low (most rows spread) | 7,297 s |
| 20, σ 0.15 | 0.12 | 0.05 | low; column 0 attracts many rows | 10,611 s |
| 20, σ 0.03 | 0.20 | 0.05 | low; column 0 still attracts | not logged |

At N = 10 the errors go to ring neighbours (0 → 1, 2 → 1, 4 → 5, 7 ↔ 6). Between 10 and 15 the readout breaks down.
Predictions: N = 10 mean ≥ 0.40 right, ≥ 8/10 first wrong; N = 20 < 0.30 right; σ 0.03 gain ≥ 0.10 wrong (+0.08,
one seed, 6 blocks per row = steps of 0.17). Reading: with this config the cortex path holds about 10 facts; narrowing
the input alone does not fix 20.

### §78 speed, clean profile (2026-12-05, free GPU, 12%, 8 blocks)

17 s per block, as in the runs. `nestgpu.Simulate` 102 s of 185 s simulate (about 500 calls of 25 ms per block);
`_gpu_conns` 49 s (4 calls of 12 s: cut and arm switch, once per run); Python rate updates about 20 s.
Bench (bare NEST GPU, 50 k neurons): 1.1 ms per 1 ms call, and 0.9 M idle generators add only 0.4 ms. So the 25 ms per
1 ms is the model's own network load (about 1.13 M GPU nodes, saturated CA3 / CA1), not call overhead or the generator
pool. A large speed-up needs a model change (an upstream decision) or fewer blocks (fewer sleep rounds: needs a test).

## §79. NEST GPU repro: delays are wrong beyond 2^24 connections (diagnosis, 2026-12-11)

**Why.** §74d: at 12% with `--dg-scale 11` the host and GPU connection maps differ; §77: `--dg-scale 12` runs away.
The cause was open (NEST GPU or this backend). This is a diagnosis: no memory claim, no pass rule.
**Minimal repro** (`gpu_spike/conn_readback_repro.py`, bare NEST GPU 2.0.0, no model code): N izhikevich nodes,
M random connections with random delays via `ConnectGroupGroup` one_to_one arrays (10 M per call), read back after
`Calibrate`. M ≤ 2^24 = 16,777,216: all correct. M = 16,777,217: 1 wrong delay. M = 20 M: 15.8% wrong; 60 M: 31.6%.
Independent of N (0.1 M … 3.3 M nodes), of `conn_struct_type` (0 and 1), and of how ids are read. Sources and targets
are right; a wrong delay does not match the connection's own source (error inside the stored key).
**On the model** (`gpu_spike/check_model_conns.py`, 12%, seed 606, `hpc/flags/p67.flags`, build only): DG 1:
59.4 M connections, 73,779 wrong delays (0.12%), all onto CA1 PYR. DG 11: 83.8 M connections, CA1 PYR 425,090,
DG granule cells 3,597,500 (14% of their inputs), one more population 271,066 wrong. Errors are visible only where
delays differ between connections (heterogeneity, `--dg-delay-jitter 4`).
**Reading.** §74d is this bug. Every 12% GPU result (DG 1) ran with 0.12% wrong delays onto CA1 PYR; likely small,
not tested. Not checked: whether the simulation uses the wrong delays (only the read-back is tested), and whether DG 12
runs away for this reason. Write-up for the NEST GPU developers: `gpu_spike/NEST_GPU_delay_bug_repro.md`.

**Correction (2026-12-12, §102).** The size of the error was underestimated here. The weights are wrong too, and they were not checked: at DG 1 about
17.6% of all connections, all onto CA1 PYR. The "0.12%" above counts only delays. The cause is in NEST GPU (`connect.h`), see §102.

## §80. §75 again with both STC repairs: E-LTP decay and a structural step that is not clipped away (pre-registered 2026-12-11, before any run)

**Why.** In §75 capture gave at most a small benefit (D +0.10, p 0.12). One of the two STC defects (§71 finding 5)
was still active there: the structural step is clipped back on the next call, so the third timescale did nothing.
This test repeats §75 with both repairs on, as the first step to a working capture mechanism (and later
neuromodulation of capture).
**Config** = §75 (`hpc/flags/p67.flags` without `--no-stc-hook`, `--sleep-until 24 --lii-lv-learn-until 24
--post-lesion-arms M:4,N:4,S:4`, `--stc-eltp-tau 2000`) plus `--stc-struct-rel` in both arms. Arm C: capture on
(`--prp-threshold 3`). Arm B: capture blocked (`--prp-threshold 999`). 1%, NEST GPU (box),
`TINYHIPPO_GPU_GEN_POOL=1000000` (CA3-mode sleep, §69). Both arms on the GPU; §75 (CPU) is not compared in any rule.
**Pilot** (seed 202, C and B): stop without a test if any of the §75 pilot rules fails (run fails; cut readback not 0;
no capture in C; any capture in B; sleep EC LII spikes per cell per event > 1.5 × wake; L(C) < 0.02), or if C has no
structural synapse at the cut, or no CA1 → EC LII weight above 1.5 × w_init at the cut (the structural step would
still do nothing). Also checked: the 1% model has fewer than 2^24 connections (§79 bug).
**Test** (seeds 606 … 1313): readout `analysis/score_reinstate.py`, validity as §68. Primary: D = (M − N)_C − (M − N)_B
per seed, exact sign-flip test over 8 seeds.
- Capture helps memory: mean D ≥ 0.10 and p < 0.01.
- Capture hurts memory: mean D ≤ −0.10 and p < 0.01.
- No effect shown: otherwise; "no effect, bounded" if the 95% bootstrap CI of mean D lies inside ±0.15.
Descriptive: structural synapse count and share of weights above 1.5 × w_init in C; L per arm; M − N per arm.
Prediction: no effect shown (55%); capture helps (40%).

### §80 amendment (2026-12-11 12:20, before any test run is scored): the test moves to the Mac (CPU NEST)

The GPU box went offline about 10:00 during the first test round; no box test run finished. The whole test moves to CPU
NEST on the Mac, 2 runs at a time (`--threads 3`). A first start with 3 at a time (12:20) swapped: one run grows to
about 5 GB after the first blocks, not 2.5 GB; the 3 runs stopped at 12:57 before block 1 ended and were restarted 2 at a time at 13:45. Box runs `p80_*` are not scored, so the
test does not mix backends. The GPU pilot (seed 202) passed every stop rule, but a pilot does not carry over across
backends: seed 202 runs again on CPU first (`p80cpu_C_s202`, `p80cpu_B_s202`), with the same stop rules, and is not part of
the test. Test seeds, arms, flags and PASS/FAIL rules are unchanged. Runs `out/em/p80cpu_{C,B}_sSEED`, queue
`out/em/p80cpu_queue.sh`; score with `analysis/score_p75.py --prefix p80cpu`. Same backend as §75 (also CPU).
- 15:05: the CPU pilot runs `p80cpu_{C,B}_s202` stopped together at 13:40 at block ~6 with no error in the log (cause not
  known). Instead of rerunning them, the stop rules were checked on the first test seed, 606, without reading D: capture C
  6,982 / B 0, structural C 6,640 / B 0, w > 1.5 w_init in C 13%, L(C) 0.088, EC LV 2.7–2.9 Hz in both arms, cut 100,000
  synapses in both. All stop rules pass; the test continues. Seed 202 is not rerun.
- 15:35: the GPU box is back. The test moves back to NEST GPU, as first registered: all 8 seeds (606 … 1313) on the box,
  2 pairs at a time (`out/em/p80_queue.sh`), with the GPU pilot (seed 202) as its pilot. The CPU runs `p80cpu_*` (606, 707
  finished) are not part of the test. Score: `analysis/score_p75.py --prefix p80` on the box.

### §80 result (2026-12-11 20:10): no effect shown, not bounded; capture works mechanically but does not add to memory

All 16 test runs (8 seeds × C, B; NEST GPU, 1%) finished without error. Score: `analysis/score_p75.py --prefix p80` on the
box; full output and logs in `out/box/p80/` (`p80_score.txt`).

| seed | M − N, C (capture) | M − N, B (blocked) | D | L(C) | captured / structural in C | w > 1.5 w_init in C |
|---|---|---|---|---|---|---|
| 606 | +0.28 | +0.39 | −0.11 | 0.081 | 6359 / 5957 | 11.8% |
| 707 | −0.06 | +0.17 | −0.22 | 0.094 | 7417 / 7122 | 14.1% |
| 808 | +0.00 | +0.33 | −0.33 | 0.067 | 5400 / 5042 | 10.0% |
| 909 | +0.56 | +0.00 | +0.56 | 0.082 | 6402 / 6195 | 12.3% |
| 1010 | +0.17 | +0.44 | −0.28 | 0.073 | 5510 / 5306 | 10.5% |
| 1111 | +0.33 | +0.44 | −0.11 | 0.083 | 6626 / 6431 | 12.8% |
| 1212 | −0.06 | +0.22 | −0.28 | 0.059 | 4812 / 4258 | 8.5% |
| 1313 | +0.39 | +0.28 | +0.11 | 0.093 | 7234 / 6923 | 13.7% |

- **Primary:** mean D −0.083, 95% bootstrap CI [−0.243, +0.125], positive 2/8, sign-flip p 0.80.
  Verdict: **no effect shown**. The CI is wider than ±0.15, so the result is **not bounded**.
- M − N per arm: C +0.20 (5/8 positive, p 0.031); B +0.29 (7/8, p 0.0078). Memory after the cut forms with capture
  blocked, as in §75.
- Validity (§68): teacher 0.75–0.89, sleep teacher 0.96–1.00, EC LII 1.00 in every run. EC LV 2.6–4.1 Hz, the same in
  both arms of a seed. B has 0 captures, 0 structural synapses and L 0.001 in every seed.
- Mechanism check: with both repairs, capture is active in C on every seed (4,812–7,417 captures, 4,258–7,122
  structural synapses, 8–14% of CA1 → EC LII weights above 1.5 × w_init, L 0.06–0.09). The structural step now survives
  to the cut. It does not improve the cortical memory.
- Prediction was "no effect shown" (55%). The point estimate is negative (6 of 8 seeds below 0), but p 0.80 does not
  support "capture hurts" either.

**Consequence for the plan (task 3).** Step 1 rule: "if capture still has no effect, the modulator has nothing to
amplify; record it." A per-pattern modulator on PRP gain (step 2) scales a mechanism that does not change the readout
here. Steps 2–4 are not started; the next step is open.

## §81. Task 3, steps 1b and 2: capture on the memory synapse (EC LII → EC LV), gated by a per-pattern modulator (pre-registered 2026-12-11, before any run)

**Why.** §80: capture on CA1 → EC LII does not change the memory after the cut. Three reasons, read from the code and
§80: (a) after the cut the answer comes from EC LII → EC LV, and capture was not on that path; (b) the sleep teacher is
at its ceiling (EC LII reinstated 0.96–1.00), so a louder CA1 → EC LII volley cannot carry more identity; (c) the EC LII →
EC LV weights never decay, so capture has nothing to protect. Step 1b puts STC on EC LII → EC LV; step 2 is the plan's
task-3 test: a fact with a high modulator level is remembered better after the cut, and the difference goes away when
capture is blocked.

**Code (opt-in, S0 unchanged).** `--lii-lv-eltp-tau MS` (`LIILVHook.setup_stc`): each covariance step on the learned
weights M is E-LTP; the change of a non-captured synapse decays back to 1 with this time constant, also from the last
learning event to the cut. Tag = the synapse grew in an event where its pre and post cell both fired; a tag lives 2000 ms.
PRP: each EC LV cell that fires in the event's post window gains the level of the event's pattern
(`--lii-lv-neuromod L0,L1,L2`). Capture (tag alive and PRP ≥ `--lii-lv-prp-threshold`; 0 = blocked) makes the synapse
permanent. Saved: `lii_lv/ltp_M`, `lii_lv/prp`, `lii_lv/cap_hist` (pattern, tagged, new, total per learning event).

**Config.** `hpc/flags/p67.flags` (CA1 → EC LII STC hook off, as written there) + `--sleep-until 24 --lii-lv-learn-until 24
--post-lesion-arms M:4,N:4 --cue-fracs 0.5,0.25 --n-swr 120` (7 cue blocks per arm, fraction and pattern; S is dropped: its
wrong teacher has no decay or capture) + `--lii-lv-eltp-tau 2000`. Arm C: `--lii-lv-prp-threshold 3`. Arm B:
threshold 0 (blocked). Both arms: levels 1 for the "high" pattern h and 0.25 for the other two. 1%, NEST GPU (box),
`TINYHIPPO_GPU_GEN_POOL=1000000`. With 8 events per pattern, a cell that fires only in low events reaches PRP 2 < 3.
Without capture the learned change at the cut is about e^(−6000/2000) ≈ 5% of its value 12 blocks earlier: in arm B the
memory goes by construction. B is the control for the readout (same decay, same levels, no capture), not a test of decay.

**Pilot = step 1b** (seed 202, h = 0, C and B). Stop without a test if: a run fails; B has any capture; C has no capture;
in C the captured share of synapses onto EC LV cells labelled h (label = cell index % n_groups % n_patterns) is not above
the share onto the other cells (the modulator does not reach capture); mean |w_M − 1| at the cut in B is not below
0.2 × that in C (no forgetting to protect against); the teacher (§68 validity) is below 0.7. M − N in the pilot is
descriptive.

**Test = step 2** (seeds 606 … 1313; h = seed position % 3, so 606 → 0, 707 → 1, 808 → 2, …). Readout
`analysis/score_p81.py`: the §67 match (`score_reinstate`), accuracy per true pattern on cue fractions 0.5 + 0.25. Per seed
and arm: Δ = [acc_M(h) − mean acc_M(low)] − [acc_N(h) − mean acc_N(low)] (N removes wiring bias between patterns).
D = Δ_C − Δ_B. Exact one-sided sign-flip test over 8 seeds, 95% bootstrap CI.
- **The modulator gates memory through capture:** mean Δ_C ≥ 0.15 with p < 0.01, and mean D ≥ 0.15 with p < 0.01.
- **The high fact is better, link to capture not shown:** Δ_C passes, D does not.
- **No effect shown:** otherwise; "bounded" if the CI of mean Δ_C lies inside ±0.15.
Descriptive: captures per pattern label, M − N per arm (all patterns), EC LV Hz per arm.
Prediction: gate shown 35%; no effect shown 50%; partial 15%.

## §82. Task 4, step 1: do text codes on EC LII separate facts? (no simulation; pre-registered 2026-12-11, before any run)

**Why.** Variant A of task 4 feeds a text code to EC LII instead of a ring slot. Before any model code, check that the
code of a question overlaps the code of its own fact more than the codes of the other facts.
**Method.** Facts m0–m9 (`out/nous/mem10.json`); 2–3 questions per fact in other words and 20 off-topic questions
(`llm/bench/t4_questions.json`, written before the run). Embedding `all-MiniLM-L6-v2` (384 d, normalised) → Gaussian
random projection to the 1,000 EC LII cells (1% model) → top-k cells. Overlap = shared cells / k. Primary k = 100;
k = 50 and 200 descriptive. 8 projection seeds; results are means over them. Script `analysis/t4_codes.py`.
- **PASS:** at k = 100, recall@1 by code overlap ≥ 0.80 over all 27 fact questions, and the own-fact overlap is above
  the best other-fact overlap for ≥ 90% of them.
- **FAIL (stop variant A, as in the plan):** the own-fact overlap is not above the best other-fact overlap on average.
- Otherwise **weak**: go on, but report it as a limit.
Descriptive: recall@1 by plain cosine on the embeddings (the vector-search baseline), the m7/m9 pair (near-identical
facts) separately, and the AUC of "best fact overlap" between fact questions and off-topic questions (an upper bound
for a model-side "do not remember").
Prediction: PASS 70% (a random projection keeps cosine order roughly; top-k adds noise), weak 25%, FAIL 5%.

### §82 result (2026-12-11 20:40): PASS; also step 2 (baselines) on the same set

`out/emb_venv/bin/python analysis/t4_codes.py` (8 projection seeds; 28 fact questions — the pre-registration says 27, a counting slip that does not change the rule):

| k | recall@1 (code overlap) | own > best other | own overlap | best other | m7/m9 | off-topic AUC |
|---|---|---|---|---|---|---|
| 50 | 1.000 (min 1.000) | 1.000 | 0.49 | 0.17 | 1.000 | 1.000 |
| 100 | 1.000 (min 1.000) | 1.000 | 0.56 | 0.24 | 1.000 | 1.000 |
| 200 | 1.000 (min 1.000) | 1.000 | 0.64 | 0.35 | 1.000 | 1.000 |

- Verdict at k = 100: **PASS**. Variant A goes on.
- Baselines (task 4, step 2): vector search (cosine on the same embeddings) recall@1 1.000, off-topic AUC 1.000;
  TF-IDF recall@1 0.929 (2 of 28 wrong: "Which author invented the character Katniss?" and "Which playwright is the
  author of Macbeth?" both → m9), off-topic AUC 1.000.
- Limit: every question names the fact's entity, so this set is easy; the vector baseline is at ceiling. The SNN cannot
  beat it here; a comparison that can show a difference is task 5 (sleep-only), not recall@1 on this set.
- The code keeps a gap of about 0.3 between own and best other overlap at k = 50–100: that is the margin the model's
  EC LII → EC LV readout has to keep.

## §83. Task 4, step 4: `--ec-codes` (code, 2026-12-11)

`--ec-codes FILE` (JSON: one list of EC LII cell indices per pattern) replaces the ring drive: the pattern drive goes to
the code cells (gain 1), the others get the base rate. The hippocampal index stays: a code cell of pattern p gets the ring
position p / n_patterns, so the EC LII group labels, the clustered EC LII → DG path and the mossy-fibre grouping follow
the code (a cell in several codes takes the first; other cells keep their random position).
**Deviation from the plan text (step 4 said "clustering off with codes").** With clustering off, `--mf-group-frac` (needed
by the §74b config) is not allowed, so the codes-vs-ring comparison (step 5) would also change the DG → CA3 wiring. With the
code-derived positions, step 5 compares only the input. **Decision D3 changes:** the input is no longer a slot (a).
Codes are written by `analysis/make_ec_codes.py` (random, or text as §82). S0 digest `8631eb29…` unchanged. Smoke test
(1% CPU, 6 blocks, random codes k 100): EC LII spikes per cell in the event window 0.27–0.37 in code cells, 0.00–0.02 in
the others; codes saved in `ec_codes/`.

## §84. Task 4, steps 3 and 5: calibration of k, then random codes vs the ring (pre-registered 2026-12-11, before the step-5 runs)

**Step 3, calibration (done, CPU, 1%, seed 42, 3 wake blocks each, random codes, p67 config).** EC LII spikes in the
event window (total per event / share of cells active) against the ring (wake blocks 24–35 of `p80cpu_C_s606`):
ring 106 / 0.098; codes k 100: 41 / 0.034; k 200: 72 / 0.055; k 300: 103 / 0.079. **k = 300 is used** (matches the ring's
EC LII drive). EC LV is noisy over 3 blocks (ring 311; k 100 209, k 200 373, k 300 140) and is checked again in step 5.
At k = 300 the §82 text check still passes (own overlap 0.70 vs best other 0.44, recall@1 1.000, 8 projection seeds).
Peak rate and weight are unchanged.

**Step 5, test.** Do random codes (no text) carry the memory as well as the ring? §74b design: `hpc/flags/p67.flags` +
`--sleep-until 24 --post-lesion-arms M:4,N:4,S:4 --sleep-ca1-ec-gain 1.3`, 1%, NEST GPU, seeds 606, 707, 808, 909. Arm R
(ring): no other flag. Arm K (codes): `--ec-codes`, 3 random codes of 300 cells, code seed = run seed
(`analysis/make_ec_codes.py random 3 300 SEED`). Readout `analysis/score_reinstate.py`; per seed M − N per arm.
- **PASS (codes not worse):** mean (M − N)_K ≥ mean (M − N)_R − 0.10, and (M − N)_K > 0 on ≥ 3 of 4 seeds.
- **FAIL:** otherwise. Then the memory depends on the ring, and text codes (task 4, step 6) wait for a decision.
Validity as §68 (teacher ≥ 0.7) in both arms; EC LII and EC LV Hz per arm descriptive.
Note: with 4 seeds an exact sign-flip test cannot reach p < 0.01; this is a non-inferiority check, not a claim.
Prediction: PASS 55%.

### §81 pilot (step 1b) result (2026-12-11 21:10): every stop rule passes, but the captured trace is small

Seed 202, h = 0, NEST GPU, both runs finished (2,072 s / 2,084 s). Score `out/box/p81/p81_pilot_score.txt`.

| arm | teacher | M per pattern (0 = h) | N per pattern | M − N | Δ | mean abs(w_M − 1) at the cut | captures | capture share per label 0 / 1 / 2 |
|---|---|---|---|---|---|---|---|---|
| C | 0.89 | 0.14 / 0.36 / 0.57 | 0.14 / 0.43 / 0.36 | +0.05 | −0.07 | 0.004 | 2,633 | 0.025 / 0.024 / 0.016 |
| B | 0.89 | 0.07 / 0.43 / 0.36 | 0.14 / 0.43 / 0.36 | −0.02 | −0.07 | 0.000 | 0 | 0 |

- Stop rules: no failure; B 0 captures; C 2,633; h-share 0.025 above the other labels (mean 0.020, but only 0.001 above
  label 1); B weight change 0.000 < 0.2 × 0.004; teacher 0.89. **The test runs, as pre-registered.**
- Weak points, seen before the test: (1) the trace C keeps at the cut is small: mean abs(w_M − 1) 0.004 against 0.021
  without decay (§80 runs, seed 606); (2) PRP does not stay with one pattern: 198 EC LV cells reach PRP ≥ 3, and the
  maximum, 12 = 8 × 1 + 16 × 0.25, means some cells fire in every event of every pattern. The modulator therefore reaches
  capture only weakly, so the test may well show no effect.
- Night queue on the box (`out/em/box_queue81.sh`, jobs `out/em/box_jobs81.txt`, 4 at a time, started 21:10): §81 test
  (16 runs), then §84 (8 runs).

## §85. Task 4, steps 6–7: recall from the cortex cued by question codes (pre-registered 2026-12-11, before any run; runs only if §84 passes)

**Code (opt-in).** `--ec-cue-codes FILE` (`analysis/make_ec_codes.py probes`): after the cut each block's cue is the next
probe code at full drive (questions of the stored facts, label = fact; off-topic questions, label −1); the arms take turns
per full pass over the probes. Saved in `ec_cue_codes/`. `--save-epoch-weights` now also saves the learned EC LII → EC LV
weights after each learning block (`epoch_weights/lii_lv_M`, plan task 7.1). Scorer `analysis/score_t4.py`.
**Config.** `hpc/flags/p67.flags` + `--sleep-ca1-ec-gain 1.3`, `--ec-codes` = text codes of the facts (k 300, projection
seed = run seed), `--ec-cue-codes` = their questions (`llm/bench/t4_questions.json`) + the first N_off off-topic questions,
N_off = number of questions capped at 20. Schedule as the v2 backend: sleep 8 rounds × F blocks (`--sleep-until`
= `--lii-lv-learn-until` = 8F), 4 wake rounds (template), cut, then one pass over the probes per arm, arms M:4, N:4.
F = 3, 6, 10 facts (`out/nous/mem{3,6,10}.json`, `--n-patterns F`). 1%, NEST GPU. Seed 202 = calibration (threshold
only); test seeds 606, 707, 808, 909.
**Readout.** Answer = fact with the best template match; confidence = best − second correlation. Recall@1 over question
probes; false recall = share of off-topic probes answered. The "do not remember" threshold = the confidence that
maximises (recall at threshold − false recall) on seed 202, per F, fixed before the test seeds are scored.
- **Recall from the model works (per F):** mean recall@1 (M) − recall@1 (N) ≥ 0.20 and M > N on ≥ 3 of 4 seeds.
- **"Do not remember" from the model works (per F):** mean AUC of confidence (question vs off-topic, arm M) ≥ 0.70 and
  > 0.5 on ≥ 3 of 4 seeds.
- Otherwise not shown for that F. Baselines on the same questions (§82): vector search recall@1 1.00, TF-IDF 0.93,
  off-topic AUC 1.00 for both. The SNN is not expected to beat them on this set; the point is that the answer and the
  "do not remember" come from the model itself.
Prediction: recall works at F = 3 (65%), F = 6 (45%), F = 10 (25%); "do not remember" works at F = 3 (35%).
Code check (2026-12-11 21:35): S0 digest `8631eb29…` unchanged. Smoke test (1% CPU, 3 facts, text codes k 300, 15
probes, 33 blocks): probes in turn, arm M on the first pass and N on the second; EC LII spikes per cell 0.30–0.34 in the
probe's cells, 0.00 in the others; `epoch_weights/lii_lv_M` has one row per learning block.

## §86. Plan task 7.3: DG size of every 12% result (audit, 2026-12-11, no new runs)

Rule 3 of the plan: every 12% result carries its DG size. Read from the flag files each section names (`m1.flags`,
`L48.flags`, `p67.flags` all set `--dg-scale 1`; `h17.flags` sets `--dg-scale 12`) and from the section text.

| Section | 12% result | DG | NEST GPU delay bug (§79) |
|---|---|---|---|
| §59, §60, §61, §62, §63, §64, §65 | `m1` / `L48` wiring, GPU | **DG 1%** | 0.12% wrong delays onto CA1 PYR |
| §67 (12% GPU replication) | EC LII → EC LV after the cut | **DG 1%** | same |
| §74c, §74e | sleep gain ×1.3 test, 4 seeds | **DG 1%** | same |
| §78 | v2 LLM, 6–20 facts | **DG 1%** | same |
| §69 | H17 and its twin | **true 12% DG** (`h17.flags`) | DG 11 already has 14% wrong delays onto granule cells; DG 12 has more connections. **§69 ran inside the bug** |
| §74d | `--dg-scale 11` | 92% DG | the bug itself (§79) |
| §77 | DG 3 … 12 diagnosis | per run | DG ≥ 11 affected |

- Every 12% result in this log except §69 and the diagnoses is **DG 1%**: the hippocampal input stage is 1/12 of its
  12% size. None of them is a full 12% model.
- **§69 is not valid as written:** H17 and its twin ran at DG 12 on NEST GPU, above the 2^24-connection limit, so part of
  the DG delays were wrong in both arms. Its reading ("G2 and G1 at 12% are wiring") needs a rerun at DG 1 or on CPU before
  it is used. Marked here; the §69 text is not changed.
- RESULTS.md is the upstream file and is not edited here.

## §87. Plan task 7.2: why the sleep gain works in a band around ×1.3 (analysis, 2026-12-11, no new runs; one seed)

Data: the §68 / §74 / §74b pilots on seed 202 (1% CPU, same config, G = 1, 1.2, 1.3, 1.5, 2, 3), EC LII spikes in the
event window, 24 sleep blocks and the 12 wake blocks after them. "Wake set" = cells that fire in any wake block of the
same pattern.

| G | sleep cells per event | own-pattern share (home group) | wake set covered per event | sleep cells outside the wake set | spikes per cell, sleep : wake |
|---|---|---|---|---|---|
| 1.0 | 24 | 0.84 | 0.18 | 0.06 | 0.27 |
| 1.2 | 53 | 0.81 | 0.31 | 0.29 | 0.61 |
| 1.3 | 97 | 0.81 | 0.44 | 0.36 | 1.10 |
| 1.5 | 178 | 0.83 | 0.61 | 0.47 | 1.97 |
| 2 | 317 | 0.80 | 0.80 | 0.65 | 3.75 |
| 3 | 659 | 0.57 | 0.90 | 0.79 | 11.59 |

Cells active at a lower G are still active at the next G: 0.99, 0.98, 0.96, 1.00, 1.00.

**Reading (mechanism, descriptive).**
1. The gain recruits EC LII cells by a threshold: the same cells stay on, and new ones are added from the tail of the
   CA1 → EC LII input distribution (nesting ≥ 0.96). The tail is steep: each +0.2 to +0.3 in G about doubles the active cells.
2. Pattern identity in sleep does not depend on G up to 2 (own-pattern share 0.80–0.84); it breaks only at 3 (0.57).
   So the low end is not a problem of the wrong cells, and the high end is not first a loss of identity.
3. The low end (G 1): sleep activates only 18% of the wake set, at 0.27 × the wake rate. EC LII → EC LV learns on
   few of the cells that a cue will drive after the cut, so the learned trace is weak (§68 FAIL).
4. The high end (G ≥ 1.5): sleep activity is 2–12 × wake, and half or more of the sleep cells are outside the wake set.
   The covariance rule then puts much of the change on cells the cue does not drive, and EC LII fires far more than in
   wake (the §74 pilot rule called this runaway).
5. The working band (§74b, §74c, §74e: 1.2–1.4) is where sleep EC LII activity is near the wake level (0.6–1.25 ×).
   **The gain works by matching sleep EC LII activity to wake.** A gain-free version would set the gain per run to hit
   this match (a homeostatic target), not use a fixed ×1.3.
Limits: one seed, CPU, no causal test (the band itself is from §74b–§74e).

### §84 amendment (2026-12-11 22:20, before any §84 run finished): the GPU box went offline about 22:10

The box dropped off Tailscale during the first round of the night queue (§81 test runs, none finished; no §84 run had
started). §84 moves to CPU NEST on the Mac, both arms (R and K) on CPU, so the comparison does not mix backends: 2 runs
at a time (`--threads 3`, one seed pair per run, `out/em/p84cpu_pair.sh SEED`), runs `out/em/p84cpu_{R,K}_sSEED`.
Seeds, flags, codes and rules unchanged. If the box comes back, it runs only the §81 test; §84 box runs, if any, are
not scored. §81 stays on the GPU (its pilot is GPU).
- 2026-12-11 23:57: the box is back (rebooted about 23:28 Mac time). The first round of the §81 test (seeds 606, 707, C and
  B) had finished at 22:10, just before it went down. The other 12 §81 runs restart on the box
  (`out/em/box_queue81b.sh`); §84 stays on the Mac as amended (606 and 707 done, 808 running); no §84 run goes on the box.

### §84 result (2026-12-12 01:40, CPU, 4 seeds): FAIL, random codes carry the memory worse than the ring

| seed | M − N, R (ring) | M − N, K (codes) | teacher R / K |
|---|---|---|---|
| 606 | 0.00 | +0.11 | 0.83 / 0.78 |
| 707 | +0.67 | +0.22 | 0.83 / 0.78 |
| 808 | +0.17 | +0.11 | 0.89 / 0.89 |
| 909 | +0.50 | +0.06 | 0.92 / 0.83 |
| mean | +0.333 | +0.125 | |

K is above 0 on 4/4, but the mean is 0.21 below the ring (allowed: 0.10). **FAIL.** The prediction (PASS 55%) was wrong.
§85 does not run as registered. Scores: `out/box/p84/`.

**Diagnosis (exploratory, after the result, same files; `analysis/diag_p84.py`).**
- Not supported: "codes overlap more". EC LII cosine between patterns in wake is 0.31–0.40 (K) and 0.31–0.34 (R).
- In sleep the hippocampus reinstates the code less well: sleep–wake r of the same pattern 0.35–0.39 (K) against
  0.52–0.58 (R), no overlap between arms.
- A likely cause is the labelling rule of §83: a cell in several codes takes the FIRST one. Share of code cells labelled
  with their own pattern: 1.00 / 0.67–0.72 / 0.48–0.52 for patterns 0 / 1 / 2. Recall (M) follows it: mean 0.58 / 0.46 /
  0.25. CA1 → EC LII follows the label, so half of code 2 is not reached by its own replay. Not a causal test.

## §88. Step 5 again with balanced labels (pre-registered 2026-12-12, before any run)

**Change (one).** In `--ec-codes`, a cell in several codes takes one of them at random (seeded), not the first.
§84 arm K is reproducible only with commit `63deb91`.
**Check before the test** (seed 202, CPU, 36 blocks, no test blocks): the own-label share differs by < 0.15 between
patterns, and the mean same-pattern sleep–wake r is above 0.39 (the best §84 K seed). Otherwise stop: the label order is not
the cause.
**Test.** As §84 (arms R and K, flags, k 300, rules), on fresh seeds 1010, 1111, 1212, 1313, because 606–909 were used for
the diagnosis. NEST GPU for both arms, after the §81 queue. PASS: mean (M − N)_K ≥ mean (M − N)_R − 0.10 and
(M − N)_K > 0 on ≥ 3/4 seeds. Prediction: PASS 45%.
**Known limit for more facts:** one label per cell cannot hold 10 codes of 300 cells in 1,000 cells. §85 at F = 6 and 10
needs a smaller k or cells with several labels; its config is revised before it runs.

### §88 check (2026-12-12 01:49, seed 202, CPU): passes, the test is queued

Own-label share 0.71 / 0.74 / 0.72 (spread 0.03, limit 0.15); same-pattern sleep–wake r 0.41 / 0.48 / 0.58, mean 0.49
(limit 0.39; ring in §84 0.52–0.58). Seed 202 was not run with the old labels, so this is not a paired comparison. The test
(8 runs) starts on the box by itself after the §81 queue (`out/em/box_chain88.sh`).

### §81 note (2026-12-12 03:15, before the score): one output file was lost

All 16 test runs finished, but `p81_C_s707.h5` is 0 bytes: the box went down about a minute after that run ended. The
other 15 files read correctly. The run is repeated with the same seed, flags and code version (`63deb91^`, the version
the queue used). The scorer stopped at this file; only seed 606 was seen before the repeat. The test is scored when all
8 seeds are present.

### §81 result (2026-12-12 04:45, NEST GPU 1%, 8 seeds): no effect shown, not bounded

Score `out/box/p81/p81_score.txt`. Teacher 0.75–0.97 in every run; EC LV Hz equal between arms of a seed (within 0.1).

| | mean | 95% CI | positive | p | needed |
|---|---|---|---|---|---|
| Δ_C (high − low fact, capture on) | +0.183 | [+0.080, +0.286] | 6/8 | 0.0156 | ≥ 0.15, p < 0.01 |
| Δ_B (capture blocked) | +0.094 | [−0.009, +0.183] | 6/8 | 0.074 | — |
| D = Δ_C − Δ_B | +0.089 | [−0.036, +0.223] | 5/8 | 0.148 | ≥ 0.15, p < 0.01 |

Verdict by the rule: **no effect shown.** Δ_C misses the p limit, and about half of it is also there with capture blocked,
so it cannot be given to the modulator. The plan's task-3 criterion is not met. Prediction (no effect 50%) right.

**Why (exploratory, after the score).**
- The modulator does not select synapses. The captured share on EC LV cells labelled h over the other cells is 1.11 on
  average (1.0 = no selection), above 1.1 on only 2 of 8 seeds. PRP belongs to the whole cell: 226–517 of the 600 EC LV
  cells reach the threshold, and then any live tag on them is captured, also tags of low facts.
- Capture itself keeps little: mean abs(w_M − 1) 0.004–0.007. M − N over all facts: C +0.08 (p 0.035), B +0.01 (p 0.42),
  C − B +0.07, 7/8 positive, p 0.039. This hints that capture now protects memory (in §80 it did not), but it was not
  the registered test and does not reach p < 0.01.

**Decision (plan).** Task 3 stops here as a negative result. Steps 3 and 4 (novelty, importance from the LLM) set the
level of a modulator that does not reach the memory, so they are not started. A later attempt needs PRP that is local to
a part of the cell (dendritic branch), not more seeds of this version.

### §88 result (2026-12-12 05:30, NEST GPU, 4 fresh seeds): FAIL by the rule; the diagnosis finds the readout, not the codes

M − N: ring +0.39 / +0.56 / −0.06 / +0.83, mean **+0.431**; codes +0.11 / +0.11 / +0.17 / 0.00, mean **+0.097**. Limit −0.10: **FAIL.**
(K 1010 also misses the validity limit: teacher 0.69.) Balanced labels are not the fix. Prediction (PASS 45%) wrong.

**Diagnosis (exploratory, existing files; `analysis/diag_codes.py`, `analysis/score_sleep_template.py`,
`out/box/p88/`).** The §67 readout compares the answer after the cut with the EC LV pattern of the WAKE blocks. The synapses
were taught by the EC LV pattern of the SLEEP blocks. These two differ: same-pattern correlation over cells +0.23 (ring) and
+0.08 (codes). Scored against the sleep blocks, which never overlap with the test blocks:

| run set | M − N, wake reference | M − N, sleep reference | M − S, sleep reference |
|---|---|---|---|
| §84 ring / codes (4 seeds) | +0.33 / +0.13 | +0.63 / +0.56 | +0.88 / +0.88 |
| §88 ring / codes (4 seeds) | +0.43 / +0.10 | +0.57 / +0.63 | +0.97 / +0.93 |
| §80 capture on / blocked (8) | +0.20 / +0.29 | +0.54 / +0.59 (8/8) | +0.88 / +0.88 |
| §81 capture on / blocked, with decay (8) | +0.09 / +0.03 | **+0.41 (8/8) / +0.00 (3/8)** | — |

Accuracy of M against sleep is 0.89–1.00 in §84 and §88 (chance 0.33).
- Controls that could fail and do not: no learning (N) 0.11–0.67, near chance on average; wrong teacher (S) answers the
  pattern it was taught (p − 1) in 0.72–1.00; a decayed trace (§81 B) gives +0.00.
- Reading: learning in sleep works almost fully, and the codes carry it as well as the ring. The loss in §68–§88 scores is
  the step from the sleep pattern to the wake pattern. **This is also a real limit of the model:** after the cut, the cortex
  recalls what it replayed in sleep, which is not what EC LV did in wake.
- §81 again with this reference (`score_p81.py --sleep-ref`): the modulator still has no effect (Δ_C +0.03, p 0.28).
  Capture with decay does keep the memory (+0.41 against 0.00). §80 stays as it is: without decay capture is not needed.
- All of this was found after the results, so it needs a registered test on fresh seeds. Old verdicts are not changed.

## §89. Task 4, steps 6–7 (replaces §85) and the capture test, with the sleep reference (pre-registered 2026-12-12, before any run)

**Why go on after two FAILs at step 5.** The gate asked if the codes carry the memory; its readout measured mostly the
sleep–wake difference. This is a decision made after seeing the data; part A tests it on fresh seeds.
**Readout (primary in both parts).** Reference = mean EC LV count 30–50 ms per fact over the sleep blocks (the replayed fact
is known to the hippocampal index). Wake reference is reported as secondary, never swapped in.
**Part A, questions as cues.** Config, schedule, probes and facts (F = 3, 6, 10) as §85, code version of §88.
Calibration seed 202 (threshold only); test seeds 1414, 1515, 1616, 1717. Rules per F as §85:
- recall works: mean recall@1 (M − N) ≥ 0.20 and M > N on ≥ 3/4 seeds;
- "do not remember" works: mean confidence AUC (question vs off-topic, M) ≥ 0.70 and > 0.5 on ≥ 3/4 seeds.
Reported: recall and false recall at the threshold that maximises their difference on seed 202.
Prediction: recall F 3 85%, F 6 70%, F 10 50%; "do not remember" F 3 50%, F 6 45%, F 10 40%.
**Part B, capture (after A).** §81 arms C and B with level 1 for every fact, seeds 1414 … 2121 (8). D = (M − N)_C − (M − N)_B.
Capture keeps the memory under decay: mean D ≥ 0.15 and exact sign-flip p < 0.01. B forgets by construction; what can
fail is C (captured synapses need not carry the fact). Prediction: passes 85%.

### §88 addition (2026-12-12, exploratory): older runs scored against the sleep reference

`out/box/p88/older_sleep_template.txt`. Accuracy of arm M, or M − N.

| runs | wake reference | sleep reference |
|---|---|---|
| §76, 1%, 8 seeds, M − N | +0.24 | +0.66 (8/8) |
| §74e, 12% (DG 1%), G 1.2, 4 seeds, M − N | +0.65 | +0.68 |
| §78, 12% (DG 1%), seed 202, 6 facts | 0.67 | 0.94 |
| 10 facts | 0.63 | 0.75 |
| 15 facts | 0.14 | 0.20 |
| 20 facts / 20 facts, σ 0.03 | 0.12 / 0.20 | 0.00 / 0.00 |

- The wake–sleep gap is mainly a 1% problem; at 12% both references agree for 3 facts.
- The capacity limit of §78 is real: 15 and 20 facts fail with both references, so it is not a readout artefact.
- Open: 20 facts give 0.00, below chance (0.05). The answers are wrong in a systematic way; the cause is not known.
- §89 queue started on the box about 05:34 (`out/em/box_queue89.sh`): part A 15 runs, then part B 16 runs.

### §89 A, interim (2026-12-12): F = 10 fails; the hippocampus does not replay the facts

Sleep reference, seeds 202 (calibration), 1414, 1515, 1616. Seed 1717 and F 6, F 3 still run.

| seed | recall M | recall N | AUC (question vs off-topic) | recall at the threshold |
|---|---|---|---|---|
| 202 (calibration) | 0.00 | 0.04 | — | — |
| 1414 | 0.14 | 0.14 | 0.42 | 0.00 |
| 1515 | 0.18 | 0.07 | 0.46 | 0.00 |
| 1616 | 0.04 | 0.04 | 0.43 | 0.00 |

- Recall at F 10: **FAIL** already (M > N on 1 of 3 seeds; the rule needs 3 of 4).
- Cause (exploratory, `analysis/diag_p89.py`). Leave-one-out decoding of the replayed fact in sleep, chance 0.10:
  CA3 0.10–0.38, CA1 0.10–0.24, EC LII 0.12–0.28, EC LV 0.09–0.20. EC LII in wake: 1.00. The cortex has no teacher.
- Why: 1% has 10 CA3 groups, so each of 10 facts gets one group. CA3 fires the correct group in 0–10 ms (17.6 Hz against
  0.1 Hz). A non-specific burst of all groups follows at 20–70 ms. The learning window of EC LV is 30–50 ms.
  With more groups per fact a second correct impulse comes during the burst.
- 12% (§78, seed 202, 35 groups): 6, 10 and 15 facts (at least 2 groups per fact) decode at about 1.00 in all stages.
  20 facts (at least 1 group; the step is set by the smallest, 102 ms) decode at 0.01 in CA3. So the failure at 20 facts is
  a replay failure. The failure at 15 facts is not: there the teacher is correct and the loss comes later.
- Prediction before the F 6 score: F 6 at 1% also has facts with one group and a 102 ms step, so it should fail the same way.
  This is worse than the prediction of §89 (70%).

## §90. More CA3 groups, so that every fact is a sequence (pre-registered 2026-12-12, before any run)

**Question.** Does the replay carry 10 facts at 1% when each fact has at least 2 CA3 groups? The flag `--n-groups` exists (§15);
no new code. Cell counts stay the same, except CA3 deep 660 → 640, CA1 basket 140 → 160 and OLM 90 → 80 at G 40.
**Pilot** (seed 202, GPU, sleep blocks only, `out/em/p90_pilot.sh F G`): F 10 with G 20 (2 groups per fact, step 51 ms) and
G 40 (4 groups, step 25.5 ms). Baseline: §89 F 10 seed 202 (G 10).
Readout: `analysis/sleep_loo.py`. A value of G goes on if decoding is ≥ 0.80 in CA1 **and** in EC LV (30–50 ms).
If both pass, the smaller G is used. If none passes, stop: F 10 then needs 12%.
**Test, only if the pilot passes.** §89 A again with this G for all F (3, 6, 10), same rules, fresh seeds 2222, 2323, 2424, 2525,
threshold from seed 202. Prediction: G 40 passes the pilot 60%, G 20 35%.

### §90 result (2026-12-12): pilot FAIL, no test run

Decoding of the replayed fact in sleep, F 10, seed 202, chance 0.10 (`analysis/sleep_loo.py`):

| G (groups per fact) | CA3 | CA1 | EC LII | EC LV 30–50 ms |
|---|---|---|---|---|
| 10 (1), §89 | 0.31 | 0.24 | 0.15 | 0.10 |
| 20 (2) | **1.00** | 0.76 | 0.36 | 0.20 |
| 40 (4) | **1.00** | 0.35 | 0.35 | 0.55 |
| 35 (3–4) at 12%, §78 run, ring | 1.00 | 1.00 | 1.00 | 1.00 |

- The rule needs ≥ 0.80 in CA1 and EC LV: neither G passes. The favoured prediction (G 40 passes, 60%) was wrong.
- More groups repair CA3. So the diagnosis of §89 holds for CA3, but it is not the whole cause at 1%.
- The next loss is in CA1 and EC LII. EC LII gives 0.02 spikes per cell per sleep block, against 0.09 in a 3-fact run.
- By the rule, 10 facts at 1% stop here and go to 12%.

## §91. Questions as cues at 12% (DG 1%) (pre-registered 2026-12-12, before any run)

**Question.** Same as §89 A, at the scale where the hippocampus replays 10 facts.
**Config.** §89 A with `--scale 12 --dg-scale 1` (35 CA3 groups, the default). EC LII has 12,005 cells; codes have k = 3,600
(the same 30% as 300 of 1,000), made by `out/em/p91_codes.sh`. Run script `out/em/p91_one.sh F SEED`. Model code unchanged.
**Gate (seed 202, F 10):** decoding in sleep ≥ 0.80 in EC LV. If it fails, stop: codes do not replay at 12%. This can fail:
the §78 run used the ring, and codes of different facts share cells.
**Test.** Seeds 2222, 2323, 2424, 2525; F 10, then 6, then 3; threshold per F from seed 202. Readout and rules as §89 A
(sleep reference primary): mean recall@1 (M − N) ≥ 0.20 and M > N on ≥ 3/4; mean AUC ≥ 0.70 and > 0.5 on ≥ 3/4.
Prediction: gate 75%; recall F 10 55%, F 6 70%, F 3 85%; "do not remember" F 10 35%, F 6 45%, F 3 50%.

## §92. The second loss at 1%: CA3 → CA1 wiring (analysis and pilot, pre-registered 2026-12-12 before the pilot)

**Code.** `grouped_fixed_connect` gives each CA1 cell `k_home = min(0.7 · K, group size)` inputs from its own CA3 group
(K = 500). At 1% a group is smaller than 350 cells, so the 0.7 is never reached. The rest of the 500 comes from other groups.
**Data** (`analysis/own_contrast.py`, seed 202, sleep): spikes per cell in cells of the replayed fact / in the other cells.

| run | own inputs of 500 | drive of one group impulse (w) | CA3 | CA1 | EC LII |
|---|---|---|---|---|---|
| F 3, G 10, 1% (works) | 264 (53%) | 1,394 | 2.40 | 1.74 | 16.4 |
| F 10, G 10, 1% | 264 (53%) | 1,394 | 1.54 | 0.81 | 0.81 |
| F 10, G 20, 1% | 132 (26%) | 697 | 2.15 | **1.25** | 1.97 |
| F 10, G 40, 1% | 66 (13%) | 348 | 2.04 | **1.15** | 1.83 |
| F 10, G 35, 12% ring (works) | 350 (70%) | 2,100 | 4.69 | 3.86 | 32.7 |
| F 20, G 35, 12% ring (fails) | 350 (70%) | 2,100 | 1.26 | 0.84 | 0.61 |

- With G 20 and 40 CA3 has the same contrast as the working 3-fact run, but CA1 loses most of it. EC LII has a high
  threshold: it answers only when the CA1 contrast is large.
- With one group per fact (first impulse only) the fact's own CA1 cells fire less than the others.
**Causal pilot.** Lower the Schaffer in-degree so that the own share is 70% again: G 40 with K 94 (66 own), G 20 with K 188
(132 own). The code scales the weight by 1/K, so the mean drive stays; one group impulse becomes 1,853 w. Same seed, codes,
gate as §90: decoding in sleep ≥ 0.80 in CA1 **and** EC LV (30–50 ms). Script `out/em/p92_pilot.sh F G K`. No code change.
It can fail: the CA3 contrast (about 2) is still half of the 12% value, and fewer, stronger synapses add noise.
Prediction: G 40 / K 94 passes 55%; G 20 / K 188 passes 35% (its second impulse comes at 51 ms, after the learning window).
One seed: a pass is a reason for a test, not a result.

### §89 A result (2026-12-12): 3 facts PASS on both rules; 6 and 10 facts FAIL on both (1%, sleep reference)

Test seeds 1414, 1515, 1616, 1717; threshold from seed 202. Tables: `out/box/p89/score_f{3,6,10}.txt`.

| F | recall@1 M per seed | M | N | M − N | M > N | AUC M per seed | mean AUC | recall / false recall at the threshold |
|---|---|---|---|---|---|---|---|---|
| 3 | 0.78, 0.89, 1.00, 0.89 | **0.89** | 0.28 | **+0.61** | 4/4 | 0.72, 0.75, 0.79, 0.68 | **0.74** | 0.67 / 0.39 |
| 6 | 0.39, 0.17, 0.28, 0.28 | 0.28 | 0.17 | +0.11 | 4/4 | 0.67, 0.65, 0.58, 0.44 | 0.59 | 0.06 / 0.14 |
| 10 | 0.14, 0.18, 0.04, 0.00 | 0.09 | 0.07 | +0.02 | 1/4 | 0.42, 0.46, 0.43, 0.43 | 0.44 | 0.00 / 0.03 |

- **3 facts:** recall works, "do not remember" works by the rule (AUC ≥ 0.70, > 0.5 on 4/4). In use it is weak: at the
  threshold the model still answers 39% of the off-topic questions (11–67% per seed).
- **6 and 10 facts:** both rules fail. Cause: the facts are not replayed in sleep. EC LV decoding in sleep is 0.96–1.00 at F 3
  and 0.15–0.31 at F 6 (chance 0.17). Continued in §90 and §92.
- Wake reference (secondary): F 3 M 0.62, N 0.33.
- Baselines on the 10-fact set (§82): TF-IDF recall@1 0.93, vector search 1.00, off-topic AUC 1.00 for both. The SNN is below both.
- Predictions: F 3 right; F 6 and F 10 recall (70%, 50%) wrong.

## §93. Task 4 step 8a: does a fact select its own CA3 cells without slots? (pre-registered 2026-12-12, before any run)

**Why.** The input has no ring, but the place of a fact in the hippocampus is still assigned: the pattern number sets its CA3
groups, and EC LII labels taken from the codes set the wiring. To remove this, CA3 must select a distinct cell set for each
fact from the input alone. If it does not, there is nothing to replay in sleep.
**Runs.** CPU NEST (Mac), 1%, `out/em/p93_one.sh F SEED`: §89 flags, but every group fraction 0 (Schaffer, CA1 → EC LII,
cortex including EC LV → CA3, mossy fibres, EC LII → CA3) and `--dg-ec-cluster-sigma 0`. Wake blocks only, 8 per fact, text codes.
F 3 and F 10, seeds 202 and 1414. Model code unchanged.
**Readout** (`analysis/ca3_index.py`): leave-one-out decoding in CA3; contrast of the fact's own CA3 set (N/F cells), chosen on
the odd presentations and measured on the even ones. Null: the set of another fact.
**PASS for an F:** on both seeds decoding ≥ 0.80 and contrast ≥ 2.0. 2.0 is the CA3 contrast in sleep of the runs of §92.
F 10 fails and F 3 passes: go on with 3 facts. F 3 fails: stop step 8 with this wiring.
Prediction: F 3 passes 60%, F 10 40%. Decoding alone is likely (the input differs); the contrast can fail, because random
convergent wiring mixes the codes, and codes share about 30% of their cells.

### §92 result, G 40 / K 94 (2026-12-12): gate PASS (one seed)

Sleep decoding, F 10, seed 202: CA3 1.00, **CA1 1.00, EC LII 0.99, EC LV 1.00** (§90, G 40 / K 500: 1.00 / 0.35 / 0.35 / 0.55).
Only the Schaffer in-degree changed, so the low own-group share was the second loss. Both changes are needed: groups (CA3)
and in-degree (CA1). EC LII gives 0.09 spikes per cell, as in the 3-fact runs. Prediction (55%) right. G 20 / K 188 still runs.

**G 20 / K 188 (added 12:11): gate FAIL.** CA3 0.97, CA1 0.96, EC LII 0.90, EC LV 0.25. The in-degree repairs CA1 and EC LII here too,
but EC LV does not decode the fact in 30–50 ms: the second impulse comes at 51 ms, after the window. As predicted (35%).
So the cortex needs a correct impulse inside its learning window; G 40 (step 25.5 ms) gives it.

### §93 result (2026-12-12): F 3 FAIL; step 8 stops with this wiring

| seed | CA3 decoding (chance 0.33) | held-out contrast, own set | set of another fact |
|---|---|---|---|
| 202 | 0.08 | 1.19 | 1.19 |
| 1414 | 0.12 | 1.21 | 1.21 |

- EC LII decodes 1.00. CA3 does not select cells for a fact at all. The F 10 runs were stopped: the rule does not need them.
- **The same holds with slots** (exploratory, §89 F 3 seed 202, wake blocks): CA3 0.00, DG granule cells 0.00, EC LII 1.00.
  So with text codes the hippocampus does not encode the fact in wake. The fact enters CA3 only by the sleep scaffold,
  which is set by the pattern number. "The hippocampus teaches the cortex" holds; "the hippocampus stores the fact" is not shown.
- Cause (offline, `analysis/offline_ec_dg.py`): the signal is there. The same EC LII spikes through random wiring with a
  winner-take-all give decoding 1.00 in DG and CA3, also with private noise of 2 SD. A code cell gives only 0.26 spikes per block,
  so a CA3 cell (12 inputs of weight 1) gets about one weak input spike and fires with the population burst instead.

## §94. Task 4 test at 1% with the repaired replay (pre-registered 2026-12-12, before any run)

**Question.** §89 A with every fact replayed: do 6 and 10 facts pass now? **Change:** `--n-groups 40 --schaffer-k 94` (§92), for all F.
Script `out/em/p94_one.sh F SEED`, GPU, 1%. Calibration seed 202 (threshold), test seeds 2222, 2323, 2424, 2525 (not used at 1%).
Order F 10, 6, 3. Readout and rules as §89 A (sleep reference): mean recall@1 M − N ≥ 0.20 and M > N on ≥ 3/4; mean AUC ≥ 0.70 and
> 0.5 on ≥ 3/4. F 3 must also stay a PASS: the change must not break what works.
Prediction: recall F 10 60%, F 6 70%, F 3 85%; "do not remember" F 10 30%, F 6 40%, F 3 55%. The recall can still fail: 10 codes
share cells, and learning (8 rounds) was set for 3 facts.

## §95. Stronger EC LII → CA3 input in wake (pre-registered 2026-12-12, before any run)

**Why.** §93: the input is too weak, not absent. Runs as §93 (no slot labels, wake only, CPU), but `--ec-ca3-w` 4, 8 and 16 instead of 1.
Sleep scaffold pulses that fire CA3 cells bring about 8 spikes of weight 2.5, so about 20 weight units; one or two EC LII spikes need w ≈ 8–16.
**Calibration:** F 3, seed 202. Rule of §93: CA3 decoding ≥ 0.80 and held-out contrast ≥ 2.0; also the share of active CA3 cells ≤ 0.50
(no runaway). The smallest passing w goes to the test: F 3 on seed 1414, then F 10 on both seeds, same rule.
If no w passes, stop and look at DG. Prediction: some w passes 55%; the common burst can hide the input at every w.

### §95 result (2026-12-12): no weight passes the rule; the input helps but the burst hides it

F 3, seed 202, no slot labels, wake, CA3 counts 0–120 ms (rule: decoding ≥ 0.80, contrast ≥ 2.0):

| w | CA3 decoding | contrast, own set | set of another fact | active cells |
|---|---|---|---|---|
| 1 (§93) | 0.08 | 1.19 | 1.19 | 0.25 |
| 8 | 0.46 | 1.18 | 1.11 | 0.30 |
| 16 | **1.00** | 1.26 | 0.91 | 0.47 |

w 4 (added 12:11): decoding 0.08, contrast 1.17 / 1.19, active 0.27. Verdict: **FAIL by the contrast rule** at every w, so §95 stops.
Exploratory, first 30 ms only (before the population burst of 20–60 ms), own set = 264 cells (10%): at w 16 the own set is
3.33 times more active than the rest, the set of another fact 1.30 times. At w 1 there is almost no such difference (1.73 / 1.54).
So at w 16 the fact does select CA3 cells, in the first 30 ms.

## §96. The early CA3 index on fresh seeds (pre-registered 2026-12-12, before any run)

**Why.** The window and the set size of §95 were chosen after the result on seed 202. This is the test on other seeds.
**Runs.** As §95 with `--ec-ca3-w 16`: F 3 and F 10, seeds 1414 and 2222 (`out/em/p95_one.sh F SEED 16`, Mac, CPU).
**Rule per F, both seeds** (`analysis/ca3_index.py --early`): CA3 decoding in 0–30 ms ≥ 0.80; own-set contrast ≥ 2.0 (held out); and
own contrast ≥ 1.5 × the contrast of another fact's set.
PASS for F 3: write step 8b (sleep replays the set of cells recorded in wake, not an assigned group). F 10 decides the fact count.
FAIL for F 3: stop, and look at the DG path.
Prediction: F 3 80%, F 10 55% (10 codes share more cells, so the sets overlap more).

### §96 result (2026-12-12): F 3 PASS; F 10 passes on the first seed, the second runs

CA3 0–30 ms, own set 264 cells, no slot labels, `--ec-ca3-w 16`:

| F | seed | CA3 decoding | contrast, own set | set of another fact | CA1 decoding, 0–120 ms |
|---|---|---|---|---|---|
| 3 | 1414 | 1.00 | 3.18 | 1.16 | 0.25 |
| 3 | 2222 | 1.00 | 3.03 | 1.09 | 0.25 |
| 10 | 1414 | 1.00 | 2.95 | 1.38 | 0.07 |

So the fact alone selects its CA3 cells. This is the index that sleep can replay (step 8b). CA1 does not carry the fact in wake
(chance 0.33 / 0.10), so the return path CA1 → EC LII cannot be learned in wake yet (step 8c).

## §97. Can CA1 carry the fact without slots? (pilot, pre-registered 2026-12-12, before any run)

**Idea.** An ungrouped CA1 cell takes 500 of 2,640 CA3 cells, so all CA1 cells get almost the same input: about 50 ± 6 inputs from
a fact's 264 cells (13% spread). With 94 inputs it is 9.4 ± 2.9 (31%), with 30 inputs 3.0 ± 1.6 (55%). The code keeps the mean drive
(weight × 1/K). Fewer inputs make CA1 cells differ more between facts.
**Runs.** §96 config plus `--schaffer-k` 94 and 30; F 3, seed 202, Mac (`out/em/p97_one.sh`). K 500 = §95 w 16 (CA1 0.08).
**Gate:** CA1 decoding in wake, 0–120 ms, ≥ 0.80. The largest passing K is confirmed on seeds 1414 and 2222, same rule.
If neither passes, the population burst has to be handled first; no code for step 8b or 8c before that.
Prediction: K 30 passes 55%, K 94 40%. It can fail: the burst drives 93% as many spikes as there are CA1 cells, whatever the fact is.

### §96 result, F 10 (2026-12-12): PASS on both seeds

Seed 2222: CA3 decoding 1.00, contrast 3.19, set of another fact 1.41 (seed 1414: 1.00, 2.95, 1.38). §96 passes for F 3 and F 10.

## §98. Readout for one question at a time, and the "do not remember" signal (step 9; chosen on seed 202, rule written before §94 is scored)

**Problem found.** The readout of §84–§94 subtracts the mean over all probes of the arm. On seed 202 (§89, F 3, arm M) recall@1 is 0.89 with
this batch mean, but 0.33 (chance) when a probe is centred on the sleep templates alone. So the current number needs a batch of questions.
**Proposal.** Subtract a fixed baseline: the mean EC LV response to the off-topic probes of the same arm (a probe never counts in its own
baseline). A live agent can measure this once after the cut. Seed 202: recall@1 0.89.
**Signals for "do not remember"** (`analysis/confidence.py`, seed 202, arm M, AUC): batch gap 0.83 (current), best correlation 0.83, gap with the
fixed baseline 0.79, best correlation with the fixed baseline 0.83, EC LV spike count 0.28. No cortical signal is better than the current one.
Match of the question with the EC LII sleep pattern: 0.94, but 0.84 without learning too, so it measures the input, not the memory.
**Test on §94, seeds 2222 … 2525, per F:**
- the fixed baseline can replace the batch mean if mean recall@1 is at most 0.10 lower and M − N ≥ 0.20, M > N on ≥ 3/4;
- "do not remember" with the best correlation and the fixed baseline works if mean AUC ≥ 0.70 and > 0.5 on ≥ 3/4.
Prediction: the baseline passes for F 3 75%; the signal passes for F 3 55%. No large gain is expected from the readout, so a better
"do not remember" probably needs a change in the model, not in the score.

### §97 result (2026-12-12): gate FAIL (0.79 at K 30; the rule is 0.80)

F 3, seed 202, wake, no slot labels: CA1 decoding 0–120 ms 0.08 (K 500), 0.29 (K 94), **0.79** (K 30, 19 of 24 blocks). In 20–40 and 40–70 ms
K 30 gives 0.96 and 1.00 (exploratory). Fewer inputs help in the predicted way, but the gate is not passed. The threshold is not moved.
CA1 fires more at K 30: 1.74 spikes per cell per block against 0.93 at K 500.

## §99. Can CA1 → EC LII be learned in wake without slots? (offline readout; pre-registered 2026-12-12 before the fresh seeds)

**Why.** CA1 decoding is a proxy. What step 8c needs is a map from CA1 to the fact's code that can be learned in wake.
`analysis/offline_return_path.py`: real wake spikes, 50 random CA1 inputs per EC LII cell, covariance weights from the odd presentations,
tested on the even ones. Accuracy = share of test blocks in which the recalled EC LII pattern matches the right code best.
Seed 202 (exploratory, 12 test blocks): K 500 0.25, K 94 0.33, **K 30 0.83**; shuffled facts 0.33; chance 0.33.
**This is a new test after a failed gate, chosen because K 30 looked good.** So only fresh seeds count.
**Runs.** `out/em/p97_one.sh F SEED 30`, F 3 and F 10, seeds 1414 and 2222, Mac.
**PASS F 3:** accuracy ≥ 0.70 on both seeds and at least 0.30 above the shuffled weights. **PASS F 10:** accuracy ≥ 0.50 on both seeds and
at least 0.30 above shuffled. CA1 decoding is reported next to it.
F 3 passes: write the code for steps 8b and 8c. F 3 fails: stop step 8 and report that the slot-free path is open at CA1.
Prediction: F 3 60%, F 10 40% (12 test blocks at F 3, so one seed can miss by chance).

### §99 result, F 3 (2026-12-12): FAIL (1 of 2 seeds); step 8 stops here

| seed | path accuracy (rule ≥ 0.70) | shuffled | CA1 decoding |
|---|---|---|---|
| 1414 | 0.83 | 0.08 | 0.92 |
| 2222 | **0.42** | 0.50 | 0.58 |

- Without slots a fact selects its CA3 cells (§96, all seeds), but CA1 passes it on only in some networks. So no code for steps 8b and 8c.
- Open point: CA1. The population burst at 20–70 ms drives most CA1 cells whatever the fact is (§97).
- F 10 runs go on to the end (40 test blocks per seed, more exact than 12), but they do not change this verdict.
- Prediction (60%) wrong.

### §99, F 10 (2026-12-12): FAIL, descriptive

Path accuracy 0.28 (seed 1414, shuffled 0.23) and 0.30 (2222, shuffled 0.05); rule ≥ 0.50. CA1 decoding 0.40 and 0.66. The F 3 verdict stays.

### §91, calibration seed 202, F 10 at 12% (DG 1%) (2026-12-12): gate PASS

- Decoding in sleep: CA3 0.97, CA1 0.99, EC LII 0.99, **EC LV 1.00** (gate ≥ 0.80).
- Questions after the cut: **recall@1 M 0.79, N 0.00** (28 questions, chance 0.10); AUC question against off-topic 0.88 (N 0.38). Threshold 0.0200.
- With the fixed baseline of §98 (one question at a time): recall 0.79, AUC of the best correlation 0.91.
- This is the calibration seed, not the test. The test runs on 2222, 2323, 2424, 2525 (`out/em/box_queue91.sh`, 2 at a time).

### §94, interim (2026-12-12): F 10 at 1% with the repaired replay, 2 of 5 seeds

| seed | EC LV decoding in sleep | recall@1 M / N | AUC M | mean of the 2–3 questions of a fact, M |
|---|---|---|---|---|
| 202 (calibration) | 0.96 | 0.21 / 0.07 | 0.53 | 0.40 |
| 2222 | 0.97 | 0.46 / 0.07 | 0.65 | 0.70 |

- Replay is repaired, and recall rises from 0.09 (§89) but stays far below 12%.
- Exploratory cause (`analysis/diag_p89.py`, `probe_average.py`): the learned weights are right. The mean wake pattern of a fact through the weights
  points to the right fact in 1.00 of cases; a single question in 0.64–0.71 (12%: 0.96). An answer has about 500 EC LV spikes at 1% and 6,000 at 12%.
  So the third loss at 1% is the noise of one short presentation in a small network, not the memory.

### §89 B, amendment (2026-12-12 13:50, before any run of part B is scored): CPU instead of GPU

The GPU goes to §91. The first 4 GPU runs of part B were stopped unfinished and are not used. Both arms, all 8 seeds run on the Mac with
CPU NEST (`out/em/p89b_mac.sh ARM SEED`, files `p89bc_*`), so the comparison does not mix backends. Flags, seeds and rule stay.

### LLM v2 readout moved to the sleep reference (2026-12-12, after the §89 A pass at 3 facts)

`cortex_table` (`llm/backends/tinyhippo.py`) now takes the template from the sleep blocks. No change to the run or the model.
Saved run of §78 (3 facts, seed 202, 1% CPU): mean diagonal 0.72 → **0.94** (1.00 / 0.83 / 1.00). Same data, one seed: a check, not a test.
`tests/test_tinyhippo.py`: 6 pass. Still open in v2: the text picks the slot (TF-IDF); the question code is not fed to the model there.

### §94, interim (2026-12-12 15:50): F 10 at 1%, 3 of 4 test seeds

| seed | recall@1 M / N | recall with the fixed baseline (§98), M | AUC M |
|---|---|---|---|
| 2222 | 0.46 / 0.07 | 0.46 | 0.65 |
| 2323 | 0.25 / 0.11 | 0.25 | 0.36 |
| 2424 | 0.39 / 0.11 | 0.46 | 0.40 |

M − N so far +0.27, positive 3/3. "Do not remember" at F 10 is already FAIL: the mean AUC cannot reach 0.70 (at most 0.60).
EC LV decoding in sleep 0.90–0.97, so the replay repair of §92 holds on fresh seeds. The recall verdict waits for seed 2525.

### Preparation of plan task 5.1 (recall against the amount of sleep), offline, 2026-12-12

`analysis/sleep_dose_offline.py`: real question spikes through the weights saved after r rounds of sleep (linear, upper estimate).

| run | 0 | 1 | 2 | 4 | 8 rounds |
|---|---|---|---|---|---|
| F 3, 1%, 1414 / 1515 | 0.33 / 0.33 | 0.67 / 0.89 | 0.78 / 0.89 | 0.89 / 0.89 | 0.89 / 0.89 |
| F 10, 1%, 2222 / 2424 | 0.11 / 0.11 | 0.11 / 0.50 | 0.14 / 0.54 | 0.46 / 0.54 | 0.61 / 0.61 |

3 facts are learned after 1–2 rounds, so a dose curve there would show little. 10 facts still gain at 8 rounds. So task 5.1 has to use 10 facts.
The weights are saved per epoch, so one run could test several doses as post-cut arms. This needs a small opt-in change; not written yet.

## Script outputs and how to read them (2026-12-12, §89–§99)

The text output of the scorers is in `docs/results/outputs/` (one file per test, from §80 on). The h5 files and simulation logs stay
outside git (`out/`, size). Each block below is the script output, then the reading. Arms: M = learned weights, N = no learning.

### §89 A, 3 facts, 1% (`s89a_f3.txt`)
```
p89_f3_s1414.h5 M: recall@1 0.78 (9 probes), confidence AUC question vs off-topic 0.72 (gap 0.100 / 0.071), EC LV 8.1 Hz, thr 0.0732: recall 0.67, false recall 0.67
p89_f3_s1414.h5 N: recall@1 0.22 (9 probes), confidence AUC question vs off-topic 0.68 (gap 0.065 / 0.036), EC LV 7.7 Hz, thr 0.0732: recall 0.11, false recall 0.00
p89_f3_s1515.h5 M: recall@1 0.89 (9 probes), confidence AUC question vs off-topic 0.75 (gap 0.116 / 0.062), EC LV 8.1 Hz, thr 0.0732: recall 0.78, false recall 0.44
p89_f3_s1515.h5 N: recall@1 0.22 (9 probes), confidence AUC question vs off-topic 0.43 (gap 0.040 / 0.044), EC LV 7.9 Hz, thr 0.0732: recall 0.11, false recall 0.11
p89_f3_s1616.h5 M: recall@1 1.00 (9 probes), confidence AUC question vs off-topic 0.79 (gap 0.101 / 0.055), EC LV 7.9 Hz, thr 0.0732: recall 0.67, false recall 0.33
p89_f3_s1616.h5 N: recall@1 0.33 (9 probes), confidence AUC question vs off-topic 0.37 (gap 0.054 / 0.074), EC LV 7.6 Hz, thr 0.0732: recall 0.11, false recall 0.44
p89_f3_s1717.h5 M: recall@1 0.89 (9 probes), confidence AUC question vs off-topic 0.68 (gap 0.128 / 0.036), EC LV 6.0 Hz, thr 0.0732: recall 0.56, false recall 0.11
p89_f3_s1717.h5 N: recall@1 0.33 (9 probes), confidence AUC question vs off-topic 0.44 (gap 0.056 / 0.054), EC LV 6.1 Hz, thr 0.0732: recall 0.22, false recall 0.33
```

**Reading.** M is right in 78–100% of the questions, N in 22–33% (chance 33%), on every seed. So the answer comes from what the synapses learned
in sleep. "gap" is the confidence: higher for questions about stored facts than for off-topic ones (AUC 0.68–0.79), but the two overlap,
so at the threshold 11–67% of the off-topic questions still get an answer.

### §89 A, 10 facts, 1% (`s89a_f10.txt`)
```
p89_f10_s1414.h5 M: recall@1 0.14 (28 probes), confidence AUC question vs off-topic 0.42 (gap 0.027 / 0.034), EC LV 7.7 Hz, thr 0.083: recall 0.00, false recall 0.05
p89_f10_s1414.h5 N: recall@1 0.14 (28 probes), confidence AUC question vs off-topic 0.32 (gap 0.023 / 0.035), EC LV 7.9 Hz, thr 0.083: recall 0.00, false recall 0.05
p89_f10_s1515.h5 M: recall@1 0.18 (28 probes), confidence AUC question vs off-topic 0.46 (gap 0.020 / 0.025), EC LV 8.1 Hz, thr 0.083: recall 0.00, false recall 0.00
p89_f10_s1515.h5 N: recall@1 0.07 (28 probes), confidence AUC question vs off-topic 0.51 (gap 0.026 / 0.030), EC LV 8.0 Hz, thr 0.083: recall 0.00, false recall 0.10
p89_f10_s1616.h5 M: recall@1 0.04 (28 probes), confidence AUC question vs off-topic 0.43 (gap 0.020 / 0.023), EC LV 7.9 Hz, thr 0.083: recall 0.00, false recall 0.00
p89_f10_s1616.h5 N: recall@1 0.04 (28 probes), confidence AUC question vs off-topic 0.45 (gap 0.026 / 0.024), EC LV 7.9 Hz, thr 0.083: recall 0.00, false recall 0.00
p89_f10_s1717.h5 M: recall@1 0.00 (28 probes), confidence AUC question vs off-topic 0.43 (gap 0.021 / 0.025), EC LV 6.1 Hz, thr 0.083: recall 0.00, false recall 0.05
p89_f10_s1717.h5 N: recall@1 0.04 (28 probes), confidence AUC question vs off-topic 0.43 (gap 0.030 / 0.029), EC LV 6.2 Hz, thr 0.083: recall 0.00, false recall 0.00
```

**Reading.** M and N are the same and near chance (10%). Nothing was learned that a question can use.

### §90, §92: where the fact is lost in sleep, 10 facts (`s90_s92_sleep_decoding.txt`)
```
p89_f10_s202.h5  F 10  G 10  chance 0.10 | CA3 0.31 (0.26 sp/cell) | CA1 0.24 (0.65 sp/cell) | EC LII 0.15 (0.02 sp/cell) | EC LV 0.10 (0.21 sp/cell)
p90_f10_g20_s202.h5  F 10  G 20  chance 0.10 | CA3 1.00 (0.29 sp/cell) | CA1 0.76 (0.69 sp/cell) | EC LII 0.36 (0.02 sp/cell) | EC LV 0.20 (0.25 sp/cell)
p90_f10_g40_s202.h5  F 10  G 40  chance 0.10 | CA3 1.00 (0.27 sp/cell) | CA1 0.35 (0.63 sp/cell) | EC LII 0.35 (0.02 sp/cell) | EC LV 0.55 (0.20 sp/cell)
p92_f10_g20_k188_s202.h5  F 10  G 20  chance 0.10 | CA3 0.97 (0.35 sp/cell) | CA1 0.96 (0.88 sp/cell) | EC LII 0.90 (0.07 sp/cell) | EC LV 0.25 (0.33 sp/cell)
p92_f10_g40_k94_s202.h5  F 10  G 40  chance 0.10 | CA3 1.00 (0.33 sp/cell) | CA1 1.00 (0.91 sp/cell) | EC LII 0.99 (0.09 sp/cell) | EC LV 1.00 (0.34 sp/cell)
```

**Reading.** The numbers are the share of sleep blocks in which the activity of a stage shows the right fact. Line 1: lost in CA3.
Lines 2–3 (more groups): CA3 repaired, lost in CA1. Line 4 (fewer CA1 inputs, 2 groups per fact): lost only in EC LV, because the second impulse is late.
Line 5 (fewer inputs, 4 groups per fact): no loss in any stage. One seed; §94 repeats it on other seeds.

### §91, 12% (DG 1%), 10 facts, calibration seed (`s91_f10_calibration.txt`)
```
p91_f10_s202.h5  F 10  G 35  chance 0.10 | CA3 0.97 (0.33 sp/cell) | CA1 0.99 (0.95 sp/cell) | EC LII 0.99 (0.10 sp/cell) | EC LV 1.00 (0.25 sp/cell)
p91_f10_s202.h5 M: recall@1 0.79 (28 probes), confidence AUC question vs off-topic 0.88 (gap 0.038 / 0.005), EC LV 7.0 Hz, best threshold 0.0200
p91_f10_s202.h5 N: recall@1 0.00 (28 probes), confidence AUC question vs off-topic 0.38 (gap 0.007 / 0.009), EC LV 7.2 Hz, best threshold 0.0199
p91_f10_s202.h5 M: recall@1 batch 0.79 single 0.11 fixed 0.79 | AUC gap_batch 0.88, gap 0.49, best 0.43, best_batch 0.93, gap_fix 0.86, best_fix 0.91, rate 0.60, in_best 0.77
p91_f10_s202.h5 N: recall@1 batch 0.00 single 0.11 fixed 0.00 | AUC gap_batch 0.38, gap 0.45, best 0.63, best_batch 0.49, gap_fix 0.31, best_fix 0.46, rate 0.51, in_best 0.73
```

**Reading.** Replay is complete in every stage. M answers 79% of 28 questions, N none. "batch" needs a set of questions, "single" uses the sleep
templates alone and fails (0.11), "fixed" subtracts the mean response to off-topic questions and keeps 0.79. Calibration seed, so not a test result.

### §94, 1%, 10 facts, repaired replay, 202 = calibration (`s94_f10_interim.txt`, seed 2525 still runs)
```
p94_f10_s202.h5 M: recall@1 0.21 (28 probes), confidence AUC question vs off-topic 0.53 (gap 0.029 / 0.028), EC LV 7.0 Hz, thr 0.1018: recall 0.00, false recall 0.00
p94_f10_s202.h5 N: recall@1 0.07 (28 probes), confidence AUC question vs off-topic 0.53 (gap 0.023 / 0.020), EC LV 7.0 Hz, thr 0.1018: recall 0.00, false recall 0.00
p94_f10_s2222.h5 M: recall@1 0.46 (28 probes), confidence AUC question vs off-topic 0.65 (gap 0.036 / 0.022), EC LV 7.2 Hz, thr 0.1018: recall 0.00, false recall 0.00
p94_f10_s2222.h5 N: recall@1 0.07 (28 probes), confidence AUC question vs off-topic 0.55 (gap 0.022 / 0.015), EC LV 7.1 Hz, thr 0.1018: recall 0.00, false recall 0.00
p94_f10_s2323.h5 M: recall@1 0.25 (28 probes), confidence AUC question vs off-topic 0.36 (gap 0.027 / 0.038), EC LV 6.1 Hz, thr 0.1018: recall 0.00, false recall 0.00
p94_f10_s2323.h5 N: recall@1 0.11 (28 probes), confidence AUC question vs off-topic 0.42 (gap 0.025 / 0.025), EC LV 5.9 Hz, thr 0.1018: recall 0.00, false recall 0.00
p94_f10_s2424.h5 M: recall@1 0.39 (28 probes), confidence AUC question vs off-topic 0.40 (gap 0.025 / 0.033), EC LV 6.9 Hz, thr 0.1018: recall 0.04, false recall 0.00
p94_f10_s2424.h5 N: recall@1 0.11 (28 probes), confidence AUC question vs off-topic 0.50 (gap 0.024 / 0.027), EC LV 6.6 Hz, thr 0.1018: recall 0.00, false recall 0.00
```

**Reading.** M is above N on every seed, so the repair helps the answers too. The level (21–46%) is far below 12% with the same replay quality.
AUC is near 0.5 on most seeds: at 1% the model cannot tell a known question from an off-topic one with 10 facts.

### §93, §95, §96: does a fact choose its own CA3 cells without slots? (`s93_s95_s96_ca3_index.txt`)
```
# ca3_index.py, 0-120 ms
p93_f3_s202.h5  F 3 chance 0.33 | wake LOO ec_lii 1.00, ca3_sup 0.08, ca1_pyr 0.33 | CA3 0.25 sp/cell, active 0.25 | held-out contrast own set 1.19 (min 1.16), set of another fact 1.19
p93_f3_s1414.h5  F 3 chance 0.33 | wake LOO ec_lii 1.00, ca3_sup 0.12, ca1_pyr 0.04 | CA3 0.26 sp/cell, active 0.26 | held-out contrast own set 1.21 (min 1.15), set of another fact 1.21
p95_f3_w4_s202.h5  F 3 chance 0.33 | wake LOO ec_lii 1.00, ca3_sup 0.08, ca1_pyr 0.29 | CA3 0.27 sp/cell, active 0.27 | held-out contrast own set 1.17 (min 1.12), set of another fact 1.19
p95_f3_w8_s202.h5  F 3 chance 0.33 | wake LOO ec_lii 1.00, ca3_sup 0.46, ca1_pyr 0.21 | CA3 0.30 sp/cell, active 0.30 | held-out contrast own set 1.18 (min 1.14), set of another fact 1.11
p95_f3_w16_s202.h5  F 3 chance 0.33 | wake LOO ec_lii 1.00, ca3_sup 1.00, ca1_pyr 0.08 | CA3 0.48 sp/cell, active 0.47 | held-out contrast own set 1.26 (min 1.19), set of another fact 0.91
# ca3_index.py --early, 0-30 ms
p93_f3_s202.h5  F 3 chance 0.33 | wake LOO ec_lii 1.00, ca3_sup 0.29, ca1_pyr 0.33 | CA3 0.02 sp/cell, active 0.02 | held-out contrast own set 1.73 (min 1.53), set of another fact 1.54
p95_f3_w8_s202.h5  F 3 chance 0.33 | wake LOO ec_lii 1.00, ca3_sup 0.79, ca1_pyr 0.21 | CA3 0.03 sp/cell, active 0.03 | held-out contrast own set 2.42 (min 2.12), set of another fact 1.74
p95_f3_w16_s202.h5  F 3 chance 0.33 | wake LOO ec_lii 1.00, ca3_sup 1.00, ca1_pyr 0.08 | CA3 0.11 sp/cell, active 0.11 | held-out contrast own set 3.33 (min 2.81), set of another fact 1.30
p95_f3_w16_s1414.h5  F 3 chance 0.33 | wake LOO ec_lii 1.00, ca3_sup 1.00, ca1_pyr 0.25 | CA3 0.14 sp/cell, active 0.14 | held-out contrast own set 3.18 (min 2.67), set of another fact 1.16
p95_f3_w16_s2222.h5  F 3 chance 0.33 | wake LOO ec_lii 1.00, ca3_sup 1.00, ca1_pyr 0.25 | CA3 0.12 sp/cell, active 0.12 | held-out contrast own set 3.03 (min 2.98), set of another fact 1.09
p95_f10_w16_s1414.h5  F 10 chance 0.10 | wake LOO ec_lii 1.00, ca3_sup 1.00, ca1_pyr 0.07 | CA3 0.14 sp/cell, active 0.14 | held-out contrast own set 2.95 (min 2.43), set of another fact 1.38
p95_f10_w16_s2222.h5  F 10 chance 0.10 | wake LOO ec_lii 1.00, ca3_sup 1.00, ca1_pyr 0.15 | CA3 0.12 sp/cell, active 0.12 | held-out contrast own set 3.19 (min 2.35), set of another fact 1.41
```

**Reading.** "held-out contrast own set" = how much more active the fact's cells are than the rest, on blocks not used to choose them; "set of another fact"
is the control. Weak input (p93): both are equal, so there is no choice. Input 16 (p95 w16) in the first 30 ms: 3 against 1.1–1.4, so the fact chooses
its cells. Over 120 ms the population burst hides this.

### §97, §99: can CA1 carry the fact without slots? (`s97_s99_ca1_path.txt`)
```
# ca3_index.py
p97_f3_k94_s202.h5  F 3 chance 0.33 | wake LOO ec_lii 1.00, ca3_sup 1.00, ca1_pyr 0.29 | CA3 0.51 sp/cell, active 0.50 | held-out contrast own set 1.26 (min 1.24), set of another fact 0.92
p97_f3_k30_s202.h5  F 3 chance 0.33 | wake LOO ec_lii 1.00, ca3_sup 1.00, ca1_pyr 0.79 | CA3 0.56 sp/cell, active 0.54 | held-out contrast own set 1.20 (min 1.16), set of another fact 0.92
p97_f3_k30_s1414.h5  F 3 chance 0.33 | wake LOO ec_lii 1.00, ca3_sup 1.00, ca1_pyr 0.92 | CA3 0.56 sp/cell, active 0.55 | held-out contrast own set 1.24 (min 1.18), set of another fact 0.91
p97_f3_k30_s2222.h5  F 3 chance 0.33 | wake LOO ec_lii 1.00, ca3_sup 1.00, ca1_pyr 0.58 | CA3 0.50 sp/cell, active 0.49 | held-out contrast own set 1.34 (min 1.31), set of another fact 0.90
p97_f10_k30_s1414.h5  F 10 chance 0.10 | wake LOO ec_lii 1.00, ca3_sup 1.00, ca1_pyr 0.40 | CA3 0.58 sp/cell, active 0.56 | held-out contrast own set 1.23 (min 1.10), set of another fact 0.92
p97_f10_k30_s2222.h5  F 10 chance 0.10 | wake LOO ec_lii 1.00, ca3_sup 1.00, ca1_pyr 0.66 | CA3 0.52 sp/cell, active 0.51 | held-out contrast own set 1.29 (min 1.23), set of another fact 0.94
# offline_return_path.py
p95_f3_w16_s202.h5 F 3: enrichment of the own code 1.41 (shuffled 1.52, best possible 3.33), accuracy 0.25 (shuffled 0.33, chance 0.33)
p97_f3_k94_s202.h5 F 3: enrichment of the own code 1.64 (shuffled 1.63, best possible 3.33), accuracy 0.33 (shuffled 0.33, chance 0.33)
p97_f3_k30_s202.h5 F 3: enrichment of the own code 1.66 (shuffled 1.49, best possible 3.33), accuracy 0.83 (shuffled 0.33, chance 0.33)
p97_f3_k30_s1414.h5 F 3: enrichment of the own code 1.73 (shuffled 1.35, best possible 3.33), accuracy 0.83 (shuffled 0.08, chance 0.33)
p97_f3_k30_s2222.h5 F 3: enrichment of the own code 1.75 (shuffled 1.62, best possible 3.33), accuracy 0.42 (shuffled 0.50, chance 0.33)
p97_f10_k30_s1414.h5 F 10: enrichment of the own code 1.33 (shuffled 1.29, best possible 3.33), accuracy 0.28 (shuffled 0.23, chance 0.10)
p97_f10_k30_s2222.h5 F 10: enrichment of the own code 1.29 (shuffled 1.14, best possible 3.33), accuracy 0.30 (shuffled 0.05, chance 0.10)
```

**Reading.** "accuracy" = how often CA1 activity recalls the right code through weights learned in wake; "shuffled" = the same with mixed facts.
K 30 works on seeds 202 and 1414 (0.83) and fails on 2222 (0.42, below its own shuffle). With 10 facts it is 0.28–0.30. So CA1 is the open problem.

### §91, interim (2026-12-12 17:10): F 10 at 12% (DG 1%), 2 of 4 test seeds (`s91_f10_interim.txt`)

```
p91_f10_s2222.h5  F 10  G 35  chance 0.10 | CA3 1.00 (0.35 sp/cell) | CA1 1.00 (1.00 sp/cell) | EC LII 1.00 (0.11 sp/cell) | EC LV 1.00 (0.24 sp/cell)
p91_f10_s2323.h5  F 10  G 35  chance 0.10 | CA3 1.00 (0.35 sp/cell) | CA1 1.00 (0.97 sp/cell) | EC LII 1.00 (0.11 sp/cell) | EC LV 1.00 (0.23 sp/cell)
p91_f10_s2222.h5 M: recall@1 0.93 (28 probes), confidence AUC question vs off-topic 0.94 (gap 0.045 / 0.008), EC LV 6.7 Hz, thr 0.02: recall 0.75, false recall 0.05
p91_f10_s2222.h5 N: recall@1 0.11 (28 probes), confidence AUC question vs off-topic 0.39 (gap 0.006 / 0.009), EC LV 6.8 Hz, thr 0.02: recall 0.00, false recall 0.00
p91_f10_s2323.h5 M: recall@1 0.96 (28 probes), confidence AUC question vs off-topic 0.95 (gap 0.043 / 0.008), EC LV 7.0 Hz, thr 0.02: recall 0.86, false recall 0.15
p91_f10_s2323.h5 N: recall@1 0.07 (28 probes), confidence AUC question vs off-topic 0.37 (gap 0.005 / 0.008), EC LV 7.2 Hz, thr 0.02: recall 0.00, false recall 0.00
p91_f10_s2222.h5 M: recall@1 batch 0.93 single 0.07 fixed 0.93 | AUC gap_batch 0.94, gap 0.39, best 0.45, best_batch 0.97, gap_fix 0.91, best_fix 0.96, rate 0.44, in_best 0.76
p91_f10_s2222.h5 N: recall@1 batch 0.11 single 0.07 fixed 0.11 | AUC gap_batch 0.39, gap 0.55, best 0.61, best_batch 0.40, gap_fix 0.34, best_fix 0.38, rate 0.42, in_best 0.77
p91_f10_s2323.h5 M: recall@1 batch 0.96 single 0.21 fixed 0.96 | AUC gap_batch 0.95, gap 0.44, best 0.52, best_batch 0.99, gap_fix 0.91, best_fix 0.98, rate 0.73, in_best 0.89
p91_f10_s2323.h5 N: recall@1 batch 0.07 single 0.07 fixed 0.00 | AUC gap_batch 0.37, gap 0.56, best 0.56, best_batch 0.42, gap_fix 0.38, best_fix 0.41, rate 0.71, in_best 0.91
```

**Reading.** Both fresh seeds are above the calibration seed: recall@1 0.93 and 0.96 with learning, 0.11 and 0.07 without (chance 0.10).
Question against off-topic: AUC 0.94 and 0.95 (N 0.39 and 0.37). With the threshold fixed on seed 202 (0.0200) the model answers 75% and 86%
of the questions correctly and gives an answer to 5% and 15% of the off-topic questions. The fixed baseline of §98 gives the same recall (0.93, 0.96).
The verdict waits for seeds 2424 and 2525 (rule: M > N on ≥ 3/4, mean M − N ≥ 0.20, mean AUC ≥ 0.70).

### §94 and §98, result for F 10 at 1% (2026-12-12 18:10), 4 test seeds (`s94_f10.txt`)

| seed | EC LV decoding in sleep | recall@1 M / N | fixed baseline (§98) M / N | AUC M (batch gap) | AUC M (§98 signal `best_fix`) |
|---|---|---|---|---|---|
| 2222 | 0.97 | 0.46 / 0.07 | 0.46 / 0.04 | 0.65 | 0.66 |
| 2323 | 0.97 | 0.25 / 0.11 | 0.25 / 0.18 | 0.36 | 0.47 |
| 2424 | 0.90 | 0.39 / 0.11 | 0.46 / 0.07 | 0.40 | 0.46 |
| 2525 | 0.96 | 0.43 / 0.14 | 0.39 / 0.21 | 0.60 | 0.68 |
| mean | 0.95 | 0.38 / 0.11 | 0.39 / 0.13 | 0.50 | 0.57 |

**Verdicts.**
- §94 recall, F 10: **PASS** (mean M − N +0.27, M > N on 4/4). §89 A without the repaired replay failed here (0.09 / 0.07, other seeds).
- §94 "do not remember", F 10: **FAIL** (mean AUC 0.50, above 0.5 on 2/4).
- §98 fixed baseline, F 10: **PASS** (mean recall 0.39 against 0.38, M − N +0.27, 4/4). One question at a time is enough after one calibration.
- §98 signal `best_fix`, F 10: **FAIL** (mean AUC 0.57, 2/4).

**Reading.** PASS means "better than without learning", not "usable": 38% correct answers at 1%, against 93–96% on the two §91 test seeds scored
so far at 12%. The threshold of seed 202 (0.1018) is so high that the model at 1% almost never answers (recall 0.00–0.04).

F 6, calibration seed 202: recall 0.50 / 0.39, AUC 0.62, threshold **0.0940**. The test seeds of F 6 run now.

## §100. Recall against the amount of sleep (plan task 5.1; pre-registered 2026-12-12 18:30, before any run)

**Question.** Does the cortex answer better after more sleep? Zero sleep gives zero recall by construction (the path learns only in sleep), so
the test compares amounts of sleep: 1, 2, 4 and 8 rounds. One round = every fact replayed once.

**Offline check first** (`analysis/sleep_dose_replay.py`, `s100_offline_dose.txt`). The covariance rule is replayed on the saved sleep spikes;
the final weights match the saved ones exactly (max difference 0.0000). Recall of the question spikes through the weights after r rounds, linear, no spiking cortex:

| run, 10 facts | 0 | 1 | 2 | 4 | 8 rounds |
|---|---|---|---|---|---|
| 12% (DG 1%), 202 / 2222 / 2323 | 0.11 / 0.11 / 0.11 | 0.71 / 0.71 / 0.86 | 0.82 / 0.89 / 1.00 | 0.89 / 0.89 / 0.96 | 0.93 / 0.96 / 1.00 |
| 1%, 2222 / 2525 | 0.11 / 0.11 | 0.11 / 0.18 | 0.14 / 0.25 | 0.46 / 0.50 | 0.61 / 0.57 |

The linear estimate at 12% is near its ceiling after 2 rounds. The weight change after 1 round is about a quarter of the change after 8, and the
spiking cortex adds noise, so the real curve can be steeper. The offline numbers do not decide the result.

**Config.** §91 F 10 (12%, DG 1%), without wake blocks before the cut. Arms after the cut, on the same network and the same 48 probes:
D1, D2, D4 (weights after 1, 2, 4 rounds), M (8 rounds), N (no learning). New opt-in arm `Dr` of `--post-lesion-arms`.
Fresh seeds 2626, 2727, 2828, 2929. Script `out/em/p100_one.sh SEED`. Starts after the §91 queue and the S0 check of the new code.

**Rule.** PASS: mean recall@1 M − D1 ≥ 0.15 and M > D1 on ≥ 3/4 seeds. Readout as §91 (sleep templates of all 8 rounds, for every arm).
Reported without a rule: the full curve, D1 − N, AUC per arm.
**Limit of the claim.** A PASS shows that more replay gives better recall. It does not show that sleep is better than the same number of wake repeats.
Prediction: D1 0.45, D2 0.70, D4 0.85, M 0.92; PASS 80%.

### §100, amendment (2026-12-12 19:20, before any run): the wake blocks stay

The cut directly after the last sleep block stops the run: `--sleep-ca1-ec-gain` restores the CA1 → EC LII build weights in that block, after the cut
has set them to 0, and its check fails (seen in a 21-block trial at 1%). The check works as intended: without it the cut would be undone.
So the blocks between sleep and the cut stay as in §91 (80 sleep, cut at 120). Arms, seeds and the rule do not change.

### §5.2 / §5.3 of the plan, offline check (2026-12-12, `analysis/forget_offline.py`, `s101_offline_forget.txt`)

Recorded sleep events of three 12% runs (DG 1%, 10 facts), put in a new order, through the learning rule. Linear, no spiking cortex, so an upper estimate.

| recall of facts A | after night 1 | night 2 without A | without A, B 4 times over | night 2 with A |
|---|---|---|---|---|
| 202 / 2222 / 2323 | 0.93 / 0.98 / 1.00 | 0.88 / 0.85 / 0.95 | 0.69 / 0.64 / 0.78 | 0.93 / 1.00 / 1.00 |

Facts that are not replayed lose recall, replayed ones keep it. With an equal night 2 the loss is small (0.05–0.13); with 4 times more new events it is
0.22–0.34. So the 5.2 test needs a strong night 2. Similar facts: the set of 10 holds one close pair (7 and 9, code overlap 0.74, others ≤ 0.43), 4 questions
per run. The cortex mixes them up (own fact 7 of 12, partner 4), a search on the codes gets 12 of 12. One pair is too few for test 5.3: it needs a fact set with more pairs.

## §101. NEST GPU speed: the time went into unused generators (2026-12-12)

**Why.** A block took the same time at 1% and 12%, and published networks of this size run near real time on an older GPU, while this model was about 34 times
slower than real time. So §78 ("the 25 ms per 1 ms is the model's own network load") had to be checked again.

**Measured** (`gpu_spike/prof_gpu.py`, 1%, own other runs paused for the solo rows; `s101_gpu_speed.txt`):

| state of the GPU | wall ms per model ms |
|---|---|
| 5 processes at once | 87–93 |
| one process | 18–25 |
| one process, all generators at 0 Hz and all cells silent | 14–24 |
| **one process, `TINYHIPPO_GPU_CUE_SLOTS=0`** | **4.3–4.6** |

**Reading.**
- The time does not depend on spikes. **The §78 conclusion is wrong** for 1%: it is a fixed cost per step, not network load.
- The backend makes 3 spare cue generators per population (51 NEST GPU node groups). NEST GPU starts separate kernels for each group in every 0.1 ms step.
  They have weight 0 and serve only cues that are created during a run (`--cortical-recall`, G2). The runs of §67–§100 do not use them; a run that needs one stops with an error.
- Processes that share the GPU wait for each other in every step. Four at once finish about the same work per hour as one after another.

**Same result?** 1%, seed 202, 21 blocks with learning, the cut and 4 arms, 3 spare generators against 0: **every spike of all 15 recorded populations and all learned weights are
identical.** Simulation time 85 s without; the run with them took 468 s, part of it with the GPU shared, so the ratio of 3–5 comes from the table, not from this pair.
**12%:** two runs at once now take 21 s per block each, against 50 s each before (then with two 1% runs beside them).
**Correction (§102):** "same result" was checked only at 1%. At 12% every run with this setting stopped at the end of sleep: the setting moved the NEST GPU block bug
onto CA1 → EC LII. The setting is right, but it had to be tested at 12% before the queue used it. The restarted runs gave no results.
**Change:** run scripts set `TINYHIPPO_GPU_CUE_SLOTS=0`. Model code and backend code are unchanged. The unfinished runs of §91 (F 10, 2424 and 2525) and §94 (F 6, 2323 and 2424)
were stopped and started again from block 0 with this setting (`out/em/box_queue_fast.sh`), same flags and seeds.
**Open:** a profile at 12%, where the rest of the time is not explained yet.

## §102. The NEST GPU block bug, what it did to the 12% runs, and a shorter way to run a test (2026-12-12)

**What happened.** All §91 runs with 0 spare generators stopped at the end of sleep: `connection map: host and GPU connections differ`.
**Cause** (found in the NEST GPU source). Connections are stored in blocks of 2^24 = 16,777,216. When one `Connect` call continues in the next block, that part gets
its weights and delays from the start of the arrays. Sources and targets are right, no error is raised. This is the §79 bug; §79 saw only the delays.
**Fix.** The library on the GPU box is rebuilt with the fix (fork `nest-gpu`, branch `tinyhippo`, commit `acffc8e`); checked there at 12%: all 58,010,250 connections
match in source, target, weight and delay. Also `simbackend_nestgpu.py` now ends every `Connect` call where a block ends, so the result no longer depends on the library version.
The host crash on the same day had another cause (a fault of one CPU core).

**Damage to the finished 12% runs** (`gpu_spike/block_bug_damage.py`, host only, §91 F 10, seed 2222, 3 spare generators; `s102_block_bug_damage.txt`).
The bug is applied to the host list of connections. Check of the method: it predicts 73,766 wrong delays; §79 counted 73,779 on the GPU (other seed).

| projection | connections | wrong weight | mean weight, asked → got |
|---|---|---|---|
| CA3 SUP → CA1 PYR | 27.6 M | 22% | 0.828 → 0.828 |
| CA3 DEEP → CA1 PYR | 9.2 M | 47% | 1.033 → 0.963 |
| CA1 OLM → CA1 PYR | 1.1 M | 7% | −1.50 → −1.32 (78,170 became excitatory) |
| all others, also every path into EC LII, EC LV and the learned one | — | 0 | unchanged |

**Reading.**
- With 3 spare generators the damage is only in the input of CA1 PYR: weights mixed inside the same source population, 7% less drive from CA3 DEEP, 12% less OLM inhibition.
- In one run the learned and the unlearned arm use the same network, so "learned against not learned" is still a fair comparison. But the network is not the model that the text describes.
- **All 12% GPU results from before 2026-12-12 stay preliminary until rerun:** §58 (12% part), §67, §69, §74c, §74e, §77, §78, §91. 1% runs fit in one block and are right.
- §77 (runaway at full DG) has to be tested again: this bug can be the reason.

**A shorter run.** After the cut nothing from the hippocampus reaches EC LII or EC LV, and the learned path is fixed. But a §91 run computes the whole network in all blocks:
80 sleep, 40 wake, 96 questions. Now:
1. The learning run has only the sleep blocks (`--lesion-at U --cue-from U --n-swr U`): 80 blocks instead of 216.
2. `cortex_probe.py` asks the questions on EC LII and EC LV alone, with the saved weights: about 5 s for 48 questions in two arms at 1% on a laptop CPU.
   Each arm is a copy of EC LV with its own weights, so all arms see the same input spikes.

**Check against the whole network** (`gpu_spike/check_cortex_probe.py`, CPU against CPU, the 16 runs of §89 B, the same cues; `s102_cortex_probe_check.txt`):

| | whole network | cortex alone | difference (95% CI) |
|---|---|---|---|
| recall, learned | 0.585 | 0.579 | −0.006 ± 0.036 |
| recall, not learned | 0.376 | 0.353 | −0.024 ± 0.054 |
| EC LII, Hz | 0.251 | 0.252 | 0.000 ± 0.003 |
| EC LV, Hz | 2.449 | 2.441 | −0.009 ± 0.050 |

The first version failed this check (EC LII 17% too quiet): it did not set the cell heterogeneity (`--het`). After the repair the rates agree.

**What this opens.** A question can be asked many times with new noise, which makes a seed less noisy. The dose curve of §100 needs no own runs: the weights after every round are
saved, arms D1, D2, D4 are just more copies.

**Backend options** (all opt-in): `TINYHIPPO_GPU_GEN_SHARE=1` (equal generators become one, §101), `TINYHIPPO_GPU_NEURON_POOL=N` (all populations in one NEST GPU node group:
2 kernels per step instead of 34). Reading spikes is faster too. Checked without a GPU (`gpu_spike/test_backend_host.py`, `s102_backend_host_test.txt`): with every combination each cell gets
the same input in every step, the same spikes are recorded, and the weights are right with the old library; the control without the split at the block end fails.
Shared generators on the GPU at 1%, 4 seeds (21 blocks): no population shown different; EC LII in sleep −12% on 4 of 4 seeds (p 0.12, from a few large bursts), to be looked at again.
**Not tested yet:** the neuron pool and `cortex_probe.py` on a real GPU, and the speed at 12%. CPU NEST on the laptop is no way out at 12%: about 1,800 s per second of model time.

**`Dr` arms** are now in `replay_scaled.py` (opt-in); the default model is unchanged (S0 digest `8631eb29…`).

**Dose curve at 1% for free** (exploratory, no rule; the finished §94 runs, 10 facts, 5 seeds, each question 8 times; `s102_dose_f10_1pct.txt`):

| rounds of sleep | 0 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| recall, mean of 5 seeds (chance 0.10) | 0.09 | 0.11 | 0.14 | 0.22 | 0.32 |

More sleep gives more recall on every seed from 2 rounds on (2 < 4 < 8). The test of §100 at 12% stays as registered, but its arms come from `cortex_probe.py`.

### §89 B result (2026-12-12): capture keeps the memory, PASS

8 fresh seeds, 1%, CPU, 3 facts, sleep reference, E-LTP decay 2 s in both arms (`s89b_capture.txt`). M − N = learned minus not learned.

| seed | 1414 | 1515 | 1616 | 1717 | 1818 | 1919 | 2020 | 2121 | mean |
|---|---|---|---|---|---|---|---|---|---|
| D = (M − N) with capture − (M − N) without | 0.55 | 0.57 | 0.50 | 0.31 | 0.50 | 0.43 | 0.60 | 0.57 | **0.50** |

M − N is 0.51 with capture and 0.01 without. Rule: mean D ≥ 0.15 and p < 0.01. Result: D 0.50, 8 of 8, p 0.0078: **PASS**.
**Reading.** When early LTP decays, only captured synapses carry the fact to the test. That the memory is lost without capture follows from the design; that the captured synapses
are enough for recall is the result. With the wake reference the picture is weaker (the §88 reason). Scale 1% only.

## §103. Does the cortex forget what sleep stops replaying? (plan task 5.2; pre-registered 2026-12-12 22:55, before any run)

**Question.** The weights do not decay, so a fact can be lost only because new facts overwrite it. Does replay of an old fact during the second night protect it?
**Design**, inside one network. 10 facts, split at random per seed: A1 (3), A2 (3), B (4). Night 1: A1 and A2, 10 rounds (60 events). Night 2: B and A1, 20 rounds (140 events).
A2 is never replayed again. Questions on the cortex alone (`cortex_probe.py`), each asked 8 times, with the weights after night 1 (arm D6) and after night 2 (M); N = no learning.
**New option** `--sleep-schedule`: the fact of each sleep event (default: in turn, as before).
**Offline check first** (`analysis/forget_design.py`, `s103_offline_design.txt`; recorded events of three 1% runs, linear): A2 falls from 0.64–0.69 to 0.16–0.38, A1 stays at 0.60–0.75.
The check has no spiking cortex, and §94 shows that at 1% the spiking cortex loses much of the linear recall. So the test can fail: recall after night 1 can be too low to lose.
**Config.** 1%, CPU, §94 model (40 CA3 groups, Schaffer in-degree 94). Seeds 606, 707, 808, 909, 1414, 1515, 1616, 1717. Script `out/em/p103_one.sh SEED`.
**Rule** (`analysis/score_p103.py`). Effect = (change of A1 over night 2) − (change of A2). PASS: mean ≥ 0.15 and exact sign-flip p < 0.01 (8 seeds).
**Validity:** mean recall of A1 and A2 after night 1 ≥ N + 0.10; otherwise the test is "not decidable at 1%", not a FAIL.
**Limit of the claim.** This is protection by replay against overwriting. It does not show that sleep is better than the same events in wake. 1% is the pilot; the main test is 12% on the GPU.
Prediction: PASS 65%, not decidable 20%.

**Result (2026-12-13 03:56, 8 seeds, 1%, CPU; output `s103_forgetting.txt`): PASS.** Effect +0.265 (rule ≥ 0.15), positive 8/8, sign-flip p 0.0078.
The test is valid: recall after night 1 is 0.39 against 0.10 without learning (+0.29, 8/8).

| Facts | After night 1 | After night 2 | Change | Seeds | p |
|---|---|---|---|---|---|
| A1, replayed in both nights | 0.40 | 0.56 | +0.17 | 8/8 up | 0.0078 |
| A2, replayed in night 1 only | 0.39 | 0.29 | −0.10 | 7/8 down | 0.016 |
| B, replayed in night 2 only | 0.09 | 0.44 | +0.35 | 8/8 up | 0.0078 |

The rows of the table are exploratory; only the difference between A1 and A2 was pre-registered.
**Reading.** Facts that sleep goes on replaying get stronger while new facts are learned; facts that it stops replaying get weaker. The split was random, so replay is the cause of the difference.
About two thirds of the effect is the gain of A1 and one third is the loss of A2. The loss is partial: A2 is still above no learning after 140 events without replay (+0.16, 7/8).
The offline check predicted a larger loss (to 0.16–0.38 from 0.64–0.69); the spiking cortex starts lower, so it has less to lose.
**Not shown:** that sleep is better than the same events in wake, and that the result holds at 12%. At 1% recall differs much between seeds (A1 after night 1: 0.17–0.75).

## §105. Are similar facts told apart, and does more sleep help? (plan task 5.3; pre-registered 2026-12-12 23:04, before any run)

(§104 is kept for the 12% rerun of §91 on the GPU.)
**Facts.** 5 pairs written for this test (`llm/bench/mem_pairs10.json`, questions `t5_pair_questions.json`): same sentence, other name, **other answer** (Macbeth / Scotland, Hamlet / Denmark).
Codes: facts of a pair share 45–62% of their cells (chance 30%). A question shares 71% with its own fact and 48% with the partner. A search on the codes finds the right fact for every question
(recall 1.00 on 4 seeds). So the sleep path cannot win against the search here; the test asks how the cortex handles overlap.
**Config.** 1%, CPU, §94 model, 8 rounds of sleep, seeds 606, 707, 808, 909, 1414, 1515, 1616, 1717; weights after 1, 2, 4, 8 rounds (D1, D2, D4, M) and N; each question 8 times.
Script `out/em/p105_one.sh`, scorer `analysis/score_p105.py`.
**Measure.** share = own answers / (own + partner answers); 0.5 = the pair is not told apart.
**Rules** (exact sign-flip, 8 seeds). (a) The pair is told apart: mean share M ≥ 0.60 and p < 0.01. (b) More sleep helps: mean share M − D1 ≥ 0.05 and p < 0.01.
Reported: errors to the partner against errors to each other fact, the whole curve.
**Limit.** With almost no learning the share is 0.5 by construction, so (b) shows that learning goes on to separate the pair, not that a confusion which exists in wake is repaired.
Prediction: (a) 70%, (b) 65%.

**Result (2026-12-13 05:49, 8 seeds, 1%, CPU; output `s105_pairs.txt`): both rules PASS.**
(a) The pair is told apart: mean share M 0.75 (rule ≥ 0.60), above 0.5 on 8/8, p 0.0078. (b) More sleep helps: M − D1 +0.22 (rule ≥ 0.05), 8/8, p 0.0078.

| Weights after | own fact | partner | each other fact | share |
|---|---|---|---|---|
| no learning | 0.10 | 0.10 | 0.10 | 0.51 |
| 1 round | 0.12 | 0.11 | 0.10 | 0.53 |
| 2 rounds | 0.17 | 0.11 | 0.09 | 0.62 |
| 4 rounds | 0.25 | 0.13 | 0.08 | 0.66 |
| 8 rounds | 0.37 | 0.12 | 0.06 | 0.75 |

**Reading.** Learning raises the answers with the own fact by 0.27 and leaves the answers with the partner almost as they were (+0.02). Answers outside the pair fall.
So the cortex learns what separates two similar facts, not only what they share. Similarity still costs something: after 8 rounds an error falls on the partner twice as often
as on any other fact (0.12 against 0.06, 7/8, p 0.023).
Single seeds have a bias without learning (share N from 0.33 to 0.78). It averages out (0.51), and the comparison with N on the same seed gives the same answer (+0.25, 8/8, p 0.0078, exploratory).
**Not shown:** that sleep repairs a confusion that exists in wake (see the limit above), and that the model is better than a search on the codes: that search makes no error here. 12% is open.

## §106. How many facts fit? 10, 15, 20 facts with text codes (plan task 6; pre-registered 2026-12-13 04:57, before any run)

**Question.** §78 fell apart at 15 and 20 facts, with the ring as input and one seed. Does the same happen with text codes and the repaired replay (§92)?
**Facts.** `out/nous/mem10/15/20.json` (the same first facts in each set), 2–3 questions per fact, questions for facts 10–19 written now (`llm/bench/t6_questions20.json`), 18 off-topic questions.
**Checked first.** (1) The input does not set the limit: facts share 33–35% of their cells at every F (chance 30%), and a search on the codes finds the right fact for every question at F 20.
(2) EC LII cells are shared out evenly between the facts that use them (about 97 per fact at F 10, 49 at F 20), so late facts are not at a disadvantage.
Recall of a fact does not depend on its place in the list (§103, §105 runs: mean rank correlation 0.0). (3) The number of CA3 groups per fact can set the limit: 40 groups give 4 per fact at F 10, but 2 at F 20,
and then the second correct impulse comes at 51 ms, after the learning window (30–50 ms).
**Pilot** (seed 202, F 20, 4 rounds, `out/em/p106_one.sh 20 202 G K 4`): G 40 / K 94 (2 groups per fact) against G 80 / K 47 (4 groups per fact, Schaffer in-degree scaled as in §92).
Gate: decoding of the replayed fact in sleep ≥ 0.80 in CA1 **and** EC LV (`analysis/sleep_loo.py`). Both pass: the higher EC LV value is used. None passes: the limit at 1% is the replay; stop and report that.
**Test** (1%, CPU, 8 rounds, seeds 606, 707, 808, 909; F 20, 15, 10). If G 80 wins, G = 4F and K = 94 · 40 / G for every F; if G 40 wins, G 40 / K 94 for every F.
**Rule per F.** The memory holds F facts if mean recall@1 M − N ≥ 0.20 and M > N on 4/4 seeds. Capacity = the largest F that holds. N = no learning, same seed.
Reported: facts held = F · (M − N) / (1 − N), decoding in sleep, AUC for off-topic questions, the curve over rounds.
**Limit of the claim.** With G = 4F a fact has fewer CA3 cells when F grows. So the curve describes this model at 1%, not the cortex alone.
Prediction: pilot G 80 passes 55%, G 40 passes 25%. If the pilot passes: F 10 holds 90%, F 15 60%, F 20 35%.
**Correction before any result (05:51).** The model rounds EC LII to a multiple of G: 1,000 cells at G 40, 960 at G 80, 1,020 at G 60. The first start of G 80 stopped while the network was built, because the codes
were made for 1,000 cells. Codes are now made per G with the same share of active cells (30%). 76 questions and off-topic questions per run. The rest of the plan is unchanged.
**Second correction before any result (06:21).** Both pilot runs finished the simulation, then failed when the file was written: the fact files with 15 and 20 facts had no field `agent`. Nothing was saved and nothing was read.
New fact files with the same texts: `llm/bench/mem_t6_{10,15,20}.json`. The whole chain (sleep, file, questions, score) was then checked on one short block per fact, and the pilot was started again with the same settings.

### §106 result (2026-12-13 06:48): pilot FAIL, no test run; the reason is found

Seed 202, F 20, 4 rounds. Decoding of the replayed fact in sleep, chance 0.05 (`s106_pilot.txt`):

| G (groups per fact) | CA1 | EC LII | EC LV 30–50 ms (gate ≥ 0.80) | EC LV 50–70 ms | recall M / N |
|---|---|---|---|---|---|
| 40 (2) | 0.99 | 0.79 | **0.01** | 0.89 | 0.09 / 0.06 |
| 80 (4) | 0.96 | 0.88 | **0.53** | 0.53 | 0.07 / 0.06 |
| 40 (4) at F 10, first 4 rounds, three §105 runs | 1.00 | 0.95–1.00 | 0.95–1.00 | 0.93–0.95 | |

- By the rule the test is not run. 1% with this replay does not hold 20 facts. 15 facts were not tested. The prediction (G 80 passes, 55%) was wrong.
- The check before the pilot was right about the cause of the first loss: with 2 groups per fact EC LV gets the right fact at 50–70 ms, after the learning window.

**Exploratory, no new simulation.** The synapses EC LII → EC LV are silent in sleep, so their weights can be computed again from the recorded spikes with another window or learning rate (`analysis/relearn.py`;
control: the window and rate of the run give the saved weights back, largest difference 6e-8). With the window 50–70 ms the learned weights of G 40 hold the facts (0.76 of the questions without spiking noise), but the spiking EC LV
answers 0.10 (N 0.05), and 0.12 at G 80 (N 0.07). So the late window explains the first loss only. A second loss is in the answer.
**Where the answer is lost** (F 10, seeds 606 and 707, `s106_answer_loss.txt`; real EC LII spikes of one question):

| Recall from | 606 | 707 |
|---|---|---|
| learned part of the weights (w − 1) | 0.82 | 0.76 |
| whole weights, with the random wiring (w) | 0.73 | 0.33 |
| the same with a threshold (strongest 50% of cells) | 0.63 | 0.34 |
| spiking EC LV | 0.51 | 0.30 |

- The random wiring gives each question its own EC LV pattern. Its spread is 3 times that of the learned part (4.4 against 1.5), so it hides the answer.
- This is not noise of one presentation: the sum of 8 presentations gives 0.51 instead of 0.37 (8 seeds, `s106_pooled.txt`), and the learned part alone gives 0.94 with the ideal question code.

## §107. A higher learning rate for EC LII → EC LV (pre-registered 2026-12-13 07:03, before any spiking recall at another rate at F 10)

**Question.** Does a larger learned part make the answer visible above the random wiring? The rate η 0.1 was fixed in §67 for 3 facts and never tuned.
**Method.** No new sleep runs for the test: the 8 runs of §105 (10 facts, seeds 606, 707, 808, 909, 1414, 1515, 1616, 1717), weights learned again with another η from the same spikes, questions on the cortex alone.
**Choice of η on other seeds:** §105 runs with seeds 202 and 303 (running now). η from 0.1, 0.2, 0.3, 0.5; the one with the highest mean recall@1 M is used. If that is 0.1, stop: no effect.
**Rule.** Recall@1 M at the chosen η minus recall@1 M at 0.1, one presentation, same seed: PASS if mean ≥ 0.05 and exact sign-flip p < 0.01 (8 seeds). Arm N does not depend on η.
Reported: share of the pair (§105 measure), AUC for off-topic questions is not available in these runs (no off-topic probes).
**Already seen:** the linear numbers at η 0.1–3 on seeds 606 and 707 (table file above: with the random wiring 0.73 → 0.81 and 0.33 → 0.51 at η 0.3), and F 20, seed 202: no clear gain (0.10 → 0.10, 0.12 → 0.14).
So the result without 606 and 707 is also reported. A rate that is too high can fail: at η 1 the linear recall falls, because the last events overwrite the first.
Prediction: PASS 60%.

**Choice of η (07:29, seeds 202 and 303, `s107_calibration.txt`):** mean recall M 0.367 / 0.423 / 0.438 / 0.440 at η 0.1 / 0.2 / 0.3 / 0.5. By the rule η = 0.5 is tested. The lead over 0.3 is one answer in 480, so 0.3 is
computed on the same seeds as a secondary number; it does not decide the test. The control η 0.1 is asked again with the same script and thread count.

**Result (2026-12-13 07:44, 8 seeds, 1%, CPU; output `s107_test.txt`): PASS.** Recall@1 M 0.487 at η 0.5 against 0.372 at η 0.1: +0.115 (rule ≥ 0.05), 8/8, p 0.0078. Without 606 and 707: +0.113, 6/6.

| η | 1 round | 2 rounds | 4 rounds | 8 rounds | share of the pair | no learning |
|---|---|---|---|---|---|---|
| 0.1 | 0.12 | 0.17 | 0.25 | 0.37 | 0.74 | 0.09 |
| 0.3 (secondary) | 0.18 | 0.26 | 0.37 | 0.47 | 0.80 | 0.09 |
| 0.5 | 0.21 | 0.30 | 0.38 | 0.49 | 0.83 | 0.09 |

**Reading.** The sleep is the same, only the weight step is larger. The memory was in the weights and the random wiring hid it, as the analysis of §106 said. Four rounds at η 0.5 give what eight gave at 0.1 (0.38 and 0.37).
It is not the full repair: the learned part alone gives 0.94 with the ideal question code at η 0.1. The pair of similar facts is told apart better too (+0.09, 8/8, p 0.0078, exploratory).
**Not shown:** that it helps at 12%, where the answer is already good, or with 20 facts (no gain on one seed, §106).
**Cost check (written 07:45, before it is run).** A faster rate can also overwrite old facts faster. The 8 runs of §103 (two nights) are learned again at η 0.5 and asked the same way (`out/em/p107_forget.sh`). Exploratory, no PASS rule:
A2 (not replayed in night 2) after night 2 at η 0.5 against 0.1. Expected: A2 falls more, because night 2 changes the weights more.

**Cost, result (07:50; `s107_forgetting.txt`, `s107_forgetting_compare.txt`): the higher rate forgets faster, and over two nights it remembers less in total.** Same spikes, 8 seeds, means:

| | η 0.1 | η 0.5 | change | p |
|---|---|---|---|---|
| A2 after night 1 | 0.39 | 0.47 | +0.09 | 0.031 |
| A2 after night 2 (not replayed in it) | 0.29 | 0.20 | −0.09 | 0.016 |
| loss of A2 over night 2 | −0.10 | −0.27 | −0.18 | 0.0078 |
| A1 after night 2 (replayed in both) | 0.56 | 0.50 | −0.06 | 0.031 |
| all 10 facts after night 2 | 0.43 | 0.40 | −0.04 | 0.039 |

**Decision.** η stays 0.1 in the model. η 0.5 is better only when all facts are replayed in one night. With nights that bring new facts it overwrites the old ones. This is the usual conflict between fast learning and stable memory.
The §107 PASS holds for what it tested (one night, all facts replayed); it is not a reason to change the default.

## §104. Questions as cues at 12% (DG 1%), rerun with correct weights, and the dose curve (pre-registered 2026-12-13 07:36, before any run; needs the GPU)

**Why.** All earlier 12% runs had wrong weights on the inputs of CA1 (§102). This replaces §91 and §100. Old files stay and are never mixed with the new ones.
**Config.** §91 (`--scale 12 --dg-scale 1`, 35 CA3 groups, codes `p91_*`, η 0.1) in the short form of §102: the whole network only for the 8F sleep blocks, then every question 4 times on the cortex alone.
Arms N, D1, D2, D4 and M (0, 1, 2, 4, 8 rounds). Script `out/em/p104_one.sh F SEED`, one run at a time. New on the GPU and checked only on the CPU and at 1% so far: the neuron pool, shared generators, `cortex_probe.py`.
**Step 0, before any result counts** (seed 202). (a) `p104_one.sh check 10 202`: every connection read back, all sources, targets, weights and delays right. (b) F 10, seed 202 runs to the end of the questions.
(c) Gate as §91: decoding of the replayed fact in sleep ≥ 0.80 in EC LV (`analysis/sleep_loo.py`). Any of the three fails: stop.
**Test.** Seeds 2222, 2323, 2424, 2525; F 10, then 6, then 3; threshold for "do not remember" per F from seed 202 (F 6 and F 3 each need a run on 202).
**Rules.** Recall (as §91): mean recall@1 M − N ≥ 0.20 and M > N on ≥ 3/4. "Do not remember": mean AUC ≥ 0.70 and > 0.5 on ≥ 3/4. Dose (as §100, F 10): mean recall@1 M − D1 ≥ 0.15 and M > D1 on ≥ 3/4.
**Already seen:** §91 with the damaged wiring on 202, 2222 and 2323 (recall 0.79–0.96, N 0.00–0.11). With four seeds no p < 0.01 is possible; the rules are the ones of §91 and §100.
**Secondary (added after §107, before any run):** the same runs learned again at η 0.5 with `analysis/relearn.py`; reported next to η 0.1, it does not decide any rule.
Prediction: step 0 80%; recall F 10 90%, F 6 92%, F 3 92%; "do not remember" F 10 85%; dose 75%.

**Step 0 (2026-12-13 10:02, seed 202, GPU, 12%, DG 1%): passed.** (a) All 58,003,435 connections on the GPU are right: sources, targets, weights, delays (`s104_check_f10_s202.txt`). (b) The run finished: 8.4 min for the network run, 2.1 min for 192 questions × 5 arms.
(c) Decoding of the replayed fact in sleep: CA3 1.00, CA1 1.00, EC LII 0.99, EC LV 1.00 (rule ≥ 0.80).
Calibration seed, not part of the test: recall@1 M 0.91, N 0.06; after 1, 2, 4 rounds 0.21, 0.55, 0.85; AUC 0.84. **Threshold for "do not remember" at F 10: 0.0223** (fixed here, before any test seed).
The host of the GPU was released for use on 2026-12-13; one run at a time.

**Result, 10 facts (2026-12-13 10:43, 4 test seeds, GPU, 12%, DG 1%; output `s104_f10.txt`): all three rules PASS.**

| Seed | no learning | 1 round | 2 | 4 | 8 rounds (M) | AUC | right above the threshold | off-topic questions answered |
|---|---|---|---|---|---|---|---|---|
| 2222 | 0.06 | 0.29 | 0.54 | 0.70 | 0.92 | 0.86 | 0.71 | 0.11 |
| 2323 | 0.06 | 0.24 | 0.48 | 0.84 | 0.94 | 0.90 | 0.77 | 0.11 |
| 2424 | 0.17 | 0.44 | 0.71 | 0.88 | 0.91 | 0.86 | 0.70 | 0.09 |
| 2525 | 0.06 | 0.32 | 0.54 | 0.82 | 0.85 | 0.81 | 0.59 | 0.10 |
| mean | 0.09 | 0.32 | 0.57 | 0.81 | **0.91** | 0.86 | 0.69 | 0.10 |

- Recall: M − N +0.82 (rule ≥ 0.20), 4/4. "Do not remember": AUC 0.86 (rule ≥ 0.70), 4/4. Dose: M − D1 +0.58 (rule ≥ 0.15), 4/4.
- **Reading.** With correct weights the cortex alone names the right fact for 91% of the questions. Every doubling of sleep adds recall on every seed. So the good numbers of §91 did not come from the wiring bug.
- With the threshold fixed on seed 202 the model answers 10% of the off-topic questions, and gives the right answer to 69% of the real ones; it keeps silent or errs on the rest. The threshold costs about a quarter of the right answers.
- Four seeds cannot give p < 0.01; the claim rests on the size of the effect, on 4/4 and on the 1% tests with 8 seeds.

**Result, 6 and 3 facts (2026-12-13 11:32, same four seeds; output `s104_f6_f3.txt`; thresholds from seed 202: 0.0233 and 0.0445): both rules PASS for both.**

| Facts | no learning | 1 round | 2 | 4 | 8 rounds (M) | M − N | M > N | AUC | right above the threshold | off-topic questions answered |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.34 | 0.79 | 0.94 | 0.99 | **1.00** | +0.66 | 4/4 | 0.98 | 0.97 | 0.06 |
| 6 | 0.17 | 0.31 | 0.46 | 0.67 | **0.90** | +0.73 | 4/4 | 0.78 | 0.52 | 0.10 |
| 10 | 0.09 | 0.32 | 0.57 | 0.81 | **0.91** | +0.82 | 4/4 | 0.86 | 0.69 | 0.10 |

Recall stays near 0.9 from 6 to 10 facts. "Do not remember" is nearly perfect with 3 facts and weaker with 6 than with 10; this is not explained (6 facts get 48 sleep events, 10 facts 80).

**Secondary: the same nights learned again at η 0.5** (2026-12-13 14:18; F 10, four test seeds; both rates asked on the laptop CPU, so the numbers at 0.1 differ a little from the GPU table; `s104_eta.txt`).
Recall@1 0.95 against 0.91 at η 0.1 (higher on 3/4, per seed +0.08, +0.01, −0.01, +0.10); AUC 0.91 against 0.88. A small gain near the ceiling, not a test. η stays 0.1, because 0.5 forgets faster over two nights (§107, 1%).
§104 is closed.

## §108. The question goes into the model when it is asked (plan task 8, steps 1 and 2; pre-registered 2026-12-13 08:10, before any backend answer except one trial question on seed 202)

**Why.** In the v1 and v2 memory backends a text match (TF-IDF) picks the fact, and the model only adds a row of a table computed during sleep. So the model never sees the question.
**New backend `tinyhippo-live`** (`llm/backends/tinyhippo.py`, opt-in). `sleep(n)`: text codes, then the sleep blocks on the whole network (config of §94 / §105, 1%). `recall(cue)`: the question gets its own code and is shown 8 times to the
cortex alone, with the weights saved in the HDF5 of the night. The answer is the fact whose sleep pattern the EC LV response matches best. There is no text match.
**One question alone needs another baseline.** The batch readout subtracts the mean over all test questions. Here the mean response to 12 fixed general questions is subtracted (asked once after sleep; none of them is in the test).
**Test.** The 8 finished nights of §105 (10 facts in 5 similar pairs, seeds 606 ... 1717). Every question is asked alone, as a separate process: 30 questions and 18 off-topic. Arm N (weights without learning) is read from the same answer file.
**Rule.** PASS if (a) mean recall@1 M − N ≥ 0.20 with exact sign-flip p < 0.01 (8 seeds) and (b) the median time of one `recall` is < 60 s (goal of task 8).
**Already seen:** the same nights read one question at a time from the batch files (`analysis/live_readout.py`, 8 presentations, off-topic probes as baseline): 0.50, batch 0.55, no learning 0.10; AUC for off-topic 0.63.
So this checks the new path (own code per question, other baseline, separate process), not whether the memory exists. It fails if the code of a question or the baseline is wrong.
**Not expected:** a useful "do not remember" at 1%; the AUC is reported without a rule, and `min_score` stays 0.
Prediction: PASS 93%.

**Result (2026-12-13 08:54, 8 seeds, 1%, CPU; output `s108_live.txt`): PASS.** (a) Recall@1 M 0.458, no learning 0.079: +0.379 (rule ≥ 0.20), 8/8, p 0.0078. (b) One answer takes 6.5 s (median), the longest 8.1 s (goal < 60 s).

| Seed | 606 | 707 | 808 | 909 | 1414 | 1515 | 1616 | 1717 |
|---|---|---|---|---|---|---|---|---|
| M | 0.53 | 0.43 | 0.53 | 0.43 | 0.50 | 0.60 | 0.30 | 0.33 |
| no learning | 0.03 | 0.03 | 0.13 | 0.13 | 0.13 | 0.03 | 0.10 | 0.03 |

**Reading.** The question now goes through the spiking cortex when it is asked, and the learned weights choose the fact. No server that stays in memory is needed at 1%: the cortex alone is built again for each question in seconds.
The live answer is somewhat lower than the batch reading of the same nights (0.46 against 0.55, not tested): it has no mean over the other test questions, only the fixed baseline.
More than half of the answers are still wrong at 1%. The AUC for off-topic questions is 0.63 (0.55–0.72), so the backend cannot say "I do not remember" at 1%; it always gives its best match.
**Whole chain once** (`llm/bench/live_e2e.py`, new seed 2626, facts of §106, output `s108_e2e_s2626.txt`; a demonstration, no rule): remember 10 facts, sleep 8 rounds (24 min), 28 questions one at a time: 12 right (0.43), 5.1 s per answer.
**Not shown:** 12%, the GPU, the agent itself, and a comparison with a plain vector search (which finds the right fact for nearly every question, §105).

## §109. A new night goes on from the earlier ones (plan task 8, step 3; pre-registered 2026-12-13 08:38, before any run longer than 13 events)

**Why.** Until now every `sleep` simulated all nights again from the start, with all facts known from the first block. A real memory learns new facts later and goes on from what it has.
**Method.** Each night is its own run. The EC LII → EC LV synapses are silent in sleep, so the weights of all nights together follow exactly from the recorded spikes (`analysis/join_nights.py`; control: one night joined gives the saved weights, difference 0).
Two opt-in additions to the simulator: `--noise-seed` (new input noise, same wiring) and empty entries in `--ec-codes` (a free place without a fact). S0 digest `8631eb29…` is unchanged.
**What stays the same between nights and what does not.** Cortex: the same cells and synapses (checked by the script). Hippocampus: the paths from EC LII follow the codes, so they are drawn again when new facts are stored.
Before this section, two §103 and §105 nights with other facts and the same seed were compared: the EC LV pattern of a place is similar (r 0.81, 0.80; other places −0.09).
**Design.** The facts and groups of §103, 10 rounds per night instead of 10 and 20. Night 1: only A1 and A2 are stored (6 facts, 60 events). Night 2, a new run: B is stored too; A1 and B are replayed (70 events), A2 is not.
Questions on the cortex alone with the joined weights, 8 times each: after night 1 (D6), after night 2 (M), no learning (N). 1%, CPU, seeds 606, 707, 808, 909, 1414, 1515, 1616, 1717.
Script `out/em/p109_one.sh SEED`, scorer `analysis/score_p109.py`.
**Rules** (exact sign-flip, 8 seeds). (a) Night 1 is kept: recall of A2 after night 2, M − N ≥ 0.10 and p < 0.01. (b) Night 2 learns: recall of B, M − N ≥ 0.15 and p < 0.01. PASS needs both.
**It can fail:** the hippocampus is drawn again in night 2, so A1, A2 and the places of B can get another EC LV pattern than in night 1; then the weights of night 1 point to patterns that are no longer used.
**Already seen:** §103 (one long run): A2 0.39 → 0.29 (N 0.13), B 0.44 after 20 rounds. One smoke run of 13 events on seed 606: A2 0.25 (N 0.14), B 0.11 (N 0.06).
Reported without a rule: the change of A1 and A2 over night 2, next to §103.
Prediction: (a) 70%, (b) 85%, both 62%.

**Result (2026-12-13 12:24, 8 seeds; output `s109_nights.txt`): both rules PASS.**

| Facts | after night 1 | after night 2 | no learning |
|---|---|---|---|
| A1, replayed in both nights | 0.52 | 0.66 | 0.11 |
| A2, replayed in night 1 only | 0.53 | 0.48 | 0.12 |
| B, learned in night 2 | 0.07 | 0.38 | 0.11 |

(a) Night 1 is kept: A2 after night 2, M − N +0.36, 8/8, p 0.0078. (b) Night 2 learns: B, M − N +0.27, 8/8, p 0.0078.
Without a rule: A1 grows over night 2 (+0.14, 8/8), A2 falls a little (−0.04, 7/8 lower, p 0.039).
**Reading.** The memory can learn new facts later and go on from the earlier nights; the old nights are not simulated again. The hippocampus drawn again in night 2 does not break the memory of night 1.
The small loss of A2 is not comparable with §103 (−0.10): night 2 has half the rounds here.
**Limits.** 1%, CPU. `--noise-seed` is not tested on the GPU. The synapses EC LII → EC LV stay silent in sleep by the design of the model; joining the nights is exact only because of this.

**Sleep in the background, checked once with the real simulation** (2026-12-13 12:48, 1%, seed 202, two nights of 2 rounds; `s109_background_sleep.txt`; a check of the program, not of memory quality).
`sleep` returns at once; a second `sleep` during the night is refused; a question during night 2 is answered from night 1 in 6 s; a fact stored during the night counts as "not slept" until the next night has replayed it;
after a restart from the files on disk the same question gets the same scores. This closes step 4 of plan task 8 at 1%.

## §110. Forgetting without replay at 12% (DG 1%) (plan task 5.2; pre-registered 2026-12-13 10:25, before any run)

**Question.** As §103 (1%, PASS), at the main scale and with correct weights on the GPU: is a fact that sleep goes on replaying protected, and one that it stops replaying partly overwritten by new facts?
**The §103 schedule does not fit 12%.** Offline check on the recorded events of seed 202 (`analysis/forget_design.py`, linear, `s110_offline_design.txt`): with 10 rounds in night 1 and 20 in night 2 the effect is only +0.08, because both groups stay near 1.00.
With 4 and 20 rounds it is +0.41. So night 1 has **5 rounds** (30 events: A1, A2) and night 2 **20 rounds** (140 events: A1, B). The linear check overestimates recall; the spiking cortex is at 0.70–0.85 after 4 rounds (§104).
**Config.** §104 config and script flags, one run with `--sleep-schedule`; groups drawn per seed as in §103. Questions 4 times each, weights after night 1 (D3), after night 2 (M), no learning (N). Seeds 2222, 2323, 2424, 2525, 2626, 2727, 2828, 2929.
Seed 202 runs first to check the chain; it is not counted. Script `out/em/p110_one.sh forget SEED`, scorer `analysis/score_p103.py` (arm D3).
**Rule** (as §103). Effect = (change of A1 over night 2) − (change of A2). PASS: mean ≥ 0.15 and exact sign-flip p < 0.01 (8 seeds).
**Validity:** mean recall of A1 and A2 after night 1 ≥ N + 0.10; otherwise "not decidable".
**It can fail:** at 12% the code of a fact is spread over more cells, so new facts may not overwrite it.
Prediction: PASS 70%.

**Result (2026-12-13 14:30, 8 seeds, GPU, 12%, DG 1%; output `s110_forget.txt`): PASS.** Effect +0.37 (rule ≥ 0.15), 8/8, p 0.0078. Valid: after night 1 both groups are far above no learning.

| Facts | after night 1 | after night 2 | no learning |
|---|---|---|---|
| A1, replayed in both nights | 0.76 | 0.99 | 0.10 |
| A2, replayed in night 1 only | 0.89 | 0.75 | 0.11 |
| B, replayed in night 2 only | 0.07 | 0.97 | 0.11 |

**Reading.** A fact that sleep stops replaying is partly overwritten by new facts (−0.14, lower on 7/8, equal on one), but most of it stays. A fact that sleep goes on replaying is kept and even grows (+0.23). As §103 at 1%, now at the main scale and with correct weights.
The effect is the sum of both: about 60% of it is the gain of A1 and 40% the loss of A2. The four new facts are learned almost completely in one night of 20 rounds.
**Limits.** DG 1%. One network per seed. The weights do not decay with time, so here a fact is lost only when others overwrite it.

## §111. Similar facts at 12% (DG 1%) (plan task 5.3; pre-registered 2026-12-13 10:25, before any run)

As §105 (1%, PASS) with the §104 config: 5 pairs of similar facts (`llm/bench/mem_pairs10.json`), 8 rounds of sleep, questions 4 times each, weights after 1, 2, 4, 8 rounds and without learning. Codes for 12,005 cells, 3,600 per fact, made the same way.
Seeds as §110, seed 202 first (not counted). Script `out/em/p110_one.sh pairs SEED`, scorer `analysis/score_p105.py`.
**Rules** (as §105, exact sign-flip, 8 seeds). share = own / (own + partner). (a) The pair is told apart: mean share M ≥ 0.60 and p < 0.01. (b) More sleep helps: mean share M − D1 ≥ 0.05 and p < 0.01.
**Already seen:** 1% (share 0.75; M − D1 +0.22) and recall 0.91–0.94 for 10 different facts at 12% (§104, three seeds).
Prediction: (a) 95%, (b) 85%.

**Result (2026-12-13 15:53, 8 seeds, GPU, 12%, DG 1%; output `s111_pairs.txt`): both rules PASS.** (a) Mean share M 0.97 (rule ≥ 0.60), above 0.5 on 8/8, p 0.0078. (b) M − D1 +0.23 (rule ≥ 0.05), 8/8, p 0.0078.

| Weights | right fact | its similar partner | each other fact | share |
|---|---|---|---|---|
| no learning | 0.09 | 0.09 | 0.10 | 0.48 |
| 1 round | 0.33 | 0.11 | 0.07 | 0.74 |
| 2 rounds | 0.54 | 0.11 | 0.04 | 0.83 |
| 4 rounds | 0.82 | 0.06 | 0.01 | 0.93 |
| 8 rounds | **0.93** | 0.03 | 0.01 | **0.97** |

**Reading.** More sleep separates similar facts: the right answer grows and the wrong answer "the similar fact" falls from 0.11 to 0.03. At 1% the share ended at 0.75 (§105), here at 0.97. The partner is still the most likely error (0.03 against 0.01 for another fact, p 0.055).
**Limits.** DG 1%. Every round also adds recall in general; the test does not show a special mechanism for similar facts. A plain vector search tells these pairs apart without sleep (§105).

## §112. Do 20 facts fit at 12% (DG 1%)? (plan task 6; pre-registered 2026-12-13 11:07, before any run)

**Why.** 10 facts are held at 12% (§104: recall 0.91). At 1% 20 facts failed because the replay of a fact came too late (§106).
**Config.** §104 with 20 facts (`llm/bench/mem_t6_20.json`, questions as §106: 58 about the facts, 18 off-topic). **Two settings must follow the number of facts**, so that each fact gets the replay it has at 10 facts (§92, §106):
CA3 groups G = 3.5 F (70 instead of 35; 3–4 groups per fact) and Schaffer in-degree K = 500 · 35 / G (250; the own share of a CA1 cell stays 70%, the code scales the weight by 1/K). EC LII has 11,970 cells at G 70, codes are made for this number (30%).
**Consequence:** a fact gets half the CA3 and CA1 cells it has at 10 facts. The result describes this model with its cells divided among more facts.
**Checked first:** a search on the codes finds the right fact for every question (seeds 202, 2222), so the input does not set the limit.
**Pilot** (seed 202): first 1 round to check the chain, then 8 rounds. Gate as §106: decoding of the replayed fact in sleep ≥ 0.80 in CA1 and EC LV. If it fails, no test.
**Test:** seeds 2222, 2323, 2424, 2525, 8 rounds, questions 4 times each. Script `out/em/p112_one.sh 20 SEED 8`.
**Rules.** (a) 20 facts are held: mean recall@1 M − N ≥ 0.20 and M > N on 4/4. (b) More facts in the store give more facts in memory: facts held = F · (M − N) / (1 − N) is larger at F 20 than at F 10 (§104) on the same seed, 4/4.
(a) without (b) means that 20 facts share the place of 10. Reported: the dose curve, AUC for off-topic questions.
Prediction: gate 75%; (a) 70%, (b) 55%.

**Pilot (2026-12-13 16:20, seed 202, GPU; output `s112_pilot_s202.txt`): the gate passes** (decoding of the replayed fact: CA3 0.98, CA1 1.00, EC LV 1.00), no spike overflow. So sleep replays all 20 facts and each one can be told apart.
Recall@1 is low: 0.07, 0.10, 0.21, 0.29 after 1, 2, 4, 8 rounds, no learning 0.05; AUC 0.54. At F 10 on the same seed: 0.91. The four test seeds run as registered.
**Expected from the pilot:** (a) is near its limit (+0.24 against ≥ 0.20), (b) will probably fail: about 5 facts held against 9 at F 10.
**First look at the cause** (the recorded nights of seed 202): at F 20 a sleep event wakes 5.0% of the EC LII cells against 8.2% at F 10, because a fact has half the CA1 cells. The mean change of a synapse is 0.082 against 0.127. So the input that teaches the cortex is weaker.

**Cause, checked on the recorded night of seed 202** (2026-12-13 16:48, laptop CPU, no new simulation of sleep; `s112_eta_s202.txt`).

| | F 10 | F 20 |
|---|---|---|
| a sleep event wakes of the fact's own EC LII cells | 21% | 10% |
| ... and of the other EC LII cells | 2.6% | 2.9% |
| EC LV pattern: two events of the same fact / of different facts (r) | 0.64 / 0.18 | 0.49 / 0.26 |

The questions are not the limit: their codes still find the right sleep pattern of EC LII every time. Two things are weaker: the replay of the fact in EC LII (half), and the difference between the EC LV patterns.
The same night learned again: recall@1 0.31 at η 0.1, **0.57 at η 0.5**, 0.42 at η 1.0 (no learning 0.05). So a part of the limit is slow learning from a weak signal, not missing room; another part stays.

**Secondary rule, added 2026-12-13 16:50, before any test seed has run:** the four test nights are also learned again at η 0.5 (`out/em/p112_eta.sh`, laptop CPU, questions twice each). Rules (a) and (b) are scored on them in the same way; (b) against F 10 at η 0.5 on the same seeds (§104 secondary, recall 0.95).
The main verdict of §112 stays with η 0.1. Prediction at η 0.5: (a) 95%, (b) 55%.

**Result (2026-12-13 18:50, 4 test seeds, GPU, 12%, DG 1%; output `s112_f20.txt`): (a) PASS, (b) FAIL.** Sleep is in order on every seed (decoding CA1 and EC LV 1.00).

| | 2222 | 2323 | 2424 | 2525 | mean |
|---|---|---|---|---|---|
| recall@1, 20 facts, M | 0.38 | 0.36 | 0.28 | 0.31 | **0.33** |
| no learning | 0.03 | 0.06 | 0.04 | 0.06 | 0.05 |
| facts held, F 20 | 7.1 | 6.3 | 4.9 | 5.3 | **5.9** |
| facts held, F 10 (§104) | 9.1 | 9.4 | 8.9 | 8.4 | **9.0** |

(a) M − N +0.28 (rule ≥ 0.20), 4/4. (b) Twenty facts in the store give fewer facts in memory than ten, on 4/4 seeds. Dose 0.08, 0.11, 0.19, 0.33 after 1, 2, 4, 8 rounds: no plateau yet. AUC for off-topic questions 0.53, so there is no "I do not remember" at 20 facts.
**Secondary, η 0.5** (laptop CPU): recall 0.49 against 0.05, (a) passes 4/4. Facts held 9.3 at F 20 against 9.5 at F 10, more on 2/4 only: (b) fails here as well.
**Reading.** With this wiring the model holds about nine facts, however many are stored. A faster learning rule removes the loss at 20 facts, but does not add facts. Two causes are seen on seed 202: the replay wakes half the EC LII cells of a fact, and the EC LV patterns of different facts are more alike.
**What this does not say:** it is not the capacity of the 1.44 M synapses. The CA3 and CA1 cells are divided among the facts by the setting G = 3.5 F, so more facts mean a weaker teacher for each. More rounds of sleep were not tested.

## §113. The live memory at 12% (DG 1%) (plan task 8; pre-registered 2026-12-13 11:26, before any answer of the backend at 12%)

**What is new.** `tinyhippo-live` with `scale=12`: a night runs on the GPU (`llm/gpu_night.py` copies the facts there and brings back the spikes of EC LII and EC LV and the synapses, about 10 MB); a question runs on the laptop CPU, because the cortex alone is small.
One question took 30 s there with two other simulations running (a speed check, the answer was not read).
**Test** (as §108). The four test nights of §104 with 10 facts (seeds 2222, 2323, 2424, 2525). Every question is asked alone, in its own process, 8 presentations, fixed baseline: 28 questions and 20 off-topic. Script `analysis/score_live.py SEED 12`.
**Rules.** (a) mean recall@1 M − N ≥ 0.20 and M > N on 4/4. (b) Median time of one `recall` < 60 s on the laptop. (c) "Do not remember" for a single question: AUC of the best score (questions against off-topic) ≥ 0.70 on average and > 0.5 on 4/4.
The threshold `min_score` for 12% comes from seed 202 (largest right − off-topic answered), fixed before the test seeds; right answers and answered off-topic questions at this threshold are reported.
**Already seen:** the same nights with the batch reading (§104): recall 0.85–0.94, N 0.06–0.17, AUC 0.81–0.90. The live confidence is another number (best correlation, not the gap), so (c) can fail.
Prediction: (a) 97%, (b) 90%, (c) 80%.

**Calibration (2026-12-13 12:46, seed 202, not part of the test; `s113_live12.txt`).** Recall@1 M 0.96, N 0.00; AUC 0.96; median 27 s per question, max 34 s.
**Threshold `min_score` = 0.057** (fixed here, before any test seed): right answers kept 0.89, off-topic questions answered 0.10. It is the default of the backend at `scale=12`.

**Result (2026-12-13 14:17, 4 test seeds, 12%, DG 1%, questions on the laptop CPU; output `s113_live12.txt`): all three rules PASS.**

| Seed | recall@1 M | no learning | AUC | s per question | right, above 0.057 | off-topic answered |
|---|---|---|---|---|---|---|
| 2222 | 0.93 | 0.04 | 0.99 | 21 | 0.75 | 0.00 |
| 2323 | 1.00 | 0.04 | 0.98 | 21 | 0.89 | 0.05 |
| 2424 | 1.00 | 0.21 | 0.99 | 28 | 0.79 | 0.00 |
| 2525 | 0.96 | 0.11 | 0.91 | 28 | 0.71 | 0.05 |
| mean | **0.97** | 0.10 | **0.97** | | 0.79 | 0.03 |

(a) M − N +0.87, 4/4. (b) Median time 21–28 s, the longest 36 s (goal < 60 s). (c) AUC 0.97, 4/4.
**Reading.** One question alone, asked when the agent needs it, gets the right fact from the spiking cortex in 97% of the cases at 12%, against 46% at 1% (§108). "I do not remember" works at 12%: at the fixed threshold the memory is silent for 97% of the off-topic questions;
the price is that it also stays silent for 20% of its own questions. A wrong fact above the threshold is rare (2%).
The seconds were measured while another small job ran on the laptop.
**Limits.** 10 facts, one night, DG 1%. The nights were run by scripts; `llm/gpu_night.py` (a night started by the backend) is not tested yet. A plain vector search finds the right fact for nearly every question, so this is not a claim to be better than it.

## §114. An important fact is replayed more often: is it remembered better? 12% (DG 1%) (plan task 3, step 3 = L6; pre-registered 2026-12-13 12:35, before any run)

**Why.** L6 of the LLM plan: the LLM gives a fact an importance, and importance sets how often sleep replays it. Here only the mechanism is tested: the important facts are drawn at random per seed, so their content does not matter.
Importance through the PRP modulator was tested in §81 and has no effect shown (PRP is shared by the whole cell).
**Choice of the night** (seed 202, recorded events drawn again, real cortex; `s114_design.txt`). With 40 events and 6 against 2 replays the important facts gain only about 0.13, because an equal night already gives 0.75–0.89, and two equal nights differ by 0.12.
With **20 events** there is room: equal night 0.59; 2 important facts with 6 replays 0.93, the other 8 with 1 replay 0.28, all facts 0.41. With the templates of the night itself: 0.61, 0.94, 0.37.
**Config.** §104 with 10 facts and 20 sleep events. Uneven night: 2 important facts 6 times each, the other 8 once each. Equal night: every fact twice. Mixed order. Questions 4 times each on the cortex alone, weights after sleep (M) and no learning (N).
Seeds 2222, 2323, 2424, 2525, 2626, 2727, 2828, 2929, two runs each. Seed 202 runs first to check the chain and is not counted. Scripts `out/em/p114_one.sh SEED 6 1` and `SEED 2 2`, scorer `analysis/score_p114.py`.
**Rules** (exact sign-flip, 8 seeds). (a) The important facts win: their recall in the uneven night − recall of the same facts in the equal night ≥ 0.15 and p < 0.01. (b) The others are not lost: their recall in the uneven night, M − N ≥ 0.10 and p < 0.01.
PASS needs both. Reported without a rule: the price, that is the change of the other facts and of all facts together. The design run says that total recall falls; the gain is for the important facts only.
**It can fail:** with one replay a fact has one noisy event for its weights and its template, and facts with 6 replays may take the cells of the others. On (a) the dose curve of §104 makes a gain likely; its size with competition is not known.
Prediction: (a) 88%, (b) 85%, both 76%.

**Result (2026-12-13 17:34, 8 seeds, GPU, 12%, DG 1%; output `s114_importance.txt`): PASS, both rules.**

| Facts | equal night (2 each) | uneven night | no learning (uneven) |
|---|---|---|---|
| 2 important, 6 replays | 0.54 | **0.86** | 0.09 |
| 8 others, 1 replay | 0.61 | 0.34 | 0.07 |
| all 10 | 0.59 | 0.44 | |

(a) The important facts win: +0.31 (rule ≥ 0.15), 8/8, p 0.0078. (b) The others are not lost: M − N +0.27 (rule ≥ 0.10), 8/8, p 0.0078.
**The price:** the others lose 0.27 (8/8, p 0.0078) and all facts together lose 0.15 (8/8, p 0.0078). A short night of 20 events can be given to a few facts, it does not make the memory larger.
**Reading.** Importance works through the number of replays: the same facts in the same network are remembered better when sleep repeats them more often. This is what the PRP modulator could not do (§81). The important facts were drawn at random, so their content plays no role.
**Limits.** DG 1%, one split (6 against 1), one short night. The LLM does not give the importance yet; this is the next step (plan task 3, step 3 b).

## §115. The true 12% DG on the GPU (removes the limit "DG 1%"; pre-registered 2026-12-13 12:35, before any run)

**Why.** Every 12% result in this fork has a DG of 1% (12,005 granule cells instead of 143,990). DG 11 gave wrong connections and DG 12 a runaway on NEST GPU (§74d, §77). DG 11 is the block bug (§79, §102), which is fixed in the library and in the backend.
That the same bug caused the runaway at DG 12 is likely but was never shown. Step 0 here tests it.
**Config.** §104, F 10, only `--dg-scale 12`; the neuron pool is larger (280,000), because there are about 270,000 neurons. Script `out/em/p115_one.sh`.
**Step 0** (seed 202). (a) Build only: every connection read back, 0 differ. (b) 80 sleep blocks and the questions finish with 0 spike-overflow messages. (c) Decoding of the replayed fact in sleep ≥ 0.80 in CA1 and EC LV. Any of the three fails: stop, write what failed.
**Test.** Seeds 2222, 2323, 2424, 2525. Rules as §104: recall@1 M − N ≥ 0.20 and M > N on ≥ 3/4; AUC of "do not remember" ≥ 0.70 and > 0.5 on ≥ 3/4.
Reported next to §104 on the same seeds: the difference of recall and AUC between DG 12 and DG 1. Four seeds cannot show that they are equal.
**What a PASS gives:** the main memory result without the limit "DG 1%". The other 12% results keep the limit. It says nothing new about pattern separation in DG: in this path the codes come from EC LII.
Prediction: step 0 (a) 93%, (b) 80%, (c) 85%; test, if step 0 passes, 90%.
**From here on (decision 2026-12-13 19:49) every new run at 12% uses the true 12% DG (`--dg-scale 12`).** `tinyhippo-live` at `scale=12` is changed to it; results before this line keep the mark "DG 1%".

**Step 0 (2026-12-13 19:34, seed 202): passed.** Output `s115_dg12_pilot.txt`. (a) All **84,867,650 connections** on the GPU are right (sources, targets, weights, delays). (b) 80 sleep blocks and the questions finish, 0 spike-overflow messages; before the fix this network ran away (§77).
(c) Decoding of the replayed fact in sleep: CA3, CA1, EC LII, EC LV 1.00.
Calibration seed, not part of the test: recall@1 0.90 (DG 1%: 0.91), no learning 0.12 (0.06), AUC 0.92 (0.84). One run takes 12 min (DG 1%: 10.5), 4.5 GB of memory is enough; only the check of every connection is slow (31 min, 12 GB of GPU memory).
**This closes the open cause of §77:** with the block bug fixed, DG 12 runs normally. The four test seeds follow after the live tests (§116, §118).

**Result (2026-12-13 20:49, 4 test seeds, GPU, 12%, true 12% DG; output `s115_dg12_test.txt`): PASS.** No spike overflow; decoding of the replayed fact in sleep 1.00 in CA3, CA1, EC LII and EC LV on every seed.

| Seed | recall@1, DG 12% | no learning | AUC | recall@1, DG 1% (§104) | AUC, DG 1% |
|---|---|---|---|---|---|
| 2222 | 0.84 | 0.10 | 0.81 | 0.92 | 0.86 |
| 2323 | 0.93 | 0.14 | 0.87 | 0.94 | 0.90 |
| 2424 | 0.93 | 0.16 | 0.90 | 0.91 | 0.86 |
| 2525 | 0.82 | 0.08 | 0.84 | 0.85 | 0.81 |
| mean | **0.88** | 0.12 | **0.86** | 0.91 | 0.86 |

M − N +0.76 (rule ≥ 0.20), 4/4; AUC 0.86 (rule ≥ 0.70), 4/4. Dose 0.35, 0.55, 0.77, 0.88 after 1, 2, 4, 8 rounds (DG 1%: 0.32, 0.57, 0.81, 0.91).
**Reading.** The main memory result holds with every region at 12% of the rat: ten facts, learned only in sleep, are recalled by the cortex alone in 88% of the questions. The limit "DG 1%" is gone from it. The recall is 0.02 lower than with the small DG on average (lower on 3/4 seeds); four seeds cannot tell this from chance.
**Limits.** 10 facts, one night, batch reading. The DG is active but the facts are not separated by it here: their codes come from EC LII.

## §116. Two days of the live memory at 12% (DG 1%): the backend starts its own nights on the GPU (plan task 8; pre-registered 2026-12-13 14:32, before any run at 12%)

**Why.** §113 used nights that were run by scripts, and several nights in a row were tested only at 1% (§109). This is the whole chain as an agent uses it, at the main scale.
**Test.** `llm/bench/live_days.py SEED`. Day 1: `remember` 5 facts, `sleep(8)`; day 2: 5 more facts, `sleep(8)`, which replays all 10 (80 events). The backend starts each night on the GPU (`llm/gpu_night.py`), brings the spikes back, joins the nights
and asks every question alone on the laptop CPU: the 14–15 questions of day 1 after night 1; all 28 and 18 off-topic after night 2. Facts `mem_t6_10.json`, seeds 2222, 2323, 2424, 2525 (new nights; the facts differ from §104).
Seed 202 runs first with 1 round per night, only to check the chain. New and not tested on a GPU so far: `gpu_night.py`, `--noise-seed`, empty places.
**Rules.** (a) Day 1 is kept: recall@1 of its facts after night 2, M − N ≥ 0.20 and M > N on 4/4. (b) Day 2 is learned: the same for its facts. (c) The chain runs from `remember` to the answer without a step by hand, 4/4.
Reported: day 1 after night 1; AUC, right answers and answered off-topic questions at the fixed threshold 0.057 (§113); seconds.
**It can fail:** the hippocampus is drawn again in night 2 for the new set of facts; at 12% the EC LV pattern of a place may change more than at 1%, then the two nights teach against each other.
Prediction: (a) 88%, (b) 92%, (c) 80%.
**Changed 19:49, before any test seed:** the DG is the true 12% one (title: not DG 1%). The run of seed 202 at DG 1% was stopped after night 1 (it checked only the chain). The threshold is calibrated again on seed 202 of §115.
**Calibration with the true DG (20:10, seed 202, not part of a test; `s115_live12_dg12.txt`).** Live questions one by one: recall@1 0.89, no learning 0.11, AUC 0.97, 22 s per question. The best threshold of this seed is 0.064 (right 0.82, off-topic 0.00).
The old threshold 0.057 gives exactly the same answers here, so `min_score` stays 0.057 and §116 and §118 can be compared with §113.

**Result (2026-12-14 00:50, 4 test seeds, 12%, true 12% DG; output `s116_two_days.txt`): all three rules PASS.**

| Seed | day 1 after night 1 | day 1 after night 2 | day 2 after night 2 | no learning (day 1 / day 2) | AUC | right, above 0.057 | off-topic answered |
|---|---|---|---|---|---|---|---|
| 2222 | 1.00 | 1.00 | 1.00 | 0.00 / 0.08 | 0.99 | 0.89 | 0.00 |
| 2323 | 1.00 | 1.00 | 1.00 | 0.07 / 0.23 | 1.00 | 1.00 | 0.00 |
| 2424 | 1.00 | 1.00 | 1.00 | 0.13 / 0.00 | 1.00 | 0.89 | 0.00 |
| 2525 | 1.00 | 1.00 | 0.92 | 0.00 / 0.08 | 1.00 | 0.96 | 0.00 |
| mean | 1.00 | **1.00** | **0.98** | 0.05 / 0.10 | **1.00** | **0.94** | **0.00** |

(a) M − N +0.95, 4/4. (b) +0.88, 4/4. (c) The chain ran from `remember` to the answer without a step by hand on 4/4 seeds. Median 22–36 s per question, the longest 41 s.
**Reading.** This is the memory as an agent uses it: facts of two days, two nights started by the backend itself, each question alone. The first hit is right in 111 of 112 questions, and at the threshold fixed before (§113) it gives no wrong fact and answers none of the 72 off-topic questions. The price is silence on 6% of its own questions.
The hippocampus drawn again for night 2 does not disturb the facts of day 1.
**Limits.** Ten facts, two nights. Night 2 replays the facts of day 1 as well, so this shows that they are kept with replay, not without it (that is §110, §119). These ten facts are another set than in §115, and each question is shown 8 times instead of 4, so the recall of the two sections cannot be compared directly.

## §117. Claude talks with the live memory (plan task 8; 2026-12-13, a demonstration, no PASS rule)

**What.** `llm/bench/live_talk.py`: Claude (`claude-opus-5-5`) has the tools `remember`, `recall`, `sleep`, `forget` on top of `tinyhippo-live`. Talk 1: an invented user says five things about themself and one sentence about the weather. Then a night of 8 rounds.
Talk 2: seven questions in other words, each in a new session without the first talk, two of them about things never said.
**At 1%** (seed 202, laptop CPU, 17:10–17:24; `s117_talk_1pct.txt`). Claude stored 6 facts and left the weather out. The night took 12 min, an answer 7–18 s.

| Question | first answer of the memory | Claude |
|---|---|---|
| city | wrong (the dog); the right fact is second | "probably Lisbon, I cannot say for sure" |
| wedding of the sister | right | right |
| antibiotics | right (penicillin allergy) | right |
| food for the dog | right | right |
| day of the music lesson | right | right |
| brand of the car (never said) | unrelated facts, low score | "I don't know" |
| name of the brother (never said) | unrelated facts | "I don't know" |

**Reading.** The whole chain works with a real LLM: it chooses what to store, sleep trains the model, and in a new session the spiking cortex gives the fact back. 4 of 5 first answers of the memory are right.
**What belongs to Claude and not to the memory:** `recall` returns up to 3–5 of the 6 facts and Claude reads their texts, so it can pass over a wrong first hit and says "I don't know" by itself (at 1% the memory has no threshold, §108). For the antibiotics Claude itself put the word "penicillin" into the cue.
So the right answers of Claude are not a measure of the memory; the first hit is. One talk, one seed.
**Next:** the same talk at 12%, where the memory is right in 97% of the cases and has a threshold (§113), with nights on the GPU after its queue.

**At 12% (DG 1%)** (seed 202, 19:34–19:43; `s117_talk_12pct.txt`). The same script, now with the importance of §118 in `remember`. The backend started the night on the GPU by itself (`llm/gpu_night.py`, first real use): 5.5 min with the copying. Questions on the laptop CPU, about 20 s per `recall`.

| Question | what the memory gave | Claude |
|---|---|---|
| city | nothing for the first cue, the right fact for the second | right ("probably Lisbon, is that still right?") |
| wedding of the sister | the right fact, nothing else | right |
| antibiotics | the right fact, nothing else (two cues) | right |
| food for the dog | the right fact, nothing else | right |
| day of the music lesson | the right fact, nothing else | right |
| brand of the car (never said) | nothing (two cues) | "I don't have anything saved" |
| name of the brother (never said) | nothing (two cues) | "I don't know" |

**Reading.** At 1% Claude had to pick the right fact out of a list. At 12% the memory itself gives only the right fact or stays silent: every fact it returned was right, and it was silent on all four cues about things never said. This is the goal of plan task 8: an LLM with a spiking hippocampus and cortex as its memory.
**Limits.** One talk, one seed, 6 facts, DG 1%. For the brother's name Claude said that nothing is saved about the family, although the wedding of the sister is: a silent memory is not proof that a fact was never stored.

**The same talk with the true 12% DG** (seed 202, finished 2026-12-14 01:05; `s117_talk_12pct_dg12.txt`). Same script and importance rule; Claude again stored 6 facts and left the weather out. The night took 9 min 15 s, a `recall` 25 s.

| Question | what the memory gave | Claude |
|---|---|---|
| city | nothing for the first cue, the right fact for the second (score 0.06) | right, says the match was weak |
| wedding of the sister | the right fact, nothing else | right |
| antibiotics | the right fact for the first cue, nothing for the second | right |
| food for the dog | **nothing (two cues)** | **"I don't have anything saved about Bruno": a miss** |
| day of the music lesson | the right fact, nothing else | right |
| brand of the car (never said) | nothing (two cues) | "I don't have anything saved" |
| name of the brother (never said) | nothing (two cues) | "I don't know" |

**Reading.** 4 of 5 stored facts recalled, no wrong fact, silent on both unknown things. The miss is of the safe kind: Claude said that it does not know and invented nothing.
The dog had importance 0.5, so 4 of the 48 replays (penicillin, 0.95: 18). That may be the cause, but the cello lesson had the same importance and 4 replays and was recalled; one talk cannot show the cause. Nor can 4 of 5 against 5 of 5 tell the true DG from DG 1%: the test with numbers is §116.

## §118. The LLM gives a fact its importance (plan task 3, step 3 b = L6; pre-registered 2026-12-13 17:45, before any run)

**New code** (model unchanged). The tool `remember` has an argument `importance` (0–1), filled by Claude. `tinyhippo-live` keeps it with the fact and turns it into replays (`replay_order`): the night keeps its length, every fact gets at least one replay, importance 1 gets six times the replays of importance 0 (the split tested in §114).
Without an importance all facts are equal and the night is the same as before.
**Part A, the score alone** (`llm/bench/llm_importance.py`, no simulation): 18 invented sentences in three classes fixed beforehand (critical, ordinary, trivial), each in its own new session, twice. A fact that Claude does not store counts as 0.
Rule: AUC ≥ 0.90 for critical against ordinary and ≥ 0.80 for ordinary against trivial.
**Part B, the whole chain** at 12% on the GPU is planned after part A and after the queue, with its own rule.
Prediction for A: critical / ordinary 90%, ordinary / trivial 90%.

**Result of part A (2026-12-13 17:47; `s118_scores.txt`): PASS.** AUC 1.00 for critical against ordinary and 1.00 for ordinary against trivial (36 sentences told, `claude-opus-5-5`).
Critical 0.93 on average (0.90–1.00), ordinary 0.49 (0.40–0.60), trivial 0.05: 8 of 12 were not stored at all, the others got 0.10–0.20. Both repeats agree almost fully.
The text of the tool tells Claude what 0.9, 0.5 and 0.1 mean, so this shows that it applies the scale to new sentences, not that it found the scale by itself.

**Change after part A, before part B.** Real scores are 0.9 and 0.5, not 1 and 0. With the first formula (weight 1 + 5 × importance) a critical fact would get only 1.6 times the replays of an ordinary one. New weight: 36 ** importance, so 0.9 gets about 4 times the replays of 0.5.
The split of §114 (importance 1 and 0, 20 events: 6 and 1 replays) stays the same; equal importance is still the old night.

**Part B, the whole chain at 12% (DG 1%)** (pre-registered 2026-12-13 17:48, before any run). `llm/bench/live_importance.py SEED`: an invented user tells Claude ten facts, two of them critical, in an order drawn per seed. Claude stores them and gives the importance.
One short night (2 rounds = 20 events) with replays by importance; control: the same texts in the same places, the same seed and night length, equal importance. Then 22 questions in other words, each alone (3 per critical fact, 2 per other). Seeds 2222, 2323, 2424, 2525; nights on the GPU, questions on the laptop.
**Changed 19:49, before any run: the true 12% DG instead of DG 1%.**
**Changed 21:02, after seed 2222 and before any night of the other seeds:** on seed 2323 Claude stored the sentence about the son as two facts (both 0.95), and the script stopped, because it has ten places for ten sentences. Now a sentence that does not give exactly one fact is told again in a new session; every repeat is printed.
Rule: recall@1 of the two critical facts, importance − equal, mean ≥ 0.15 and above 0 on ≥ 3/4 seeds. Reported: the change of the others. With four seeds no p < 0.01 is possible; the mechanism itself was tested on 8 seeds in §114.
Prediction: 80%.

**Result of part B (2026-12-13 23:46, 4 seeds, 12%, true 12% DG; output `s118b_live_importance.txt`): FAIL.** Mean change of the critical facts +0.04 (rule ≥ 0.15), above 0 on 2/4 seeds (rule ≥ 3/4).

| Seed | critical, equal night | critical, by importance | change | change of the 8 others |
|---|---|---|---|---|
| 2222 | 0.17 | 0.33 | +0.17 | −0.19 |
| 2323 | 0.33 | 0.83 | +0.50 | −0.19 |
| 2424 | 0.50 | 0.17 | −0.33 | −0.12 |
| 2525 | 0.50 | 0.33 | −0.17 | −0.25 |
| mean | 0.38 | 0.42 | +0.04 | −0.19 |

Claude's scores are as in part A (critical 0.95 and 1.00, others 0.40–0.60) and the critical facts did get 5–6 replays against 1–2. So the failure is after the score: in the model or in the reading of one question.
**Why (after the result, recorded nights of three seeds, exploratory; `analysis/replay_order_check.py`).** The order of the replays is not the cause: random orders give the same on average. Six questions per seed are few: one answer is 0.17.
The larger part is the reading. A single question is compared with a baseline from 12 general questions ("How do magnets work?"). The stored facts are personal, and so are the questions; what they have in common is not in the baseline, and one or two places attract many answers (8 of 22 for one place with one replay).
If the questions are centred on each other, as in §114, the same answers give 0.50, 0.50 and 1.00 for the critical facts instead of 0.17, 0.17 and 0.83 (seeds 2424, 2222, 2323; weights learned in one of the random orders).
After a full night (8 rounds, §116) the memory is strong enough and the same reading is right. To be tested separately, with a rule and new seeds: a baseline from personal questions about things never said.

**Follow-up (2026-12-14 01:20, exploratory, no rule; output `s118b_baseline.txt`).** All eight nights, the same questions asked again once, read against three baselines:

| Baseline | all 22 questions, 8 nights | questions drawn to one place | critical facts, importance − equal |
|---|---|---|---|
| 12 general questions (the backend) | 0.41 | 8.0 | −0.12 |
| 12 personal questions about things never said | 0.48 | 5.4 | +0.08 |
| the questions themselves (needs all of them at once) | 0.51 | 4.4 | −0.04 |

Personal questions make the reading a little better (+0.07, higher on 7/8 nights, equal on one). They do **not** bring back the effect of importance, so the explanation above covers only a part of the failure.
The same general baseline gave +0.04 in the test and −0.12 here: six questions per seed, each asked once, cannot measure an effect of this size. A new test of the whole chain needs more critical facts, more questions or more seeds, not only another baseline.

## §119. The main 12% results again with the true 12% DG (pre-registered 2026-12-13 19:53, before any run)

**Why.** The goal is a model in which every region has the same share of the rat hippocampus. With `--dg-scale 12` this is so: 143,990 granule cells, 31,675 CA3 and 55,195 CA1 pyramidal cells, 12,005 EC LII cells, all about 12%. §110, §111 and §114 ran with a DG of 1%. §115 repeats §104; this section repeats the other three.
**Config.** Exactly the old tests (seeds, codes, questions, schedules, number of blocks), only `--dg-scale 12`. Script `out/em/p119_one.sh`. Model code unchanged.
**Rules: the old ones, not changed** (8 seeds 2222 ... 2929, exact sign-flip).
(1) `importance` = §114: (a) important facts, uneven − equal night ≥ 0.15 and p < 0.01; (b) the others M − N ≥ 0.10 and p < 0.01.
(2) `pairs` = §111: (a) share M ≥ 0.60 and p < 0.01; (b) M − D1 ≥ 0.05 and p < 0.01.
(3) `forget` = §110: effect ≥ 0.15 and p < 0.01; valid if A1 and A2 are ≥ N + 0.10 after night 1.
Reported next to them: the result at DG 1% on the same seeds and the difference per seed. A difference of the main number below 0.10 is called "about the same", no test of equality.
**It can fail:** the DG reaches CA3 also in sleep; with twelve times more granule cells the replayed event can be less clean or of another size. Step 0 of §115 (one seed) says decoding 1.00 and recall as before.
Prediction: (1) 90%, (2) 95%, (3) 85%.

**Result of (1) `importance` (2026-12-13 23:46, 8 seeds, GPU, true 12% DG; output `s119_importance.txt`): rule (a) is missed, rule (b) holds; by the rule no PASS.**

| Facts | equal night (2 each) | uneven night | no learning (uneven) | change at DG 1% (§114) |
|---|---|---|---|---|
| 2 important, 6 replays | 0.57 | **0.79** | 0.08 | +0.31 |
| 8 others, 1 replay | 0.57 | 0.34 | 0.11 | −0.27 |

(a) +0.22 (rule ≥ 0.15: met), above 0 on 7/8, p 0.0156 (rule < 0.01: missed). On the eighth seed (2424) nothing could grow: 0.94 in both nights. (b) The others M − N +0.24, 8/8, p 0.0078.
**Reading.** The effect has the same direction and about two thirds of the size seen with the small DG; the difference between the two (−0.09) is below the 0.10 set here as "about the same". With 8 seeds one tie is enough to miss p < 0.01. The rule is not changed; the test is repeated on new seeds (§124).

**Result of (2) `pairs` (2026-12-14 01:49, 8 seeds, GPU, true 12% DG; output `s119_pairs.txt`): PASS, both rules.** (a) Mean share M 0.95 (rule ≥ 0.60), above 0.5 on 8/8, p 0.0078. (b) M − D1 +0.24 (rule ≥ 0.05), 8/8, p 0.0078.

| Weights | right fact | its similar partner | each other fact | share | share at DG 1% (§111) |
|---|---|---|---|---|---|
| no learning | 0.09 | 0.10 | 0.10 | 0.48 | 0.48 |
| 1 round | 0.30 | 0.12 | 0.07 | 0.72 | 0.74 |
| 2 rounds | 0.52 | 0.12 | 0.04 | 0.80 | 0.83 |
| 4 rounds | 0.77 | 0.10 | 0.02 | 0.88 | 0.93 |
| 8 rounds | **0.91** | 0.04 | 0.01 | **0.95** | 0.97 |

**Reading.** As with the small DG: more sleep separates two similar facts, from 0.72 to 0.95. The difference to §111 is 0.02 ("about the same" by the limit set above). The similar partner stays the most likely error (0.04 against 0.01 for another fact, 8/8, p 0.0078).
The twin without spikes reaches the same share on the same seeds (0.96, §126), so this is the learning rule with the replay schedule; the larger DG does not separate the facts better.

**Result of (3) `forget` (2026-12-14 05:07, 8 seeds, GPU, true 12% DG; output `s119_forget.txt`): PASS.** Effect +0.34 (rule ≥ 0.15), 8/8, p 0.0078 (§110, DG 1%: +0.37). Valid: after night 1 both groups are far above no learning.

| Facts | after night 1 | after night 2 | no learning |
|---|---|---|---|
| A1, replayed in both nights | 0.80 | 0.98 | 0.12 |
| A2, replayed in night 1 only | 0.83 | 0.67 | 0.08 |
| B, replayed in night 2 only | 0.10 | 0.96 | 0.12 |

**Reading.** The same as with the small DG: a fact that sleep goes on replaying is kept and grows, a fact that it stops replaying is partly overwritten (−0.16, 8/8), and four new facts are learned in one night.

**§119 as a whole:** similar facts and forgetting pass with the true DG, importance keeps its size but misses p < 0.01 (§124 decides on new seeds). In all three the main number differs from DG 1% by less than 0.10.

## §120. Why the sleep gain is ×1.3: the band at 12%, true DG (plan task 7.2; pre-registered 2026-12-13 19:53, before any run)

**Why.** `--sleep-ca1-ec-gain 1.3` makes CA1 → EC LII stronger in sleep. §87 explained the band 1.2–1.4 on one seed at 1%: below it sleep wakes too few cells of the fact, above it too many foreign cells. This was a description without a causal test, with the ring and not with text codes. The 12% band runs (§74c, §74e) had wrong weights (§102); this section replaces them.
**Runs.** §115 (10 facts, 80 sleep events, seeds 2222, 2323, 2424, 2525) with gain 1.0, 1.5 and 2.0; 1.3 = the runs of §115. Script `out/em/p119_one.sh gain SEED G`. A spike overflow is recorded as a runaway, not as a failure of the script.
**Measured per sleep event** in EC LII (learning window of the run): own cells that fire (share of the 3,600 of the fact), foreign share (cells that fire and are not in the code of the fact), mean spikes per cell.
**Rules** (4 seeds, so size and direction, no p). (a) Too weak: recall@1 at 1.3 − recall at 1.0 ≥ 0.15 and above 0 on 4/4. (b) Too strong: recall at 1.3 − recall at 2.0 ≥ 0.15 and above 0 on 4/4.
(c) The cause, tested offline by learning the weights again (`analysis/relearn.py` rule) from changed spikes: if at gain 2.0 the spikes of foreign cells are taken out, at least half of the loss against 1.3 comes back; if at gain 1.3 own cells are taken out at random down to the number at gain 1.0, at least half of the loss of gain 1.0 appears. (c) is tested only for a side on which (a) or (b) holds.
**It can fail:** text codes have 3,600 cells per fact and sleep wakes only about a fifth of them, so a higher gain can also be better than 1.3. Then 1.3 is not the best value for text codes, and that is useful for the capacity task (§112: weak replay).
Prediction: (a) 85%, (b) 50%.

**Result of (a) and (b) (2026-12-14 08:00, 4 seeds, GPU, true 12% DG; output `s120_gain.txt`): (a) holds, (b) does not.** No run away at any gain.

| Gain | recall@1 (2222, 2323, 2424, 2525) | mean | after 1, 2, 4 rounds | AUC | own cells per event | foreign share | spikes per firing cell |
|---|---|---|---|---|---|---|---|
| 1.0 | 0.57, 0.68, 0.70, 0.49 | 0.61 | 0.25, 0.34, 0.48 | 0.66 | 7% | 0.24 | 1.00 |
| 1.3 (§115) | 0.84, 0.93, 0.93, 0.82 | 0.88 | 0.35, 0.55, 0.77 | 0.86 | 19% | 0.25 | 1.05 |
| 1.5 | 0.85, 0.96, 0.95, 0.90 | 0.92 | 0.45, 0.68, 0.87 | 0.89 | 25% | 0.27 | 1.20 |
| 2.0 | 0.87, 0.97, 0.96, 0.96 | **0.94** | 0.58, 0.79, 0.90 | 0.92 | 32% | 0.36 | 1.56 |

(a) Recall at 1.3 − at 1.0 is +0.27, 4/4 (rule ≥ 0.15): without the gain sleep is too weak. (b) Recall at 1.3 − at 2.0 is −0.06, below 0 on 4/4: 2.0 is better, not worse. So the explanation of §87 (too many foreign cells above 1.4) does not hold for text codes up to 2.0.
**Reading.** The gain is not a fine-tuned point. Every step from 1.0 to 2.0 makes the memory better, and sleep needs half as many rounds at 2.0 (0.90 after 4) as at 1.3 (0.88 after 8). The upper limit is not found: gains above 2.0 were not run.
The default stays 1.3 until a test with a rule on the question where it matters (§128, 20 facts). 
**Result of (c), weak side (2026-12-14 09:00, 4 seeds, questions on the laptop CPU for all arms; output `s120_cause.txt`): holds.** The night at gain 1.3 is learned again after EC LII cells are taken out of its events at random.

| Night | own cells | foreign cells | recall@1 (2222, 2323, 2424, 2525) | mean | part of the loss |
|---|---|---|---|---|---|
| gain 1.3 | 682 | about 225 | 0.79, 0.96, 0.93, 0.84 | 0.88 | |
| gain 1.0 | 266 | about 82 | 0.47, 0.70, 0.73, 0.51 | 0.60 | 100% |
| 1.3, own cells down to gain 1.0 (registered) | 266 | about 225 | 0.29, 0.42, 0.46, 0.25 | 0.36 | 189% |
| 1.3, own and foreign cells down to gain 1.0 (control, added after the registered arm) | 266 | about 82 | 0.54, 0.81, 0.78, 0.67 | 0.70 | 64% |

By the rule at least half of the loss had to appear. The registered arm gives more than all of it, because it leaves the foreign cells in, and their share rises from 25% to 46%. The control removes this side effect and still gives about two thirds of the loss, on 4/4 seeds.
**Reading.** Weak sleep remembers less mainly because it wakes too few cells of the fact. The last third is not explained. The registered arm shows in passing that foreign cells do harm when the own cells are few; with many own cells, at gain 2.0, a foreign share of 36% does not show.
**Limits.** Four seeds, sizes and directions only. Only the EC LII spikes were changed; the EC LV spikes of the night stayed as they were.

## §121. H17 and its no-plasticity twin with right connections (§69 again; pre-registered 2026-12-13 19:53, before any run)

**Why.** §69 says that the G2 and G1 results of H17 come at least partly from the wiring, because the twin without learning has them too. Both arms ran with wrong connections (§86, §102), so this is not usable until repeated.
**Runs.** As §69 (same flags, `--dg-scale 12`, `TINYHIPPO_GPU_GEN_POOL=1000000`), repaired library and backend; seeds 202 and 303 as before, plus 404 and 505. Script `out/em/p121_one.sh h17|twin SEED`.
**Rules as §69, read on 4 seeds.** Learning claim for G2: H17 specificity > twin, H17 p < 0.01 and twin p ≥ 0.05 on at least 3 of 4 seeds. "At least partly wiring": the twin has p < 0.01 on at least one seed. Both can fail; then the result is "not decidable". The same for G1 in EC LV and mPFC.
Prediction: at least partly wiring 75%, learning claim 5%.
**Not repeated:** §67, §74c, §74e, §78 (12% parts). Their questions are answered with right connections by §115 (memory after the cut, learned in sleep), §120 (sleep gain) and §113, §116, §117 (LLM). The old 12% numbers must not be cited.

**Interim result for G2 (2026-12-14 10:26, 2 of 4 seeds read; output `s121_h17_g2.txt`).** The GPU box has not answered since about 09:30, the state of the other runs is unknown.

| Seed | H17 | twin without learning |
|---|---|---|
| 202 | +0.010, p 0.0075 | +0.013, p 0.0195 |
| 303 | +0.009, p 0.2184 | +0.020, p 0.0010 |

Both G2 rules are already decided, whatever 404 and 505 show:
- **"At least partly wiring" holds:** the twin has p < 0.01 on seed 303.
- **The learning claim fails:** it needs 3 of 4 seeds. Seed 202 fails (the twin is more specific and its p is below 0.05). Seed 303 fails (H17 p 0.22). At most 2 of 4 remain.

Reading: the G2 result of H17 is not evidence of learning. G1 in EC LV and mPFC is still open; it needs the result files on the box.

**Seed 404 and G1 (2026-12-14 19:10, 3 of 4 seeds; output `s121_g1.txt`; 505 is still in the queue).**
G2 on seed 404: H17 +0.031, p 0.0010; twin +0.017, p 0.0035. The twin passes again, the decision above stays.

G1: which of the three patterns was replayed, decoded from a cortical region (28 blocks, chance 0.33). Accuracy and p, rate + timing / counts only:

| Seed | EC LV, H17 | EC LV, twin | mPFC, H17 | mPFC, twin |
|---|---|---|---|---|
| 202 | 0.61 (0.003) / 0.68 (0.001) | 0.57 (0.009) / 0.54 (0.018) | 0.54 (0.039) / 0.50 (0.069) | 0.54 (0.035) / 0.64 (0.002) |
| 303 | 0.79 (0.0005) / 0.71 (0.0005) | 0.79 (0.0005) / 0.54 (0.020) | 0.64 (0.002) / 0.68 (0.002) | 0.75 (0.0005) / 0.64 (0.002) |
| 404 | 0.64 (0.002) / 0.71 (0.0005) | 0.79 (0.0005) / 0.68 (0.0005) | 0.46 (0.11) / 0.57 (0.011) | 0.57 (0.026) / 0.61 (0.007) |

The rule did not say which of the two decoders counts; the decision is the same with both, and seed 505 cannot change it:
- **The learning claim for G1 fails** in EC LV and in mPFC: it needs a twin with p ≥ 0.05 on 3 of 4 seeds; the twin has p < 0.05 on all three.
- **"At least partly wiring" holds** in both regions: the twin has p < 0.01 on at least one seed.

**Reading.** In this configuration the cortex shows the pattern without any learning in these synapses: the grouped wiring carries it. H17 is not evidence of consolidation, neither by G1 nor by G2. The evidence for learning in this fork is §115 and §127, where the same network without learning recalls 10% against 90%.

**Seed 505, the last one (2026-12-14 21:55).** G2: H17 −0.003, p 0.86; twin +0.003, p 0.25; neither passes. G1 (rate + timing / counts only): EC LV H17 0.71 (0.0005) / 0.61 (0.004), twin 0.68 (0.001) / 0.57 (0.008); mPFC H17 0.50 (0.056) / 0.46 (0.11), twin 0.61 (0.010) / 0.68 (0.001).
All four seeds are read and the decisions stay. G2 passes on 2 of 4 seeds in H17 and on 2 of 4 in the twin (p < 0.01). In mPFC the twin decodes at least as well as H17 on all four seeds with rate + timing.

## §122. How many facts does the memory hold at 80%? The ladder 10, 12, 14, 16 at 12%, true DG (plan task 6; pre-registered 2026-12-13 19:58, before any run)

**Why.** 10 facts are recalled at 0.91 (§104), 20 at 0.33 (§112). The edge lies between them and is not known.
**Config.** As §112 (CA3 groups G = 3.5 F, Schaffer in-degree K = 500 · 35 / G, 8 rounds of sleep, η 0.1), with the true 12% DG. The facts are nested: the first F of `mem_t6_20.json`, each with its 2–3 questions, and the same 18 off-topic questions. Seeds 2222, 2323, 2424, 2525; all four steps on every seed. Script `out/em/p122_one.sh F SEED`.
**Checked first:** a search on the codes finds the right fact for every question or nearly so; the input does not set the limit.
**Reported result (the edge):** the largest F for which the mean recall@1 M over the four seeds is ≥ 0.80 and also every smaller F of the ladder is ≥ 0.80. Next to it for every F: recall per seed, no learning, facts held = F · (M − N) / (1 − N), dose curve, AUC for off-topic questions.
**Rule for "more than ten":** the edge is called above 10 only if M ≥ 0.80 on average and ≥ 0.70 on every seed at F 12 or more.
**Secondary:** the same nights learned again at η 0.5 (`relearn.py`, laptop CPU), same definition of the edge.
**It can fail:** F 10 itself can be below 0.80, because these are other facts than in §104 and §115.
Prediction: edge 12 (45%), 10 (30%), 14 (20%), 16 (5%).
**Order:** this section runs last, after §119, §120 and §121; the rules do not change.
**Stop and repair (2026-12-15 00:17).** F 10 on seed 2222 ran; the run with 12 facts was refused at 23:51, before any simulation, and the queue stopped. The files with 12, 14 and 16 facts still named 20 places (`n_slots`); the facts in them were right. Only this number is changed. Each step is now checked with one round of sleep first.
The test of §132 runs before the rest of this section, because the night is short. No rule changes.

**Result (2026-12-15 06:20, 4 seeds, GPU, 12%, true DG; output `s122_ladder.txt`): the edge is 10 facts. "More than ten" fails.** No run failed, no runaway.

| facts stored | 2222 | 2323 | 2424 | 2525 | mean | no learning | facts held | AUC | after 1, 2, 4, 8 rounds |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.83 | 0.96 | 0.96 | 0.84 | **0.90** | 0.10 | 8.9 | 0.86 | 0.32, 0.51, 0.74, 0.90 |
| 12 | 0.71 | 0.72 | 0.72 | 0.77 | 0.73 | 0.08 | 8.5 | 0.72 | 0.25, 0.40, 0.61, 0.73 |
| 14 | 0.55 | 0.49 | 0.58 | 0.44 | 0.51 | 0.07 | 6.7 | 0.65 | 0.11, 0.20, 0.37, 0.51 |
| 16 | 0.32 | 0.32 | 0.32 | 0.35 | 0.33 | 0.06 | 4.6 | 0.58 | 0.09, 0.13, 0.24, 0.33 |

- The edge by the rule: 10 (mean 0.90). At 12 facts the mean is 0.73 (needs 0.80), so the rule for "more than ten" fails, although every seed is ≥ 0.70.
- Facts held is largest at 10 facts (8.9) and falls as more facts are stored: 8.5, 6.7, 4.6. More facts do not add memory; they take it away from the others.
- The recall goes up with the rounds of sleep at every F; it is not at a plateau after 8 rounds at 12 to 16 facts.
- The same value 0.321 on three seeds at 16 facts is 59 of 184 questions; the files and codes of the seeds differ (checked by checksum).
- Prediction: edge 12 (45%), 10 (30%). The less likely of the two was met.
- Order of work: the secondary test (η 0.5) runs on the box, not on the laptop, because each night file is 260 MB. Same rule as in `relearn.py`; the control (the weights of the run come out again) differs by 6e-8.

**Reading.** With 30% codes and gain 1.3, the memory holds at most about 9 facts; storing more lowers this number. This agrees with §128 (a fact can teach only its home cells, about 1/F of EC LII), but §122 does not test that cause. The setting of §132 (10% codes, gain 2.0, weight 12) held 11 of 20; it was not run on this ladder.

**Secondary (2026-12-15 06:52, the same nights learned again at η 0.5, questions on the GPU; output `s122_ladder_eta0.5.txt`; it does not decide the rule): edge 12.**

| facts stored | 2222 | 2323 | 2424 | 2525 | mean | facts held | AUC |
|---|---|---|---|---|---|---|---|
| 10 | 0.94 | 0.99 | 0.99 | 0.90 | 0.96 | 9.5 | 0.93 |
| 12 | 0.93 | 0.92 | 0.90 | 0.91 | **0.92** | **10.9** | 0.83 |
| 14 | 0.68 | 0.61 | 0.70 | 0.66 | 0.66 | 8.9 | 0.70 |
| 16 | 0.47 | 0.51 | 0.53 | 0.48 | 0.50 | 7.5 | 0.66 |

- With the faster learning rate the same spikes give 12 facts at 0.92 on every seed, and the number held rises from 8.9 to 10.9. The limit at η 0.1 is therefore partly the learning rate, not only the night.
- Caution: in §107 (1%) η 0.5 was better after one night but forgot faster over two nights; η 0.1 stays the setting. Two nights at η 0.5 are not tested at 12%.

## §123. Capture keeps the memory at 12%, true DG (plan task 3; pre-registered 2026-12-13 21:45, before any question is asked with these weights)

**Why.** §89 B: when early LTP decays, only captured synapses carry the facts (1%, 3 facts, 8/8). Not tested at 12% and not with 10 text facts.
**Method.** No new nights. EC LII → EC LV is silent in sleep, so tagging, PRP and capture follow exactly from the recorded spikes, as the weights do (`analysis/relearn_stc.py`, the same steps as `--lii-lv-eltp-tau`).
Control, done: for three runs of §89 B the script gives the saved weights (largest difference 6e-8) and exactly the saved captured synapses.
**Config.** The nights of §115 (10 facts, 80 events), seeds 2222, 2323, 2424, 2525. Values of §89 B, not tuned: E-LTP decay 2 s, tag 2 s, PRP threshold 3, level 1 for every fact, 6.2 s between the last event and the cut. Arm C: capture on; arm B: blocked (threshold 0).
Questions as §115 on the cortex alone, 4 times each, laptop CPU for both arms. Script `out/em/p123_one.sh SEED`. Seed 202 runs first to check the chain.
**Rule** (4 seeds). D = (M − N) with capture − (M − N) without: mean ≥ 0.15 and above 0 on 4/4. Reported: share of captured synapses, recall next to §115 (no decay).
**It can fail:** B forgets by construction, so the open question is C. PRP is shared by the whole cell: with ten facts every EC LV cell reaches the threshold early, and then foreign growth is captured as well.
Prediction: PASS 85%; recall in C below the one without decay (0.88) 70%.

**Result (2026-12-13 23:00, 4 test seeds, 12%, true 12% DG, questions on the laptop CPU; output `s123_capture12.txt`): PASS.** D = +0.70 (rule ≥ 0.15), 4/4.

| Seed | capture on | capture blocked | no learning | captured synapses |
|---|---|---|---|---|
| 2222 | 0.69 | 0.05 | 0.05 | 25% |
| 2323 | 0.92 | 0.15 | 0.16 | 27% |
| 2424 | 0.88 | 0.15 | 0.15 | 31% |
| 2525 | 0.69 | 0.04 | 0.04 | 27% |
| mean | **0.79** | 0.10 | 0.10 | 27% |

**Reading.** When early LTP decays in 2 s, about a quarter of the synapses is captured, and these are enough to recall ten facts in 79% of the questions six seconds after sleep. Without capture nothing is left; that follows from the design and is the control, not the finding.
Without any decay the same nights give 0.88 (§115, asked on the GPU, so only a rough comparison): capture keeps most of the memory, not all.
**Limits.** The decay and the gap are seconds of model time, far shorter than in the animal. The threshold was taken from §89 B and not varied. Capture keeps what was learned; it does not choose between facts (§81).

## §124. Importance with the true 12% DG on eight new seeds (pre-registered 2026-12-13 23:46, before any run)

**Why.** §119 (1) missed p < 0.01 by one tie (p 0.0156). Adding seeds to it would be a second look at the same test. This is a new test that stands alone.
**Runs and rules.** Exactly §119 (1), seeds 3030, 3131, 3232, 3333, 3434, 3535, 3636, 3737: (a) important facts, uneven − equal night ≥ 0.15 and exact sign-flip p < 0.01; (b) the others M − N ≥ 0.10 and p < 0.01. Scored on these seeds only.
Reported in addition, without a rule: both sets together (16 seeds). It runs after §121 and before §122.
Prediction: (a) 60%, (b) 97%.
**Order changed 2026-12-14 11:41, before any run of §124, §127, §128:** §127, §124, §128, the other two seeds of §121, §122. The G2 result of §121 is already decided; no rule changes.

**Result (2026-12-14 18:45, 8 new seeds, GPU, 12%, true 12% DG; outputs `s124_importance.txt`, `s124_importance_16_seeds.txt`): rule (a) is missed again, rule (b) holds; by the rule no PASS.**

| Facts | equal night (2 each) | uneven night | change | above 0 | p |
|---|---|---|---|---|---|
| 2 important, 6 replays | 0.59 | **0.83** | +0.24 | 6/8 | 0.039 (rule < 0.01: missed) |
| 8 others, 1 replay | 0.54 | 0.29 | −0.25 | 0/8 | 0.0078 |

(a) The size is there (+0.24, rule ≥ 0.15), the p is not. The important facts fell on seeds 3131 (0.92 → 0.83) and 3434 (0.75 → 0.67). (b) The others M − N +0.21, 8/8, p 0.0078. The recorded schedules are as planned on all 16 nights (6 and 1, or 2 each).
**Both sets together, as announced, without a rule (16 seeds):** important facts +0.23, 13/16, p 0.0006; the others −0.24, 0/16.
**Why 8 seeds miss (exploratory, after the result).** The facts are drawn at random, and 11 of the 32 important facts are already at 0.85 or more after the equal night; they cannot grow (mean change −0.02). The other 21 gain +0.36. One by one: 21 better, 7 the same, 4 worse; important facts below 0.5: 13 → 3.
The margin (score of the right fact − mean of the other nine, the measure of §131 A) has no such limit: it grows on 8/8 seeds here and 8/8 in §119.
**Reading.** More replays help an important fact by about the same amount in both tests. The registered test failed twice, and this stays the result of §119 (1) and §124; the combined p is descriptive, because the first set was known. The yes/no count on two random facts per seed is a weak measure. §131 C has 12 seeds and the same kind of measure, so it can miss for the same reason; its rule does not change.

## §125. A non-spiking twin of the memory (exploratory, 2026-12-14 01:09, seed 202 only, no rule)

**Why.** An outside review of the branch points out that importance, forgetting and the separation of similar facts all come from how often a fact is replayed, so a learner without spikes could show them too. No test here excludes that. This is the first look, before a test is planned.
**Twin** (`analysis/twin.py`, laptop, about 1 min). The same EC LII codes, replay schedules, learning rule (covariance, η 0.1, limits 0.1–1.9) and number of synapses per EC LV cell (200). Instead of the spiking hippocampus every fact gets a fixed random EC LV pattern: a perfect teacher.
Without noise the twin answers everything right, so it shows no importance effect: there is nothing to gain. One free number, the noise on the input of a question, is therefore needed to compare it with the model. Output `s125_twin_pilot.txt`.

| | model, true 12% DG (4 or 8 seeds) | twin, noise 150 (1 seed) |
|---|---|---|
| 10 facts after 1, 2, 4, 8 rounds (§115) | 0.35, 0.55, 0.77, 0.88 | 0.27, 0.48, 0.88, 0.99 |
| important facts, equal → uneven night (§119) | 0.57 → 0.79 | 0.53 → 0.86 |
| the other facts | 0.57 → 0.34 | 0.53 → 0.38 |
| 20 facts, 8 rounds (§112, DG 1%) | 0.33 | 0.91 |

**Reading.** With one fitted number the simple twin shows the same dose curve and the same importance effect. So these effects follow from the learning rule and the replay schedule; they are no evidence that spikes or the hippocampus are needed for them.
What the spiking model adds is a mechanism: the hippocampus itself replays the pattern and teaches the cortex. The limit near 9 facts is not a limit of the cortical synapses: the twin holds 20 with the same number of them. The loss is in the spiking replay or in the spiking answer.
**Limits.** One seed, which is the calibration seed; the noise was chosen after seeing the result; forgetting was not tried.

## §126. The non-spiking twin on eight seeds (pre-registered 2026-12-14 01:11, before any run on these seeds)

**Question.** Which of the sleep effects does a learner without spikes show with the same codes and the same replay schedule, and is any of them larger in the spiking model?
**Twin.** As §125, nothing tuned again: noise 150 (chosen on seed 202), one random target per fact and one wiring per seed, every question 4 times. Seeds 2222 ... 2929, the codes, questions and schedules of §119. Script `analysis/twin_test.py`, laptop.
**Rules** (exact sign-flip, 8 seeds).
(a) The twin shows the effect, for each of three: importance (important facts, uneven − equal night ≥ 0.15), forgetting (effect as §110 ≥ 0.15), similar facts (share M ≥ 0.60 and M − 1 round ≥ 0.05), each with p < 0.01.
Then the effect is credited to the learning rule and the schedule, not to the spikes.
(b) The spiking model adds something to an effect: model (§119, same seeds) − twin ≥ 0.10 and p < 0.01.
**Known before:** the model's importance effect on these seeds (+0.22); its results for forgetting and similar facts with the true DG do not exist yet. The twin was seen on seed 202 only, never with the forgetting schedule.
**It can fail:** the noise was fitted to ten facts in a night of 20 events; at 30 and 170 events the twin can be at its ceiling, and then it cannot forget.
Prediction: (a) importance 95%, similar facts 90%, forgetting 50%; (b) for any of the three 10%.
**Limit.** The twin gets a perfect teacher. It answers "are spikes needed for this behaviour", not "does the hippocampus work".

**Result (2026-12-14 01:12, 8 seeds, laptop; output `s126_twin.txt`): rule (a) holds for all three effects.** The time in the first version of the two headings (01:17) was a wrong clock reading and is corrected.

| Effect | twin, 8 seeds | p | spiking model |
|---|---|---|---|
| important facts, equal → uneven night | 0.48 → 0.92 (+0.44) | 0.0078 | 0.57 → 0.79 (+0.22, §119) |
| the others | 0.43 → 0.24 (−0.19) | 0.0078 | 0.57 → 0.34 (−0.23) |
| similar facts, share after 1 → 8 rounds | 0.70 → 0.96 | 0.0078 | 0.74 → 0.97 (§111, DG 1%) |
| forgetting: A1 replayed | 0.81 → 0.99 | | 0.76 → 0.99 (§110, DG 1%) |
| forgetting: A2 no longer replayed | 0.85 → 0.41 | | 0.89 → 0.75 (§110, DG 1%) |
| effect A1 − A2 | +0.62 | 0.0078 | +0.37 |

**Reading.** A learner without spikes shows all three effects with the same codes and the same schedule. They follow from the learning rule and from how often a fact is replayed, and must not be presented as a result of the spikes.
(b) Importance: the model's effect is smaller than the twin's, so the model adds nothing there. Similar facts (added 01:54, §119): share 0.95 in the model, 0.96 in the twin, gain from 1 to 8 rounds +0.24 and +0.27: the model adds nothing. Forgetting waits for the runs of §119.
**One difference, seen after the result:** the spiking model with the small DG lost much less of a fact that sleep stopped replaying (−0.14) than the twin (−0.44).
**Second rule, written now, before any §119 run of forgetting:** the spiking model keeps old facts better than the twin if the change of A2 over night 2, model (§119) − twin, is ≥ 0.10 on average with sign-flip p < 0.01 on the 8 seeds.
Limit of this rule: the same seeds were seen with DG 1%, and the twin's noise was fitted to another night. A pass is a lead for a cause (which part of the spiking replay protects old facts), not yet a proof.
Prediction: 80%.

**Result of (b) and of the second rule (2026-12-14 05:25; model: §119 (3)).** Forgetting, rule (b): the model's effect is smaller than the twin's (+0.34 against +0.62), so the model adds nothing to any of the three effects.
Second rule: the change of A2 is −0.16 in the model and −0.44 in the twin, difference +0.28, 8/8, p 0.0078. **The rule is met, but the control below takes away most of its meaning.**
**Control, made after the result** (`analysis/twin_rate.py`, `s126_twin_rate.txt`). The twin learns from perfect patterns, so its weights run into the limits 0.1 and 1.9; in the model only 2% of the weights are at a limit. With a lower learning rate (noise scaled with it) the twin forgets less:

| Twin, learning rate | A2 after night 1 → 2 | change | model − twin | seeds | p |
|---|---|---|---|---|---|
| 0.1 (the test) | 0.85 → 0.41 | −0.44 | +0.28 | 8/8 | 0.0078 |
| 0.03 | 0.85 → 0.56 | −0.29 | +0.14 | 8/8 | 0.0078 |
| 0.01 | 0.81 → 0.55 | −0.26 | +0.10 | 7/8 | 0.016 |

**Reading.** More than half of the difference came from the weight limits of the twin, not from the spikes. About 0.10 is left; the twin still differs from the model in its noise and in how many cells fire per event, so this rest has no clear cause. It is not presented as an advantage of the spiking model.

## §127. Four more seeds for the main result (pre-registered 2026-12-14 01:11, before any run)

**Why.** §115 (ten facts, 12%, true DG) has four seeds; with four no exact test can reach p < 0.01.
**Runs.** Exactly §115, seeds 2626, 2727, 2828, 2929, GPU, about 13 min each, after §124 and before §122.
**Rules.** The new seeds alone, as §115: M − N ≥ 0.20 and above 0 on 4/4; AUC ≥ 0.70. Both sets together (8 seeds): M − N, exact sign-flip p < 0.01, descriptive, because the first four are known.
Prediction: PASS 95%.

**Result (2026-12-14 18:45, GPU, 12%, true 12% DG; output `s127_main_result_new_seeds.txt`): PASS.** No spike overflow; decoding of the replayed fact in sleep 1.00 in CA3, CA1, EC LII and EC LV on every seed.

| Seed | 1 round | 2 | 4 | 8 rounds (recall@1) | no learning | AUC |
|---|---|---|---|---|---|---|
| 2626 | 0.40 | 0.57 | 0.90 | 0.97 | 0.09 | 0.91 |
| 2727 | 0.27 | 0.49 | 0.77 | 0.89 | 0.04 | 0.88 |
| 2828 | 0.25 | 0.58 | 0.78 | 0.91 | 0.10 | 0.83 |
| 2929 | 0.49 | 0.68 | 0.81 | 0.94 | 0.12 | 0.93 |
| mean | 0.35 | 0.58 | 0.82 | **0.93** | 0.09 | **0.89** |

M − N +0.84 (rule ≥ 0.20), 4/4; AUC 0.89 (rule ≥ 0.70), 4/4.
**Both sets together (8 seeds, descriptive):** recall 0.90 against 0.10 without learning, 8/8, exact sign-flip p 0.0078; AUC 0.87.
**Reading.** The main result repeats on new seeds: ten facts, learned only in sleep, are recalled by the cortex alone in about 90% of the questions.

## §128. 20 facts with a stronger sleep gain at 12%, true DG (plan task 6, more memory; pre-registered 2026-12-14 08:00, before any run)

**Why.** At 20 facts recall is 0.33 (§112), because a sleep event wakes only 10% of the EC LII cells of its fact (21% at ten facts). §120: a gain of 2.0 instead of 1.3 raises this share from 19% to 32% at ten facts, and recall with it. So the gain acts on the cause found in §112.
**Runs.** §112 (20 facts, G 70, K 250, 8 rounds = 160 events, codes and questions unchanged) with the true 12% DG: gain 2.0 and gain 1.3, seeds 2222, 2323, 2424, 2525. Script `out/em/p128_one.sh SEED GAIN`. A spike overflow is recorded as a runaway.
**Rules** (4 seeds). (a) The gain helps: recall@1 at 2.0 − at 1.3 ≥ 0.15 and above 0 on 4/4. (b) More than ten: facts held, F · (M − N) / (1 − N), at 20 facts and gain 2.0 larger than at 10 facts and gain 2.0 (§120) on 4/4.
(c) Reported: is recall ≥ 0.80? AUC for off-topic questions, dose, own and foreign cells per event.
**It can fail:** the gain also wakes foreign cells (36% at 2.0), and with 20 facts these belong to more other facts; the second cause of §112, EC LV patterns that are too alike, is not touched by it.
Prediction: (a) 85%, (b) 70%, (c) 20%.
**Order:** before §122. The ladder stays as registered at gain 1.3; it answers where the edge of the present setting is.

**Result (2026-12-14 20:38, 4 seeds, GPU, true 12% DG; outputs `s128_gain_20_facts.txt`, `s128_event_shares.txt`, `s128_hub_cells.txt`): FAIL, both rules.** No runaway; decoding of the replayed fact in sleep 1.00 in CA3, CA1, EC LII and EC LV on every run.

| | 2222 | 2323 | 2424 | 2525 | mean | no learning |
|---|---|---|---|---|---|---|
| recall@1, gain 1.3 | 0.15 | 0.22 | 0.22 | 0.16 | 0.19 | 0.06 |
| recall@1, gain 2.0 | 0.17 | 0.26 | 0.28 | 0.20 | **0.23** | 0.05 |
| facts held, 20 facts, gain 2.0 | 2.7 | 4.4 | 4.8 | 3.2 | 3.8 | |
| facts held, 10 facts, gain 2.0 (§120) | 8.6 | 9.6 | 9.5 | 9.6 | 9.3 | |

(a) +0.04 (rule ≥ 0.15), above 0 on 4/4: the gain helps in the right direction, but far too little. (b) Fewer facts are held at 20 than at 10, on 4/4. (c) Recall is far from 0.80; AUC 0.52, so no "I do not remember"; dose at gain 2.0: 0.08, 0.09, 0.16, 0.23 after 1, 2, 4, 8 rounds.
The predictions (a) 85% and (b) 70% were wrong.

**What the sleep events look like** (exploratory, mean of 4 seeds; r = likeness of two events):

| Night | own cells of the fact | other cells | EC LII, r other fact | EC LV, r same / other fact |
|---|---|---|---|---|
| 10 facts, gain 1.3 (§115) | 19% | 2.4% | 0.10 | 0.72 / 0.17 |
| 10 facts, gain 2.0 (§120) | 32% | 7.4% | 0.06 | 0.73 / 0.17 |
| 20 facts, gain 1.3, DG 1% (§112) | 10% | 2.8% | 0.29 | 0.50 / 0.26 |
| 20 facts, gain 1.3 | 7% | 2.6% | 0.35 | 0.59 / 0.28 |
| 20 facts, gain 2.0 | 15% | 8.3% | **0.46** | 0.59 / 0.27 |

- At 10 facts a stronger event is more of the fact. At 20 facts it is also more of the same cells for every fact: r between different facts rises to 0.46.
- On the two nights at gain 2.0 that were looked at (2323, 2525), about 10% of the EC LII cells answer to six or more facts and give 64% of all firing in sleep. At 10 facts (2323) it is 6% of the cells and 30% of the firing.
- These cells are in the code of only 6 of 20 facts, as any other cell. So the codes do not cause it; it arises in the model. Why just these cells fire is not known (guess: their excitability differs, `--het 0.30`).

**The true DG makes the 20-fact memory weaker:** 0.19 against 0.33 at DG 1% (§112) on the same seeds, codes and questions, lower on 4/4. The event is weaker (7% against 10% of the own cells); CA3 and CA1 also fire less (0.20 against 0.26 and 0.76 against 0.84 spikes per cell).
At 10 facts the same change costs 0.02 (§115). So the DG does influence sleep in this model; how, was not tested. The connections of this setting (70 groups with the true DG) were not read back one by one.
**Why, found the same evening (2026-12-14 22:28, seeds 2323 and 2525, recorded nights; `out/em/p132_home.py`, `p132_ca1.py`).**
- **A ceiling in the wiring.** An EC LII cell that is in the codes of several facts gets its grouped CA1 inputs from one of them only, drawn at random (§88). So a fact can wake only its "home" cells: 1,112 of 3,600 (31% of the code) at 10 facts, 593 of 3,591 (16.5%) at 20. Code cells with another home fire no more than cells outside the code (0.020 against 0.025; 0.028 against 0.027).
  At gain 2.0 the event is already near this ceiling: 0.92 of the home cells fire at 10 facts, 0.53 at 20. The number of home cells per fact falls as 1 / F, so the total number of taught cells stays the same however many facts are stored.
- **The cells that answer to many facts are the most excitable ones:** their constant current `I_e` (drawn from N(0, 1.5), clipped at ±3) is +2.4 to +2.9 against about −0.2 for the others; it separates the two kinds with AUC 0.99. The guess about `--het 0.30` above is replaced by this.
- **The direct repair does not work:** if a cell got 35 inputs from each of its facts, the burst of the whole CA1 at 30–60 ms (0.65 spikes per cell in the groups of the other facts) would give it about 9 mV per fact, about 45 mV at 20 facts, more than its own fact gives (20 mV).

**What follows.** The number in the overview for 20 facts becomes 19% (gain 1.3) and 23% (gain 2.0) with the true DG. More gain alone is not the way to more memory.

## §129. Is the weak sleep event enough to explain the limit at 20 facts? The twin with the model's events (exploratory, 2026-12-14 11:00, before any run; no rule)

**Why.** The twin of §125 holds 20 facts (0.91, one seed), the spiking model does not (0.33, §112). But the twin learns from the whole code of a fact. A sleep event of the model wakes only 19% of the fact's EC LII cells at 10 facts (§120) and 10% at 20 facts (§112), plus 2.6% and 2.9% of the other cells.
**Twin.** As §126, with these shares put into every event: a share `own` of the fact's cells and a share `leak` of the other cells. Two variants, because the model lies between them: the same cells at every event of a fact (fixed), or new cells each time (fresh).
The only free number, the noise of a question, is fitted once per variant on seed 202 at 10 facts, so that 8 rounds give about 0.90 (§115, that seed), then frozen. Script `analysis/twin_weak.py`, laptop.
**Runs.** Seeds 2222, 2323, 2424, 2525 (codes and questions of §115 and §112): 10 facts at 19%; 20 facts at 10%, at 19% and with the whole code at the noise of §126 (the single-seed number of §125 on four seeds).
**What it can show.** If the twin with 10% falls to about 0.33, the weak event explains the limit, and a stronger event (§128) should help. If it stays far above, another cause is missing (EC LV patterns that are too alike, §112).
Limit: the model's 20 facts ran with DG 1%; the twin has no DG.
Prediction: 20 facts at 10%: 0.45–0.65 (60%); at 19%: above 0.75 (70%).

**Result (2026-12-14 11:01, laptop, about 2 min; output `s129_twin_weak.txt`).** The fitted noise is 35 in both variants.

| Twin, 4 seeds | after 1, 2, 4, 8 rounds (fixed cells) | 8 rounds, fresh cells | spiking model |
|---|---|---|---|
| 10 facts, 19% of the cells | 0.21, 0.32, 0.57, 0.82 | 0.85 | 0.35, 0.55, 0.77, 0.88 (§115) |
| **20 facts, 10%** | **0.07, 0.09, 0.15, 0.31** | **0.36** | **0.08, 0.11, 0.19, 0.33** (§112) |
| 20 facts, 19% | 0.11, 0.19, 0.43, 0.76 | 0.83 | not run |
| 20 facts, whole code, noise 150 | 0.86 after 8 rounds (0.84–0.90) | | |

Map at 20 facts, recall after 8 / 16 rounds (fixed cells; fresh cells in brackets): own 10%: 0.31 / 0.50 (0.36 / 0.76); 16%: 0.63 / 0.84 (0.72 / 0.96); 19%: 0.76 / 0.91 (0.83 / 0.98); 25%: 0.89 / 0.97 (0.94 / 1.00).
**Reading.** The noise was fitted at 10 facts only. With it, the share of cells an event wakes is enough to give the recall and the dose curve of the model at 20 facts. So the weak sleep event can explain the limit of about nine facts; a lack of room in the synapses is not needed for it.
The prediction for 10% was wrong (0.45–0.65 expected, 0.31–0.36 found), the one for 19% held. The single-seed number of §125 (0.91) is 0.86 on four seeds.
**Limits.** "Enough" is not "proven": the EC LV patterns, also more alike at 20 facts (§112), stay perfect in the twin. The shares of §112 come from one seed at DG 1%. At 10 facts the twin learns slower than the model in the first rounds.
**Test of this explanation, fixed now (no run of §128 exists yet).** When §128 is done, the own and foreign shares of its eight nights are measured (`gain_band.py show`) and put into this twin, noise 35, nothing else changed.
The explanation holds if at both gains the model's mean recall lies between the twin's fixed and fresh value, widened by 0.10 on both sides. Otherwise another cause limits 20 facts. Prediction: holds at gain 1.3 80%, at gain 2.0 60%.

**Result of this test (2026-12-14 20:38; output `s129_twin_test.txt`): the explanation holds at both gains.** The shares of every night were put in as measured, nothing was fitted.

| 20 facts | own / other cells | twin, fixed – fresh cells | allowed | model |
|---|---|---|---|---|
| gain 1.3 | 7% / 2.6% | 0.19 – 0.21 | 0.09 to 0.31 | **0.19** |
| gain 2.0 | 15% / 8.3% | 0.28 – 0.37 | 0.18 to 0.47 | **0.23** |

**Reading.** How many right and how many wrong cells an event wakes is enough to give the recall at 20 facts, also after the change of the DG and of the gain. At gain 2.0 the model is below both variants of the twin. This fits the cells that fire for many facts (§128), which the twin does not have: its wrong cells are drawn at random. The band of ±0.10 is wide, so this is support, not proof.
**For the plan:** to hold 20 facts, sleep must wake more cells of the fact **without** waking the same cells for every fact.

**For the plan:** a stronger event is the first way to more memory (§128). Sixteen rounds alone should not reach 0.80 at the present strength.

## §130. Give the DG its own job: separate similar facts (plan task 4 step 8 and the open point "the DG does not separate"; part A 2026-12-14, part B pre-registered before any run)

**Question.** Why does the DG separate nothing here, and can it?
**Part A, existing runs** (`analysis/dg_role.py`, output `s130_dg_role.txt`, 1%).
- In the sleep nights the replay starts in CA3: the scaffold pulses go to the CA3 groups of the fact. The DG is not on the way to them. It decodes the fact at 0.54–0.72 (chance 0.10), because it follows the places that the wiring assigns.
- Without assigned places, in wake (§97 runs, 10 facts), the DG decodes the fact at 0.03 and 0.07 (chance 0.10), EC LII at 1.00. So the fact does not reach the DG at all.
- The wiring could do it. The same codes through random wiring (50 inputs per granule cell, the 3% most driven cells fire): the overlap of two similar facts falls from 0.33 in EC LII to 0.05–0.06 in the DG.

So the separation is missing because the input is too weak: one code cell gives about 0.26 spikes per block (§93), the weight is 0.6, and the random background of a granule cell is much larger.
**Part B, pilot.** Five pairs of similar facts (§105), no assigned places at all (every group share 0, as §93), wake only, 6 blocks per fact, 1%, Mac. One knob, the existing flag `--w-ec-dg`: 4, 8 and 16 instead of 0.6. Seed 202. The direct path EC LII → CA3 stays at 1, where it does not carry the fact (§93). Script `out/em/p130_one.sh SEED W`.
**Readout** (`analysis/dg_separation.py`, spikes 0–120 ms). Decoding in the DG, leave one out. Similarity ratio S of a layer = r(fact, its partner) / r(fact, the same fact), each time between the mean patterns of the odd and of the even blocks, after the mean over all facts is removed; 1 = the two facts look the same.
**Gate for a weight, all three:** DG decoding ≥ 0.80; S(DG) ≤ S(EC LII) − 0.10; active granule cells per block ≤ 0.10 (sparse, no runaway). The smallest passing weight goes to fresh seeds 303 and 606 with the same gate on both. CA3 decoding and S are reported.
**It can fail:** the granule cells get the EC LII burst of the loop at the same time; a strong weight can fire them all (notes in `build_dg_module`: runaway at K · w near 120 mV), and with the burst the fact is hidden, as in CA3 (§95).
**If it passes:** the next step is DG → CA3 in wake with the same facts, then a night that replays the cells the fact has chosen. CA1 is still open (§99). If no weight passes: stop and look at the background drive of the granule cells.
Prediction: some weight passes on seed 202 45%.
**Runs (2026-12-14 11:38).** The first start (11:27) was killed at 11:33 together with the session that ran it, about 16 of 62 blocks done, nothing read. Started again unchanged: weights 4 and 8, seed 202.

**Result of part B (2026-12-14 12:01, seed 202, 1%, Mac; output `s130_dg_pilot.txt`): no weight passes. FAIL, stop.**

| Weight | DG decoding (≥ 0.80) | S(DG), S(EC LII) (DG lower by ≥ 0.10) | active granule cells (≤ 0.10) |
|---|---|---|---|
| 4 | 0.77 | 0.22, 0.17 | 0.50 |
| 8 | 0.32 | −0.28, 0.04 (r of the fact with itself only 0.14) | 0.98 |

Weight 16 was registered and is **not run**: at 8 the whole network already runs away (DG 98%, CA3 100%, EC LII 81% of the cells), so 16 cannot meet the limit of 10%. Seeds 303 and 606 are not run, because no weight passed.
**When the DG carries the fact (after the result, exploratory, `analysis/dg_early.py`).** In the first 30 ms the DG decodes the fact at 1.00 at both weights (14% and 31% of the cells active); then a burst of the whole loop fires most cells and hides it, as in CA3 (§95).
So a stronger input does bring the fact to the DG. But also in these 30 ms the DG does not separate: at weight 4, S 0.18 against 0.17 in EC LII. Overlap of the most active cells: the same fact 0.24, the similar fact 0.15, other facts 0.11 (EC LII 0.88, 0.61, 0.49).
The second limit is that the same fact wakes other granule cells each time (0.24 with itself). The offline number of part A (0.33 → 0.05) has no noise and no loop, so it was too optimistic.
**Background drive, the point to look at after a FAIL:** in the 10 ms bins of the last 50 ms before the event at most 2% of the granule cells fire. The background is not what hides the fact at these weights; the burst and the poor repetition are.
**Reading.** "Only the weight is too small" is wrong. A DG that separates needs a stop for the burst and the same cells at every repetition, so a change of the DG circuit, not one knob. Nothing further is registered. One seed, 1%.

## §131. Why did importance from the LLM not help in §118 B? Part A: the recorded nights read with a graded measure (exploratory, 2026-12-14 11:38, no rule)

**Why.** §118 B failed with 6 questions per seed, each right or wrong. Before a larger test: is the effect there and only the count too coarse, or is it missing? Every question of the follow-up was already shown 8 times, so asking again adds little. No new run.
**Measure** (`analysis/importance_margin.py`, output `s131_importance_margin.txt`). Margin = score of the right fact − mean score of the other nine, from the recorded answers. §114 (DG 1%, importance passed) is the positive control. The answers of §119 are on the GPU box and were not read.

| Change of the margin, importance − equal night | §114, 8 seeds | §118 B, 4 seeds |
|---|---|---|
| critical facts | +0.028, 8/8 | **+0.005**, 3/4 |
| the others | −0.012, 0/8 | −0.011, 0/4 |

The others lose the same amount in both tests. The critical facts gain about five times less in §118 B. So the size of the test is not the only reason.
**The two critical facts behave differently.** Allergy: +0.011, +0.017, +0.016, +0.032 (4/4 up). Son with epilepsy: −0.003, −0.000, −0.022, −0.012 (0/4 up). The same two facts were used on every seed, so more seeds would repeat the same two facts.
In §114 the important facts were drawn per seed, and all 16 of them grew.
**What differs in the input.** A question of a critical fact hits 48% of the cells of its fact in §118 B and 64–71% in §114; the best other fact 38% against 37–50%. The two critical facts share 47% of their cells (both are about health), in §114 30–38%.
These are differences between the tests, not a shown cause: facts, DG size and baseline differ too.
**Reading.** The FAIL of §118 B stays. A new test needs many different critical facts, drawn per seed, not only more seeds. The power estimate made before (12 seeds, 3 critical facts) assumed that all facts respond as in §119; that is not so here. No such test is registered yet.
**Limits.** Found after the result, 4 seeds, 2 facts; no claim about the son's fact outside this set.

**Part B: the same texts in the non-spiking twin** (exploratory, 2026-12-14 14:12; `analysis/twin_importance.py`, output `s131_twin.txt`; twin of §129, noise 35, nothing fitted again). Change of the margin:

| More replays for | allergy | son | the model |
|---|---|---|---|
| both (as in §118 B) | +0.020 | +0.013 (3/4 up) | +0.019 and −0.009 |
| the allergy alone | +0.031 | −0.010 | not run |
| the son alone | −0.003 | +0.027 | not run |

In the twin two critical facts that are replayed more often at the same time take a part of the gain from each other (they share 47% of their cells). This can be one reason for the small gain in §118 B. It does not explain the whole: the twin still gives the son's fact a gain, the model does not.
On the nights of §114 the twin gives +0.035 (model +0.028), so texts of the kind of §118 B give less in the twin as well.

**Part C: a new test of the whole chain** (pre-registered 2026-12-14 14:16, before any night at 12% and before Claude has seen the new sentences; needs the GPU).
**Question.** Are facts that Claude calls important remembered better, for critical facts in general and not for two chosen ones?
**Facts** (`llm/bench/importance_pool.json`). 12 critical facts with 4 questions each, 8 ordinary ones with 2. Every seed gets 2 critical and the 8 ordinary facts; every critical fact is used on two seeds with different partners; pairs and order are drawn by a fixed number, not by overlap.
A vector search finds the right fact for all 64 questions (two questions were reworded for this before any run), so the input does not set the limit.
**Runs** (`llm/bench/live_importance_pool.py`). Step 1: Claude stores the ten facts of each seed and gives the importance, every sentence in its own session; texts and scores are saved and not changed by hand. Step 2, seeds 3838, 3939, 4040, 4141, 4242, 4343, 4444, 4545, 4646, 4747, 4848, 4949:
a night of 2 rounds (20 events) with replays by importance against the same night with equal importance, true 12% DG, gain 1.3. Questions on the laptop, 8 times each, every question read alone against the baseline of the backend. Scorer `analysis/score_p131.py`.
**Rule, unit = seed.** PASS: recall@1 of the two critical facts, importance − equal, mean ≥ 0.15 and exact sign-flip p < 0.01 over the 12 seeds, and above 0 for at least 9 of the 12 critical facts (mean of their two seeds).
If p < 0.01 but the mean is below 0.15: "an effect, smaller than required", not a PASS. Otherwise FAIL. Reported: margin, the other facts, recall per fact, Claude's scores, overlap of the two critical facts.
No further seeds are added after the result.
**It can fail:** the gain in §118 B was +0.04. Rough chance of the first two conditions: 90% at a true effect of 0.22 (§119), 68% at 0.18, 42% at 0.15, 15% at 0.11. These numbers take the spread from the twin plus a noise of 0.15 per seed, which is a guess from §118 B.
Prediction: PASS 35%, smaller effect 15%, FAIL 50%.
**Time.** 24 nights, about 2.5 h GPU; order: after §121, before §122. The chain is checked first at 1% on seed 202 (importance set by hand, not part of the test).
**Step 0, the chain (2026-12-14 14:25, seed 202, 1%, importance set by hand):** night, questions and scorer run to the end. The recall is near chance, as expected of two rounds at 1%; not part of the test.
**Step 1, Claude (2026-12-14 14:38–14:49, `claude-opus-5-5`; `s131_pool_facts.json`): done for all 12 seeds.** Scores: critical 0.92 on average (0.90–1.00), ordinary 0.50 (0.40–0.60). Replays in a night of 20 events: critical 5.0 (4-6), ordinary 1.2 (1-2); equal night 2 each.
**Two changes, both before any night at 12%:**
- The sentence about the passport held two facts (the date it expires and the date of the flight), and Claude stored them as two in 40 of 40 sessions. It is now "My passport expires on the 2nd of March, I must renew it before then.", with three of its four questions changed. A vector search still finds the right fact for all 64 questions.
- A sentence that is stored as two facts is told again up to 40 times instead of 5. The epilepsy sentence needed this (6 sessions with two facts in all). So the test says nothing about a fact that Claude splits.

**Result of part C (2026-12-15 00:15, 12 seeds, nights on the GPU, questions on the laptop; outputs `s131_c_score.txt`, `s131_c_nights.json`): PASS.**

| Recall@1, 12 seeds | equal night | night by Claude's importance | change | above 0 | exact p |
|---|---|---|---|---|---|
| 2 critical facts (2 → 5.0 replays) | 0.51 | **0.75** | **+0.24** (rule ≥ 0.15) | 8/12, 3 the same, 1 worse | 0.0078 (rule < 0.01) |
| 8 ordinary facts (2 → 1.2 replays) | 0.54 | 0.34 | −0.20 | 1/12 | 0.0049 |

Above 0 for 10 of the 12 critical facts (rule ≥ 9); not for the tax return (−0.25) and the bicycle brakes (−0.12). The graded margin of the critical facts grows on 11 of 12 seeds (+0.015, p 0.0010).
Every night was checked against the flags and code files made before the run; every night has 20 events.
**Reading.** The whole chain works: Claude hears a sentence, calls it important, sleep repeats it more often, and the cortex remembers it better. The size is the one of importance set by hand (+0.22 in §119, +0.24 in §124). §118 failed with two fixed facts on four seeds; the result of §118 stays as it is.
**Limits.** The p is close to the limit. The critical facts were chosen by us to be clearly critical; a fact that Claude splits in two was told again (see above). One night of 20 events with ten facts. The price is the same as in §114: the ordinary facts lose 0.20. The prediction (PASS 35%) was too low.
The questions ran in two parts, because the first task met the time limit of 2 hours after 9 seeds; the other 3 seeds ran with the same command. No seed was looked at to decide anything.

## §132. Sparser codes: 20 facts with codes on 10% of the EC LII cells instead of 30% (more memory, plan step 10; pre-registered 2026-12-14 22:32, before any run)

**Why.** §128 found that a fact can teach only 16.5% of its code at 20 facts, because codes take 30% of the cells and a cell in six codes works for one fact only. With codes on 10% of the cells a cell is in two codes, and about 40% of a code can be taught. The question also wakes fewer cells that were taught for other facts.
**Twin estimate** (exploratory, with the real homes, the measured firing of home cells and the excitable cells as leak; noise 35; seeds 2222, 2323): 30% codes 0.23 (model 0.19); 10% codes 0.41 to 0.70 at gain 1.3 and 0.66 to 0.91 at gain 2.0, depending on how the noise of a sparser question grows. At 30% and gain 2.0 the twin gives 0.44 and the model 0.23, so the estimate can be too high.
**Config.** §128, only the code files differ: the same texts, projection and questions, the best 1,197 cells instead of 3,591 (`analysis/make_ec_codes.py`). A question wakes three times fewer cells, so the weight of EC LII → EC LV during the questions (4 mV) may have to grow. No model code is changed. Script `out/em/p132_one.sh`.
Checked first: the code of every question is closest to the code of its own fact (seeds 2222, 2323: 58 of 58; overlap 0.56 with it, 0.23 with the best other; at 30%: 0.70 and 0.44).
**Pilot** (seed 202, not counted): sleep gain 1.3 and 2.0, question weight 4, 8 and 12. The pair with the highest recall@1 is frozen for the test (a tie: the smaller gain, then the smaller weight). **Gate:** recall@1 ≥ 0.40; otherwise no test.
**Test:** seeds 2222, 2323, 2424, 2525 with the frozen pair. Two controls on the nights of §128 with the same gain: (C1) old questions at the new weight, (C2) 10% questions at the new weight.
**Rules** (4 seeds). (a) Sparser codes help: recall@1 − recall@1 of §128 at the same sleep gain ≥ 0.15 and above 0 on 4/4. (b) More than ten: facts held, F · (M − N) / (1 − N), larger than at 10 facts with 30% codes and the same gain (§115 or §120) on 4/4.
(c) Reported: recall ≥ 0.80? AUC, dose, shares per event. If C1 or C2 alone gives half of the gain or more, the gain is not credited to the night.
**It can fail:** the questions become noisier with fewer cells; the excitable cells stay; the twin overrates gain 2.0.
Prediction: gate 75%, (a) 70%, (b) 35%.
**Order:** the pilot goes before the rest of §122, the test after §122. The box runs all of it alone; the choice is made by the script with the rule above.
**Order changed 2026-12-15 00:17, before any run of the test:** the test runs before the rest of §122 (see there).

**Pilot (2026-12-14 23:51, seed 202; not counted): the gate is passed.** No runaway, decoding of the replayed fact in sleep 1.00 in all four regions.

| recall@1 at question weight | 4 | 8 | 12 | no learning | own cells per event | other cells |
|---|---|---|---|---|---|---|
| gain 1.3 | 0.28 | 0.44 | 0.45 | 0.07–0.10 | 14% | 3.1% |
| gain 2.0 | 0.36 | 0.58 | **0.61** | 0.09–0.11 | 25% | 9.0% |

EC LV fires at 1.9, 6.4 and 11.3 Hz at the three weights (7 Hz in the old setting). Frozen by the script for the test: **gain 2.0, weight 12**. With 30% codes on this seed: 0.29 (§112, DG 1%, gain 1.3).

**Result of the test (2026-12-15 02:50, 4 seeds, GPU, 12%, true DG; output `s132_sparse_codes.txt`): rules (a) and (b) hold, but by the registered control half of the gain is not credited to the night.** No runaway; decoding of the replayed fact in sleep 1.00 in all four regions on every seed.

| 20 facts, sleep gain 2.0 | 2222 | 2323 | 2424 | 2525 | mean |
|---|---|---|---|---|---|
| 30% codes, weight 4 (§128) | 0.17 | 0.26 | 0.28 | 0.20 | 0.23 |
| C1: the same nights, old questions, weight 12 | 0.29 | 0.53 | 0.43 | 0.37 | 0.41 |
| C2: the same nights, 10% questions, weight 12 | 0.24 | 0.47 | 0.33 | 0.39 | 0.36 |
| **10% codes, weight 12** | **0.49** | **0.63** | **0.53** | **0.67** | **0.58** |
| no learning | 0.03 | 0.07 | 0.06 | 0.04 | 0.05 |
| facts held, 20 facts, 10% codes | 9.5 | 12.1 | 10.0 | 13.2 | 11.2 |
| facts held, 10 facts, 30% codes (§120) | 8.5 | 9.7 | 9.5 | 9.5 | 9.3 |

- (a) +0.35 against §128 (rule ≥ 0.15), 4/4. (b) More facts are held at 20 than at 10, 4/4. (c) Recall 0.58, not ≥ 0.80; AUC 0.67; dose 0.12, 0.22, 0.46, 0.58 after 1, 2, 4, 8 rounds; own cells per event 25% (§128: 15%), other cells 8.8%.
- **Control C1 gives +0.18 = 0.506 of the gain.** By the rule written before the test (half or more), the gain is not credited to the night: half of it comes from the stronger question weight, which helps the old codes too.
- Reported without a rule: on the same seeds the new nights are better than C1 by +0.17 and better than C2 by +0.22, on 4/4. So the sparser night adds something of its own; it is about half of the total, not all of it.
- The predictions (a) 70% and (b) 35% were met; the control was not foreseen.

**Reading.** With codes on 10% of the cells and the question weight raised to 12 mV, the model holds about 11 facts out of 20, more than with 10 facts (9.3). This is the first setting in which storing more facts gives more facts in memory. Half of the change is the stronger question; the weight 12 was chosen on the pilot seed for the new codes and was not tuned for the old ones (old codes at 12 drive EC LV to 25 Hz instead of 7).
**Limits.** 4 seeds, one gain, one weight; recall 0.58 is still far from 0.80. The default model is not changed (only code files and the question weight).

## §133. Does the faster rate η 0.5 cost old facts over two nights at 12%? (more memory, plan step 10; pre-registered 2026-12-15 13:14, before any question at η 0.5 on these nights)

**Why.** In §122 the same nights learned at η 0.5 hold 12 facts at 0.92 instead of 10. At 1% the same rate overwrote facts of night 1 faster when night 2 brought new facts (§107, cost check). Before η 0.5 can be used for more memory, this cost is measured at the main scale.
**Method.** No new simulation. The 8 two-night runs of §119 (3) (12%, true DG, seeds 2222 ... 2929; night 1: A1 and A2, 5 rounds; night 2: A1 and B, 20 rounds) are learned again from their recorded spikes with `analysis/relearn.py` at η 0.1 (control, must give the saved weights) and at η 0.5. Questions on the cortex alone, GPU, as §119: arms D3 (after night 1), M (after night 2), N; 4 repeats. Both rates are asked again with the same script. Script `out/em/p133_one.sh SEED ETA`; scorers `analysis/score_p103.py out/em/p110_sets.txt`, `analysis/compare_forgetting.py`.
**Rule.** η 0.5 is called safe for two nights (PASS) if both hold: (a) A2 after night 2 (facts that night 2 does not replay), η 0.5 − η 0.1, mean ≥ −0.05; (b) all ten facts after night 2, η 0.5 − η 0.1, mean ≥ 0. Otherwise FAIL. Reported with the exact sign-flip p (8 seeds) and the rows of §107: A1, A2 after night 1 and 2, the loss of A2 over night 2.
**It can fail:** at 12% A1 and B are near 1.00 at η 0.1 (§119), so a faster rate can only show its cost on A2; at 1% A2 after night 2 fell from 0.29 to 0.20.
Prediction: FAIL 65%.

## §134. Fixed places, again: a write mode with a weaker CA3 → CA1 input in wake (plan task 4 step 8, reopened; pilot pre-registered 2026-12-15 13:45, before any run)

**Why.** Step 8 (no assigned places) stopped at CA1 (§99): without labels a fact selects its CA3 cells (§96), but CA1 carries it in only one network of two. Time course of the §97 run (seed 202, F 3, K 30; 10 ms bins, active share): CA3 SUP 0.11–0.15 while CA1 PYR 0.35–0.51 at 10–40 ms. CA1 fires far more than its input; the Schaffer weight in these runs is ×1.5 (`--schaffer-w-scale 1.5` in `p67.flags`), raised for the replay in sleep.
**Idea (Hasselmo 2002).** In the brain, writing and replay use different gains: during writing acetylcholine lowers the CA3 → CA1 and CA3 → CA3 synapses, so the input decides which cells fire. Here the first step is the CA3 → CA1 gain alone. These runs are wake only, so the existing flag `--schaffer-w-scale` acts as the write mode; no code. A phase switch (weak in wake, strong in sleep) is written only if this passes.
**Pilot.** `out/em/p97_one.sh` settings (no labels at all, `--ec-ca3-w 16`, K 30), F 3, seed 2222 (the seed that failed in §99), `--schaffer-w-scale` 0.75 and 0.4 (now 1.5). Mac, CPU. Script `out/em/p134_one.sh F SEED SCALE`.
**Gate for a scale** (the rule of §99 plus CA1 itself): path accuracy ≥ 0.70 and ≥ 0.30 above shuffled (`analysis/offline_return_path.py --k 50`); CA1 decoding ≥ 0.80 (0–120 ms); CA1 active share in 0–120 ms ≤ 0.50. The largest passing scale goes to the test.
**Test, if a scale passes:** fresh seeds 2323 and 2424, F 3 and F 10, the §99 rules (F 3: accuracy ≥ 0.70, F 10: ≥ 0.50, both ≥ 0.30 above shuffled, both seeds).
**It can fail:** with a weaker input CA1 may stay silent in wake, then there is nothing to learn the return path from.
Prediction: some scale passes on 2222, 40%.

## §135. DG with feedforward inhibition: EC LII also drives the DG basket cells (open point "the DG does not separate", after §130; pilot pre-registered 2026-12-15 13:55, before any run)

**Why.** §130: with a stronger EC LII → DG input (w 4) the DG carries the fact in the first 30 ms, then a burst of the loop fires 50% of the granule cells and hides it. In the model the DG basket cells get only granule and mossy cells (feedback). In the brain the perforant path also drives them directly (feedforward), so the inhibition rises together with the input and only the most driven granule cells fire.
**Code (opt-in).** New flag `--w-ec-dg-basket W`: EC LII → DG basket cells, the same in-degree (50) and delay (3 ms) as EC LII → granule cells. Default 0 adds no connection, so the default model is unchanged (S0 digest checked before any test run).
**Pilot.** §130 settings (`out/em/p130_one.sh`: five pairs of similar facts, wake only, no assigned places, 1%, Mac), seed 202, `--w-ec-dg 4`, basket weight 4 and 8. Script `out/em/p135_one.sh SEED W_EC_DG W_BASKET`.
**Gate: the §130 gate, unchanged** (`analysis/dg_separation.py`, 0–120 ms): DG decoding ≥ 0.80; S(DG) ≤ S(EC LII) − 0.10; active granule cells per block ≤ 0.10. The smallest passing basket weight goes to seeds 303 and 606, same gate on both.
**It can fail:** §130 found a second limit: the same fact wakes other granule cells each time (overlap with itself 0.24). Inhibition does not fix that; then the gate fails on separation, not on the burst.
**If it passes:** the next step is the young granule cells as a label of the night (`--dg-neurogenesis`, existing flags), registered separately.
Prediction: some weight passes, 25%.

**Result of the §134 pilot (2026-12-15 14:00, seed 2222, F 3, 1%, Mac): no scale passes. FAIL, stop.**

| Schaffer scale | path accuracy (≥ 0.70), shuffled | CA1 decoding (≥ 0.80) | CA1 active (≤ 0.50) | CA3 decoding, active |
|---|---|---|---|---|
| 1.5 (§99) | 0.42, 0.50 | 0.58 | 0.98 | 1.00, 0.49 |
| 0.75 | 0.42, 0.33 | 0.58 | 0.58 | 1.00, 0.43 |
| 0.4 | 0.67, 0.08 | 0.21 | 0.18 | 1.00, 0.39 |

- A weaker input calms CA1 (98% → 18% active), but it does not make CA1 carry the fact: decoding falls to 0.21 (chance 0.33). The path accuracy at 0.4 (0.67, shuffled 0.08) is near the gate but misses it.
- CA3 still fires 39–49% of its cells in 0–120 ms; only its first 30 ms are fact specific (§96). With 30 random inputs CA1 reads a broad CA3 burst, so a weaker gain only scales it down.
- Prediction (40%) wrong. Not run: the test seeds.
**Reading.** The CA3 → CA1 gain is not the limit. If the write mode is pursued, its second half (a weaker CA3 → CA3 recurrence in wake, so that CA3 stays near its input-driven 30 ms set) is the next candidate; it needs code and its own registration.

**Result of §133 (2026-12-15 14:05, 8 seeds, GPU, 12%, true DG; output `s133_eta_two_nights.txt`): PASS. At 12% the faster rate does not cost old facts.** The control (η 0.1, asked again) gives exactly the numbers of §119 (3) on every seed.

| mean of 8 seeds | η 0.1 | η 0.5 | change | above 0 | p |
|---|---|---|---|---|---|
| A1 after night 1 | 0.80 | 0.89 | +0.10 | 7/8 | 0.016 |
| A2 after night 1 | 0.83 | 0.94 | +0.11 | 6/8 | 0.031 |
| **A2 after night 2 (not replayed in it)** | 0.67 | **0.80** | **+0.12** | 6/8 | 0.047 |
| loss of A2 over night 2 | −0.16 | −0.14 | +0.02 | 4/8 | 0.72 |
| A1 after night 2 | 0.98 | 0.97 | −0.01 | 2/8 | 0.88 |
| B after night 2 (new facts) | 0.96 | 0.95 | −0.01 | 3/8 | 0.34 |
| **all ten facts after night 2** | 0.88 | **0.91** | **+0.03** | 5/8 | 0.12 |

- (a) A2 after night 2: +0.12 (rule ≥ −0.05). (b) All ten: +0.03 (rule ≥ 0). Both hold.
- At 12% night 2 takes the same share from A2 at both rates (−0.16 and −0.14); η 0.5 starts higher and stays higher. At 1% (§107) it took much more (−0.27 against −0.10). The forgetting test of §110 still passes at η 0.5 (effect +0.22, 8/8, p 0.0078).
- Prediction FAIL 65%: wrong.
**Reading.** The cost seen at 1% does not appear at the main scale: η 0.5 is a candidate for more memory. **Not tested:** two nights with more than 10 facts at η 0.5, and the default stays η 0.1 until a run with the new rate in the simulation itself (not only learned again) is registered.

## §136. Twelve facts over two nights with η 0.5 in the simulation itself (more memory, plan step 10; pre-registered 2026-12-15 14:02, before any run)

**Why.** §122: one night at η 0.5 holds 12 facts at 0.92. §133: at 10 facts η 0.5 does not cost old facts over two nights. Not tested: two nights with more than 10 facts, and η 0.5 set in the run itself (so far the weights were only learned again from recorded spikes).
**Note on the second point.** EC LII → EC LV is silent in sleep (§67), so the spikes do not depend on η and a run at η 0.5 must give the same weights as `relearn.py`. This is checked, not assumed: the run's own weights are learned again at its η and must match (`relearn.py` control, < 1e-3), or the run counts as failed.
**Config.** 12%, true DG, GPU, 12 facts (`mem_t6_12.json`, codes and questions of §122), G 42, K 416, gain 1.3, `--lii-lv-cov-eta 0.5`. Three groups of 4 facts per seed (`out/em/p136_sched.py`, `p136_sets.txt`): night 1 A1 + A2, 6 rounds (48 events, arm D4); night 2 A1 + B, 20 rounds. Control: the same spikes learned at η 0.1. Questions on the cortex alone, 4 repeats, arms D4, M, N. Seeds 2222, 2323, 2424, 2525. Script `out/em/p136_one.sh SEED` (`check`: 3 + 2 rounds, one seed, the whole chain first; not counted).
**Rule. PASS if (a) and (b) hold.** (a) The memory holds 12 facts over two nights: at η 0.5 the mean recall@1 of all 12 facts after night 2 (groups weighted equally) ≥ 0.80. (b) No cost against η 0.1, as §133: A2 after night 2 (not replayed in it), η 0.5 − η 0.1 ≥ −0.05, and all 12 after night 2 ≥ 0.
Reported: each group after each night, no learning, the forgetting effect of §110, exact sign-flip p (4 seeds, so p ≥ 0.0625 and only descriptive).
**It can fail:** A2 (4 facts replayed only in the short night 1) may fall far in a 20-round night 2 with more facts; at η 0.1 a fact not replayed lost 0.16 at 10 facts (§133).
Prediction: PASS 55%.

**Result of the §135 pilot (2026-12-15 14:25, seed 202, 1%, Mac; output `s135_dg_ff_pilot.txt`): no weight passes. FAIL by the gate.**

| basket weight | DG decoding (≥ 0.80) | S(DG), S(EC LII) (DG ≤ EC − 0.10) | active granule cells (≤ 0.10) | CA3 0–30 ms decoding, active |
|---|---|---|---|---|
| 0 (§130) | 0.77 | 0.22, 0.17 | 0.50 | 0.95, 0.68 |
| 4 | **0.97** | 0.10, 0.13 | 0.25 | 0.85, 0.43 |
| 8 | **0.93** | 0.07, 0.14 | 0.12 | 0.57, 0.16 |

- Feedforward inhibition works in the expected direction on all three numbers: the DG now carries the fact over the whole 0–120 ms (0.77 → 0.97), fewer granule cells fire (50% → 12%), and the DG separates similar facts better than its input (S 0.07 against 0.14 in EC LII). This is the first time the DG separates more than EC LII.
- The gate is missed on the size: S is lower by 0.07, not 0.10, and 12% of the cells fire, not ≤ 10%.
- CA3 still bursts after 30 ms (82% and 50% active in 0–120 ms); CA1 does not carry the fact (0.03–0.05). The DG alone does not fix the loop.
- Prediction (25%) for a pass: not met; the direction was right.
**Reading.** Not a pass, but the first change that moves the DG toward its job. A larger weight is the obvious next step; it is a new pilot after a failed gate and needs its own registration and fresh seeds.

### §135b. Basket weight 16 on fresh seeds (new pilot after the failed §135 gate; pre-registered 2026-12-15 14:18, before any run)

**Why.** §135 moved all three numbers in the right direction with the weight (4 → 8); the gate was missed on size. The weight 16 is chosen after seeing that trend, so it is tested only on seeds not used so far in this line: 303 and 606.
**Runs.** `out/em/p135_one.sh SEED 4 16`, seeds 303 and 606, Mac, 1%. No other change.
**Gate: the §130 gate, unchanged, on both seeds:** DG decoding ≥ 0.80; S(DG) ≤ S(EC LII) − 0.10; active granule cells ≤ 0.10. Reported: CA3 and CA1 as in §135.
**If it passes:** the next steps are the S0 digest (default unchanged), then the young granule cells as a label of the night, registered separately.
**It can fail:** a stronger inhibition can also silence the cells that carry the fact (DG decoding fell from 0.97 to 0.93 between 4 and 8).
Prediction: pass on both seeds, 35%.

**Result of §135b (2026-12-15 14:45, seeds 303 and 606, 1%, Mac; output `s135b_dg_ff_w16.txt`): FAIL on both seeds (DG decoding).**

| seed | DG decoding (≥ 0.80) | S(DG), S(EC LII) | active granule cells (≤ 0.10) | CA3 0–30 ms decoding | CA1 decoding |
|---|---|---|---|---|---|
| 303 | **0.65** | −0.05, 0.10 (passes) | 0.085 (passes) | 0.07 | 0.00 |
| 606 | **0.65** | 0.09, 0.11 (fails) | 0.099 (passes) | 0.23 | 0.00 |

- At 16 the DG is sparse enough, but it loses the fact: decoding 0.65, as foreseen under "it can fail". CA3 no longer gets the fact at all (0.07 and 0.23, chance 0.10), so the DG output became too weak to drive CA3.
- Over 4, 8, 16 the one weight trades decoding against sparseness; no value meets all three parts of the gate. Prediction (35%) wrong.
**Decision.** The DG line with one inhibition weight stops here. The young granule cells (step В) depended on it and are not started. What stays: feedforward inhibition is what lets the DG separate more than its input (§135, weight 8); a DG that also passes the fact on needs the inhibition and the DG → CA3 drive changed together, which is a new design, not a weight.

## §137. Write mode, part 2: a weaker CA3 → CA3 recurrence in wake (plan item 11; pilot pre-registered 2026-12-15 15:30, before any run)

**Why.** §134: a weaker CA3 → CA1 input calms CA1 but does not make it carry the fact, because CA3 itself fires 39–49% of its cells in 0–120 ms and only its first 30 ms are fact specific (§96). In the theory of the write mode (Hasselmo 2002) acetylcholine lowers the CA3 recurrence too, so CA3 stays near the cells that its input selects.
**Code (opt-in).** New flag `--ca3-rec-scale X`: one multiplier on every weight of the CA3 sequence chain (CA3 → CA3, both layers). Default 1.0 multiplies by one, so the weights and the default model are unchanged (S0 digest before any test run). These runs are wake only, so a fixed value acts as the write mode; a phase switch is written only if this passes.
**Pilot.** §134 settings with the Schaffer weight back at its usual ×1.5 (no labels at all, `--ec-ca3-w 16`, K 30), F 3, seed 2222 (failed in §99 and §134), `--ca3-rec-scale` 0.5 and 0.25. Mac, CPU. Script `out/em/p137_one.sh F SEED X`.
**Gate: the §134 gate, unchanged:** path accuracy ≥ 0.70 and ≥ 0.30 above shuffled (`offline_return_path.py --k 50`); CA1 decoding ≥ 0.80 (0–120 ms); CA1 active share ≤ 0.50. Reported: CA3 decoding and active share in 0–120 ms and 0–30 ms. The largest passing scale goes to the §134 test (seeds 2323 and 2424, F 3 and F 10).
**It can fail:** the CA3 burst may come from the EC LII → CA3 input (w 16) and the loop, not from the recurrence; then CA3 stays broad.
Prediction: some scale passes, 30%.

**Result of the §137 pilot (2026-12-15 15:45, seed 2222, F 3, 1%, Mac): FAIL by the gate (CA1 active share); the other two parts pass at 0.25.**

| CA3 → CA3 scale | path accuracy (≥ 0.70), shuffled | CA1 decoding (≥ 0.80) | CA1 active (≤ 0.50) | CA3 SUP 0–120 ms decoding, active |
|---|---|---|---|---|
| 1.0 (§99) | 0.42, 0.50 | 0.58 | 0.98 | 1.00, 0.49 |
| 0.5 | 0.67, 0.33 | **0.92** | 0.98 | 1.00, 0.47 |
| 0.25 | **0.75**, 0.33 | **1.00** | 0.98 | 1.00, 0.47 |

- A weaker recurrence makes CA1 carry the fact on the seed that failed (0.58 → 1.00), and the return path reaches the §99 rule (0.75, 0.42 above shuffled). The CA1 limit of 0.50 active, added in §134, is missed: 98% of CA1 cells still fire.
- Unexpected: the CA3 SUP activity barely changes (0.49 → 0.47, the same 10 ms profile). So the gain does not come from a sparser CA3 SUP; the mechanism is not known (CA3 DEEP was not read).
- Prediction (30%): not met by the rule.
**Reading.** The rule is not changed: FAIL. But this is the first setting in which CA1 carries the fact without labels on the seed where §99 failed. A combination with the weaker Schaffer input of §134 (which took CA1 from 98% to 58% active) is the next candidate; it needs its own registration and fresh seeds.

### §137b. Both halves of the write mode together, on fresh seeds (pre-registered 2026-12-15 16:14, before any run)

**Why.** §137: CA3 → CA3 ×0.25 makes CA1 carry the fact without labels (0.58 → 1.00), but 98% of CA1 fires. §134: a weaker CA3 → CA1 input lowers that (×0.75: 98% → 58%). The pair is chosen after seeing both pilots, so it is tested only on seeds not used in this line.
**Runs.** `out/em/p137_one.sh` settings with `--ca3-rec-scale 0.25 --schaffer-w-scale 0.5` (instead of 1.5), F 3, seeds 2323 and 2424. Mac, CPU. Script `out/em/p137b_one.sh F SEED`.
**Rule: the §134 gate on both seeds:** path accuracy ≥ 0.70 and ≥ 0.30 above shuffled; CA1 decoding ≥ 0.80; CA1 active share ≤ 0.50. If it passes: F 10 on the same two seeds with the §99 rule for F 10 (accuracy ≥ 0.50, ≥ 0.30 above shuffled), then the phase switch (write mode only in wake) as code.
**It can fail:** §134 showed that a Schaffer input of ×0.4 leaves CA1 too quiet to carry the fact (decoding 0.21); ×0.5 is near that.
Prediction: pass on both seeds, 35%.

**Result of §136 (2026-12-15 16:25, 4 seeds, GPU, 12%, true DG; output `s136_two_nights_12.txt`; scorer `analysis/score_p136.py`): FAIL by (b).** Valid: on every seed the run's own weights learned again at η 0.5 equal the saved ones (6e-8), so η set in the run and η learned again are the same, as expected.

| mean of 4 seeds | η 0.1 | η 0.5 | change |
|---|---|---|---|
| A2 after night 1 (6 rounds) | 0.73 | 0.88 | +0.14 (4/4) |
| A2 after night 2 (not replayed in it) | 0.62 | 0.62 | 0.00 |
| loss of A2 over night 2 | −0.12 | **−0.26** | −0.14 |
| A1 after night 2 | 0.96 | 0.91 | −0.04 |
| B after night 2 | 0.91 | 0.91 | 0.00 |
| **all 12 after night 2** | **0.83** | **0.81** | −0.01 (2/4) |

- (a) holds: 12 facts over two nights at 0.81 (rule ≥ 0.80). (b) fails: η 0.5 is not better than η 0.1 for all 12 (−0.014; rule ≥ 0). A2 is the same at both rates (rule ≥ −0.05 holds).
- With 12 facts the cost of §107 comes back: η 0.5 learns A2 faster in the short night 1 (+0.14) and loses it twice as fast in night 2 (−0.26 against −0.12). At 10 facts (§133) the loss was the same at both rates.
- Not foreseen: at η 0.1 the same two nights also hold 12 facts at 0.83, because A1 is replayed in both nights (26 rounds in all) and B gets 20 rounds; §122 had 8 rounds for every fact.
- Prediction PASS 55%: wrong.
**Reading.** Over two nights η 0.5 gives no gain at 12 facts; the one-night gain of §122 is lost to faster overwriting. η stays 0.1. The way to 12 facts here is more sleep rounds, not a faster rate (seen, not tested by a rule: η 0.1 at 0.83).

**Result of §137b (2026-12-15 16:25, seeds 2323 and 2424, F 3, 1%, Mac; output `s137b_write_mode.txt`): FAIL on both seeds.**

| seed | path accuracy (≥ 0.70), shuffled | CA1 decoding (≥ 0.80) | CA1 active (≤ 0.50) | CA3 SUP decoding, active |
|---|---|---|---|---|
| 2323 | 0.17, 0.42 | 0.33 | 0.27 | 1.00, 0.39 |
| 2424 | 0.33, 0.50 | 0.58 | 0.27 | 1.00, 0.36 |

- With the Schaffer input at ×0.5 CA1 is quiet enough (27% active) but no longer carries the fact (chance 0.33), as foreseen under "it can fail". Prediction (35%) wrong.
- Over §134, §137 and §137b one pattern holds: CA1 carries the fact only when nearly all of it fires, and stops carrying it when it is quiet. The two gains of the write mode do not separate these.
**Decision.** The write-mode line with fixed gains stops here. Not tested: whether §137 alone (CA3 → CA3 ×0.25, CA1 at 98%) carries the fact on fresh seeds; under the current rule it cannot pass, because the activity limit is part of the gate.

## §138. Longer sleep: 12 and 14 facts with 16 rounds instead of 8 (more memory, plan step 10; pre-registered 2026-12-15 16:27, before any run)

**Why.** §122: at 8 rounds the edge is 10 facts (12 facts: 0.73), and the recall still rises from 4 to 8 rounds at every F (12 facts: 0.61 → 0.73). §136: two nights at η 0.1 held 12 facts at 0.83 with 20–26 rounds per fact. So the next lever is the number of rounds, not the rate.
**Config.** Exactly §122 (12%, true DG, gain 1.3, η 0.1, G 3.5 F, K 500 · 35 / G, the same codes, questions and seeds 2222, 2323, 2424, 2525), only 16 rounds of sleep (U = 16 F). Arms D1, D2, D4, D8, M (16 rounds), N. F 12 on all four seeds first, then F 14. Script `out/em/p138_one.sh F SEED`.
**Rule (the §122 rule for "more than ten").** PASS if at F 12 after 16 rounds the mean recall@1 is ≥ 0.80 and every seed is ≥ 0.70. Reported: F 14 with the same numbers, facts held, AUC, the dose D1 … D8 … M, and M − D8 per seed (does the second half of the night still add?).
**It can fail:** the gain per doubling of sleep may shrink (§122, 12 facts: +0.15 from 2 to 4 rounds, +0.12 from 4 to 8), and more events also move the weights of other facts.
Prediction: PASS 60%; F 14 at 16 rounds ≥ 0.80: 20%.

**Result for 12 facts (2026-12-15 18:20, 4 seeds, GPU, 12%, true DG): PASS.** F 14 does not change the rule.

| 12 facts | 2222 | 2323 | 2424 | 2525 | mean |
|---|---|---|---|---|---|
| 16 rounds | 0.80 | 0.88 | 0.85 | 0.85 | **0.84** |
| 8 rounds (arm D8, same run) | 0.62 | 0.72 | 0.74 | 0.66 | 0.69 |
| no learning | 0.07 | 0.08 | 0.01 | 0.10 | 0.07 |
| facts held at 16 rounds | 9.4 | 10.4 | 10.1 | 9.9 | 10.0 |

- Rule: mean 0.84 (≥ 0.80) and every seed ≥ 0.70 (lowest 0.80): holds. The edge is above ten facts with 16 rounds.
- The second half of the night still adds +0.16 (M − D8 above 0 on 4/4); dose 0.21, 0.36, 0.54, 0.69, 0.84 after 1, 2, 4, 8, 16 rounds, no plateau yet. AUC 0.79.
- Facts held rises from 8.5 (§122, 8 rounds) to 10.0.
- Prediction PASS 60%: met.

**Result for 14 facts (2026-12-15 21:05, 4 seeds, reported, not part of the rule): 16 rounds do not reach 0.80.**

| 14 facts | 2222 | 2323 | 2424 | 2525 | mean |
|---|---|---|---|---|---|
| 16 rounds | 0.66 | 0.49 | 0.73 | 0.67 | **0.64** |
| 8 rounds (arm D8, same run) | 0.57 | 0.42 | 0.60 | 0.59 | 0.54 |
| no learning | 0.09 | 0.06 | 0.06 | 0.05 | 0.07 |
| facts held at 16 rounds | 8.7 | 6.5 | 10.0 | 9.1 | 8.6 |

- Mean 0.64, lowest seed 0.49: below the 0.80 line. Prediction "F 14 ≥ 0.80: 20%": not met.
- The second half of the night adds less than at 12 facts: M − D8 +0.09 (above 0 on 4/4) vs +0.16. Dose 0.13, 0.20, 0.38, 0.54, 0.64. AUC 0.70.
- Facts held: 8.6 at 14 facts vs 10.0 at 12 facts. More facts give fewer held facts, so 12 facts with 16 rounds is the edge in this design.
- Output: `docs/results/outputs/s138_long_sleep.txt` (score_t4 `run` on `out/em/p138_fF_sS_q.h5`).

**S0 check after §135 and §137 (2026-12-15 18:35).** The opt-in flags `--w-ec-dg-basket` and `--ca3-rec-scale` are in `replay_scaled.py`; the S0 run (`out/em/s0.flags`, `--threads 1`) gives the reference digest `8631eb29…` (`analysis/h5_digest.py out/s0_fix.h5 out/s0_after138.h5`). The default model is unchanged.

## §139. Live demos at 12%: Claude talks to the spiking memory, and how Claude should word a recall cue (demo, no PASS rule; 2026-12-15 / 16)

**Why.** A working prototype to show: Claude stores facts in one talk, the memory sleeps on the GPU, Claude is asked in new sessions. Settings are the best tested ones: 10 facts with 8 rounds (§104, §115, §116), 12 facts with 16 rounds (§138).
**Config.** `llm/bench/live_talk12.py` (phases tell, night, ask), backend `tinyhippo-live`, 12%, true DG, night on the GPU box (`llm/gpu_night.py`), questions to the cortex alone on the Mac CPU, seed 202, Claude `claude-sonnet-5-5` (talk 1 of the 12-fact demo ran with `claude-opus-5-5`).
Facts: the user tells 13 sentences (moved to Lisbon, sister Clara's wedding in Porto, penicillin allergy, dog Bruno eats salmon food, cello on Thursdays, weather small talk, Benfica, red Vespa, grandmother Rosa turns 90, Lisbon half marathon, coriander, gym locker 47, Moby Dick); the first F facts are used.
Questions: one per fact in other words (e.g. "The doctor wants to prescribe me antibiotics. Is there something I should tell them?"), each in a new session, plus 3 about things never said (brother, study, blood type).
G = max(35, 3.5 F), K = 500 · 35 / G. No rule, no seeds: a demo. Every claim about memory stays with §104 … §138.

**Step 1: the threshold of 0.057 is wrong for 12 facts.** In the first 12-fact demo every recall gave "no matching memories" (`out/llm_live/demo12_ask_thr057_failed.txt`). The cortex had the right fact first, but its score was below 0.057, which was set at 10 facts (§113).
New threshold by the §113 rule (largest share of right answers above it minus off-topic cues above it), on the demo memory itself, with cues written like Claude's, not the demo questions (`analysis/calib_live12.py`, `s139_calib12.txt`): **0.044** (right answered 0.67, off-topic 0.00; at 0.057 right only 0.38).

**Step 2: the cue style.** The 10-fact demos at 0.057 recalled 4 of 10 (equal) and 3 of 10 (importance). Claude wrote short key words as cues ("pet dog cat food"); all stored facts start with "The user …".
Check without Claude on the 10-fact memory (`analysis/cue_style10.py`, `s139_cue_style10.txt`):

| Cue style | right fact first | first and above 0.057 | mean best score |
|---|---|---|---|
| Claude's key words from the demo | 9/10 | 1/10 | 0.049 |
| the user's question | 6/10 | 3/10 | 0.047 |
| a sentence in the style of a stored fact, without the answer | 9/10 | 5/10 | 0.066 |

The cortex finds the right fact; key words only give low scores. New opt-in instruction for Claude, `llm.agent.LIVE_CUES` (the default `SYSTEM` is unchanged): write each cue as one short English sentence in the style of a stored fact, e.g. "The user's cat has a name."
Thresholds for this style by the §113 rule (`analysis/calib_live.py`, 2 fact-style cues per fact not used in the demo, 20 off-topic; `s139_calib_style{6,10,12}.txt`):

| Memory | best threshold | right answered | wrong answered | off-topic answered | at 0.057: right / off-topic |
|---|---|---|---|---|---|
| 6 facts, 8 rounds (night 437 s) | 0.0227 | 0.75 | 0.17 | 0.25 | 0.25 / 0.00 |
| 10 facts, 8 rounds | 0.0443 | 0.90 | 0.00 | 0.15 | 0.60 / 0.00 |
| 12 facts, 16 rounds | 0.0385 | 0.67 | 0.00 | 0.10 | 0.29 / 0.00 |

- Recall@1 of the fact-style cues: 0.83, 0.90, 0.79. Key-word thresholds by the same rule: 0.0357, 0.0534, 0.0436 (`s139_calib_style*.txt`; the 12-fact key-word part repeats `s139_calib12.txt` exactly).
- 6 facts score lower than 10, not higher: all scores and the threshold drop. A guess, not checked: a night of 6 facts has 48 sleep events against 80, so the weights learn less. With 12 right cues the 6-fact threshold is noisy; at 0.0227 the memory also answers a quarter of off-topic cues, and Claude has to filter them.

The key-word cues of the calibration are not a fair control here: half of them hold the answer ("Lisbon", "penicillin allergy").

**Step 3: the demos with fact-style cues** (`live_talk12.py ask ... --fact-cues`):

| Demo | cues, threshold | facts recalled | memory gave a wrong fact | Claude said a wrong fact | never said: silent |
|---|---|---|---|---|---|
| 10 facts, equal | key words, 0.057 | 4/10 | 1 (penicillin for Thai food) | 0 | 3/3 |
| 10 facts, equal | **fact-style, 0.044** | **8/10** | 1 (penicillin for Thai food) | 0 | 3/3 |
| 10 facts, importance | key words, 0.057 | 3/10 | 1 | 0 | 3/3 |
| 10 facts, importance | **fact-style, 0.044** | **6/10** | 1 | 0 | 3/3 |
| 12 facts, 16 rounds | key words, 0.044 | 4/12 | 1 (coriander for the commute) | 0 | 3/3 |
| 12 facts, 16 rounds | **fact-style, 0.0385** | **8/12** | 1 (Rosa first for the wedding; Clara second, Claude used Clara) | 0 | 3/3 |

- Missed with fact-style cues: Lisbon and coriander (10, equal); Lisbon, Bruno, Benfica, coriander (10, importance); Lisbon, penicillin, cello, Benfica (12). "Moved to Lisbon" is never recalled.
- `recall` returns up to 3 facts above the threshold; Claude picks the one that fits the question.
- Importance: Claude gave penicillin 0.95, Clara 0.8, Rosa 0.7, Lisbon and the marathon 0.6, Bruno, cello and Benfica 0.5, Vespa and coriander 0.4. Recalled: every fact at ≥ 0.7, and the marathon; lost: three of the five facts at ≤ 0.5. One talk, one seed: an illustration of §114 / §131, not evidence.
- When the memory gives a wrong fact, Claude checks it against the question and does not use it (penicillin is "a drug allergy, it does not affect what you order").
- Nights on the box: 10 facts × 8 rounds 637 s and 635 s, 12 × 16 1587 s. One recall on the Mac about 25 s; a question with two recalls about 50 s.
- Below §116 (111 of 112): there the cue was the full question and the facts were encyclopedic with unique names. Personal facts that all start with "The user …" give closer codes.
- Outputs: `s139_talk10_equal.txt`, `s139_talk10_importance.txt` (key words), `s139_talk10_equal_fact.txt`, `s139_talk10_importance_fact.txt`, `s139_talk12_equal.txt`, `s139_talk12_equal_fact.txt`.
The Telegram bot (`tg_bot/`) uses `LIVE_CUES` and these thresholds (6: 0.0227, 10: 0.044, 12: 0.0385). They come from one demo memory each and are not checked on other seeds.

## §140. Wording corrections after an external review (2026-12-16; no runs, no code change)

An external review of §116–§138 recomputed the p-values and means from the committed outputs; all matched. It found wording above the data. Older sections are not rewritten; the corrections are listed here and applied to `OVERVIEW_2026-12-14_ru.md` and `WORKLOG_SUMMARY.md`.

- **§116 title** says "DG 1%". The runs used the true 12% DG (`--dg-scale 12`), as the section notes at 19:49.
- **§116 "0 of 72 off-topic"**: 18 easy off-topic questions on 4 seeds, so the effective n is 18. No near-miss negatives (similar facts that were never stored) were tested.
- **§131C**: PASS at the registered seed level (p 0.0078). Per fact p 0.012 (12 critical facts, each on two seeds). Ordinary facts 0.54 → 0.34, so the mean over all 10 facts is about 0.53 → 0.42. Headline now: works for critical facts, total recall does not grow.
- **§125/§126 "the rule and schedule explain it"** → "consistent with; spikes are not shown to be needed". The twin had a perfect teacher (a fixed EC LV pattern) and noise fitted on seed 202, so it is an upper bound, not a matched rival. The ~0.10 forgetting residual (model − twin, 7/8) is the only measured difference in the model's favour.
- **§132 ">10 facts"**: by the registered control rule the gain is not credited to the night (C1 gives 0.506 of it); the sparse night adds +0.17 over C1 (4/4). The 20- and 10-fact arms use different question weights (12 vs 4).
- **Scale labels**: the §134, §135 and §137/§137b pilots ran at 1% on the Mac (1–2 seeds), not at 12% as the overview said.
- **Summary**: header date, statuses of §81, §83–84, §85 (replaced by §89), §98 (F 6 and F 3 never scored; queue dropped after §102), §100 (replaced by §104), and the §67/§74c rows (old 12% runs invalid, §102; 12% shown again in §115, §127).
- **Tied seed values** (§122: F 10 0.955 / 0.955 with facts held 9.5 / 9.5; F 16 0.321 three times with facts held 4.1 / 4.6 / 4.8): not explained; recorded as an open item.
- **Pilot outputs**: the path-accuracy columns of §134 and §137 are recomputed and committed (`outputs/s134_s137_pilots_return_path.txt`, all equal to the tables). The CA1 decoding / active columns came from an unsaved inline readout and are not reproduced.

Not taken up: the review's proposed new experiments (slot-free placement, a fact-update benchmark against recency-ranked vector search). They are outside the current plan.

## §141. Is random EC LII → CA3 → CA1 wiring the reason the slot-free path fails at CA1? (offline, 2026-12-16; no runs, no model code)

**Why.** The slot-free runs (§97, §99, §134, §137) wire EC LII → CA3 → CA1 at random (all group fractions 0). Suggested cause of the failure: random connections; suggested fix: predictable ones.
**Method.** `analysis/wiring_selectivity.py` (numpy, 7 s). Sizes of the 1% slot-free runs: EC LII 1000, real fact codes (300 cells, `out/em/p85_codes_F_sSEED.json`), EC → CA3 K 12, CA3 SUP 2640, Schaffer K 500 or 30, CA1 4600. Each stage: drive = active inputs, active set = top 10%. Each fact shown 8 times with noise (code cells on with p 0.8, 5% of other cells on). Wiring: random (as the runs), grouped (10 blocks, g → g), topographic (ring, Gaussian σ 3%). Control: local codes (each fact one band of 300 cells, as with slots). Readout: CV of the drive over cells; decoding accuracy of the fact from the active set (nearest mean, leave-one-out).
**Result (F 3 and F 10, seeds 202 and 2222; output `s141_wiring_selectivity.txt`).** CA1 decoding accuracy:

| wiring | real codes F 3 | real codes F 10 | local codes F 10 |
|---|---|---|---|
| random, K 500 (as runs before §97) | 1.00, 1.00 | 1.00, 1.00 | 1.00, 1.00 |
| random, K 30 (as §97–§137) | 1.00, 1.00 | 1.00, 1.00 | 1.00, 1.00 |
| grouped | 0.71, 0.75 | 0.39, 0.21 | 0.42, 0.42 |
| topographic | 0.88, 0.83 | 0.55, 0.57 | 0.89, 0.84 |

CV of the CA1 drive: random K 500 0.12, random K 30 0.55, grouped 0.53–0.63, topographic 0.45–0.54.
**Reading.**
- Random wiring carries the fact to CA1 without loss in this model. Predictable wiring loses it with scattered codes (F 10: 0.21–0.57): a code spread over the whole EC LII falls about equally on every block or neighbourhood. Topographic wiring helps only local codes, which is what slots give.
- The weak point of random K 500 is the small contrast: every CA1 cell gets almost the same drive (CV 0.12, as §97 computed). Here a perfect top-10% competition still reads it; the spiking CA1 has no such competition and fires 93–98% of cells in the burst. K 30 raises the contrast (0.55), which matches the gain from K 500 to K 30 in §97 (CA1 decoding 0.08 → 0.79).
- So the evidence points to the CA1 regime (no sparse competition, population burst), not to random wiring. Making the wiring predictable is not expected to help and makes the readout worse for the real codes.
- Limits: a rate model with ideal top-10% selection and my own noise model; no spikes, no recurrence, no inhibition dynamics. It can only rule a wiring in or out at the level of information, not show that a spiking CA1 will use it.

## §142. Feedforward inhibition in CA1 for the slot-free path (pilot pre-registered 2026-12-16 16:29, before any run)

**Why.** §141: random wiring carries the fact to CA1, but every CA1 cell gets almost the same drive, and the spiking CA1 fires 93–98% of its cells in wake, so a top-k competition is missing. Feedforward inhibition (CA3 → CA1 basket → CA1 PYR) grows with the total CA3 input and leaves only the cells with the most input firing: a soft top-k. §134 lowered the Schaffer drive itself and lost the fact; this changes the inhibition, not the drive.
**Code.** Two opt-in flags, 1.0 = off: `--ca1-ff-scale X` (CA3 → CA1 basket weights × X), `--ca1-ie-scale X` (CA1 basket → PYR weights × X). S0 must stay bit-identical.
**Pilot.** `out/em/p97_one.sh` settings (no labels, `--ec-ca3-w 16`, K 30), F 3, seed 2222 (failed in §99), `--ca1-ff-scale` 2 and 4. Mac, CPU, 1%. If neither passes and CA1 stays above 0.50 active: `--ca1-ff-scale 4 --ca1-ie-scale 2`. No other settings.
**Gate (the §134 gate):** path accuracy ≥ 0.70 and ≥ 0.30 above shuffled (`analysis/offline_return_path.py --k 50`); CA1 decoding ≥ 0.80 (0–120 ms); CA1 active share in 0–120 ms ≤ 0.50 (`analysis/ca1_regime.py`, which reproduces the §134/§137 columns).
**Test, if a setting passes:** fresh seeds 2323 and 2424, F 3 then F 10, the §99 rules (F 3: accuracy ≥ 0.70, F 10: ≥ 0.50, both ≥ 0.30 above shuffled, both seeds) plus CA1 active ≤ 0.50. Then one 12% check on the GPU before any claim.
**It can fail:** with 140 basket cells at 1% the inhibition is global, so it may silence CA1 evenly (as §134) instead of selecting.
Prediction: some setting passes the pilot gate, 25%.

**Result of §142 (2026-12-16 16:47, seed 2222, F 3, 1%, Mac; output `s142_ca1_inhibition.txt`): FAIL, no setting passes the gate. The line stops.**
S0 is bit-identical with the new flags (digest `8631eb29…`).

| setting | path accuracy (≥ 0.70), shuffled | CA1 decoding (≥ 0.80) | CA1 active (≤ 0.50) |
|---|---|---|---|
| none (§99, K 30) | 0.42, 0.50 | 0.58 | 0.98 |
| CA3 → basket ×2 | 0.42, 0.42 | **0.83** | 0.87 |
| CA3 → basket ×4 | 0.17, 0.42 | 0.42 | 0.62 |
| CA3 → basket ×4, basket → PYR ×2 | 0.33, 0.33 | 0.42 | **0.46** |

- Prediction (25%): not met.
- Same pattern as §134: inhibition lowers CA1 activity, but the fact goes with it. The global inhibition (140 basket cells at 1%) silences CA1 evenly instead of keeping the cells with the most fact input. ×2 raises CA1 decoding (0.58 → 0.83) at 87% active, but the return path stays at shuffled level.
- With §141: the information reaches CA1 in the wiring; no tested CA1 setting (Schaffer drive §134, CA3 recurrence §137, both §137b, feedforward inhibition §142) makes a sparse CA1 that keeps it. A top-k CA1 would need a different inhibitory circuit (local, many basket cells per CA1 cell) or learned Schaffer weights; neither is built.

## §143. Feedback inhibition in CA1 (E%-max / k-WTA) for the slot-free path (pilot pre-registered 2026-12-16 17:00, before any run)

**Why.** §142 and the research note (`docs/plans/research_slot_free_ca1_2026-12-16.md`): a CA1 basket cell gets 700 CA3 inputs and a tonic 820 Hz drive, but only 10 CA1 PYR inputs (w 0.5). So CA1 inhibition is feedforward; it scales the output evenly (Pouille et al. 2009) and does not pick winners. In E%-max (de Almeida, Idiart & Lisman 2009) fast feedback inhibition from the first cells to fire silences the rest, so only the most-driven cells fire.
**Code.** Two opt-in flags: `--ca1-ei-k K` (CA1 PYR → basket in-degree; 0 = default 10) and `--ca1-ei-scale X` (its weight × X; 1.0 = off). Used with `--ca1-ff-scale` (§142) to move inhibition from feedforward to feedback. S0 must stay bit-identical.
**Pilot.** `out/em/p142_one.sh` settings (no labels, `--ec-ca3-w 16`, K 30), F 3, seed 2222. Mac, CPU, 1%. Three settings, no others:
A `--ca1-ei-k 200 --ca1-ei-scale 2 --ca1-ff-scale 0.5`; B `--ca1-ei-k 400 --ca1-ei-scale 2 --ca1-ff-scale 0.5`; C = A plus `--ca1-ie-scale 2`.
**Gate (as §134, §142):** path accuracy ≥ 0.70 and ≥ 0.30 above shuffled (`offline_return_path.py --k 50`); CA1 decoding ≥ 0.80; CA1 active ≤ 0.50 (`ca1_regime.py`).
**Test, if a setting passes:** fresh seeds 2323 and 2424, F 3 then F 10, the §99 rules plus CA1 active ≤ 0.50; then one 12% check on the GPU before any claim.
**It can fail:** the CA3 burst is one synchronous wave; feedback (delay 1.5 ms) may come too late to select, or may lock CA1 into the same few hub cells for every fact.
Prediction: some setting passes the pilot gate, 25%.

**Result of §143 (2026-12-16 17:27, seed 2222, F 3, 1%, Mac; output `s143_ca1_feedback.txt`): FAIL, CA1 stays 98% active in every setting.** S0 bit-identical (`8631eb29…`).

| setting | path accuracy, shuffled | CA1 decoding | CA1 active | basket Hz 0–120 ms |
|---|---|---|---|---|
| A: PYR → basket K 200 w ×2, CA3 → basket ×0.5 | 0.50, 0.58 | 0.58 | 0.98 | 93 |
| B: K 400 w ×2, ×0.5 | 0.58, 0.25 | 0.21 | 0.98 | 127 |
| C: A + basket → PYR ×2 | 0.25, 0.08 | 0.25 | 0.98 | 91 |

- Prediction (25%): not met.
- Why (10 ms bins): the feedback loop works but comes late. CA1 PYR fires as one wave at 20–50 ms (21–26% of cells per 10 ms, then 45–53%); the basket cells reach 170–330 Hz only in the 30–40 ms bin. Over 0–120 ms every cell fires at least once.
- **Exploratory finding (window chosen after seeing the data, not counted):** the first CA1 wave alone carries the fact. In 0–30 ms, the §97 runs without any new flag give CA1 decoding 0.99–1.00 at 33–37% active (seeds 202, 1414, 2222; F 3 and F 10), and the offline return path passes the §99 rules on every one of them: F 3 0.83 / 1.00 / 0.92 (shuffled 0.17 / 0.25 / 0.50), F 10 0.72 / 0.82 (shuffled 0.10 / 0.15). The §99 failure on 2222 came from the 0–120 ms window, which mixes the fact-specific first wave with the later burst. Same idea as the CA3 early index of §96 (0–30 ms). `offline_return_path.py` has a new opt-in `--win A,B` for the CA1 window.

## §144. The first CA1 wave carries the fact without slots (test pre-registered 2026-12-16, before any run, on fresh seeds)

**Why.** §143 exploratory: CA1 0–30 ms carries the fact and passes the §99 return-path rule on all existing slot-free runs. The window was chosen after seeing the data, so only fresh seeds count.
**Runs.** `out/em/p97_one.sh F SEED 30` (the §97/§99 config, no new flag, model code unchanged), F 3 and F 10, seeds 2525, 1515, 1616, 1717 (never used in the slot-free line). Mac, CPU, 1%.
**Readout.** `analysis/offline_return_path.py --k 50 --win 0,30` (path accuracy, shuffled) and CA1 0–30 ms decoding and active share (as `ca1_regime.py`, window 0–30). Window fixed now: 0–30 ms.
**PASS F 3:** accuracy ≥ 0.70 and ≥ 0.30 above shuffled on ≥ 3 of 4 seeds, mean accuracy ≥ 0.70; CA1 active (0–30 ms) ≤ 0.50 on every seed. **PASS F 10:** accuracy ≥ 0.50 and ≥ 0.30 above shuffled on ≥ 3 of 4 seeds, mean ≥ 0.50; same activity limit.
**If PASS:** the slot-free CA1 → EC LII path is open at 1% as an offline readout; next steps are a 12% check and the in-model learning of the return path in the first-wave window (step 8c). **If FAIL:** the slot-free line stays closed.
**It can fail:** on some seeds the first wave may start later or carry the burst from the start.
Prediction: F 3 PASS 70%, F 10 PASS 55%.

**Result (2026-12-16, 19:05): PASS for F 3 and F 10.** Output: [s144_first_wave.txt](outputs/s144_first_wave.txt).

| F | Seed | Path accuracy | Shuffled | CA1 decoding (0–30 ms) | CA1 active (0–30 ms) |
|---|---|---|---|---|---|
| 3 | 2525 | 1.00 | 0.25 | 1.00 | 0.32 |
| 3 | 1515 | 0.92 | 0.42 | 1.00 | 0.36 |
| 3 | 1616 | 1.00 | 0.50 | 1.00 | 0.34 |
| 3 | 1717 | 0.92 | 0.33 | 1.00 | 0.31 |
| 10 | 2525 | 0.85 | 0.03 | 1.00 | 0.34 |
| 10 | 1515 | 0.78 | 0.15 | 1.00 | 0.38 |
| 10 | 1616 | 0.65 | 0.10 | 1.00 | 0.34 |
| 10 | 1717 | 0.70 | 0.03 | 1.00 | 0.33 |

- F 3: 4 of 4 seeds pass (rule: 3 of 4), mean 0.96 (rule: 0.70). F 10: 4 of 4 seeds pass, mean 0.75 (rule: 0.50; chance 0.10). CA1 active 0.31–0.38 on every seed (limit 0.50).
- Reading: without slots, CA3 picks its own cells (§96) and the first CA1 wave carries the fact to a CA1 → EC LII readout. The earlier failures (§97, §99, §134, §137) came from the 0–120 ms window: the later CA1 burst (93–98% active) buries the first wave.
- Limits: 1% only, Mac CPU; the return path is an offline covariance readout (odd presentations train, even ones test), not a synapse the model learns; the 0–30 ms window comes from §143 data (fixed before these runs). p137b-type configs have almost no first wave, so the result holds for the §97 config only.
- Next (as registered): a 12% check of the same readout, then in-model learning of the CA1 → EC LII path restricted to the first-wave window (plan step 8c).

## §145. The first CA1 wave at 12% (test pre-registered 2026-12-16, before any run)

**Why.** §144 passed at 1% only. Plan rule: a result counts after it holds at 12%.
**Runs.** GPU box, `out/em/p145_one.sh F SEED`: the §144 config (p97 flags, K 30, no slots, no new flag, model code unchanged) at `--scale 12 --dg-scale 12`, `--backend nestgpu`; fact codes for the 12,005 EC LII cells (`out/em/p91_codes_fF_sSEED.json`, 3,600 cells, made by `analysis/make_ec_codes.py` as in §91). F 3 and F 10, seeds 2525, 1515, 1616, 1717. First a build-only connection check (`check 10 2525`), then one job at a time; the queue stops at the first failure or spike overflow.
**Readout.** Unchanged from §144: `offline_return_path.py --k 50 --win 0,30`, `ca1_regime.py --win 0,30`.
**PASS F 3:** accuracy ≥ 0.70 and ≥ 0.30 above shuffled on ≥ 3 of 4 seeds, mean ≥ 0.70; CA1 active (0–30 ms) ≤ 0.50 on every seed. **PASS F 10:** accuracy ≥ 0.50 and ≥ 0.30 above shuffled on ≥ 3 of 4 seeds, mean ≥ 0.50; same activity limit.
**If PASS:** next is in-model learning of CA1 → EC LII in the first-wave window (step 8c). **If FAIL:** the §144 result stays a 1% pilot; we look at the 12% CA1 timing before any change.
**It can fail:** at 12% each CA1 cell gets the same in-degrees but CA3 has 12 times more cells, so the first wave may be wider or later; the GPU CA1 runs slightly lower (§58).
Prediction: F 3 PASS 55%, F 10 PASS 45%.

**Result (2026-12-16, scored 22:35): PASS for F 3 and F 10.** Output: [s145_first_wave_12.txt](outputs/s145_first_wave_12.txt). Connection check: 0 of 50,221,210 differ. No run failed, no spike overflow. Wall time 3.6 min (F 3), 10.5 min (F 10).

| F | Seed | Path accuracy | Shuffled | CA1 decoding (0–30 ms) | CA1 active (0–30 ms) |
|---|---|---|---|---|---|
| 3 | 2525 | 1.00 | 0.00 | 1.00 | 0.47 |
| 3 | 1515 | 1.00 | 0.00 | 1.00 | 0.46 |
| 3 | 1616 | 1.00 | 0.00 | 1.00 | 0.46 |
| 3 | 1717 | 1.00 | 0.08 | 1.00 | 0.47 |
| 10 | 2525 | 1.00 | 0.10 | 1.00 | 0.47 |
| 10 | 1515 | 1.00 | 0.12 | 1.00 | 0.47 |
| 10 | 1616 | 1.00 | 0.12 | 1.00 | 0.46 |
| 10 | 1717 | 1.00 | 0.15 | 1.00 | 0.48 |

- 8 of 8 seeds pass; mean accuracy 1.00 for F 3 and F 10 (chance 0.33 and 0.10). Return-path enrichment is higher than at 1% (F 10: 1.76–1.80 vs 1.57–1.71).
- CA1 active in the first wave is 0.46–0.48: inside the 0.50 limit, but with little margin, and higher than at 1% (0.31–0.38).
- Reading: at 12% the slot-free chain EC LII → CA3 → CA1 → EC LII carries the fact on every seed when the first CA1 wave is read. More cells per stage average out the noise of one presentation, so 1.00 at 12% versus 0.65–1.00 at 1% is expected rather than suspicious; still, every accuracy is at ceiling, so this test cannot rank variants.
- Limits: the return path is still an offline covariance readout, not a synapse the model learns; wake presentations only (no sleep, no questions after a cut).
- Next (as registered): in-model learning of CA1 → EC LII in the first-wave window (step 8c).

## §146. The model learns CA1 → EC LII itself, in wake, from the first CA1 wave (plan task 4 step 8c; pre-registered 2026-12-16 22:55, before the test runs)

**Why.** §144–§145 read the return path offline. Without slots the model must learn it: in the slot runs CA1 → EC LII is wired by the code labels.
**Change (opt-in, S0 digest 8631eb29… unchanged, checked 22:52).** `--ca1-ec-cov-eta ETA --ca1-ec-cov-until N --ca1-ec-cov-start X`: the existing covariance rule (`run_cov_hook`, §48, common mode removed as in §50, clip ×0.1 … ×1.5 of the build weight) on the CA1 → EC LII synapses, after every wake presentation of epochs 0 … N−1. Pre = CA1 spikes 0–30 ms (the first wave, `--ca1-ec-cov-win-pre`), post = EC LII spikes 0–120 ms. Start ×X of the build weight. The learned weights go to the HDF5 (`ca1_ec_cov`).
**1% pilot (Mac, F 3, seed 2525, not a test seed).** Start ×1, η 0.1: weights moved < 1%, accuracy 0.42 = build weights; the change itself carried the fact (1.00), but the random build weights buried it. An offline replay of the rule on the recorded spikes reproduced the in-model numbers (0.42, enrichment 1.01) and showed that a path that starts at the floor (×0.1) and grows by learning carries the fact (η 1: 1.00). In the model, start ×0.1, η 1: **accuracy 0.92 (build weights 0.25), enrichment 1.77**, 19% of the weights at the floor, 2% at the ceiling. Parameters fixed from this pilot: **η 1, start ×0.1, learning on the first half of the presentations.**
**12% pilot:** seed 202 (calibration seed), F 10: only checks that the hook runs on the GPU at 12% and does not saturate. It may change η once, before the test runs; the change will be written here.
**12% pilot result (23:22):** seed 202, F 10, η 1: accuracy 0.97 (build weights 0.15), enrichment 1.37, 7% of the weights at the floor, 3% at the ceiling; CA1 first wave active 0.49. η stays 1. Connection check of the config: 0 of 50,219,660 differ.
**Test.** GPU box, 12%, full DG (`out/em/p146_one.sh 10 SEED`): the §145 config plus the flags above; seeds 2222, 2323, 2424, 2525 (the §115 test seeds, so §147 can compare with the slot runs on the same seeds). Readout `analysis/score_ca1_ec_learned.py`: held-out presentations (second half), first-wave CA1 counts × the model's own learned weights → EC LII drive, top 10% → the fact (as §144). Control: the same with the build weights.
**PASS:** accuracy ≥ 0.50 and ≥ 0.30 above the build-weight control on ≥ 3 of 4 seeds, mean ≥ 0.50 (chance 0.10); share of weights at the floor or the ceiling < 0.50 on every seed.
**It can fail:** at 12% EC LII and CA1 counts differ from 1%, so η 1 can be too weak or saturate.
Prediction: PASS 65%.

**Result (2026-12-17 01:20): PASS.** Held-out accuracy with the model's own learned CA1 → EC LII weights (chance 0.10; build weights in brackets): 2222 0.97 (0.03), 2323 1.00 (0.07), 2424 0.95 (0.10), 2525 0.97 (0.05); mean 0.97, every seed ≥ 0.85 above the control. Enrichment 1.37–1.39 (build 1.00–1.01, best 3.33). Weights at the floor 0.09, at the ceiling 0.03 on every seed (sum 0.12 < 0.50). CA1 first wave active 0.48–0.49, CA1 and CA3 SUP decoding 1.00. Output: `docs/results/outputs/s146_ca1_ec_learned_12.txt`.
Reading: without any fact label in the wiring, the model learns the CA1 → EC LII return path itself, in wake, from the first CA1 wave, at 12% with full DG on 4 seeds.

## §147. A night without slots: recall by questions after the cut (plan task 4 steps 8b and 8d; pre-registered 2026-12-16 22:55, before the test runs)

**Why.** The last fixed slots: in sleep the scaffold drives the CA3 groups assigned to the fact, and CA1 → EC LII, CA3 → CA1, EC LII → DG, DG → CA3 and CA1 → EC LV are wired by group labels. This test removes all of them at once and asks the questions of §115.
**Change (opt-in, S0 unchanged).** `--ca3-replay-sets FILE`: in sleep blocks the scaffold drives the CA3 SUP cells that fired selectively for the fact in the first wave (0–30 ms) of the day's presentations (score = mean count for the fact − mean count over all presentations, cells with score > 0, best first, at most as many cells as the fact's groups hold), in place of the fact's groups. `--ca1-ec-weights FILE`: CA1 → EC LII starts from the weights the day learned (§146); the synapse set must match the day run exactly, else the run stops. Inputs made by `analysis/make_night_inputs.py DAY.h5`. The replay drive itself stays scripted, as in every sleep result so far (§68): what is new is that its content comes from the network's own choice.
**Night** (`out/em/p147_one.sh 10 SEED`, after the day run of §146 on the same seed): the §115 night (80 sleep blocks on the whole network, EC LII → EC LV learning, sleep gain 1.3, cut, every question 4 times on the cortex alone, arms M, N, D1, D2, D4) with every group fraction 0 (`--schaffer-group-frac 0 --ca1-ec-group-frac 0 --cortex-group-frac 0 --mf-group-frac 0 --ec-ca3-group-frac 0 --dg-ec-cluster-sigma 0`), the §144 wiring (`--ec-ca3-w 16 --schaffer-k 30`) and the two flags above. Seeds 2222, 2323, 2424, 2525; 12%, full DG, GPU. Pilot first on seed 202 (not counted): it may change the sleep gain once, before the test runs.
**Readout** `analysis/score_t4.py` (sleep template, as §115).
**PASS = the §115 rules:** recall@1 M − N ≥ 0.20 and M > N on ≥ 3 of 4 seeds; AUC of "do not remember" ≥ 0.70 and > 0.5 on ≥ 3 of 4. Reported next to §115 (slots, same seeds: recall 0.84 / 0.93 / 0.93 / 0.82, mean 0.88). Four seeds cannot show the two are equal.
**It can fail:** the scripted drive of scattered CA3 cells may not give a selective CA1 event in sleep; the learned CA1 → EC LII weights are weaker on average (×0.2) than the build weights, so EC LII may fire too little in sleep for EC LII → EC LV to learn.
Prediction: PASS 40%.

**Result (2026-12-17 01:30): the test was not run; no night configuration passed the pilot.** This is recorded as a negative (pilot series, not a test).
- 12%, seed 202, F 10 (chance 0.10), 5 configurations (`docs/results/outputs/s147_night_pilots_12.txt`): recall M / N = base 0.06 / 0.08; learned weights scaled to the build mean (`--ca1-ec-weights-norm`) 0.11 / 0.06; plus EC → CA3 weight 1 in sleep 0.12 / 0.13; plus CA3 recurrence ×0.1 0.12 / 0.11; plus CA3 DEEP cells in the replay sets (`--ca3-replay-deep`) 0.06 / 0.04. AUC 0.37–0.59. Every M − N ≤ +0.05.
- 1%, seed 2525, F 3 (chance 0.33), 19 configurations (`docs/results/outputs/s147_night_pilots_1pc.txt`, rescored with the default window): best M − N +0.11; none reaches +0.20.
- Where the fact is lost (`analysis/night_stages.py`, `docs/results/outputs/s147_night_stages_12.txt`, sleep blocks, 0–120 ms): the scripted replay of the network's own CA3 cells is selective (CA3 decoding 1.00), and with the DEEP cells CA1 becomes selective too (decoding 0.96). But each event ends in a global burst: CA1 97% active in 0–120 ms (0–30 ms: 4–6%), and EC LII fires the codes of all facts nearly equally (own code 0.285 spikes/cell, other codes 0.259, ratio 1.10). In the slot night of §115 on seed 2222, CA1 is 68% active and EC LII fires the own code 10× more than the other codes (0.191 vs 0.019).
- The burst stayed with CA3 recurrence ×0.01, with the EC → CA3 and mossy loop cut in sleep and with a single minimal volley in place of the scaffold (1% pilots). Offline, learning on any window that holds the burst loses the fact (day and night).
- Reading: without slots, the wake first wave carries the fact (§144–§146), but the sleep event in this model is a global CA3 → CA1 burst. With slot wiring the burst itself is shaped by the fact's groups, so it still carries the fact. Without it, it carries the codes of all facts. The remaining obstacle is the shape of the sleep event, not the randomness of the wiring (§141, §148).

## §148. The question itself: do predictable EC → CA3 → CA1 → EC connections help without slots? (pre-registered 2026-12-17 01:20, before any run)

**Why.** The slot-free failure (§97, §99, §134, §137) was put down to random EC → CA3 → CA1 wiring, with the proposal to make the connections predictable. §141 tested this offline (random wiring carries the fact; grouped and topographic wiring lose scattered codes); §144–§146 showed in the spiking model that the random wiring carries the fact in the first CA1 wave. This test puts the proposal itself into the spiking model at 12%.
**Change (opt-in, S0 unchanged).** `--ec-group-by-index`: EC LII group labels = cell index mod n_groups even with fact codes. With `--ec-ca3-group-frac 0.7 --schaffer-group-frac 0.7 --ca1-ec-group-frac 0.7` every hop is predictable, g → g (EC group → CA3 block → CA1 group → EC group), but the wiring knows nothing of the facts (aligning it with the facts is exactly what the slots do).
**Runs.** `out/em/p148_one.sh F SEED`: the §145 config (12%, full DG, GPU, K 30, w 16, real MiniLM codes) plus the flags above; F 3 and F 10, seeds 2525, 1515, 1616, 1717 (paired with §145, same codes).
**Readout.** As §145 (`offline_return_path.py --k 50`, `ca1_regime.py`) in two CA1 windows: 0–30 ms (first wave) and 0–120 ms (the window where the slot-free path failed). The §145 runs are scored in 0–120 ms as well, as the paired random-wiring baseline.
**Rules.** "Predictable wiring helps": return-path accuracy in 0–120 ms ≥ random + 0.20 on ≥ 3 of 4 seeds (for F 3 and F 10 separately). "Predictable wiring hurts": accuracy in 0–30 ms ≤ random − 0.20 on ≥ 3 of 4 seeds. Otherwise: no difference shown.
Prediction: does not help in 0–120 ms (80%); hurts in 0–30 ms at F 10 (60%).
**Addendum (2026-12-17 01:25, after the §145 baseline was scored in 0–120 ms and before any §148 number was seen).** Random wiring is near the ceiling of the accuracy readout in 0–120 ms as well (`docs/results/outputs/s148_baseline_random_12.txt`): F 3 1.00 / 1.00 / 1.00 / 0.92, F 10 0.88 / 0.95 / 0.95 / 0.75 (seeds 2525, 1515, 1616, 1717); in 0–30 ms 1.00 on all 8. So the "helps" rule on accuracy cannot pass by construction (at most 1 of 4 seeds has room for +0.20). The rules stay as written; a secondary readout is added that has room: the enrichment of the own code (random: 0–30 ms F 3 2.21–2.32, F 10 1.76–1.80; 0–120 ms F 3 1.72–1.79, F 10 1.34–1.37; best possible 3.33 at F 10, 1.0 = no identity). "Helps" (secondary): 0–120 ms enrichment ≥ random + 0.20 on ≥ 3 of 4 seeds; "hurts" (secondary): 0–30 ms enrichment ≤ random − 0.20 on ≥ 3 of 4 seeds.

**Exploratory pilot added (2026-12-17 01:35, before it runs): the night with predictable wiring.** §148 reads the wake path only, but the slot-free night failed (§147). The night pilot asks whether index-grouped wiring (g → g on every hop, as §148) gives a sleep event that carries the fact. 1%, Mac, F 3, seed 2525 (chance 0.33): §146 day + §147 night (`p146_mac.sh` / `p147_mac.sh` with `EXTRA="--ec-group-by-index --ec-ca3-group-frac 0.7 --schaffer-group-frac 0.7 --ca1-ec-group-frac 0.7"`), two night variants: base, and the best 12% variant (NORM, EC → CA3 weight 1, DEEP). Pilot only (one seed); a go to a 12% test needs M − N ≥ +0.20. Prediction: fails (80%): fact codes are scattered over all index groups, so a g → g burst still lights the codes of all facts.
**Night pilot result (01:50): no go.** Index-grouped wiring, 1%, F 3, seed 2525 (`docs/results/outputs/s148_night_pilot_1pc.txt`). Day: the learned CA1 → EC LII path gives 0.67 (build 0.33), lower than with random wiring on the same seed (0.92, §146 pilot). Night recall M / N: base 0.42 / 0.28 (+0.14), DEEP variant 0.42 / 0.42 (0.00); the go rule +0.20 is not met. The sleep event stays a global burst (CA1 93–96% active in 0–120 ms, as with random wiring: 93–95%), and EC LII fires the codes of all facts nearly equally: own 0.343 vs other 0.320 spikes/cell (ratio 1.07; random wiring 0.293 vs 0.286, 1.02). Predictable wiring without fact labels does not shape the sleep burst by fact.
**Result (2026-12-17 02:20): no difference shown — predictable wiring neither helps nor hurts by the rules.** 12%, full DG, GPU, 8 runs, paired with §145 (random) on the same seeds and codes (`docs/results/outputs/s148_predictable_12.txt`, baseline `s148_baseline_random_12.txt`; logs `res/2026-12-17/p148/`). Seeds in the order 2525, 1515, 1616, 1717; predictable − random:

| | 0–30 ms accuracy | 0–30 ms enrichment | 0–120 ms accuracy | 0–120 ms enrichment |
|---|---|---|---|---|
| F 3 | 1.00 vs 1.00 (all) | +0.04 / +0.04 / +0.03 / +0.01 | 1.00 / 1.00 / 1.00 / 0.92 vs the same | +0.14 / +0.14 / +0.15 / +0.07 |
| F 10 | 1.00 vs 1.00 (all) | +0.06 / +0.05 / +0.03 / +0.05 | 0.90 / 0.90 / 0.95 / 0.95 vs 0.88 / 0.95 / 0.95 / 0.75 | +0.11 / +0.14 / +0.14 / +0.11 |

- Primary "helps" (0–120 ms accuracy +0.20 on ≥ 3 of 4): no (1 of 4 at F 10, 0 of 4 at F 3). Primary "hurts" (0–30 ms accuracy −0.20): no (all 1.00).
- Secondary "helps" (0–120 ms enrichment +0.20 on ≥ 3 of 4): no; the gain is +0.07 … +0.15, positive on 8 of 8 runs. A small, consistent gain in the late window, below the pre-registered size.
- The global CA1 burst stays: CA1 active 1.00 in 0–120 ms on all 8 runs (random 1.00); first wave 0.46–0.47 (random 0.46–0.48).
- With the 1% night pilot (no go, above) and §141: making EC → CA3 → CA1 → EC predictable does not remove the slot-free failure. The wake path already carries the fact with random wiring (§144–§146: 0.75–1.00). What fails is the sleep event: a global burst that predictable wiring without fact labels does not shape by fact. Only wiring aligned with the facts (the slots) does that.

## §149. Why a fact that sleep stops replaying is recalled worse (exploratory, 2026-12-28; no new run)

**Why.** §119 (3) found that such a fact (A2) falls from 0.83 to 0.67 after a second night, and called it "partly overwritten". The weights were not looked at. Here they are read from the same 8 runs.
**How.** `analysis/forget_why.py`: weights EC LII → EC LV along both nights, and for the questions about A2 the score of the right fact and of the strongest other fact. No rule was fixed before; this explains §119 and tests nothing new. Output: `outputs/s149_forget_why.txt`.

| Facts | own cells → own group, night 1 → 2 | other cells → own group |
|---|---|---|
| A1, replayed in both nights | 1.110 → 1.010 | 0.937 → 0.702 |
| A2, replayed in night 1 only | 1.118 → 1.118 | 0.930 → 0.929 |
| B, replayed in night 2 only | 1.000 → 1.054 | 1.000 → 0.760 |

Questions about A2: spikes of the right group stay as they were (0.974 per cell before and after). Score of the right fact 0.043 → 0.038 (lower on 8/8), strongest other fact 0.017 → 0.025 (higher on 8/8).
**Reading.** "Partly overwritten" is the wrong word: the mean weights of the old fact do not change. The facts that were replayed get a larger difference between their own and other cells (0.17 → 0.31 for A1, 0.00 → 0.29 for B, A2 stays at 0.19),
so for a question about the old fact another fact wins more often. The old fact is outcompeted, not erased. Not shown: that the larger difference is the only cause (no run in which only this is changed).
