"""Same small networks on both simbackend backends: does each drive type give the same rates?

    python gpu_spike/drive_equiv.py --backend nest
    python gpu_spike/drive_equiv.py --backend nestgpu
Each case runs in its own process (NEST GPU has no kernel reset).
"""
import argparse, json, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np

N = 400
PYR = dict(a=0.02, b=0.2, c=-65.0, d=8.0, V_m=-65.0, U_m=-13.0, I_e=0.0)
BASKET = dict(a=0.10, b=0.2, c=-65.0, d=2.0, V_m=-65.0, U_m=-13.0, I_e=0.0)
CASES = ["poisson_low", "poisson_high", "sine_theta", "swr_window", "recurrent", "dc",
         "basket_820_w2", "basket_3000_w1", "basket_300_w6", "basket_2gens", "pyr_820_w2",
         "sine_o2o", "int_combo", "int_combo_bigdt",
         "two_one_1640", "two_same_d", "two_diff_d", "two_diff_d_1_2",
         "chunk_d10", "chunk_d15", "chunk_d30"]


def run(case, sim):
    sim.ResetKernel()
    sim.SetKernelStatus({"resolution": 0.1, "rng_seed": 7})
    pop = sim.Create("izhikevich", N, params=PYR)
    T = 2000.0
    if case == "poisson_low":       # many weak inputs: 4 kHz, w 0.5
        g = sim.Create("poisson_generator", N, params={"rate": 4000.0})
        sim.Connect(g, pop, "one_to_one", {"weight": 0.5, "delay": 1.0})
    elif case == "poisson_high":    # few strong inputs: 300 Hz, w 6
        g = sim.Create("poisson_generator", 1, params={"rate": 300.0})
        sim.Connect(g, pop, "all_to_all", {"weight": 6.0, "delay": 1.5})
    elif case == "sine_theta":
        g = sim.Create("sinusoidal_poisson_generator", 1, params={
            "rate": 1100.0, "amplitude": 1000.0, "frequency": 8.0, "phase": 0.0})
        sim.Connect(g, pop, "all_to_all", {"weight": 1.2, "delay": 1.0})
    elif case == "swr_window":      # gated: 3 kHz for 300-420 ms only
        g = sim.Create("poisson_generator", N, params={"rate": 3000.0, "start": 300.0, "stop": 420.0})
        sim.Connect(g, pop, "one_to_one", {"weight": 1.0, "delay": 1.0})
        T = 600.0
    elif case == "recurrent":       # driven pop -> pop via fixed_indegree
        drv = sim.Create("izhikevich", N, params=dict(PYR, I_e=10.0))
        sim.Connect(drv, pop, {"rule": "fixed_indegree", "indegree": 20}, {"weight": 2.0, "delay": 2.0})
    elif case.startswith("basket") or case.startswith("pyr_"):
        if case.startswith("basket"):
            sim.SetStatus(pop, {"a": 0.10, "d": 2.0})
        rate, w = {"basket_820_w2": (820, 2.0), "basket_3000_w1": (3000, 1.0), "basket_300_w6": (300, 6.0),
                   "basket_2gens": (410, 2.0), "pyr_820_w2": (820, 2.0)}[case]
        for _ in range(2 if case == "basket_2gens" else 1):
            g = sim.Create("poisson_generator", N, params={"rate": float(rate)})
            sim.Connect(g, pop, "one_to_one", {"weight": w, "delay": 1.0})
    elif case in ("sine_o2o", "int_combo", "int_combo_bigdt"):
        if case != "sine_o2o":
            sim.SetStatus(pop, {"a": 0.10, "d": 2.0})
            g = sim.Create("poisson_generator", N, params={"rate": 820.0})
            sim.Connect(g, pop, "one_to_one", {"weight": 2.0, "delay": 1.5})
        th = sim.Create("sinusoidal_poisson_generator", N, params={
            "rate": 1100.0, "amplitude": 1000.0, "frequency": 8.0, "phase": 0.0})
        sim.Connect(th, pop, "one_to_one", {"weight": 1.8 if case != "sine_o2o" else 1.2, "delay": 1.0})
    elif case.startswith("two_"):
        sim.SetStatus(pop, {"a": 0.10, "d": 2.0})
        specs = {"two_one_1640": [(1640.0, 1.0)], "two_same_d": [(820.0, 1.0), (820.0, 1.0)],
                 "two_diff_d": [(820.0, 1.0), (820.0, 1.5)], "two_diff_d_1_2": [(820.0, 1.0), (820.0, 2.0)]}[case]
        for rate, dl in specs:
            g = sim.Create("poisson_generator", N, params={"rate": rate})
            sim.Connect(g, pop, "one_to_one", {"weight": 2.0, "delay": dl})
    elif case.startswith("chunk_"):
        sim.SetStatus(pop, {"a": 0.10, "d": 2.0})
        dl = {"chunk_d10": 1.0, "chunk_d15": 1.5, "chunk_d30": 3.0}[case]
        g = sim.Create("poisson_generator", N, params={"rate": 1640.0})
        sim.Connect(g, pop, "one_to_one", {"weight": 2.0, "delay": dl})
        other = sim.Create("izhikevich", 1)          # sine drive elsewhere: forces 1 ms pieces
        th = sim.Create("sinusoidal_poisson_generator", 1, params={
            "rate": 100.0, "amplitude": 50.0, "frequency": 8.0})
        sim.Connect(th, other, "all_to_all", {"weight": 0.1, "delay": 1.0})
    elif case == "dc":
        sim.SetStatus(pop, "I_e", 8.0)
    rec = sim.Create("spike_recorder")
    sim.Connect(pop, rec)
    sim.Simulate(T)
    ev = sim.GetStatus(rec, "events")[0]
    t = np.asarray(ev["times"])
    out = {"rate_hz": len(t) / N / (T / 1000.0), "n": int(len(t))}
    if case == "swr_window":
        out["in_window"] = int(np.sum((t > 300) & (t <= 425)))
        out["first_ms"] = float(t.min()) if len(t) else None
    if case == "sine_theta":
        ph = (t % 125.0) / 125.0 * 360.0
        out["mean_phase_deg"] = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(ph))))) % 360)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="nest")
    ap.add_argument("--case")
    a = ap.parse_args()
    if a.case:
        import simbackend as sim
        sim.use(a.backend)
        print("RESULT " + json.dumps(run(a.case, sim)))
        return
    res = {}
    for c in CASES:
        o = subprocess.run([sys.executable, __file__, "--backend", a.backend, "--case", c],
                           capture_output=True, text=True)
        line = [l for l in o.stdout.splitlines() if l.startswith("RESULT ")]
        res[c] = json.loads(line[-1][7:]) if line else {"error": o.stderr[-400:]}
        print(c, res[c], flush=True)


if __name__ == "__main__":
    main()
