import h5py, numpy as np, sys
a, b = [h5py.File(p) for p in sys.argv[1:3]]
for k in a:
    if isinstance(a[k], h5py.Group) and "spk_times" in a[k]:
        x, y = a[k], b[k]; f = lambda g: np.stack([g["spk_senders"][:] - int(g.attrs["gid_first"]), np.round(g["spk_times"][:] * 10)])
        p, q = f(x), f(y); s = lambda m: m[:, np.lexsort(m)]
        same = p.shape == q.shape and np.array_equal(s(p), s(q))
        print(f"{k:14s} {p.shape[1]:8d} {q.shape[1]:8d}  {'IDENTICAL' if same else 'differs'}")
print("w_M identical:", np.array_equal(a["lii_lv/w_M"][:], b["lii_lv/w_M"][:]), "max diff", np.abs(a["lii_lv/w_M"][:] - b["lii_lv/w_M"][:]).max())
