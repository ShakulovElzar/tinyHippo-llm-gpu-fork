import h5py,numpy as np,sys
# per stage: spikes per cell per sleep block in cells whose home group belongs to the replayed fact vs the rest, by time
for p in sys.argv[1:]:
    f=h5py.File(p);G=int(f.attrs["n_groups"]);P=int(f.attrs["n_patterns"]);y=np.asarray(f.attrs["epoch_pattern"]);U=int(f["lii_lv"].attrs["learn_until"]);em=float(f.attrs["epoch_ms"]);s0=float(f.attrs["swr_fwd_start"])
    N3=int(f["ca3_sup"].attrs["n_cells"]);gs=N3//G;K=500;Kd=min(3000,N3);h=min(350,gs)
    print(f"\n{p.split('/')[-2]}/{p.split('/')[-1]} F{P} G{G} group {gs} cells; own-group inputs per CA1 cell {h} ({h/K:.0%}), drive of one group impulse {h*Kd/K:.0f} w")
    for key,lab in (("ca3_sup",None),("ca1_pyr","mod"),("ec_lii","home")):
        g=f[key];n=int(g.attrs["n_cells"]);t=g["spk_times"][:].astype(float);s=g["spk_senders"][:].astype(int)-int(g.attrs["gid_first"])
        e=(t//em).astype(int);r=t-e*em-s0;m=(e<U)&(r>=0)&(r<120)&(s>=0)&(s<n);s,e,r=s[m],e[m],r[m]
        pat=(np.minimum(np.arange(n)//gs,G-1) if lab is None else np.arange(n)%G if lab=="mod" else g["home_group"][:])%P
        own=pat[s]==y[e];no=np.mean([(pat==q).sum() for q in y[:U]]);bins=np.arange(0,130,20)
        a=np.histogram(r[own],bins)[0]/(U*no);b=np.histogram(r[~own],bins)[0]/(U*(n-no))
        print(f"  {key:8s} own  ",np.round(a,3)," sum %.3f"%a.sum());print(f"  {'':8s} other",np.round(b,3)," sum %.3f   own/other %.2f"%(b.sum(),a.sum()/max(b.sum(),1e-9)))
