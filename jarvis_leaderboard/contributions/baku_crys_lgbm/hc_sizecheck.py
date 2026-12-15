import json, zipfile, pickle, numpy as np
W="/home/ubuntu/baku_t6runs"
A=pickle.load(open(f"{W}/data/hc_atoms.pkl","rb"))
s=json.loads(zipfile.ZipFile(f"{W}/live/dl/dft_3d_ph_heat_capacity.json.zip").read("dft_3d_ph_heat_capacity.json"))
nat=lambda p: np.array([len(A[k]["elements"]) for k in s[p]])
lab=lambda p: np.array([float(v) for v in s[p].values()])
ntr,nva=nat("train"),nat("val"); ytr,yva=lab("train"),lab("val")
# 1) atom-count-only models fit on TRAIN, eval on VAL
k=(ytr/ntr).mean()                       # mean per-atom cp
p_prop=k*nva                             # y = k * n_atoms (proportional)
# OLS y ~ a + b*n
b,a=np.polyfit(ntr,ytr,1)
p_lin=a+b*nva
mae=lambda p: float(np.abs(p-yva).mean())
def r2(p): ss=((yva-p)**2).sum(); return float(1-ss/((yva-yva.mean())**2).sum())
print(f"val mean-baseline MAE {mae(np.full_like(yva,ytr.mean())):.4f}")
print(f"atom-count PROPORTIONAL (y=k*n, k={k:.3f}) val MAE {mae(p_prop):.4f}  R2 {r2(p_prop):.3f}")
print(f"atom-count OLS (y={a:.2f}+{b:.3f}*n)      val MAE {mae(p_lin):.4f}  R2 {r2(p_lin):.3f}")
print(f"corr(n_atoms, cp) train {np.corrcoef(ntr,ytr)[0,1]:.3f}")
print(f"our full-feature val MAE (from selection) 1.4469")
# 2) leakage: structure (skey) duplicates across splits
import sys; sys.path.insert(0,f"{W}/runs/lib"); from crys_feats import skey
from pymatgen.core import Structure, Lattice
def st(a): return Structure(Lattice(a["lattice_mat"]),a["elements"],a["coords"],coords_are_cartesian=a["cartesian"])
K={p:set(skey(st(A[k])) for k in s[p]) for p in ["train","val","test"]}
print("skey overlap train&val",len(K["train"]&K["val"]),"train&test",len(K["train"]&K["test"]),"val&test",len(K["val"]&K["test"]))
print("unique skeys: train",len(K["train"]),"of",len(s["train"]),"| test",len(K["test"]),"of",len(s["test"]))
