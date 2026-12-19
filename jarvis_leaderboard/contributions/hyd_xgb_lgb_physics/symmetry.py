"""Symmetry of the supplied atomic structure, without DFT scalar inputs."""
import numpy as np
import spglib
from pymatgen.core import Element
from collections import Counter

def feature_names():
    return ["sym_"+f for f in (
        "resolved","primitive_size","sites","sites_fraction","point_order","has_inversion",
        "centering","nontrivial_translations","odd_primitive","valence_mod4","min_multiplicity",
        "d_sites","d_site_fraction","d_min_multiplicity","d_max_multiplicity","d_odd_count",
        "d_largest_share","d_entropy")]

def featurize_atoms(atoms,jid=None):
    lat=np.asarray(atoms["lattice_mat"],float)
    pos=np.asarray(atoms["coords"],float)
    if atoms["cartesian"]:
        pos=pos @ np.linalg.inv(lat)
    z=np.array([Element(e).Z for e in atoms["elements"]])
    s=spglib.get_symmetry_dataset((lat,pos%1.,z),symprec=0.05)
    if s is None:
        return np.zeros(len(feature_names()),dtype=np.float32)
    active=np.isin(z,[*range(21,30),*range(39,48),*range(57,80),*range(89,104)])
    maps=np.array(s.mapping_to_primitive)
    size=len(set(maps))
    mult=len(z)//size
    eq=s.equivalent_atoms
    n=len(set(eq))
    counts=np.array(list(Counter(eq[active]).values()),float)/mult
    dsites=len(counts)
    shares=counts/max(1,counts.sum())
    point=len(s.rotations)//mult
    inversion=any(np.array_equal(r,-np.eye(3)) for r in s.rotations)
    shift=np.abs(s.translations-np.round(s.translations))
    vals=[1,size,n,n/size,point,inversion,mult,np.mean(shift.max(axis=1)>1e-5),
          (sum(z)//mult)%2,(sum(z)//mult)%4,min(Counter(eq).values())/mult,
          dsites,dsites/max(1,counts.sum()),counts.min() if dsites else 0,
          counts.max(initial=0),counts.sum()%2,shares.max(initial=0),-np.sum(shares*np.log(shares))]
    return np.array(vals,dtype=np.float32)

def compute_one(item):
    jid,atoms=item
    return jid,featurize_atoms(atoms,jid)
