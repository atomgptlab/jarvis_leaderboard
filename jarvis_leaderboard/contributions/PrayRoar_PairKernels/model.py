"""JARVIS structure-only regression via additive and pair-distribution kernels."""
import json, zipfile, numpy as np, itertools, collections, time, sys
from pathlib import Path
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import manhattan_distances,euclidean_distances
from scipy.optimize import nnls
from scipy.linalg import eigh
def read(p):
 z=zipfile.ZipFile(p);return json.loads(z.read(z.namelist()[0]))
def features(u):
 a=u["atoms"];L=np.asarray(a['lattice_mat']);f=np.asarray(a['coords']);els=a['elements'];n=len(els);f=f@np.linalg.inv(L) if a['cartesian'] else f
 f=f%1.
 shifts=np.array(list(itertools.product((-1,0,1),repeat=3)))
 D=np.linalg.norm(((f[None,:,None,:]-f[:,None,None,:]+shifts)@L),axis=-1)
 C=collections.Counter(els);v=abs(np.linalg.det(L))
 F=[collections.defaultdict(float)for _ in range(7)]
 for e,z in C.items():F[0][e]=z/n
 F[1]['v']=(v/n)**(1/3)
 for i,e in enumerate(els):
  hits=np.nonzero((D[i]>.05)&(D[i]<4.7))
  neighbors=sorted((D[i,j,k],els[j])for j,k in zip(*hits))
  for j,(d,b) in enumerate(neighbors):
   tag=min(e,b)+'-'+max(e,b)
   if j<6:
    F[2][e+str(j)+b]+=1/n
    F[2][e+str(j)+b+'d']+=d/n
   for l,width in enumerate([.04,.14,.36]):
    p=round(d/width)
    for k in range(p-3,p+4):
     F[l+3][tag+str(k)]+=np.exp(-.5*(k-d/width)**2)/(d**2*n)
   if d<2.95:F[6][tag]+=1/n
  for j in [1,2,3,4,6]:
   F[6][e+str(sorted(b for d,b in neighbors[:j]))]+=1/n
 return F
def kernels(rows):
 fs=[features(u) for u in rows]
 mats=[DictVectorizer().fit_transform(z) for z in zip(*fs)]
 mats+= [__import__('scipy').sparse.hstack([mats[i]for i in g]).tocsr()for g in [[3,4,5],[0,2,4,6]]]
 
 for k,m in enumerate(mats):
  x=normalize(m);A=(x@x.T).toarray()
  yield A
  if k!=1:
   yield A**3
   yield np.exp(-4*np.sqrt(np.maximum(1-A,0)))
  if k in [0,1,2,6]or m.shape[1]<50:
   y=m.toarray();D=manhattan_distances(y)
   scale=np.mean(D)+1.e-9
   yield np.exp(-D/scale)
   yield np.exp(-.15*D/scale)
def fit(train,test,kerns):
 n=len(train);a=np.array(train);mean=a.mean();y=a-mean;pred=[];cv=[]
 for K in kerns:
  K=K/K.diagonal().mean()+1
  w,u=eigh(K[:n,:n],check_finite=False);v=u.T@y;uu=u*u
  for r in [.00003,.0005,.007,.06,.4]:
   g=1/(np.maximum(0,w)+r)
   alpha=u@(v*g);diag=uu@g
   cv.append(y-alpha/diag);pred.append(K[n:,:n]@alpha)
 X=np.stack(cv,1);P=np.stack(pred,1)
 h=1
 for _ in range(7):
  w=nnls(np.vstack((X*h,np.eye(X.shape[1])*.13*np.linalg.norm(y))),np.r_[y*np.ravel(h),np.zeros(X.shape[1])],maxiter=3000)[0]
  h=1/np.sqrt(.1+abs(X@w-y[:,None].reshape(-1))[:,None]/(np.std(y)+1.e-9))
 return P@w+mean
