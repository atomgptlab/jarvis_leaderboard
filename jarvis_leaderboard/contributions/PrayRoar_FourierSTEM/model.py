"""STEM image classifier. Input is pixel data only. Ignore archive directories."""
import numpy as np,zipfile,json,io,time,random,os,sys
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
from torch.nn import functional as F
def read(p):
 z=zipfile.ZipFile(p);return json.loads(z.read(z.namelist()[0]))
def build(ids):
 z=zipfile.ZipFile('stem.zip');idx={x.split('/')[-1]:x for x in z.namelist()if x.endswith('.jpg')};assert len(idx)==9150
 def img(k):
  im=Image.open(io.BytesIO(z.read(idx[k]))).convert('L')
  return np.array(im.crop((128,40,512,424)).resize((192,192),Image.Resampling.BILINEAR),dtype=np.uint8)
 return np.stack([img(k)for k in ids])
def transform(img):
 out=[];s=192;w=torch.hann_window(s,device=img.device,periodic=False);win=w[:,None]*w[None,:]
 x=torch.arange(-64,64,device=img.device);g=s-abs(x);overlap=g[:,None]*g[None,:]
 for a in img.split(64):
  a=a.float();a=(a-a.mean((1,2),keepdim=True))/a.std((1,2),keepdim=True).clamp_min(1e-5)
  fft=torch.fft.fftshift(torch.fft.fft2(a*win),dim=(-1,-2)).abs()[:,32:-32,32:-32]
  ac=torch.fft.fftshift(torch.fft.ifft2(torch.fft.fft2(a,s=(384,384)).abs().square()).real,dim=(-1,-2))[:,128:-128,128:-128]/overlap
  out.append(torch.stack([ac*3,torch.log1p(fft/40),F.avg_pool2d(a[:,None],3,stride=1,padding=1)[:,0,32:-32,32:-32]],dim=1))
 return torch.cat(out)
def block(c,d):
 return nn.Sequential(nn.Conv2d(c,d,3,padding=1,bias=False),nn.BatchNorm2d(d),nn.SiLU(),nn.Conv2d(d,d,3,padding=1,bias=False),nn.BatchNorm2d(d),nn.SiLU(),nn.MaxPool2d(2))
def net():
 return nn.Sequential(block(3,20),block(20,40),block(40,72),block(72,112),block(112,144),nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Dropout(.25),nn.Linear(576,5))
def main():
 start=time.perf_counter()
 p=Path('data/jarvis_leaderboard/benchmarks/AI/ImageClass/stem_2d_image_bravais_class.json.zip');a=read(p)
 ids=list(a['train'])+list(a['test']);n=len(a['train']);dev='cuda'if torch.cuda.is_available()else 'cpu'
 random.seed(52);np.random.seed(52);torch.manual_seed(52);torch.set_num_threads(2)
 np.save('pixels.npy',build(ids))
 X=transform(torch.from_numpy(np.load('pixels.npy')).to(dev));y=torch.tensor(list(a['train'].values()),device=dev)
 print('features',X.shape,time.perf_counter()-start)
 model=net().to(dev,memory_format=torch.channels_last);opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
 sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0025,epochs=30,steps_per_epoch=(n+63)//64,pct_start=.12)
 amp=dev=='cuda';scaler=torch.amp.GradScaler(dev,enabled=amp)
 preds=[]
 for epoch in range(30):
  model.train();ok=0
  for subs in torch.randperm(n,device=dev).split(64):
   x=X[subs]
   if random.random()<.5:x=x.flip(2)
   if random.random()<.5:x=x.flip(3)
   if random.random()<.5:x=x.transpose(2,3)
   x=x.contiguous(memory_format=torch.channels_last)
   opt.zero_grad(set_to_none=True)
   with torch.autocast(dev,enabled=amp):
    logits=model(x);loss=F.cross_entropy(logits,y[subs],label_smoothing=.025)
   ok+=(logits.argmax(1)==y[subs]).sum()
   scaler.scale(loss).backward();scaler.step(opt);scaler.update();sch.step()
  print(epoch,float(ok)/n,time.perf_counter()-start,flush=True)
  if epoch in [19,24,27,29]:
   model.eval()
   with torch.no_grad(),torch.autocast(dev,enabled=amp):
    for f in [(),(2,),(3,),(2,3)]:
     preds.append(torch.cat([model(x.flip(f).contiguous(memory_format=torch.channels_last)).float().softmax(1).cpu()for x in X[n:].split(64)]))
   np.save('stem_pred.npy',torch.stack(preds).mean(0).numpy())
 print('elapsed',time.perf_counter()-start)
if __name__=='__main__':main()