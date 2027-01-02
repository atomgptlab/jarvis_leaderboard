"""Linear-chain CRF using the ChemNLP tokenization and leaderboard training labels."""
from pathlib import Path
import sys,json,re,zipfile,time,numpy as np
import pycrfsuite
def parse(name):
 out=[]
 for s in re.split(r'\n\s*\n',Path(name).read_text(encoding='utf8').strip()):
  rows=[re.split(r' +',l)for l in s.split('\n')]
  if all(len(r)==2 for r in rows):out.append([r[0] or ' 'for r in rows])
 return out
def feats(s):
 def shape(t):
  return re.sub(r'(.)\1+',r'\1',re.sub('[A-Z]','A',re.sub('[a-z]','a',re.sub('[0-9]','0',t))))
 out=[]
 for i,t in enumerate(s):
  f=['bias']
  for o in range(-2,3):
   j=i+o;w=s[j] if 0<=j<len(s)else '#'
   f+=[f'w{o}={w}',f'q{o}={shape(w)}']
   for k in range(1,6 if o==0 else 4):f+=[f'e{o}:{k}={w[-k:]}',f'b{o}:{k}={w[:k]}']
   if o<2 and 0<=j<len(s)-1:f+=[f'p{o}={w}:{s[j+1]}',f'd{o}={shape(w)}:{shape(s[j+1])}']
  out.append(f)
 return out
def main():
 start=time.perf_counter()
 f=zipfile.ZipFile('data/jarvis_leaderboard/benchmarks/AI/TokenClass/mat_scholar_ner_labels.json.zip')
 a=json.loads(f.read(f.namelist()[0]));train=list(a['train'].values());test=list(a['test'])
 tr=pycrfsuite.Trainer(verbose=False);j=0
 for s in parse('nertrain.txt'):tr.append(feats(s),train[j:j+len(s)]);j+=len(s)
 assert j==len(train)
 tr.set_params({'c1':.12,'c2':.05,'max_iterations':100,'feature.possible_transitions':True})
 tr.train('mats.crf');tag=pycrfsuite.Tagger();tag.open('mats.crf')
 pred=[v for s in parse('nerdev.txt')for v in tag.tag(feats(s))];assert len(pred)==len(test)
 np.save('words_pred.npy',pred);print(len(pred),time.perf_counter()-start)
if __name__=='__main__':main()