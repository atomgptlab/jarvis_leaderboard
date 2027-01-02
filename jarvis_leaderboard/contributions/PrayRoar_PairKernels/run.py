from pathlib import Path
import hashlib,io,json,zipfile,csv,requests,numpy as np,time
def get(path,pair):
    url,digest=pair
    p=Path(path)
    if not p.exists():
        r=requests.get(url,timeout=240)
        r.raise_for_status()
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(r.content)
    with p.open('rb')as fp:
        if hashlib.file_digest(fp,'sha256').hexdigest()!=digest:
            raise RuntimeError(path+' input hash mismatch')
def save(index,values):
    p=Path('data/jarvis_leaderboard/benchmarks/'+tables[index]+'.json.zip')
    with zipfile.ZipFile(p)as z:ids=list(json.loads(z.read(z.namelist()[0]))['test'])
    assert len(ids)==len(values)
    b=io.StringIO()
    w=csv.writer(b,lineterminator='\n')
    w.writerow(['id','prediction'])
    w.writerows(zip(ids,values))
    with zipfile.ZipFile(files[index],'w',zipfile.ZIP_DEFLATED)as z:z.writestr(files[index][:-4],b.getvalue())
tables=['AI/SinglePropertyPrediction/AGRA_CHO_ead']
files=['AI-SinglePropertyPrediction-ead-AGRA_CHO-test-mae.csv.zip']
inputs={'AGRA_CHO.zip': ['https://ndownloader.figshare.com/files/41923275', '6873833f3518607ac1b24017358227248144b716ce736cdbe952529524675aaa'], 'data/jarvis_leaderboard/benchmarks/AI/SinglePropertyPrediction/AGRA_CHO_ead.json.zip': ['https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/767233c4e1b7778cc292b987c9a7ba633982012f/jarvis_leaderboard/benchmarks/AI/SinglePropertyPrediction/AGRA_CHO_ead.json.zip', 'f8fef6d943972734dd9d0a249aa86b52df257fe3836651c580320398eb36896a']}
for k,v in inputs.items():get(k,v)
start=time.perf_counter()
from model import read,kernels,fit
a=read('data/jarvis_leaderboard/benchmarks/'+tables[0]+'.json.zip')
rows={str(x['id']):x for x in read('AGRA_CHO.zip')}
ids=list(a['train'])+list(a['test'])
save(0,fit(list(a['train'].values()),len(a['test']),kernels([rows[i] for i in ids])))
print("seconds",time.perf_counter()-start)
