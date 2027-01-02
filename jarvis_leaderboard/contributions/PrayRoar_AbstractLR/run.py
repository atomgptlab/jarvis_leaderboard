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
tables=['AI/TextClass/arXiv_categories']
files=['AI-TextClass-categories-arXiv-test-acc.csv.zip']
inputs={'arxiv.zip': ['https://ndownloader.figshare.com/files/40566137', '2346243e75189c7cccd615205c570bc6181a5c63e7abaca215ffa433a91d3b68'], 'data/jarvis_leaderboard/benchmarks/AI/TextClass/arXiv_categories.json.zip': ['https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/767233c4e1b7778cc292b987c9a7ba633982012f/jarvis_leaderboard/benchmarks/AI/TextClass/arXiv_categories.json.zip', '257b1273547da6a432c50f5705546053745faa7577fa09262a2022c5caeec4f5']}
for k,v in inputs.items():get(k,v)
start=time.perf_counter()
import model
model.main()
save(0,np.load('arxiv_pred.npy'))
print("seconds",time.perf_counter()-start)
