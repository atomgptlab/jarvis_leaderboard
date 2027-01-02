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
tables=['AI/TokenClass/mat_scholar_ner_labels']
files=['AI-TokenClass-labels-mat_scholar_ner-test-acc.csv.zip']
inputs={'nertrain.txt': ['https://raw.githubusercontent.com/atomgptlab/chemnlp/ffed25729e9f63071f8b872e7ef200c6fde0358e/chemnlp/ner/train.txt', 'd4af76d641621157336d4fb20db3a423c2effe621d26cd3bf899d6568199ad6c'], 'nerdev.txt': ['https://raw.githubusercontent.com/atomgptlab/chemnlp/ffed25729e9f63071f8b872e7ef200c6fde0358e/chemnlp/ner/dev.txt', '33b95fd0e92c9aa29f2a96fc83fec67fd5cbb2474c1b2a2bb360533539e91ee2'], 'data/jarvis_leaderboard/benchmarks/AI/TokenClass/mat_scholar_ner_labels.json.zip': ['https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/767233c4e1b7778cc292b987c9a7ba633982012f/jarvis_leaderboard/benchmarks/AI/TokenClass/mat_scholar_ner_labels.json.zip', '9cc3272320981adebb0c7e7668f1baa3dd61d64b525e6124970ef423368b4297']}
for k,v in inputs.items():get(k,v)
start=time.perf_counter()
import model
model.main()
save(0,np.load('words_pred.npy'))
print("seconds",time.perf_counter()-start)
