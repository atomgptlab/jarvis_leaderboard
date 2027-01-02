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
tables=['AI/ImageClass/stem_2d_image_bravais_class']
files=['AI-ImageClass-bravais_class-stem_2d_image-test-acc.csv.zip']
inputs={'stem.zip': ['https://ndownloader.figshare.com/files/39127961', 'd8af55cb4300901fbecdc3c85be00ea2ed77d166ad29b6ef8a635ace2b520e4d'], 'data/jarvis_leaderboard/benchmarks/AI/ImageClass/stem_2d_image_bravais_class.json.zip': ['https://raw.githubusercontent.com/atomgptlab/jarvis_leaderboard/767233c4e1b7778cc292b987c9a7ba633982012f/jarvis_leaderboard/benchmarks/AI/ImageClass/stem_2d_image_bravais_class.json.zip', '2bda1b470be9ec1aba067709f15678eed2bdef7750193aba9901f27441a1f0d2']}
for k,v in inputs.items():get(k,v)
start=time.perf_counter()
import model
model.main()
save(0,np.load('stem_pred.npy').argmax(1))
print("seconds",time.perf_counter()-start)
