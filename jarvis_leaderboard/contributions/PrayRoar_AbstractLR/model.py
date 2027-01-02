"""Titles and abstracts only. No identifiers or overlap flag as model features."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import numpy as np,zipfile,json,time
def main():
    def read(f):
        with zipfile.ZipFile(f) as z:
            return json.loads(z.read(z.namelist()[0]))
    a=read('data/jarvis_leaderboard/benchmarks/AI/TextClass/arXiv_categories.json.zip')
    texts={r['id']:r['text']+' '+r['ctext'].removeprefix('summarize: ') for r in read('arxiv.zip')}
    train=a['train']
    test=list(a['test'])
    v=TfidfVectorizer(sublinear_tf=True,ngram_range=(1,2),min_df=3,dtype=np.float32)
    X=v.fit_transform([texts[i]for i in train])
    Y=v.transform([texts[i]for i in test])
    m=LogisticRegression(solver='saga',max_iter=55,tol=.001,C=35,random_state=42)
    m.fit(X,np.array(list(train.values())))
    np.save('arxiv_pred.npy',m.predict(Y))
if __name__=='__main__':main()