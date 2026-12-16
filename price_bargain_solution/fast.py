from features import *
from sklearn.feature_extraction import FeatureHasher
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier

def feature(a):
    f=dict(a[6])
    texts=a[5]
    for k in range(10):
        if k==6:continue
        txt=texts[k]
        if k==0:txt=txt[-100:]
        elif k==1:txt=txt[:100]
        else:txt=txt[:180]
        words=re.findall(r'[\w]+|[?!.,₽$]',txt)
        # use position-sensitive prefix/stems
        if k==0:words=words[-8:][::-1]
        elif k==1:words=words[:8]
        else:words=words[:25]
        for j,w in enumerate(words):
            f[f'{k}w:{w}']=1
            if len(w)>4:f[f'{k}p:{w[:4]}']=1;f[f'{k}p:{w[:5]}']=1
            if k in [0,1] and j<4:
                f[f'{k}pos{j}:{w}']=1;f[f'{k}posp{j}:{w[:5]}']=1
            if j:
                f[f'{k}bg:{words[j-1]}_{w}']=1
                f[f'{k}bp:{words[j-1][:5]}_{w[:5]}']=1
        if k in [0,1,2,3,4,8,9]:
            for n in [3,4]:
                for j in range(len(txt)-n+1):
                    f[f'{k}c:{txt[j:j+n]}']=1
        # vertical interaction with important near features
        for w in words[:5]:
            f[f'v{k}:{a[1]}:{w[:5]}']=1
    return {f'{k}={v}':1 for k,v in a[6].items()} | {k:v for k,v in f.items() if isinstance(v,int)}
def main():
    train,val,test=[read(f) for f in ['train','val','test']]
    rows=load('rows.pkl');nr=[len(r) for r in rows]; R=sum(rows,[]);lim=nr[0];end=lim+nr[1]
    y=np.array([x[3] for x in R],int);num=np.array([x[4] for x in R],dtype=np.float32);groups=np.array([x[0] for x in rows[0]])
    h=FeatureHasher(n_features=2**20,input_type='dict',alternate_sign=False,dtype=np.float32)
    X=h.transform(feature(a) for a in R)
    from sklearn.preprocessing import normalize
    X=normalize(X)
    X=hstack([X,csr_matrix(StandardScaler().fit(num[:lim]).transform(num)*.1)],format='csr')
    print('fast matrix',X.shape,X.nnz,flush=True)
    scores=np.zeros((len(R),2))
    for fold,(tr,va) in enumerate(GroupKFold(4).split(X[:lim],y[:lim],groups)):
        for mi,c in enumerate([.7,4.]):
            mdl=LinearSVC(C=c,dual=True,max_iter=2000,random_state=42)
            mdl.fit(X[tr],y[tr]);scores[va,mi]=mdl.decision_function(X[va]);scores[lim:,mi]+=mdl.decision_function(X[lim:])/4
        print('fast fold',fold,flush=True)
    rel=np.zeros((len(R),10),dtype=np.float32);off=0
    for rr in rows:
        by=collections.defaultdict(list)
        for i,a in enumerate(rr):by[a[0]].append(off+i)
        for ids in by.values():
            ss=scores[ids]
            for ii in ids:
                a=R[ii];other=[j for j in ids if R[j][2]!=a[2]];samepos=[j for j in ids if R[j][7:9]==a[7:9] and j!=ii]
                rel[ii]=np.concatenate([ss.max(0),scores[ii]-ss.max(0),scores[other].max(0) if other else [-8]*2,scores[samepos].max(0) if samepos else [-8]*2,np.sum(ss>scores[ii],axis=0)])
        off+=len(rr)
    z=np.hstack([num,scores,rel]);m=HistGradientBoostingClassifier(max_iter=250,max_depth=5,learning_rate=.07,l2_regularization=2,early_stopping=False)
    m.fit(z[:lim],y[:lim]);sc=m.predict_proba(z[lim:])[:,1];np.savez('fast_scores.npz',val=sc[:nr[1]],test=sc[nr[1]:])
    best=max((metrics(val,rows[1],sc[:nr[1]],th)[0],th) for th in np.arange(.15,.81,.02));print('fast',best,flush=True);metrics(val,rows[1],sc[:nr[1]],best[1],True)
    _,t,_,_=metrics(test,rows[2],sc[nr[1]:],best[1]);pd.DataFrame({'chat_id':test.chat_id,'target_price':t}).to_csv('fast_answer.csv',index=False)
if __name__=='__main__':main()
