from features import *
from sklearn.linear_model import SGDClassifier

def main():
    train,val,test=[read(f) for f in ['train','val','test']]
    patterns=mkpatterns(train)
    if os.path.exists('rows.pkl'):
        rows=load('rows.pkl')
    else:
        rows=[make_rows(d,patterns) for d in [train,val,test]];dump(rows,'rows.pkl')
    nr=[len(r) for r in rows]; R=sum(rows,[]); y=np.array([x[3] for x in R],int)
    num=np.array([x[4] for x in R],dtype=np.float32);groups=np.array([x[0] for x in rows[0]])
    lim=nr[0]; end=lim+nr[1]
    if os.path.exists('vec.pkl'):
        X=load('vec.pkl',mmap_mode='r')
    else:
        mats=[]
        for n in range(10):
            data=[x[5][n] for x in R]
            for analyzer,ngram,min_df,limit in [('char',(2,5),3,65000),('word',(1,2),2,55000)] if n!=6 else [('char',(1,4),2,5000)]:
                vec=TfidfVectorizer(analyzer=analyzer,ngram_range=ngram,min_df=min_df,max_features=limit,sublinear_tf=True,dtype=np.float32,token_pattern=r'(?u)\b\w+\b')
                vec.fit(data[:lim]);mat=vec.transform(data)
                mats.append(mat);print('vec',n,analyzer,mat.shape,flush=True)
        dic=DictVectorizer(dtype=np.float32);dic.fit([x[6] for x in R[:lim]])
        mats.append(dic.transform([x[6] for x in R]))
        mats.append(csr_matrix(StandardScaler().fit(num[:lim]).transform(num)*.25))
        X=hstack(mats,format='csr',dtype=np.float32);dump(X,'vec.pkl')
    print('X',X.shape,'nnz',X.nnz,flush=True)
    # Sparse context models, out-of-fold stacking with structured features
    if os.path.exists('sgd_scores.pkl'): scores=load('sgd_scores.pkl')
    else:
        scores=np.zeros((len(R),3))
        gkf=GroupKFold(4)
        for fold,(tr,va) in enumerate(gkf.split(X[:lim],y[:lim],groups)):
            for mi,(typ,c) in enumerate([('log',1.)]):
                mdl=SGDClassifier(loss='log_loss',alpha=0.000035,max_iter=20,tol=.001,random_state=42,average=True)
                mdl.fit(X[tr],y[tr])
                scores[va,mi]=mdl.decision_function(X[va])
                scores[lim:,mi]+=mdl.decision_function(X[lim:])/4
            print('SGD fold',fold,flush=True)
        scores[:,1]=scores[:,0];scores[:,2]=scores[:,0];dump(scores,'sgd_scores.pkl')
    for mi in range(scores.shape[1]):
        best=max((metrics(val,rows[1],scores[lim:end,mi],th)[0],th) for th in np.arange(-2,1.51,.1))
        print('sparse',mi,best,flush=True);metrics(val,rows[1],scores[lim:end,mi],best[1],True)
    # relative scores within chat and same surface spans, across occurrences
    rel=np.zeros((len(R),18),dtype=np.float32)
    offset=0
    for rr in rows:
        by=collections.defaultdict(list)
        for i,a in enumerate(rr):by[a[0]].append(offset+i)
        for ids in by.values():
            sm=scores[ids]
            for ii in ids:
                a=R[ii]
                other=[j for j in ids if R[j][2]!=a[2]]
                same=[j for j in ids if R[j][2]==a[2]]
                samepos=[j for j in ids if R[j][7:9]==a[7:9] and j!=ii]
                rel[ii]=np.concatenate([sm.max(0), scores[ii]-sm.max(0),scores[other].max(0) if other else [-8]*3,scores[same].max(0),scores[samepos].max(0) if samepos else [-8]*3, np.sum(sm>scores[ii],axis=0)])
        offset+=len(rr)
    z=np.hstack([num,scores,rel])
    # second stage dense classifier: candidate correctness and relative scoring
    MOD=[]
    for depth,leaves,reg,iters in [(5,31,2,250),(7,63,4,300),(3,15,3,350)]:
        mdl=HistGradientBoostingClassifier(max_iter=iters,learning_rate=.07,max_leaf_nodes=leaves,max_depth=depth,l2_regularization=reg,early_stopping=False,random_state=42)
        mdl.fit(z[:lim],y[:lim]);sc=mdl.predict_proba(z[lim:])[:,1]
        MOD.append(sc)
        best=max((metrics(val,rows[1],sc[:nr[1]],th)[0],th) for th in np.arange(.15,.81,.02))
        print('stack',depth,best,flush=True);metrics(val,rows[1],sc[:nr[1]],best[1],True)
    sc=np.mean(MOD,axis=0); val_sc=sc[:nr[1]];test_sc=sc[nr[1]:]
    best=max((metrics(val,rows[1],val_sc,th)[0],th) for th in np.arange(.15,.81,.01))
    print('ensemble',best,flush=True)
    thresholds={}
    for vert in val.vertical.unique():
        ix=val.vertical.values==vert
        # choose best threshold over range
        def vf(th):
            _,p,_,_=metrics(val,rows[1],val_sc,th)
            p=p[ix]; t=val.target.values[ix]
            return 2*((p==t)&(t!='NONE')).sum()/((p!='NONE').sum()+(t!='NONE').sum())
        thresholds[vert]=max((vf(th),-abs(th-best[1]),th) for th in np.arange(.17,.68,.01))[2]
    print('thresholds',thresholds,flush=True)
    _,p,b,base=metrics(val,rows[1],val_sc,thresholds,True)
    _,t,_,_=metrics(test,rows[2],test_sc,thresholds)
    pd.DataFrame({'chat_id':test.chat_id,'target_price':t}).to_csv('answer.csv',index=False)
    pd.DataFrame({'chat_id':val.chat_id,'target':val.target,'pred':p,'score':b,'best':base,'vertical':val.vertical}).to_csv('validation.csv',index=False)
    np.savez('final_scores.npz',val=val_sc,test=test_sc)
if __name__=='__main__':main()
