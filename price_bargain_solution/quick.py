from features import *
from sklearn.linear_model import SGDClassifier
def main():
 rows=load('rows.pkl');nr=[len(r) for r in rows]; R=sum(rows,[]);lim=nr[0];end=lim+nr[1]
 y=np.array([x[3] for x in R],int)
 X=load('vec.pkl',mmap_mode='r')
 print('loaded',flush=True)
 tr=X[:lim]
 m=SGDClassifier(loss='log_loss',alpha=0.000035,max_iter=20,tol=.001,random_state=42,average=True)
 m.fit(tr,y[:lim]);del tr
 sc=m.decision_function(X[lim:])
 print('trained',flush=True);val=read('val');test=read('test')
 best=max((metrics(val,rows[1],sc[:nr[1]],th)[0],th) for th in np.arange(-2,1.51,.1))
 print('quick',best,flush=True);metrics(val,rows[1],sc[:nr[1]],best[1],True)
 np.savez('quick_scores.npz',val=sc[:nr[1]],test=sc[nr[1]:])
 _,t,_,_=metrics(test,rows[2],sc[nr[1]:],best[1]);pd.DataFrame({'chat_id':test.chat_id,'target_price':t}).to_csv('quick_answer.csv',index=False)
if __name__=='__main__':main()
