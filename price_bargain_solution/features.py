import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='4'
import pandas as pd, numpy as np, re, json, math, collections, pickle, sys, time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.sparse import hstack, csr_matrix
from scipy.special import expit
from joblib import dump,load

def read(f): return pd.read_csv(f+'.csv',dtype=str,keep_default_na=False)
def pat(s): return re.sub(r'\d+', 'D', s)
def clean(s): return re.sub(r'<[^>]*>|\\u[0-9a-fA-F]{4}', ' TAG ', s)
def fmt(s):
    return re.sub(r'\d+', '0', clean(s).lower()).replace('\n',' ').strip()
def norm(s): return re.sub(r'\s+',' ',fmt(s))
def shape(s):
    return pat(s.lower()).replace('\xa0',' ')
def mkpatterns(d):
    ps={pat(t) for t in d.target if t!='NONE' and re.search(r'\d',t)}
    # Common suffixes can appear with unseen whitespace/case combinations.
    sufs=['','к','k','тыс','тыс.','т','т.','тыщ','тысяч','тысячи','тысяча','т.р','т.р.','тр','т р','т. р.','т. р','руб','руб.','рублей','р','р.','₽','млн','млн.','м','мил','мл','миллион','миллиона','миллионов','лям','ляма','лямов','тыс руб','тыс. руб.','тыс рублей','тысяч рублей','млн руб','млн рублей','млн. руб.','долларов','$','€']
    for p in ['D','D.D','D,D','D D','D D D','D.D.D','D,D,D','D\xa0D','D\xa0D\xa0D']:
        ps.update(p+sp+s for sp in ['',' ','\xa0'] for s in sufs if s or not sp)
    # compile only full-number prefix forms, other patterns separately
    def rx(p): return re.compile(re.escape(p).replace('D',r'\d+'),re.I)
    pre=[rx(p) for p in sorted(ps) if p.startswith('D')]
    odd=[rx(p) for p in sorted(ps) if not p.startswith('D')]
    words={t.lower() for t in d.target if t!='NONE' and not re.search(r'\d',t)}
    words.update('один одна одну одно два две трое три четыре пять шесть семь восемь девять десять двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот тысяча тысячи тысячу тысяч миллион миллиона миллионов лям ляма лимон полтора полтинник косарь сотка сотку десятку'.split())
    w=r'(?<![а-яёa-z])(?:'+'|'.join(re.escape(w) for w in sorted(words,key=len,reverse=True))+r')(?![а-яёa-z])'
    return pre,odd,re.compile(w,re.I)
def candidates(s,patterns):
    pre,odd,wr=patterns
    blocked=[m.span() for m in re.finditer(r'<[^>]*>|\\u[0-9a-fA-F]{4}',s)]
    def ok(i,j):
        return not any(i<b and j>a for a,b in blocked)
    c=set()
    for m in re.finditer(r'(?<!\d)\d+',s):
        i=m.start()
        if not ok(i,m.end()): continue
        for p in pre:
            a=p.match(s,i)
            if a:
                j=a.end()
                if j<len(s) and (s[j].isdigit() or (s[j].isalpha() and s[j-1].isalpha())):continue
                if ok(i,j):c.add((i,j))
    for p in odd:
        for a in p.finditer(s):
            i,j=a.span()
            if ok(i,j) and (i==0 or not s[i-1].isalnum()) and (j==len(s) or not s[j].isalnum()):c.add((i,j))
    for a in wr.finditer(s):
        if ok(*a.span()):c.add(a.span())
    return sorted(c)
def numvalue(s):
    v=re.findall(r'\d+',s)
    if not v: return 0.
    m=re.match(r'\d+(?:(?:[., ]|\xa0)\d+)*',s)
    if m:
        p=m.group(); parts=re.split(r'[., \xa0]',p)
        if len(parts)>1 and all(len(x)==3 for x in parts[1:]):n=float(''.join(parts))
        elif len(parts)==2:n=float(parts[0]+'.'+parts[1])
        elif len(parts)>2:n=float(parts[0])+sum(float(x)/10**(i+1) for i,x in enumerate(parts[1:]))
        else:n=float(parts[0])
    else:n=float(v[0])
    if re.search(r'млн|милл|лям|лимон|мил\b|(?:\d|\s)мл?\b',s,re.I):n*=1000000
    elif re.search(r'тыс|тыщ|(?:\d|\s)[ктk](?:\b|р)',s,re.I):n*=1000
    return n
def log(v):return math.log1p(max(0,v))
def make_rows(d,patterns):
    rows=[]; no=0; cover=0; pos=0
    for idx,r in enumerate(d.itertuples(index=False)):
        target=getattr(r,'target','NONE')
        ms=json.loads(r.payload)
        cc=[]
        for k,m in enumerate(ms):
            if m['side']: continue
            s=m['text']
            for i,j in candidates(s,patterns):
                cand=s[i:j]
                cc.append((k,i,j,cand,numvalue(cand)))
        if target!='NONE':
            pos+=1
            if any(c[3]==target for c in cc):cover+=1
        if not cc:no+=1; continue
        buyer_n=sum(not x['side'] for x in ms)
        maxval=max(x[4] for x in cc)
        rawmax=max([float(x) for m in ms if not m['side'] for x in re.findall(r'\d+',clean(m['text']))]+[0])
        bm=[m['text'] for m in ms if not m['side']]
        allbuyer=norm(' '.join(bm))[:700]
        # duplicate context rank features
        for k,i,j,c,v in cc:
            s=ms[k]['text']; l=s[:i]; rr=s[j:]
            previous=ms[k-1]['text'] if k>0 else ''
            nxt=ms[k+1]['text'] if k+1<len(ms) else ''
            # nearest seller messages (not just immediately next)
            prevs=next((m['text'] for m in ms[:k][::-1] if m['side']),'')
            nexts=next((m['text'] for m in ms[k+1:] if m['side']),'')
            other_msg=' '.join(m['text'] for m in ms[max(0,k-2):k] + ms[k+1:k+3] if not m['side'])
            same=[x for x in cc if x[3]==c]
            # value ranking using approximate thousand scaling
            others=[x for x in cc if x[0]!=k or x[1]!=i]
            other_v=[x[4] for x in others]
            longers=[x for x in cc if x[0]==k and x[1]==i and x[2]>j]
            shorters=[x for x in cc if x[0]==k and x[1]==i and x[2]<j]
            dgt=re.findall(r'\d+',c)
            before=l[-1:] or '^'; after=rr[:1] or '$'
            isround = (float(dgt[-1])%10==0) if dgt else False
            features=[len(c),len(dgt),len(dgt[0]) if dgt else 0,len(dgt[-1]) if dgt else 0,log(v),log(float(dgt[0])) if dgt else 0,isround,
              c.isdigit(),bool(re.search('[а-яёa-z₽$€]',c,re.I)),c[-1:].isdigit(),c.endswith('.'),' ' in c, '\xa0' in c,
              len(s),len(l),len(rr),i/max(1,len(s)),len(ms),buyer_n,k,k/max(1,len(ms)-1),len(cc),len(same),len({x[3] for x in cc}),len(longers),len(shorters),len(other_v),
              sum(x>v for x in other_v),sum(x<v for x in other_v),v==maxval,log(maxval),log(rawmax),log(max(other_v+[0])),sum(x[0]<k for x in cc),sum(x[0]>k for x in cc),
              l.strip()=='',rr.strip()=='',before.isspace(),before.isalpha(),before.isdigit(),after.isspace(),after.isalpha(),after.isdigit(),after in '.!?,;:)',before in '.!?,;:(',
              len(re.findall(r'\d+',clean(s))),len(re.findall(r'\d+',clean(l))),len(re.findall(r'\d+',clean(rr))),len(previous),len(nxt),len(prevs),len(nexts),int(k>0 and ms[k-1]['side']),int(k+1<len(ms) and ms[k+1]['side']),
              sum(x[3]==c and x[0]<k for x in cc),sum(x[3]==c and x[0]>k for x in cc),sum(x[4]==v for x in cc),int(c in prevs),int(c in nexts),int(c in nxt),
              *[int(r.vertical==v0) for v0 in ['Transport','Goods','Realty','Services']]]
            strings=[fmt(l[-100:]),fmt(rr[:100]),norm(l[-250:]+' CAND '+rr[:250]),norm(prevs)[:300],norm(nexts)[:300],norm(other_msg)[:300],shape(c),allbuyer,
                     norm(previous)[:300],norm(nxt)[:300]]
            cats={'shape':shape(c),'vertical':r.vertical,'vertical_shape':r.vertical+':'+shape(c),'before':before,'after':after,'vbin':str(int(log(v))),'vdigits':r.vertical+':'+str(len(dgt[0]) if dgt else 0),
                  'candidate':c.lower(),'leftword':(norm(l).split() or ['^'])[-1],'rightword':(norm(rr).split() or ['$'])[0]}
            # additional exact short left/right character ngrams anchor to boundaries
            for n in (1,2,3,4,5,7,10,15,20):
                cats['L'+str(n)]=fmt(l[-n:]);cats['R'+str(n)]=fmt(rr[:n])
            rows.append((idx,r.vertical,c,target==c,features,strings,cats,k,i,j))
    print('rows',len(rows),'no candidates',no,'coverage',cover,pos,flush=True)
    return rows

def metrics(df,rows,scores,thresholds=.5, details=False):
    preds=np.array(['NONE']*len(df),dtype=object)
    best=np.full(len(df),-999.)
    for a,sc in zip(rows,scores):
        ix=a[0]
        if sc>best[ix]:
            best[ix]=sc;preds[ix]=a[2]
    base=preds.copy()
    if isinstance(thresholds,dict):
        th=np.array([thresholds[v] for v in df.vertical])
    else:th=thresholds
    preds[best<th]='NONE'
    if 'target' in df:
        y=df.target.values
        res={}
        for vert in sorted(df.vertical.unique()):
            m=df.vertical.values==vert; t=y[m];p=preds[m]; den=(p!='NONE').sum()+(t!='NONE').sum()
            res[vert]=2*((p==t)&(t!='NONE')).sum()/den if den else 0
        if details:print(res,'macro',np.mean(list(res.values())), 'acc',np.mean(preds==y),flush=True)
        return np.mean(list(res.values())),preds,best,base
    return 0,preds,best,base

