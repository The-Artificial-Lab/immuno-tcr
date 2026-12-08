# D3: cohort separability. 5-fold CV; the score is always learned from the other four folds.
import csv,sys,random,collections,json
def auroc(pairs):
    pos=[s for s,y in pairs if y==1]; neg=[s for s,y in pairs if y==0]
    if not pos or not neg: return None
    c=collections.Counter(neg); below={}; run=0
    for v in sorted(set(pos)|set(neg)): below[v]=run; run+=c.get(v,0)
    return sum(below[s]+c.get(s,0)/2 for s in pos)/(len(pos)*len(neg))
def cv(rows,keyf,k=5,seed=11):
    idx=list(range(len(rows))); random.Random(seed).shuffle(idx)
    folds=[idx[i::k] for i in range(k)]; out=[None]*len(rows)
    for f in folds:
        fs=set(f); tp=collections.Counter(); tt=collections.Counter(); n=0; np_=0
        for i,r in enumerate(rows):
            if i in fs: continue
            kk=keyf(r); tt[kk]+=1; tp[kk]+=r['y']; n+=1; np_+=r['y']
        g=np_/n if n else .5
        for i in f:
            kk=keyf(rows[i]); out[i]=tp[kk]/tt[kk] if tt[kk] else g
    return out
def nullband(ys,vals,n=200,seed=17):
    rng=random.Random(seed); ys=list(ys); m=0.
    for _ in range(n):
        rng.shuffle(ys); a=auroc(list(zip(vals,ys)))
        if a is not None: m=max(m,abs(a-.5))
    return m
KEYS={'annot':lambda r:(r['annot'],),'v_gene':lambda r:(r['v'],),
      'v_gene+j_gene':lambda r:(r['v'],r['j']),'len(CDR3b) [control]':lambda r:(r['len3'],)}
path,labcol=sys.argv[1],sys.argv[2]
rows=[]
with open(path,newline='',encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        y=r.get(labcol,'').strip()
        if y not in ('0','1'): continue
        rows.append(dict(y=int(y),annot=r['annot'],v=r.get('v_gene','').strip(),
                         j=r.get('j_gene','').strip(),len3=r['len3']))
print(f"{path.split('/')[-1]}  label={labcol}  n={len(rows)}  pos={sum(r['y'] for r in rows)/len(rows):.4f}")
res=[]
for kn,kf in KEYS.items():
    sc=cv(rows,kf); ys=[r['y'] for r in rows]
    a=auroc(list(zip(sc,ys))); nb=nullband(ys,sc)
    v='SEPARATES' if abs(a-.5)>nb else 'within null'
    print(f"  {kn:22s} AUROC(CV)={a:.4f}  null={nb:.4f}  {v}")
    res.append(dict(key=kn,auroc_cv=round(a,4),null=round(nb,4),separates=abs(a-.5)>nb))
json.dump(res,open(sys.argv[3],'w'),indent=1)
