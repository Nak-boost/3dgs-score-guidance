exec(open('validation/common.py').read())
import sys
from score_guidance.trust import assign
from score_guidance.scene import UNIT
torch.set_num_threads(2)
def align(sc,x,T):
    g=sc.params(x)/UNIT; t=sc.params(T)/UNIT; out=[]
    for a in g:
        best=None
        for b in t:
            C=torch.cdist(b,a).square(); r,c=range(N),assign(C.tolist()); v=C[r,c].sum().item()
            if best is None or v<best[0]: best=(v,torch.as_tensor(c))
        out.append(best[1])
    return reorder(sc,x,torch.stack(out))
out=sys.argv[1]; cl=[c for c in TRAIN if c!=out]
sc,data,pool,ms=setup(cl)
val=torch.cat([sc.encode(objects(c,60,61000+i)) for i,c in enumerate(cl)])
fam=torch.cat([sc.encode(objects(c,8,52000+TRAIN.index(c))) for c in cl])
odd=sc.encode(objects(out,12,52000+TRAIN.index(out)))
T=torch.stack([d.mean(0) for d in data]); own=sc.encode(objects(out,64,83000+TRAIN.index(out))).mean(0,keepdim=True)
L=[calibrate(p,val) for p in ms]
fn={'none':[S(None,'none')]}
for al in (0,1):
    f=lambda p,al=al,**k:(lambda sc,x,v,im:solve(sc,align(sc,x,T) if al else x,v,im,p,'projected',.35,**k))
    fn['align' if al else 'plain']=[f(p) for p in ms]
    for pw in (4,8): fn[('align' if al else 'plain')+f' trust^{pw}']=[f(p,limit=l,power=pw) for p,l in zip(ms,L)]
for nm,x,t,sh in [('familiar',fam,T,None),('familiar shuffled',fam,T,3),('strange good start',odd,own,None),('strange poor start',odd,T,None)]:
    print(f'-- held out {out}: {nm}');show(evalset(sc,x,t,fn,shuffle=sh),fn)
