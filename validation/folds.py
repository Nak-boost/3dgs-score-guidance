exec(open('validation/common.py').read())
import time
sc,data,pool,ms=setup(TRAIN)
gt=torch.cat([sc.encode(objects(c,12,52000+i)) for i,c in enumerate(TRAIN)])
T=torch.stack([d.mean(0) for d in data]); g3=GaussianPrior(data)
print('== per-Gaussian weight, larger strengths')
for s in [1.5,2.,3.,5.,10.]:
    fn={f'gaussian s={s}':[S(p,'gaussian',s) for p in ms]}
    try: show(evalset(sc,gt,T,fn),fn)
    except Exception as e: print('  diverged at s=',s,type(e).__name__,flush=True)
print('== slot shuffle, fixed')
fn={'none':[S(None,'none')],'net':[S(p,'projected',.35) for p in ms],'GMM':[S(g3,'projected',.35)]}
for nm,sh in [('ordered',None),('shuffled',3)]: print(nm);show(evalset(sc,gt,T,fn,shuffle=sh),fn)
print('== leave one class out')
for out in TRAIN:
    cl=[c for c in TRAIN if c!=out]; sc,data,pool,ms=setup(cl); g=GaussianPrior(data)
    val=torch.cat([sc.encode(objects(c,60,61000+i)) for i,c in enumerate(cl)])
    fam=torch.cat([sc.encode(objects(c,12,52000+TRAIN.index(c))) for c in cl])
    odd=sc.encode(objects(out,12,52000+TRAIN.index(out)))
    T=torch.stack([d.mean(0) for d in data]); own=sc.encode(objects(out,64,83000+TRAIN.index(out))).mean(0,keepdim=True)
    pri={'net':ms,'GMM':[g]}; lim={k:[calibrate(p,val) for p in v] for k,v in pri.items()}
    for nm,x,t in [('familiar',fam,T),('strange, poor start',odd,T),('strange, good start',odd,own)]:
        print(f'-- held out {out}: {nm}'); tr={k:[] for k in pri}
        fn={'none':[S(None,'none')]}
        for k,v in pri.items():
            fn[k]=[S(p,'projected',.35,trace=tr[k]) for p in v]
            for pw in (1,2,4): fn[f'{k} trust^{pw}']=[S(p,'projected',.35,limit=l,power=pw) for p,l in zip(v,lim[k])]
        show(evalset(sc,x,t,fn),fn)
        for k in pri:
            t0=torch.stack(tr[k][0::24]).mean(); t1=torch.stack(tr[k][23::24]).mean()
            print(f'   surprise {k}: first {t0:.2f} last {t1:.2f}  limits {lim[k][0][0]:.2f} {lim[k][0][-1]:.2f}',flush=True)
