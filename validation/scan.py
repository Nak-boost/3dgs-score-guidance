exec(open('validation/common.py').read())
sc,data,pool,ms=setup(TRAIN)
gt=torch.cat([sc.encode(objects(c,16,52000+i)) for i,c in enumerate(TRAIN)])
T=torch.stack([d.mean(0) for d in data])
g1=GaussianPrior([pool]); g3=GaussianPrior(data)
print('== scan (validation, familiar classes)')
fn={'none':[S(None,'none')]}
for mode in ['raw','gaussian','block','projected']:
    for s in [.02,.05,.1,.18,.35,.6,1.]: fn[f'{mode} s={s}']=[S(p,mode,s) for p in ms]
for l in [10.,1e3,1e4]:
    for s in [.18,.6]:
        for mode in ['gaussian','projected']: fn[f'{mode} s={s} lam={l}']=[S(p,mode,s,l) for p in ms]
for nm,p in [('G1',g1),('GMM3',g3)]:
    for s in [.18,.35,.6,1.]: fn[f'{nm} projected s={s}']=[S(p,'projected',s)]
r=evalset(sc,gt,T,fn); show(r,fn)
