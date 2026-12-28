import sys,time,json;sys.path.insert(0,'.')
import torch,torch.nn.functional as F
from transformer_lens import HookedTransformer,HookedTransformerConfig
from src.data.modular_addition import split_tensors
from src.utils.model import build_model
from src.utils.config import load_yaml
base={**load_yaml('configs/training/default.yaml'),'device':'cuda','seed':0}
V={'baseline':{},'beta2=0.98':dict(betas=(.9,.98)),'grad clip 1.0':dict(clip=1.),'float64 loss':dict(f64=True),'lr 3e-4':dict(lr=3e-4),'no LayerNorm':dict(noln=True)}
N=15000
for name,v in V.items():
    torch.manual_seed(0)
    (x,y),(vx,vy)=split_tensors(base,'cuda')
    if v.get('noln'):
        c=build_model(base).cfg.to_dict();c['normalization_type']=None;m=HookedTransformer(HookedTransformerConfig.from_dict(c))
    else: m=build_model(base)
    o=torch.optim.AdamW(m.parameters(),lr=v.get('lr',1e-3),weight_decay=1.,betas=v.get('betas',(.9,.999)))
    H=[];t=time.time()
    for s in range(N+1):
        l=m(x)[:,-1]
        loss=F.cross_entropy(l.double() if v.get('f64') else l,y)
        o.zero_grad();loss.backward()
        g=torch.nn.utils.clip_grad_norm_(m.parameters(),v.get('clip',float('inf')))
        if s%10==0:
            with torch.no_grad(): a=(m(vx)[:,-1].argmax(-1)==vy).float().mean().item(); w=sum(q.square().sum() for q in m.parameters()).sqrt().item()
            H.append((s,loss.item(),a,g.item(),w))
        o.step()
    f=next((h[0] for h in H if h[2]>=.99),None);A=[h for h in H if f is not None and h[0]>=f]
    bad=[h for h in A if h[2]<.99];ep=sum(1 for i in range(1,len(A)) if A[i][2]<.99<=A[i-1][2])
    print(f"{name:14s} val99@{f} | below 99%: {len(bad)}/{len(A)} checks in {ep} episodes, worst {min([h[2] for h in A],default=0):.3f} | final {H[-1][2]:.4f} loss {H[-1][1]:.4f} |w| {H[-1][4]:.1f} | {time.time()-t:.0f}s",flush=True)
    if bad and name=='baseline':
        i=H.index(bad[0]);print('   around first dip (step,loss,val,grad,|w|):',[tuple(round(q,4) for q in h) for h in H[i-4:i+4]],flush=True)
    json.dump(H,open(f"{sys.argv[1]}/diag_{list(V).index(name)}.json",'w'))
