import sys,time; sys.path.insert(0,'.')
import torch,torch.nn.functional as F
from src.data.modular_addition import *
from src.training.train import build_model,evaluate
from src.patching.patcher import ActivationPatcher
dev='cuda';p=113
ds=ModularAdditionDataset(p)
def T(f,n):
    f();torch.cuda.synchronize();t=time.time()
    for _ in range(n):f()
    torch.cuda.synchronize();return (time.time()-t)/n
m=build_model(dict(p=p,n_layers=1,n_heads=4,d_model=128,d_mlp=512,seed=42)).to(dev)
o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1.)
def step(x,y):
    l=F.cross_entropy(m(x)[:,-1],y);o.zero_grad();l.backward();o.step()
for vs in (.3,.7):
    tr,va=train_test_split(ds,vs,42)
    dl=torch.utils.data.DataLoader(tr,batch_size=12769,shuffle=True);vl=torch.utils.data.DataLoader(va,batch_size=12769)
    def repo():
        for x,y in dl: step(x.to(dev),y.to(dev))
    X,Y=ds.inputs[tr.indices].to(dev),ds.labels[tr.indices].to(dev);VX,VY=ds.inputs[va.indices].to(dev),ds.labels[va.indices].to(dev)
    def ev():
        with torch.no_grad(): l=m(VX)[:,-1]; F.cross_entropy(l,VY).item()
    r=T(repo,10);e=T(lambda:evaluate(m,vl,dev),5);g=T(lambda:step(X,Y),200);ge=T(ev,50)
    print(f'val_split={vs}: repo loader step {r*1e3:.1f}ms eval {e*1e3:.1f}ms -> 50k steps, eval/10 = {(50000*r+5000*e)/60:.1f} min | tensors on GPU step {g*1e3:.2f}ms eval {ge*1e3:.2f}ms -> {(50000*g+5000*ge)/60:.1f} min')
P=ActivationPatcher(m,p,dev);_,xt,y=P.run_clean_and_corrupted(5,3)
u=T(lambda:P.patch_and_run(xt,y,hook_name='blocks.0.mlp.hook_post',patch_positions=[2]),100)
print(f'unbatched patched forward {u*1e3:.2f}ms; 50 samples x 517 components = {u*50*517/60:.1f} min; 200 samples = {u*200*517/60:.1f} min')
B=4096;x=ds.inputs[torch.randint(0,p*p,(B,))].to(dev)
def bat():
    with torch.no_grad(): m.run_with_hooks(x,fwd_hooks=[('blocks.0.mlp.hook_post',lambda a,hook:a)])
bt=T(bat,30); print(f'batched forward of {B}: {bt*1e3:.2f}ms -> 516 components x 12769 pairs = {bt*516*12769/B:.0f}s')
print('peak MB',torch.cuda.max_memory_allocated()/1e6)
