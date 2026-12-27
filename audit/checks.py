import sys,os; sys.path.insert(0,'.')
import torch,numpy as np
from src.data.modular_addition import *
from src.training.train import build_model
from src.analysis.fourier import fourier_basis
from src.analysis.neuron_analysis import compute_neuron_2d_fourier,compute_fourier_concentration
from src.analysis.minimal_circuit import evaluate_ablated
from src.patching.patcher import ActivationPatcher
dev='cuda'
def cfg(p,h,d,m): return dict(p=p,n_layers=1,n_heads=h,d_model=d,d_mlp=m,seed=42)
for p in (13,113):
    ds=ModularAdditionDataset(p); tr,va=train_test_split(ds,.3,42)
    c=torch.bincount(ds.labels[va.indices],minlength=p)
    print(f'p={p} train={len(tr)} val={len(va)} max possible acc of a constant predictor={c.max().item()/len(va):.4f}')
print('--- all heads zeroed => output independent of a,b ?')
m=build_model(cfg(113,4,128,512)).to(dev)
ds=ModularAdditionDataset(113); x=ds.inputs.to(dev)
def zero(a,hook): a[:]=0; return a
with torch.no_grad(): l=m.run_with_hooks(x,fwd_hooks=[('blocks.0.attn.hook_z',zero)])[:,-1]
print('max spread of logits over all inputs',(l.max(0).values-l.min(0).values).max().item(),'unique preds',l.argmax(-1).unique().numel())
print('--- head ablation all positions vs pos 2 only')
def za(a,hook): a[:,:,0]=0; return a
def z2(a,hook): a[:,2,0]=0; return a
with torch.no_grad():
    A=m.run_with_hooks(x,fwd_hooks=[('blocks.0.attn.hook_z',za)])[:,-1];B=m.run_with_hooks(x,fwd_hooks=[('blocks.0.attn.hook_z',z2)])[:,-1]
print('max |diff|',(A-B).abs().max().item())
print('--- 2D fourier: synthetic pure neurons, p=113 (repo transform vs correct)')
p=113;b,f=fourier_basis(p);n=torch.arange(p).float();w=2*np.pi*5/p
aa,bb=n[:,None],n[None]
sig={'cos(w(a+b))':torch.cos(w*(aa+bb)),'sin(w(a+b))':torch.sin(w*(aa+bb)),'cos(w(a-b))':torch.cos(w*(aa-bb)),'cos(wa) only':torch.cos(w*aa)+0*bb,'constant':torch.ones(p,p),'relu(cos wa+cos wb)':torch.relu(torch.cos(w*aa)+torch.cos(w*bb))}
for k,g in sig.items():
    s1=compute_neuron_2d_fourier(g[:,:,None],p,b); s2=(b@g@b.T)[None]
    print(f'{k:22s} repo diag={compute_fourier_concentration(s1).item():.3f} correct-transform diag={compute_fourier_concentration(s2).item():.3f}')
print('--- top-K per-dim component metric on RANDOM init')
for c in (cfg(13,2,32,128),cfg(113,4,128,512)):
    p=c['p'];W=build_model(c).embed.W_E.detach().cpu()[:p];b,f=fourier_basis(p);co=W.T@b.T
    print(p,[f"top{K}={((co.abs().topk(K,1).values**2).sum(1)/(co**2).sum(1)).mean().item():.3f}" for K in (1,3,5,10)])
    U=build_model(c).unembed.W_U.detach().cpu()[:,:p]; e=((U@b.T)**2).sum(0); print('   W_U global top10',(e.topk(10).values.sum()/e.sum()).item())
print('--- corruption strategies')
P=ActivationPatcher(m,113,dev)
for s in ('symmetric','zero_ablation'):
    ct,xt,y=P.run_clean_and_corrupted(5,3,s); print(s,ct.tolist(),xt.tolist(),'corrupted answer',(xt[0,0]+xt[0,1]).item()%113,'correct',y, 'denominator',P._current_metrics['clean_diff']-P._current_metrics['corrupted_diff'])
for i in range(2):
    torch.manual_seed(i); print('random corruption, global seed',i,[P.make_corrupted_inputs(5,3)[0,0].item() for _ in range(4)])
