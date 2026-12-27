import sys; sys.path.insert(0,'.')
import torch,itertools
from src.analysis.attention_patterns import load_model_from_checkpoint as L
from src.analysis.minimal_circuit import *
ck='results/checkpoints/best_val_acc.pt';s=torch.load(ck,weights_only=False);print('best step',s['step'],'val_acc',s['val_acc'])
m=L(ck);ds=ModularAdditionDataset(13);_,va=train_test_split(ds,.3,42);vl=torch.utils.data.DataLoader(va,batch_size=256)
E=lambda h,n:evaluate_ablated(m,vl,ablate_heads=h,ablate_neurons=n,p_prime=13)
N=list(range(128));print('full',E([],[]),'| no heads',E([0,1],[]),'| head0 only',E([1],[]),'| head1 only',E([0],[]),'| heads, no MLP',E([],N))
P=ActivationPatcher(m,13);import collections
for seed in range(3):
    torch.manual_seed(seed);im=compute_component_importance(P,20);o=im['neuron_importance'].argsort(descending=True).tolist()
    print('corruption seed',seed,'head recovery %',[round(100*x,1) for x in im['head_importance'].tolist()],'2 heads+15 neurons acc',E([],o[15:]),'+30',E([],o[30:]),'top5 neurons',o[:5])
from src.patching.head_patch import patch_attention_heads
for seed in range(6):
    torch.manual_seed(seed);print('head_patch.py n=50 seed',seed,[round(100*x,1) for x in patch_attention_heads(P,0,0,n_samples=50)[0].tolist()])
for st in ('symmetric','zero_ablation'):
    torch.manual_seed(0);print(st,'head recovery %',(100*patch_attention_heads(P,0,0,strategy=st,n_samples=50)[0]).tolist())
