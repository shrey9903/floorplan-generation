import sys, pickle, json, time; sys.path.insert(0,'src')
import torch, numpy as np, hgpp
g=pickle.load(open('data/graphs.pkl','rb')); sp=json.load(open('data/splits.json'))
dev='mps'; m=hgpp.load_generator(dev)
def batch(graphs):
    nds=[];eds=[];off=0
    for G in graphs:
        gi=hgpp.GraphInput(G,dev); nds.append(gi.nds); e=gi.eds.clone(); e[:,0]+=off; e[:,2]+=off; eds.append(e); off+=gi.n
    return torch.cat(nds), torch.cat(eds), off
for B in [1,4,8,16]:
    nds,eds,n=batch([g[p] for p in sp['dev'][:B]])
    z=torch.randn(n,128,device=dev); mi=torch.cat([-torch.ones(n,1,64,64,device=dev),torch.zeros(n,1,64,64,device=dev)],1)
    for dt in [torch.float32, torch.float16]:
        with torch.no_grad(), torch.autocast('mps',dtype=dt,enabled=dt==torch.float16):
            m(z,mi,nds,eds); torch.mps.synchronize(); t=time.time()
            for _ in range(5): o=m(z,mi,nds,eds)
            torch.mps.synchronize()
        print(f'B={B} nodes={n} {dt}: {(time.time()-t)/5/B*11:.3f}s per layout (11 passes)', flush=True)
