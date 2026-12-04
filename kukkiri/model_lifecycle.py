"""Explicit GPU/RAM placement for a retained restoration model set.

Restore original per-tensor placement so LTX's streamed CPU blocks stay on CPU.
GPU graphs/engines are rebuilt after a manual eject; no inference state is reused.
"""
from __future__ import annotations

import gc


def _move(tensor,device): return tensor.to(device)


def warm_ltx(model,n_frames):
    if n_frames in getattr(model,'_warmed_lengths',set()): return
    model.warm(n_frames)
    if not hasattr(model,'_warmed_lengths'): model._warmed_lengths=set()
    model._warmed_lengths.add(n_frames)


class ModelPlacement:
    def __init__(self,restorer):
        self.restorer=restorer; self.locations=[]; self.parked=False

    def park(self):
        import torch
        if self.parked: return
        if torch.cuda.is_initialized(): torch.cuda.synchronize()
        root=self.restorer
        # Engine contexts and graph captures own device memory separately from
        # PyTorch parameters. Clear these before moving the original weights.
        for name in ('_graphs','_primaries'):
            value=getattr(root,name,None)
            if isinstance(value,dict): value.clear()
        ltxs=[value for value in (getattr(root,'ltx',None),getattr(root,'_resident_ltx',None)) if value is not None]
        modules=[getattr(root,'net',None)]
        tensors=[]
        for ltx in ltxs:
            modules += [getattr(ltx,name,None) for name in ('model','encoder','decoder')]
            context=getattr(ltx,'context',None)
            if torch.is_tensor(context): tensors.append(context)
            if hasattr(ltx,'_warmed_lengths'): ltx._warmed_lengths.clear()
        for module in modules:
            if isinstance(module,torch.nn.Module): tensors.extend([*module.parameters(),*module.buffers()])
        seen=set(); self.locations=[]
        for tensor in tensors:
            if id(tensor) in seen: continue
            seen.add(id(tensor)); self.locations.append((tensor,tensor.device))
            tensor.data=_move(tensor.detach(),'cpu')
        self.parked=True
        # Compiled code can hold GPU constants. Parameters/CPU streamed-block
        # hooks remain attached; compilation is rebuilt on next GPU use.
        if hasattr(torch,'_dynamo'): torch._dynamo.reset()
        gc.collect()
        if torch.cuda.is_initialized(): torch.cuda.empty_cache()

    def resume(self):
        if not self.parked: return
        for tensor,device in self.locations: tensor.data=_move(tensor.detach(),device)
        self.locations=[]; self.parked=False


def park_cache(cache):
    for _,restorer in cache.values():
        placement=getattr(restorer,'_memory_placement',None)
        if placement is None: placement=restorer._memory_placement=ModelPlacement(restorer)
        placement.park()


def resume(restorer):
    placement=getattr(restorer,'_memory_placement',None)
    if placement is not None: placement.resume()


def clear(cache):
    cache.clear(); gc.collect()
    import torch
    if torch.cuda.is_initialized():
        torch.cuda.synchronize(); torch.cuda.empty_cache()


def state(cache):
    if not cache: return 'released'
    return 'cpu' if all(getattr(getattr(r,'_memory_placement',None),'parked',False) for _,r in cache.values()) else 'gpu'
