"""Compare eager and fused row quantization on generated GPU tensors only."""
import json
import time
import torch


def quantize(rows):
    scale = rows.abs().amax(-1, keepdim=True).float().clamp_min(1e-8) / 127.0
    quantized = (rows.float() / scale).round().clamp(-127,127).to(torch.int8)
    return quantized, scale


def dequantize(product, scale, weight_scale, bias):
    y=(product.float()*scale*weight_scale).to(bias.dtype)
    return y+bias


def main():
    torch.manual_seed(1)
    x = torch.randn((6656,3072),device='cuda',dtype=torch.bfloat16)
    torch.cuda.synchronize()
    started=time.perf_counter()
    fused=torch.compile(quantize,fullgraph=True,dynamic=True,options={"eager_numerics.division_rounding":True})
    q,s=quantize(x)
    q2,s2=fused(x)
    torch.cuda.synchronize()
    print('compile seconds',round(time.perf_counter()-started,3),flush=True)
    print('quantized differences',int((q!=q2).sum()),'scale error',float((s-s2).abs().max()),flush=True)
    for name,fn in [('eager',quantize),('fused',fused)]:
        for _ in range(3):fn(x)
        torch.cuda.synchronize()
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(30):fn(x)
        end.record();end.synchronize()
        print(name,'ms',round(begin.elapsed_time(end)/30,4),flush=True)
    product=torch.randint(-10000,10000,(6656,4096),device='cuda',dtype=torch.int32)
    scale=torch.rand((6656,1),device='cuda')*.01
    weight_scale=torch.rand((4096,),device='cuda')*.01
    bias=torch.randn((4096,),device='cuda',dtype=torch.bfloat16)
    fused_post=torch.compile(dequantize,fullgraph=True,dynamic=True,options={'emulate_precision_casts':True})
    left=dequantize(product,scale,weight_scale,bias)
    right=fused_post(product,scale,weight_scale,bias)
    torch.cuda.synchronize()
    print('dequantized differences',int((left!=right).sum()),flush=True)
    for name,fn in [('eager_post',dequantize),('fused_post',fused_post)]:
        for _ in range(3):fn(product,scale,weight_scale,bias)
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(30):fn(product,scale,weight_scale,bias)
        end.record();end.synchronize()
        print(name,'ms',round(begin.elapsed_time(end)/30,4),flush=True)


if __name__=='__main__':main()
