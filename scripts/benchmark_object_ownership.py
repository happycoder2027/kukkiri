"""CPU-only generated ownership benchmark; never reads media or model weights."""
from __future__ import annotations

import argparse
import ast
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-ref',default='447a70c')
    parser.add_argument('--iterations',type=int,default=30)
    options=parser.parse_args()
    if options.iterations<1: parser.error('--iterations must be positive')
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root/'.devdeps'),str(root)]
    for key,value in {'CUDA_VISIBLE_DEVICES':'-1','KUKKIRI_DEVICE':'cpu','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}.items():
        os.environ[key]=value
    import cv2
    import numpy as np
    import torch
    from kukkiri import mask_objects as objects
    cv2.setNumThreads(1); torch.set_num_threads(1)
    source=subprocess.check_output(['git','show',f'{options.baseline_ref}:kukkiri/mask_objects.py'],cwd=root,text=True)
    function=next(node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef) and node.name=='frame_detections')
    namespace=dict(objects.__dict__)
    exec(compile(ast.Module(body=[function],type_ignores=[]),'baseline_frame_detections','exec'),namespace)
    baseline=namespace['frame_detections']
    project={'regions':[]}
    for i in range(217):
        project['regions'].append(dict(id=f'generated-{i}',object_track=True,object_id=str(i),object_name=str(i),object_layer=i,
            enabled=True,start=i*120,end=i*120+119,
            keyframes=[{'frame':i*120,'points':[[.1,.1],[.2,.1],[.2,.2],[.1,.2]]}],samples={}))
    expected=baseline(project,0,(1080,1920)); actual=objects.frame_detections(project,0,(1080,1920))
    assert len(expected)==len(actual)==1
    assert expected[0][0]==actual[0][0] and expected[0][2]==actual[0][2]
    assert expected[0][1].box==actual[0][1].box
    np.testing.assert_array_equal(expected[0][1].mask,actual[0][1].mask)
    durations=[]
    for fn in (baseline,objects.frame_detections):
        start=time.perf_counter()
        for _ in range(options.iterations): fn(project,0,(1080,1920))
        durations.append((time.perf_counter()-start)/options.iterations)
    print(f'217 generated objects / 1 active, identical ownership: before={durations[0]*1000:.3f}ms '
          f'after={durations[1]*1000:.3f}ms speedup={durations[0]/durations[1]:.2f}x',flush=True)


if __name__=='__main__': main()
