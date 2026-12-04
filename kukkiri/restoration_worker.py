"""Persistent, reviewed-preview restoration worker with explicit memory control."""
from __future__ import annotations

import gc
import json
import logging
import os
import sys
import traceback

PREFIX='kukkiri-resident: '


def execute(request):
    from kukkiri import cli,remaster,model_lifecycle
    from kukkiri.render_preview import PreviewStopped
    action=request.get('action','render')
    if action=='cpu':
        model_lifecycle.park_cache(remaster._MODEL_CACHE)
        return 0,model_lifecycle.state(remaster._MODEL_CACHE)
    if action=='release':
        model_lifecycle.clear(remaster._MODEL_CACHE)
        return 0,'released'
    if action!='render': raise ValueError('Unknown model lifecycle request')
    args=cli.parser().parse_args(request['args'])
    if args.cmd!='restore' or not args.mask_project or args.full_frame or args.vr or args.gpus:
        raise ValueError('Resident restoration supports reviewed flat-video previews on one GPU')
    args.gpu=0  # The worker environment has already selected the physical GPU.
    os.environ['KUKKIRI_KEEP_MODELS']='1'; os.environ['KUKKIRI_SPLIT']='0'
    os.environ['KUKKIRI_REVIEW_PREVIEW_RUN']=request['id']
    os.environ['KUKKIRI_REVIEW_STOP_FILE']=request['stop_file']
    cli._RAN[0]=False
    try:
        code=cli._restore(args)
    except PreviewStopped:
        print('Review render stopped; retaining restoration weights',flush=True)
        code=130
    finally:
        os.environ.pop('KUKKIRI_REVIEW_PREVIEW_RUN',None)
        os.environ.pop('KUKKIRI_REVIEW_STOP_FILE',None)
        gc.collect()
        import torch
        if torch.cuda.is_initialized(): torch.cuda.synchronize(); torch.cuda.empty_cache()
    return code,model_lifecycle.state(remaster._MODEL_CACHE)


def serve(stream=sys.stdin,emit=None):
    emit=emit or (lambda data:print('\n'+PREFIX+json.dumps(data,separators=(',',':')),flush=True))
    emit({'event':'ready'})
    try:
        for line in stream:
            request_id=None
            try:
                if len(line)>65536: raise ValueError('Restoration request is too large')
                request=json.loads(line); request_id=request['id']
                code,state=execute(request)
                emit({'event':'done','id':request_id,'code':code,'state':state})
            except (Exception,SystemExit) as error:
                traceback.print_exc()
                from kukkiri import model_lifecycle,remaster
                model_lifecycle.clear(remaster._MODEL_CACHE)
                emit({'event':'done','id':request_id,'code':1,'state':'released','error':str(error)})
                # Inference/transfer errors can leave a CUDA context unusable.
                # Exit so the next render starts with a clean worker/context.
                break
    finally:
        from kukkiri import model_lifecycle,remaster
        model_lifecycle.clear(remaster._MODEL_CACHE)


if __name__=='__main__':
    logging.basicConfig(level=logging.WARNING,format='%(name)s: %(message)s')
    serve()
