"""Benchmark project validation/load/save using generated masks, never media."""
from pathlib import Path
import argparse,cProfile,json,pstats,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from kukkiri import mask_review as masks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames',type=int,default=2000)
    parser.add_argument('--output-dir',type=Path,default=Path('test-videos/generated-mask-io'))
    parser.add_argument('--tag',default='result')
    args=parser.parse_args()
    folder=args.output_dir.resolve(); folder.mkdir(parents=True,exist_ok=True)
    source=folder/'generated-identity-only.mp4'
    if not source.exists(): source.write_bytes(b'Generated identity placeholder. This is not decoded as media.')
    h,w=1080,1920
    project=masks.new_project(source,w,h,30.,args.frames)
    for number in range(2):
        samples={}
        for frame in range(args.frames):
            x,y=80+number*700+frame%300,100+frame//300
            grid=np.zeros((h,w),bool); grid[y:y+240,x:x+360]=True
            samples[str(frame)]={'box':[x/w,y/h,(x+360)/w,(y+240)/h],
                                 'mask':masks.pack_mask(grid),'score':.9}
        project['regions'].append({'id':f'generated-{number}','label':'mosaic','enabled':True,
                                   'start':0,'end':args.frames-1,'samples':samples,'keyframes':[]})
    project['original_masks']=masks.original_snapshot(project)
    target=folder/'generated.kukkiri-masks.json'
    report={'generated_only':True,'frames':args.frames,'regions':2,'mask_hw':[h,w]}
    profile=cProfile.Profile()
    for name,operation in [('validate',lambda:masks.validate(project)),('save',lambda:masks.save(project,target)),
                           ('load',lambda:masks.load(target,source))]:
        started=time.perf_counter(); profile.enable(); operation(); profile.disable()
        report[name+'_s']=round(time.perf_counter()-started,5)
    report['file_bytes']=target.stat().st_size
    with (folder/f'{args.tag}-profile.txt').open('w',encoding='utf-8') as stream:
        pstats.Stats(profile,stream=stream).strip_dirs().sort_stats('cumulative').print_stats(22)
    (folder/f'{args.tag}.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
