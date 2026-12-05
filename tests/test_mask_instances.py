"""Generated masks and geometric video only; no neural models or GPU access."""
import copy

import cv2
import numpy as np
import pytest

from kukkiri import mask_instances as instances,mask_review as masks,mask_objects as objects
from kukkiri.detector import Detection
from kukkiri.tracker import GappedTracker


HW=(64,96)


def rect(x,y=18,w=18,h=24,score=.9):
    mask=np.zeros(HW,bool); mask[y:y+h,x:x+w]=True
    return instances.from_mask(mask,HW,score)


def test_overlapping_boxes_and_actual_mask_overlap_keep_two_instances():
    a=np.eye(48,dtype=bool); b=np.fliplr(a).copy()
    # Give the two masks some shared pixels too; they are still separate proposals.
    a[23:26,23:26]=True; b[23:26,23:26]=True
    dets=[Detection((0,0,48,48),.9,0,a),Detection((0,0,48,48),.8,0,b)]
    old=GappedTracker(min_length=1); old.push(0,dets); assert len(old.active)==1
    separate=GappedTracker(min_length=1,separate_instances=True)
    separate.push(0,dets); assert len(separate.active)==2
    separate.push(1,list(reversed(dets)))
    np.testing.assert_array_equal(separate.active[0].masks[1],a)
    np.testing.assert_array_equal(separate.active[1].masks[1],b)
    assert all(t.split_from is None and t.absorbed_by is None for t in separate.active)


def test_fixed_slots_do_not_create_fragments_or_fill_hidden_gaps():
    tracker=instances.SlotTracker(2,HW,max_gap=2)
    for fi in range(20):
        dets=[] if 4<=fi<=12 else [rect(10),rect(60)]
        tracker.push(fi,list(reversed(dets)) if fi%2 else dets)
    assert [t.track_id for t in tracker.active]==[0,1]
    assert all(not any(f in t.boxes for f in range(4,13)) for t in tracker.active)
    assert all(t.seen[-1]==19 for t in tracker.active)
    assert tracker.active[0].boxes[19][0]==10 and tracker.active[1].boxes[19][0]==60


def test_joined_mask_is_partitioned_from_recent_seeds_and_marked_estimated():
    tracker=instances.SlotTracker(2,HW,max_gap=6)
    tracker.push(0,[rect(10,w=20),rect(36,w=20)])
    merged=rect(10,w=46)
    tracker.push(1,[merged])
    assert tracker.estimates=={(0,1),(1,1)}
    a,b=(t.masks[1] for t in tracker.active)
    assert not (a&b).any()
    np.testing.assert_array_equal(a|b,merged.mask)


def test_first_connected_blob_does_not_invent_a_second_object():
    tracker=instances.SlotTracker(2,HW)
    tracker.push(0,[rect(10,w=50)])
    assert len(tracker.active)==1 and not tracker.slots[1].seen
    assert not tracker.estimates


def test_disconnected_detector_blob_splits_into_slots_and_extra_detections_are_capped():
    a,b=rect(10),rect(60)
    merged=instances.from_mask(a.mask|b.mask,HW)
    tracker=instances.SlotTracker(2,HW)
    tracker.push(0,[merged])
    assert len(tracker.active)==2
    tracker.push(1,[a,b,rect(36,score=.2)])
    assert len(tracker.active)==2 and tracker.dropped>=1


def test_parallel_slot_preparation_has_exact_legacy_masks_and_assignments():
    from concurrent.futures import ThreadPoolExecutor
    from kukkiri.detector import Detection

    hw=(96,160)
    def proposal(rects, shape=hw, score=.8):
        mask=np.zeros(shape,bool)
        for x,y,w,h in rects:
            mask[y:y+h,x:x+w]=True
        return instances.from_mask(mask,hw,score)

    specks=[(2*x,2*y,1,1) for y in range(8) for x in range(9)]
    equal_size=proposal([(3,5,15,18),(31,7,15,18),(64,5,15,18)])
    detections=[
        [proposal([(0,3,20,21)]),proposal([(36,3,20,21)])],
        [proposal([(3,3,20,21)]),proposal([(33,3,20,21)])],
        [proposal([(6,3,45,21)])],
        [proposal([(5,3,12,10),(18,3,10,10)],(48,80))],
        [],
        [Detection((0,0,13,13),.5,0,None)],
        [], [], [],
        [equal_size,proposal([(0,1,3,3)],score=.1)],
        [proposal(specks)],
        [Detection((1,1,10,10),.5,0,np.zeros(hw,bool)),Detection((1,1,15,18),.6,2,equal_size.mask[:,::-1])],
        [Detection((20,10,100,80),.8,0,equal_size.mask[:,::-1])],
    ]

    def tracks_state(tracks):
        return [(t.track_id, t.score, tuple(t.seen), t.boxes.copy(),
                 tuple((f,m.shape,m.tobytes()) for f,m in t.masks.items())) for t in tracks]

    for count in (1,2,4):
        baseline=instances.SlotTracker(count,hw,max_gap=2,optimized=False)
        changed=instances.SlotTracker(count,hw,max_gap=2)
        with ThreadPoolExecutor(max_workers=2) as pool:
            prepared=instances.prepare_slot_batch(detections,pool)
            for fi,(dets,parts) in enumerate(zip(detections,prepared,strict=True)):
                if fi==9:
                    assert tracks_state(changed.finish())==tracks_state(baseline.finish())
                baseline.push(fi,dets)
                changed.push(fi,dets,prepared=parts)
                assert tracks_state(changed.active)==tracks_state(baseline.active),fi
                assert changed.dropped==baseline.dropped and changed.estimates==baseline.estimates


@pytest.mark.parametrize('threads',(1,4))
@pytest.mark.parametrize('origin',((0,0),(1,0),(0,1),(3,5)))
def test_windowed_slot_labelling_matches_full_frame_order_and_stats(origin,threads):
    # Equal-area specks straddling OpenCV's 2x2 scan blocks exercise label
    # order; only an even window origin preserves the full-frame numbering.
    previous=cv2.getNumThreads()
    cv2.setNumThreads(threads)
    try:
        rng=np.random.default_rng(sum(origin)*7+threads)
        mask=np.zeros((90,140),bool)
        local=rng.random((40,60))<.06
        local[5:17,9:30]=True
        ox,oy=origin
        mask[30+oy:70+oy,41+ox:101+ox]=local
        for source in (mask,mask.astype(np.uint8)):
            count,_,stats,_=cv2.connectedComponentsWithStats(source.view(np.uint8),connectivity=8)
            expected=sorted(range(1,count),key=lambda n:int(stats[n,cv2.CC_STAT_AREA]),reverse=True)[:64]
            expected=[(n,tuple(map(int,stats[n,:4])),int(stats[n,4])) for n in expected]
            (det,labels,parts),=instances._slot_components([Detection((0,0,140,90),.5,0,source)])[0]
            assert list(parts)==expected and det.mask is source
            cache=instances.MaskIoUCache()
            for part,(n,rect,area) in zip(instances._materialize_components([(det,labels,parts)],mask.shape,cache),expected):
                full=np.zeros(mask.shape,bool)
                full[np.nonzero(cv2.connectedComponents(source.view(np.uint8),connectivity=8)[1]==n)]=True
                assert np.array_equal(part.mask,full) and cache.geometry(part.mask)[2]==area
    finally:
        cv2.setNumThreads(previous)


def test_exact_slot_translation_preserves_border_clipping_and_fractional_warp():
    import cv2
    rng=np.random.default_rng(52)
    mask=rng.random((97,126))>.78
    for variant in (mask,mask[:,::-1]):
        for dx in (-200,-14,-1,0,.49,.5,1,13,200):
            for dy in (-150,-7,0,.5,9,150):
                matrix=np.float32([[1,0,dx],[0,1,dy]])
                expected=cv2.warpAffine(variant.astype(np.uint8),matrix,variant.shape[::-1],flags=cv2.INTER_NEAREST).astype(bool)
                assert np.array_equal(instances._translate_mask(variant,dx,dy),expected)


def test_clipped_partition_keeps_exact_seeds_and_first_winner_on_distance_ties():
    shape=(151,213)
    def proposal(x0,x1):
        mask=np.zeros(shape,bool)
        mask[17:104,x0:x1]=True
        return instances.from_mask(mask,shape)

    initial=[proposal(14,35),proposal(86,107)]
    merged=proposal(14,107)
    merged.mask[25:35,49:76]=False
    baseline=instances.SlotTracker(2,shape,optimized=False)
    changed=instances.SlotTracker(2,shape,parallel_split=True)
    try:
        for tracker in (baseline,changed):
            tracker.push(0,initial)
            tracker.push(1,[merged])
            assert tracker.estimates=={(0,1),(1,1)}
        for left,right in zip(baseline.active,changed.active,strict=True):
            assert left.boxes==right.boxes
            assert np.array_equal(left.masks[1],right.masks[1])
        assert changed.active[0].masks[1][50,60]
        assert changed.timing['slot_parallel_pairs']==1
    finally:
        changed.close()


def generated_video(tmp_path):
    source=tmp_path/'generated-fixed-slots.mp4'
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),10,(96,64))
    assert writer.isOpened()
    for fi in range(10):
        image=np.full((64,96,3),35,np.uint8)
        cv2.rectangle(image,(10,18),(28,42),(100,170,220),-1)
        writer.write(image)
    writer.release(); return source


def test_fast_v4_parallel_split_keeps_output_when_resuming_serial_checkpoints(tmp_path,monkeypatch):
    monkeypatch.setenv('KUKKIRI_DEVICE','cpu')
    monkeypatch.setenv('KUKKIRI_DETECT_PIPELINE','1')
    source=generated_video(tmp_path)

    class Detector:
        backend='lada-v4-fast'
        weights='generated-fake-weights'
        device='cpu'
        review_batch_size=2

        def __init__(self):
            self.cursor=0

        def detect_frames(self,frames,**kwargs):
            separated=[rect(10,w=20),rect(36,w=20)]
            joined=[rect(10,w=46)]
            output=[separated if frame%4==0 else joined
                    for frame in range(self.cursor,self.cursor+len(frames))]
            self.cursor+=len(frames)
            return output

    def stop_after_four(done,total):
        if done==4: raise RuntimeError('generated interruption')

    journal=tmp_path/'progress'
    monkeypatch.setenv('KUKKIRI_DETECT_PARALLEL_SLOT_SPLIT','0')
    with pytest.raises(RuntimeError,match='generated interruption'):
        masks.scan(source,Detector(),checkpoint_dir=journal,object_slots=2,progress=stop_after_four)
    serial=Detector()
    expected=masks.scan(source,serial,object_slots=2)
    assert serial.last_scan_timing['slot_native_pairs']>0 and serial.last_scan_timing['slot_parallel_pairs']==0

    parallel=Detector()

    def advance(count):
        parallel.cursor+=count

    monkeypatch.delenv('KUKKIRI_DETECT_PARALLEL_SLOT_SPLIT')
    actual=masks.scan(source,parallel,checkpoint_dir=journal,object_slots=2,on_resume=advance)
    assert parallel.last_scan_timing['checkpoint_frames']==4
    assert parallel.last_scan_timing['slot_parallel_enabled']
    assert parallel.last_scan_timing['slot_parallel_pairs']==serial.last_scan_timing['slot_native_pairs']
    assert [(r['object_slot'],r['samples']) for r in actual['regions']]==[
        (r['object_slot'],r['samples']) for r in expected['regions']]


def test_scanning_and_partial_redetection_keep_only_two_slot_identities(tmp_path,monkeypatch):
    monkeypatch.setenv('KUKKIRI_DEVICE','cpu')
    source=generated_video(tmp_path)
    class Detector:
        weights='generated-fake-weights'; trt=False
        def detect_frames(self,frames,**kw): return [[rect(10),rect(60)] for _ in frames]
    project=masks.scan(source,Detector(),object_slots=2)
    assert len(project['regions'])==2 and all(r['object_track'] for r in project['regions'])
    ids={r['object_slot']:r['object_id'] for r in project['regions']}
    project['regions'][0]['object_name']='Cup'
    fresh=masks.scan(source,Detector(),start_s=.3,duration_s=.3,object_slots=2)
    rescanned=masks.apply_period_detection(project,fresh,3,6)
    assert {r['object_slot']:r['object_id'] for r in rescanned['regions']}==ids
    assert len(objects.objects(rescanned))==2
    assert all(r['object_name']=='Cup' for r in rescanned['regions'] if r['object_slot']==1)
    for fi in range(10): assert len(objects.frame_detections(rescanned,fi,HW))==2
    path=tmp_path/'generated-slots.json'; masks.save(rescanned,path)
    assert len(objects.objects(masks.load(path)))==2


def test_layer_order_controls_ownership_and_preserves_tie_priority(tmp_path):
    source=tmp_path/'generated-meta.mp4'; source.write_bytes(b'generated metadata')
    project=masks.new_project(source,96,64,10.,10)
    first=masks.add_region(project,0,[[.1,.2],[.7,.2],[.7,.7],[.1,.7]],0,9)
    second=masks.add_region(project,0,[[.4,.2],[.9,.2],[.9,.7],[.4,.7]],0,9)
    a=objects.create(project,'A',0,10,[first['id']]); b=objects.create(project,'B',0,10,[second['id']])
    first['enabled']=second['enabled']=False
    before=copy.deepcopy(project)
    objects.set_layer(project,a['object_id'],2)
    assert objects.layer_ranks(project)=={b['object_id']:1,a['object_id']:2}
    dets=objects.frame_detections(project,0,HW)
    owner=next(r['object_id'] for _,d,r in dets if r and d.mask[30,50])
    assert owner==a['object_id']
    assert before['regions'][0]['samples']==project['regions'][0]['samples']
    # Stable ties use the same priority as frame_detections, not reversed order.
    a['object_layer']=b['object_layer']=0
    assert objects.layer_order(project)==[b['object_id'],a['object_id']]


def test_manual_island_split_reuses_empty_slot_instead_of_adding_objects(tmp_path):
    source=tmp_path/'generated-meta.mp4'; source.write_bytes(b'generated metadata')
    project=masks.new_project(source,96,64,10.,10); project['detector']={'object_slots':2}
    a=objects.create(project,'A',0,10); b=objects.create(project,'B',0,10)
    b['start'],b['end']=0,9
    joined=rect(10).mask|rect(60).mask
    masks.set_brush(a,0,joined,np.zeros_like(joined))
    targets=objects.split_islands(project,a['id'],0)
    assert targets==[b['id']] and len(objects.objects(project))==2
    am=masks.region_at(a,0,HW).mask; bm=masks.region_at(b,0,HW).mask
    assert not (am&bm).any(); np.testing.assert_array_equal(am|bm,joined)


def test_partial_rescan_matches_saved_identities_when_initial_left_right_order_changed(tmp_path,monkeypatch):
    monkeypatch.setenv('KUKKIRI_DEVICE','cpu')
    source=generated_video(tmp_path)
    class Detector:
        weights='generated-fake'; trt=False
        def detect_frames(self,frames,**kw): return [[rect(10),rect(60)] for _ in frames]
    project=masks.scan(source,Detector(),object_slots=2)
    cup,bill=project['regions']; cup['object_name']='Cup'; bill['object_name']='Bill'
    # Saved human corrections confirm Cup is now on the right, Bill on left.
    for fi in range(5,8):
        for region,det in ((cup,rect(60)),(bill,rect(10))):
            masks.set_brush(region,fi,det.mask,np.zeros_like(det.mask))
            region['brushes'][str(fi)]['replace_base']=True
    fresh=masks.scan(source,Detector(),start_s=.5,duration_s=.3,object_slots=2)
    result=masks.apply_period_detection(project,fresh,5,8)
    own=objects.frame_detections(result,5,HW)
    assert next(r['object_name'] for _,d,r in own if d.mask[30,65])=='Cup'
    assert next(r['object_name'] for _,d,r in own if d.mask[30,15])=='Bill'
    assert len(objects.objects(result))==2


@pytest.mark.parametrize('box_local',[False,True])
def test_box_local_seed_distance_matches_the_full_frame_transform(box_local,monkeypatch):
    from kukkiri.box_mask import BoxMask
    rng=np.random.default_rng(7); shape=(270,480)
    for _ in range(40):
        y0,x0=int(rng.integers(0,200)),int(rng.integers(0,380))
        y1,x1=int(rng.integers(y0+8,shape[0]+1)),int(rng.integers(x0+8,shape[1]+1))
        window=np.s_[y0:y1,x0:x1]
        seed=np.zeros(shape,bool)
        cy,cx=int(rng.integers(y0,y1)),int(rng.integers(x0,x1))
        seed[max(y0,cy-6):cy+6,max(x0,cx-9):min(x1,cx+9)]=True
        value=BoxMask.from_dense(seed) if box_local else seed
        monkeypatch.setenv('KUKKIRI_DETECT_FRAME_SEED_DISTANCE','1')
        full=instances.SlotTracker._seed_distance(value,window)
        monkeypatch.delenv('KUKKIRI_DETECT_FRAME_SEED_DISTANCE')
        local=instances.SlotTracker._seed_distance(value,window)
        assert local.shape==full.shape and np.allclose(local,full,rtol=1e-5,atol=1e-5)  # float32 rounding only
