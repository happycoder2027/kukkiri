"""Approved texture retention on generated geometric objects; CPU only."""
import base64
import copy
import struct

import cv2
import numpy as np
import pytest
import torch

from kukkiri import appearance_anchor as anchors,mask_review as masks,mask_objects as objects
from kukkiri.streaming import _blend_frame_gpu
from kukkiri.tracker import Track


@pytest.fixture
def scene(tmp_path):
    source=tmp_path/'generated-metadata.mp4'; source.write_bytes(b'generated metadata')
    project=masks.new_project(source,96,64,6.,12)
    cup=objects.create(project,'Cup',0,12)
    bill=objects.create(project,'Bill',0,12)
    for fi in range(12):
        small=fi>=7
        shape=np.zeros((64,96),bool)
        shape[20:40,50:70]=True if small else False
        if not small: shape[8:48,8:48]=True
        masks.set_brush(cup,fi,shape,np.zeros_like(shape))
        covering=np.zeros_like(shape)
        if 2<=fi<=5: covering[8:48,28:48]=True
        masks.set_brush(bill,fi,covering,np.zeros_like(shape))
    rendered=np.full((64,96,3),25,np.uint8)
    yy,xx=np.indices((40,40))
    rendered[8:48,8:48]=np.stack((40+xx*3,60+yy*3,80+(xx//5%2)*90),-1)
    return project,cup,bill,rendered


def test_frozen_texture_survives_partial_occlusion_and_half_size_without_decay(scene):
    project,cup,bill,rendered=scene
    anchor=anchors.capture(project,cup['object_id'],0,rendered,strength=1.)
    objects_before=copy.deepcopy(anchor)
    anchors.assign(project,cup['object_id'],anchor)
    renderer=anchors.AnchorRenderer()
    for fi in (1,2,3,4,5,6,7,8,11):
        output=anchors.alignment(project,cup['object_id'],fi,np.full_like(rendered,210))
        if fi<7:
            np.testing.assert_array_equal(output[10:46,10:26],rendered[10:46,10:26])
            if 2<=fi<=5: assert np.all(output[10:46,30:46]==210)
            else: np.testing.assert_array_equal(output[10:46,30:46],rendered[10:46,30:46])
        else:
            expected=cv2.resize(rendered[8:48,8:48],(20,20),interpolation=cv2.INTER_AREA)
            np.testing.assert_allclose(output[20:40,50:70],expected,atol=1)
        assert cup['appearance_anchor']==objects_before


def test_anchor_captured_during_coverage_never_invents_covered_reference_pixels(scene):
    project,cup,bill,rendered=scene
    rendered[8:48,28:48]=[255,0,255]  # Foreground texture must never be saved as cup.
    anchor=anchors.capture(project,cup['object_id'],3,rendered,strength=1.)
    pixels=anchors._pixels(anchor)
    assert not pixels[:,20:,3].any() and not pixels[:,20:,:3].any()
    anchors.assign(project,cup['object_id'],anchor)
    output=anchors.alignment(project,cup['object_id'],8,np.full_like(rendered,190))
    assert np.all(output[20:40,60:70]==190)  # Unseen half stays newly generated.
    assert np.any(output[20:40,50:59]!=190)


def test_activation_scene_cuts_history_resets_and_disable(scene):
    project,cup,_,rendered=scene
    anchor=anchors.capture(project,cup['object_id'],1,rendered)
    anchors.assign(project,cup['object_id'],anchor)
    assert anchors.active(project,cup,0) is None
    assert anchors.active(project,cup,8) is not None
    objects.set_history_break(project,cup['object_id'],6)
    assert anchors.active(project,cup,5) is not None
    assert anchors.active(project,cup,8) is None
    objects.set_history_break(project,cup['object_id'],6,False)
    project['cuts']=[7]
    assert anchors.active(project,cup,8) is None
    project['cuts']=[]; cup['appearance_anchor']['enabled']=False
    assert anchors.active(project,cup,3) is None


def test_real_compositor_anchor_works_with_temporal_off_and_excludes_foreground(scene):
    project,cup,_,rendered=scene
    anchor=anchors.capture(project,cup['object_id'],0,rendered,strength=1.)
    anchors.assign(project,cup['object_id'],anchor)
    fi=3; tracks=[]; acc={}
    for n,(_,det,meta) in enumerate(objects.frame_detections(project,fi,(64,96))):
        tr=Track(n,object_id=meta['object_id'],object_layer=meta['object_layer'])
        tr.boxes[fi]=meta['object_pose']; tr.masks[fi]=det.mask
        if det.erase_mask is not None: tr.erase_masks[fi]=det.erase_mask
        tr.object_boxes[fi]=meta['object_pose']
        tr.appearance_anchors[fi]=anchors.active(project,meta,fi)
        tracks.append(tr)
        acc[(n,fi)]=(torch.full((3,64,96),210.),1.,(0,0,96,64))
    output=np.full_like(rendered,10)
    assert _blend_frame_gpu(fi,sorted(tracks,key=lambda t:t.object_layer),acc,output,(64,96),anchors=anchors.AnchorRenderer())
    np.testing.assert_allclose(output[15:40,12:23],rendered[15:40,12:23],atol=1)
    assert np.all(output[15:40,32:43]==210)


def test_save_reopen_portability_and_link_preserves_approved_pixels(scene,tmp_path):
    project,cup,_,rendered=scene
    anchor=anchors.capture(project,cup['object_id'],0,rendered)
    anchors.assign(project,cup['object_id'],anchor)
    path=tmp_path/'generated-mask.json'; masks.save(project,path)
    reopened=masks.load(path)
    again=next(r for r in reopened['regions'] if r.get('object_id')==cup['object_id'])
    assert again['appearance_anchor']==anchor
    ordinary=masks.add_region(reopened,8,[[.5,.3],[.8,.3],[.8,.6],[.5,.6]],8,11)
    linked=objects.link(reopened,cup['object_id'],[ordinary['id']],0,12)
    assert linked['appearance_anchor']==anchor


def test_anchor_validation_bounds_codec_allocation_and_cache(scene,monkeypatch):
    project,cup,_,rendered=scene
    anchor=anchors.capture(project,cup['object_id'],0,rendered)
    for change in ({'strength':float('nan')},{'enabled':1},{'frame':-1},{'pose':[0,0,2,1]}):
        with pytest.raises(ValueError): anchors.validate(dict(anchor,**change),12)
    raw=bytearray(base64.b64decode(anchor['png'])); raw[16:24]=struct.pack('>II',2**20,2**20)
    bad=dict(anchor,png=base64.b64encode(raw).decode())
    monkeypatch.setattr(cv2,'imdecode',lambda *a:pytest.fail('Oversized headers must be rejected before codec allocation'))
    with pytest.raises(ValueError): anchors.validate(bad,12)


def test_static_reference_cache_is_bounded_and_strength_zero_is_identity(scene):
    project,cup,_,rendered=scene
    anchor=anchors.capture(project,cup['object_id'],0,rendered)
    renderer=anchors.AnchorRenderer(max_bytes=1)
    crop=torch.full((3,20,20),200.)
    renderer.apply(anchor,crop,torch.ones(1,20,20),(0,0,20,20),(0,0,20,20))
    assert not renderer.cache and renderer.bytes==0
    assert renderer.apply(dict(anchor,strength=0),crop,torch.ones(1,20,20),(0,0,20,20),(0,0,20,20)) is crop


def test_temporal_checkpoint_keeps_anchor_final_pixels_and_exact_continuation(scene):
    from kukkiri.temporal import TemporalStabilizer
    project,cup,_,rendered=scene
    anchor=anchors.capture(project,cup['object_id'],0,rendered,strength=1.)
    reference=anchors.AnchorRenderer()
    rect=(8,8,48,48); alpha=torch.ones(1,40,40); crop=torch.full((3,40,40),220.)
    finalize=lambda value:reference.apply(anchor,value,alpha,rect,rect)
    temporal=TemporalStabilizer(.9)
    temporal.begin_frame(0,np.full_like(rendered,20))
    temporal.apply_object(('cup',0),crop,alpha,rect,rect,30)
    temporal.begin_frame(1,np.full_like(rendered,20))
    result=temporal.apply_object(('cup',0),crop,alpha,rect,rect,30,finalize=finalize)
    expected=torch.from_numpy(rendered[8:48,8:48].copy()).permute(2,0,1).float()
    torch.testing.assert_close(result,expected)
    resumed=TemporalStabilizer(.9).load_state(temporal.export_state())
    for stabilizer in (temporal,resumed): stabilizer.begin_frame(2,np.full_like(rendered,20))
    first=temporal.apply_object(('cup',0),crop,alpha,rect,rect,30,finalize=finalize)
    second=resumed.apply_object(('cup',0),crop,alpha,rect,rect,30,finalize=finalize)
    torch.testing.assert_close(first,second,rtol=0,atol=0)
