"""Motion key workflow uses generated shapes and small CPU-only clips."""
import copy

import cv2
import numpy as np
import pytest

from kukkiri import mask_motion as motion,mask_objects as objects,mask_review as masks


def keyed_shape():
    first=np.ones((40,40),bool)
    last=first.copy(); last[:20,:20]=False
    region={'id':'generated','enabled':True,'label':'manual','start':0,'end':10,'samples':{},'keyframes':[]}
    motion.set_key(region,0,{'box':[.2,.2,.7,.7],'mask':masks.pack_mask(first)})
    motion.set_key(region,10,{'box':[.2,.2,.7,.7],'mask':masks.pack_mask(last)})
    return region,first,last


def test_different_endpoint_silhouettes_morph_instead_of_holding_left_shape():
    region,first,last=keyed_shape()
    frames=[motion.detection(region,frame,(80,80)).mask for frame in (0,3,7,10)]
    np.testing.assert_array_equal(frames[0][16:56,16:56],first)
    np.testing.assert_array_equal(frames[-1][16:56,16:56],last)
    assert frames[0].sum()>frames[1].sum()>frames[2].sum()>frames[3].sum()
    assert not np.array_equal(frames[1],frames[0]) and not np.array_equal(frames[2],frames[3])


def test_intermediate_key_captures_visible_shape_and_its_edit_updates_both_sides():
    region,_,_=keyed_shape()
    visible=motion.detection(region,5,(80,80)).mask.copy()
    before_left=motion.detection(region,4,(80,80)).mask.copy()
    before_right=motion.detection(region,6,(80,80)).mask.copy()
    endpoints=[motion.detection(region,f,(80,80)).mask.copy() for f in (0,10)]
    motion.add(region,5,(80,80))
    np.testing.assert_array_equal(motion.detection(region,5,(80,80)).mask,visible)
    edited=visible.copy(); edited[35:48,35:48]=False
    motion.set_mask(region,5,edited,(80,80))
    assert not np.array_equal(motion.detection(region,4,(80,80)).mask,before_left)
    assert not np.array_equal(motion.detection(region,6,(80,80)).mask,before_right)
    for frame,expected in zip((0,10),endpoints): np.testing.assert_array_equal(motion.detection(region,frame,(80,80)).mask,expected)


def test_same_object_animation_replaces_old_fragments_only_inside_its_span(tmp_path):
    source=tmp_path/'generated-metadata.mp4'; source.write_bytes(b'Generated identity only')
    project=masks.new_project(source,96,64,6.,12)
    original=masks.add_region(project,0,[[.1,.2],[.3,.2],[.3,.6],[.1,.6]],0,11)
    obj=objects.create(project,'A',0,12,[original['id']])
    project['regions'].remove(original)
    stale=copy.deepcopy(obj); stale['id']='generated-stale-part'
    stale['keyframes']=[{'frame':0,'points':[[.65,.2],[.8,.2],[.8,.6],[.65,.6]]}]
    project['regions'].append(stale)
    other=objects.create(project,'B',0,12)
    other['start']=0; other['end']=11
    other['keyframes']=[{'frame':0,'points':[[.85,.2],[.95,.2],[.95,.6],[.85,.6]]}]
    before=copy.deepcopy(stale); other_before=copy.deepcopy(other)
    motion.add(obj,2,(64,96)); motion.add(obj,8,(64,96))
    def object_mask(frame,oid):
        return next(d.mask for _,d,r in objects.frame_detections(project,frame,(64,96)) if r and r['object_id']==oid)
    assert object_mask(1,obj['object_id'])[20,70]
    assert not object_mask(5,obj['object_id'])[20,70]
    assert object_mask(9,obj['object_id'])[20,70]
    assert object_mask(5,other['object_id'])[20,88]
    assert stale==before and other==other_before
    obj['hidden_ranges']=[[4,6]]
    assert not any(r and r['object_id']==obj['object_id'] for _,_,r in objects.frame_detections(project,5,(64,96)))


@pytest.fixture
def dialog(tmp_path,monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM','offscreen')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','-1')
    from PySide6.QtCore import QCoreApplication,QEvent
    from PySide6.QtWidgets import QApplication
    from kukkiri import health
    from kukkiri.i18n import language,set_language
    from kukkiri.mask_editor import MaskReviewDialog
    app=QApplication.instance() or QApplication([])
    old_language=language(); set_language('en')
    monkeypatch.setattr(health,'log_dir',lambda:tmp_path/'logs')
    source=tmp_path/'generated-motion.mp4'
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),6,(96,64))
    assert writer.isOpened()
    for frame in range(12): writer.write(np.full((64,96,3),40+frame,np.uint8))
    writer.release()
    project=masks.new_project(source,96,64,6.,12)
    original=masks.add_region(project,0,[[.15,.2],[.55,.2],[.55,.7],[.15,.7]],0,11)
    obj=objects.create(project,'A',0,12,[original['id']])
    project['regions'].remove(original)
    other=objects.create(project,'B',0,12)
    other['start']=0; other['end']=11
    other['keyframes']=[{'frame':0,'points':[[.7,.2],[.9,.2],[.9,.7],[.7,.7]]}]
    path=tmp_path/'generated-masks.json'; masks.save(project,path)
    d=MaskReviewDialog(None,source,project_path=path,can_detect=False)
    d.show(); app.processEvents(); d._select_id(obj['id'])
    yield d
    d.dirty=False; d.reject(); d.deleteLater()
    QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)
    set_language(old_language)


def test_explicit_start_later_key_and_intermediate_navigation_are_visible_and_same_object(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    dialog.timeline.setValue(3)
    dialog.motion_start.click()
    region=dialog._region(); identity=region['id']; oid=region['object_id']
    assert set(region['motion_keys'])=={'3'}  # Do not seed departure frame 0.
    assert '3' in dialog.motion_info.text() and not dialog.motion_start.isEnabled()
    dialog.timeline.setValue(8); QTest.keyClick(dialog.canvas,Qt.Key.Key_K)
    region=dialog._region()
    assert region['id']==identity and region['object_id']==oid and set(region['motion_keys'])=={'3','8'}
    assert dialog.motion_key_choices.count()==2 and dialog.motion_key_choices.itemData(0)==3
    assert 'start 3' in dialog.motion_info.text() and 'end 8' in dialog.motion_info.text()
    dialog.timeline.setValue(5)
    assert 'Generated between 3 and 8' in dialog.motion_info.text()
    QTest.keyClick(dialog.canvas,Qt.Key.Key_K)
    assert set(dialog._region()['motion_keys'])=={'3','5','8'}
    assert 'intermediate key' in dialog.motion_info.text()
    dialog.motion_previous.click(); assert dialog.fi==3
    dialog.motion_next.click(); assert dialog.fi==5
    dialog.motion_next.click(); assert dialog.fi==8
    assert 'end key' in dialog.motion_info.text()
    dialog._save()
    restored=masks.load(dialog.project_path,dialog.src)
    assert set(next(r for r in restored['regions'] if r['id']==identity)['motion_keys'])=={'3','5','8'}


def test_k_stays_with_existing_animation_after_selecting_another_same_object_fragment(dialog):
    dialog.motion_start.click()
    target=dialog._region(); identity=target['id']
    fragment=copy.deepcopy(target); fragment['id']='generated-other-fragment'; fragment.pop('motion_keys')
    fragment.pop('motion_original_range',None); fragment['start']=6; fragment['end']=11
    dialog.project['regions'].append(fragment)
    before=copy.deepcopy(fragment)
    dialog._list(); dialog.timeline.setValue(8); dialog._select_id(fragment['id'])
    dialog.motion_add.click()
    assert dialog.current_id==identity and set(dialog._region()['motion_keys'])=={'0','8'}
    assert fragment==before and 'motion_keys' not in fragment


def test_morph_field_cache_is_bounded_and_invalidates_changed_endpoint_data(monkeypatch):
    motion._FIELDS.clear()
    monkeypatch.setattr(motion,'_FIELD_BYTES',5000)
    region,_,_=keyed_shape()
    before=motion.detection(region,5,(80,80)).mask.copy()
    changed=np.ones((40,40),bool); changed[20:,:20]=False
    motion.set_key(region,10,{'box':[.2,.2,.7,.7],'mask':masks.pack_mask(changed)})
    after=motion.detection(region,5,(80,80)).mask
    assert not np.array_equal(before,after)
    assert sum(field.nbytes for field in motion._FIELDS.values())<=5000
