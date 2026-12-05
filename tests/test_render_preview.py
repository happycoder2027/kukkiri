"""Final-frame cache tests use generated arrays and metadata, no user media."""
import copy
import json
import struct

import cv2
import numpy as np
import pytest

from kukkiri import render_preview as previews,mask_review as masks,mask_objects as objects,appearance_anchor


@pytest.fixture
def scene(tmp_path):
    source=tmp_path/'generated-source.mp4'; source.write_bytes(b'generated source metadata')
    project=masks.new_project(source,96,64,30.,100)
    ordinary=masks.add_region(project,0,[[.1,.2],[.5,.2],[.5,.7],[.1,.7]],0,99)
    objects.create(project,'Cup',0,100,[ordinary['id']])
    # Smooth generated pixels with mild noise: previews are lossy JPEG.
    y,x=np.mgrid[:64,:96]
    image=np.dstack([x*2,y*3,x+y]).astype(np.uint8)
    image=np.clip(image+np.random.default_rng(42).integers(-4,5,image.shape),0,255).astype(np.uint8)
    return source,project,image


def test_atomic_live_partial_preview_sampling_and_complete(scene):
    source,project,image=scene
    writer=previews.PreviewWriter(source,project,fps=15.,step=2,offset=30)
    assert not previews.runs(source)
    writer.put(0,image); writer.put(1,image+1); writer.finish(complete=True)
    run=previews.runs(source)[0]
    assert run['complete'] and run['latest']==1
    assert previews.read_frame(source,run,29) is None
    assert previews.read_frame(source,run,34) is None
    restored,represented=previews.read_frame(source,run,33)
    assert represented==32
    assert restored.shape==image.shape and np.abs(restored.astype(int)-(image+1)).mean()<3
    owner=next(r for r in project['regions'] if r.get('object_track'))
    metadata=previews.read_ownership(source,run,32,owner['object_id'])
    assert metadata is not None
    # Changing current masks cannot contaminate an anchor made from older output.
    changed=copy.deepcopy(project); changed['regions']=[]
    anchor=appearance_anchor.capture(changed,owner['object_id'],32,restored,ownership=metadata)
    assert appearance_anchor._pixels(anchor)[...,3].any()


def test_realistic_preview_mask_dimensions_allow_anchor_capture(scene):
    source,project,_=scene
    image=np.full((720,1280,3),100,np.uint8)
    writer=previews.PreviewWriter(source,project,fps=30.,step=1)
    writer.put(0,image); writer.finish()
    run=previews.runs(source)[0]
    owner=next(r for r in project['regions'] if r.get('object_track'))
    ownership=previews.read_ownership(source,run,0,owner['object_id'])
    assert ownership is not None and max(ownership['mask']['shape'])>256
    anchor=appearance_anchor.capture(project,owner['object_id'],0,image,ownership=ownership)
    assert appearance_anchor._pixels(anchor).shape[2]==4


def test_eviction_does_not_touch_ai_cache_or_embedded_anchor(scene):
    source,project,image=scene
    root=previews.folder(source); root.parent.mkdir(parents=True)
    ai=root.parent/'kukkiri-v1-untouched.kclip'; ai.write_bytes(b'AI cache')
    anchor=appearance_anchor.capture(project,objects.objects(project).popitem()[0],0,image)
    writer=previews.PreviewWriter(source,project,fps=30.,step=1,max_bytes=1)
    writer.put(0,image); writer.finish()
    run=previews.runs(source)[0]
    assert run['evicted'] and previews.read_frame(source,run,0) is None
    assert not list(writer.directory.glob('frame-*.json'))
    assert ai.read_bytes()==b'AI cache' and appearance_anchor._pixels(anchor).size>0


def test_different_snapshots_source_changes_and_corrupt_headers(scene):
    source,project,image=scene
    writer=previews.PreviewWriter(source,project,fps=30.,step=1)
    writer.put(0,image); writer.finish()
    run=previews.runs(source)[0]
    path=writer.directory/'frame-0000000000.jpg'
    good=path.read_bytes(); assert good[:2]==b'\xff\xd8'
    sof=good.index(b'\xff\xc0')
    raw=bytearray(good); raw[sof+5:sof+9]=struct.pack('>HH',65000,65000); path.write_bytes(raw)
    assert previews.read_frame(source,run,0) is None  # Rejected before decoding.
    path.write_bytes(b'\xff\xd8\xff\xd9'); assert previews.read_frame(source,run,0) is None
    path.write_bytes(b'not a jpeg'); assert previews.read_frame(source,run,0) is None
    source.write_bytes(b'different generated source')
    assert not previews.runs(source)


def test_png_frames_from_earlier_runs_still_read_and_prune(scene):
    source,project,image=scene
    writer=previews.PreviewWriter(source,project,fps=30.,step=1)
    writer.put(0,image); writer.finish()
    run=previews.runs(source)[0]
    jpeg=writer.directory/'frame-0000000000.jpg'; jpeg.unlink()
    png=jpeg.with_suffix('.png'); png.write_bytes(cv2.imencode('.png',image)[1].tobytes())
    restored,represented=previews.read_frame(source,run,0)
    assert represented==0; np.testing.assert_array_equal(restored,image)
    raw=bytearray(png.read_bytes()); raw[16:24]=struct.pack('>II',2**20,2**20); png.write_bytes(raw)
    assert previews.read_frame(source,run,0) is None
    later=previews.PreviewWriter(source,project,fps=30.,step=1,max_bytes=1)
    later.put(0,image); later.finish()
    assert not png.exists() and not png.with_suffix('.json').exists()


def test_preview_failure_is_optional_and_leaves_render_usable(scene,monkeypatch):
    source,project,image=scene
    writer=previews.PreviewWriter(source,project,fps=30.,step=1)
    monkeypatch.setattr(previews,'_atomic',lambda *a:(_ for _ in ()).throw(OSError('generated full disk')))
    writer.put(0,image); writer.finish(complete=True)
    assert writer.disabled and writer.closed


def test_metadata_replacement_succeeds_while_reader_handle_remains_open(scene):
    # The writer waits for a live index reader to close before replacing it.
    from concurrent.futures import ThreadPoolExecutor
    source,project,image=scene
    writer=previews.PreviewWriter(source,project,fps=30.,step=1)
    writer.put(0,image); writer.pending.popleft().result()
    with ThreadPoolExecutor(1) as pool:
        with previews._open_read(writer.directory/'run.json') as reader:
            assert json.load(reader)['latest']==0
            writer.put(1,image+1)
            finishing=pool.submit(writer.finish,complete=True)
        finishing.result(timeout=5)
    assert not writer.disabled
    run=previews.runs(source)[0]
    assert run['complete'] and run['latest']==1
    assert np.abs(previews.read_frame(source,run,1)[0].astype(int)-(image+1)).mean()<3


def test_transient_windows_access_denial_does_not_disable_preview(scene,monkeypatch):
    source,project,image=scene
    replace=previews.os.replace; denied=[]
    def busy_once(src,dst):
        if dst.name=='run.json' and not denied:
            denied.append(True)
            raise PermissionError('generated sharing violation')
        return replace(src,dst)
    monkeypatch.setattr(previews.os,'replace',busy_once)
    writer=previews.PreviewWriter(source,project,fps=30.,step=1)
    for fi in range(3): writer.put(fi,image+fi)
    writer.finish(complete=True)
    assert denied and not writer.disabled and previews.runs(source)[0]['latest']==2
    assert not list(writer.directory.glob('*.tmp'))


def test_display_names_do_not_change_render_snapshot_digest(scene):
    _,project,_=scene
    changed=copy.deepcopy(project)
    for region in changed['regions']:
        if region.get('object_track'): region['object_name']='New name'; region['object_color']=[1,2,3]
    assert previews.mask_digest(changed)==previews.mask_digest(project)
    changed['cuts']=[5]
    assert previews.mask_digest(changed)!=previews.mask_digest(project)


@pytest.mark.parametrize('bad',[[],{'updated':'bad'},{'first':'bad'},{'mask_digest':None}])
def test_malformed_metadata_cannot_break_preview_selection(scene,bad):
    source,project,image=scene
    writer=previews.PreviewWriter(source,project,fps=30.,step=1)
    writer.put(0,image); writer.finish()
    data=[] if isinstance(bad,list) else dict(writer.data,**bad)
    (writer.directory/'run.json').write_text(json.dumps(data),encoding='utf-8')
    assert previews.runs(source)==[]
