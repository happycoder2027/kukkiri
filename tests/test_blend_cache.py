import numpy as np
import torch

from kukkiri import streaming
from kukkiri.tracker import Track


def test_blend_cache_reuses_identical_masks_and_invalidates_on_every_input_change(monkeypatch):
    track = Track(0)
    original = np.zeros((40,60),bool)
    original[10:30,15:40] = True
    track.masks = {0:original.copy(),1:original.copy()}
    rect,hw = (0,0,60,40),(40,60)
    calls=[]
    blend=streaming.blend_mask
    def counted(*a,**kw):
        calls.append(1)
        return blend(*a,**kw)
    monkeypatch.setattr(streaming,"blend_mask",counted)
    first=streaming._blend_alpha(track,0,rect,hw,"cpu")
    second=streaming._blend_alpha(track,1,rect,hw,"cpu")
    assert first is second and len(calls)==1
    # The source array can be edited in place; cached snapshots must notice.
    track.masks[1][4:6,4:6]=True
    changed=streaming._blend_alpha(track,1,rect,hw,"cpu")
    expected=torch.from_numpy(blend(track.masks[1],rect,hw,0)).permute(2,0,1)
    torch.testing.assert_close(changed,expected,rtol=0,atol=0)
    assert len(calls)==2
    track.erase_masks[1]=np.zeros_like(original)
    track.erase_masks[1][20,20]=True
    erased=streaming._blend_alpha(track,1,rect,hw,"cpu")
    assert erased[0,20,20]==0 and len(calls)==3
    track.mask_padding=4
    streaming._blend_alpha(track,1,rect,hw,"cpu")
    assert len(calls)==4
    streaming._blend_alpha(track,1,(1,1,59,39),hw,"cpu")
    assert len(calls)==5
