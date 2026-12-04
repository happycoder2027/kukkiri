import logging

from kukkiri import reuse


def test_percent_is_weighted_by_clip_length_including_checkpoint_results(caplog):
    stats=reuse.empty()
    reuse.record(stats,range(96),'cache')
    reuse.record(stats,range(24),'generated')
    reuse.record(stats,range(120),'checkpoint')
    assert reuse.percentages(stats)=={'reused':90.,'cache':40.,'checkpoint':50.}
    with caplog.at_level(logging.WARNING): reuse.log_summary(logging.getLogger('generated-test'),stats)
    assert 'AI result reuse: 90.0%' in caplog.text
    assert 'cache 40.0%; checkpoints 50.0%' in caplog.text


def test_aggregate_split_parts_uses_frame_totals_and_keeps_missing_measurements_unknown():
    cached=reuse.empty(); reuse.record(cached,range(96),'cache')
    fresh=reuse.empty(); reuse.record(fresh,range(24),'generated')
    assert reuse.percentages(reuse.combine([cached,fresh]))['reused']==80.
    assert reuse.combine([cached,None]) is None
    assert reuse.percentages(reuse.empty()) is None
    previously_generated=reuse.empty(); reuse.record(previously_generated,range(96),'generated')
    resumed=reuse.combine([reuse.from_checkpoint(previously_generated),fresh])
    assert reuse.percentages(resumed)=={'reused':80.,'cache':0.,'checkpoint':80.}
    assert reuse.from_checkpoint(None) is None
