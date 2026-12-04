"""Profiling exports metadata only, using synthetic telemetry, never real chats."""
import importlib.util
import json
from pathlib import Path


spec=importlib.util.spec_from_file_location('agent_profile',Path(__file__).resolve().parents[1]/'scripts/profile_agent.py')
profile=importlib.util.module_from_spec(spec);spec.loader.exec_module(profile)


def event(kind,**payload): return {'type':'event_msg','timestamp':'2026-12-04T00:00:00Z','payload':dict(type=kind,turn_id='turn-a',**payload)}


def item(kind,identifier,first,last,**fields):
    return event('item_completed',started_at_ms=first,completed_at_ms=last,item=dict(type=kind,id=identifier,**fields))


def usage(response,**values):
    return {'type':'token_usage_record','payload':{'turn_id':'turn-a','response_id':response,'usage':values}}


def test_reasoning_and_parallel_commands_use_distinct_times_and_deduplicate_updates():
    events=[event('task_started'),item('Reasoning','r',0,1000,raw_content=['PRIVATE REASONING']),
        item('Reasoning','s',500,2000,summary_text=['PRIVATE SUMMARY']),
        item('CommandExecution','c',1000,2000,command=['test'],duration={'secs':1,'nanos':0},status='InProgress'),
        item('CommandExecution','c',1000,4000,command=['test'],duration={'secs':3,'nanos':0},exit_code=0,status='Completed'),
        item('CommandExecution','d',2000,5000,command=['test2'],duration={'secs':3,'nanos':0},exit_code=1,status='Completed'),
        event('task_complete',duration_ms=6000,time_to_first_token_ms=100)]
    turn=profile.summarize(events)[0]
    assert turn['wall_s']==6 and turn['reasoning_item_wall_s']==2
    assert turn['command_count']==2 and turn['command_duration_sum_s']==6 and turn['command_span_union_s']==4
    assert 'PRIVATE' not in json.dumps(turn)


def test_token_records_are_deduplicated_and_missing_fields_are_not_invented():
    row=usage('response',input_tokens=100,cached_input_tokens=90,output_tokens=20,reasoning_output_tokens=12,total_tokens=120)
    turn=profile.summarize([event('task_started'),row,row])[0]
    assert turn['model_request_count']==1 and turn['usage']['input_tokens']==100
    assert turn['usage']['uncached_input_tokens']==10 and turn['usage']['output_tokens']==20
    assert turn['usage']['cache_write_input_tokens'] is None
    empty=profile.summarize([event('task_started')])[0]
    assert empty['usage'] is None and empty['reasoning_item_wall_s'] is None


def test_export_never_includes_reasoning_outputs_or_credentials(tmp_path):
    events=[event('task_started'),item('Reasoning','r',0,10,raw_content=['PRIVATE THOUGHT']),
        item('CommandExecution','c',10,20,command=['program','--password','private-value','api_key=secret-value'],
             cwd='generated',exit_code=0,aggregated_output='PRIVATE OUTPUT'),
        event('task_complete',duration_ms=20)]
    source=tmp_path/'generated.jsonl';source.write_text('\n'.join(json.dumps(e) for e in events)+'\n{partial',encoding='utf-8')
    target=tmp_path/'report';report=profile.export(source,target)
    serialized='\n'.join(p.read_text(encoding='utf-8-sig') for p in target.iterdir())
    assert all(value not in serialized for value in ('PRIVATE','private-value','secret-value'))
    assert (target/'commands.csv').exists() and report['turns'][0]['status']=='completed'


def test_turn_snapshot_is_authoritative_instead_of_double_counting_requests():
    row=usage('r',input_tokens=100,output_tokens=10)
    row['payload']['turn_token_usage']={'input_tokens':110,'cached_input_tokens':100,'output_tokens':12,'reasoning_output_tokens':7}
    turn=profile.summarize([event('task_started'),row])[0]
    assert turn['usage']['input_tokens']==110 and turn['usage']['output_tokens']==12
    assert turn['usage']['uncached_input_tokens']==10


def test_request_timing_is_explicitly_attributed_in_event_order():
    rows=[event('task_started'),item('Reasoning','first',0,1000),usage('one',output_tokens=10),
          item('Reasoning','second',2000,4000),usage('two',output_tokens=20)]
    turn=profile.summarize(rows)[0]
    assert [r['reasoning_item_wall_s'] for r in turn['requests']]==[1,2]
    assert [r['reasoning_item_ids'] for r in turn['requests']]==[['first'],['second']]
    assert all('log order' in r['timing_attribution'] for r in turn['requests'])


def test_feature_index_includes_only_feature_reports(tmp_path):
    events=[event('task_started'),item('Reasoning','r',0,10),event('task_complete',duration_ms=30)]
    source=tmp_path/'generated.jsonl';source.write_text('\n'.join(json.dumps(e) for e in events),encoding='utf-8')
    root=tmp_path/'profiles'
    profile.export(source,root/'feature',start_turn='turn-a',label='generated feature')
    profile.export(source,root/'example',label='example only')
    profile.write_index(root)
    text=(root/'features.csv').read_text(encoding='utf-8-sig')
    assert 'generated feature' in text and 'example only' not in text


def test_rollout_lookup_matches_only_requested_session(tmp_path,monkeypatch):
    monkeypatch.setenv('CODEX_HOME',str(tmp_path))
    target='12345678-1234-1234-1234-123456789abc'
    folder=tmp_path/'sessions/2026';folder.mkdir(parents=True)
    expected=folder/f'rollout-{target}.jsonl';expected.write_text('generated metadata')
    (folder/'rollout-other-chat.jsonl').write_bytes(b'not readable UTF8\xff')
    assert profile.current_rollout(target)==expected
