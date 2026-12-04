"""Read-only Codex telemetry export. Never exports reasoning text or tool output."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime,timezone
import json
import hashlib
import os
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
REPORTS=ROOT/'.devdeps/agent-profile'
TOKEN_KEYS=('input_tokens','cached_input_tokens','cache_write_input_tokens','output_tokens','reasoning_output_tokens','total_tokens')


def timestamp_ms(value):
    if not isinstance(value,str): return None
    try: return datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()*1000
    except ValueError: return None


def union_seconds(spans):
    end=None;total=0.
    for first,last in sorted((a,b) for a,b in spans if a is not None and b is not None and b>=a):
        total+=max(0,last-max(first,end if end is not None else first));end=max(last,end or last)
    return total/1000


def redact(value):
    text=str(value)
    text=re.sub(r'\bsk-[A-Za-z0-9_-]{16,}', '[REDACTED]',text)
    text=re.sub(r'(?i)\bBearer\s+[A-Za-z0-9._~+/-]{12,}', 'Bearer [REDACTED]',text)
    return re.sub(r'''(?ix)((?:api[_-]?key|access[_-]?token|password|passwd|secret)\s*["']?\s*[:=]\s*["']?)([^\s"';,]+)''',r'\1[REDACTED]',text)


def redact_argv(command):
    values=command if isinstance(command,list) else [command]
    result=[];sensitive=False
    for value in values:
        result.append('[REDACTED]' if sensitive else redact(value))
        sensitive=bool(re.fullmatch(r'(?i)--?(?:api[-_]?key|access[-_]?token|token|password|passwd|secret)',str(value)))
    return result


def read_events(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            try: event=json.loads(line)
            except ValueError: continue  # A live append can end with a partial line.
            if isinstance(event,dict): yield event


def summarize(events):
    turns={};order=[]
    def turn(tid):
        if tid not in turns:
            order.append(tid);turns[tid]={'turn_id':tid,'started_ms':None,'completed_ms':None,'status':'in_progress',
                'reported_duration_s':None,'time_to_first_token_s':None,'items':{},'requests':{},'token_snapshot':None,'assigned_reasoning':set()}
        return turns[tid]
    for event in events:
        payload=event.get('payload',{})
        if not isinstance(payload,dict): continue
        tid=payload.get('turn_id')
        if not tid: continue
        kind=payload.get('type');record=turn(tid)
        if event.get('type')=='event_msg' and kind=='task_started':
            record['started_ms']=timestamp_ms(event.get('timestamp'))
        elif event.get('type')=='event_msg' and kind=='task_complete':
            record['completed_ms']=timestamp_ms(event.get('timestamp'));record['status']='completed'
            if payload.get('duration_ms') is not None: record['reported_duration_s']=payload['duration_ms']/1000
            if payload.get('time_to_first_token_ms') is not None: record['time_to_first_token_s']=payload['time_to_first_token_ms']/1000
        elif event.get('type')=='token_usage_record':
            response=payload.get('response_id')
            if response:
                usage=payload.get('usage',{})
                if response not in record['requests']:
                    reasoning=[i for i in record['items'].values() if i['type']=='Reasoning' and i['id'] not in record['assigned_reasoning']]
                    record['assigned_reasoning'].update(i['id'] for i in reasoning)
                    record['requests'][response]={'response_id':response,'reasoning_item_ids':[i['id'] for i in reasoning],
                        'reasoning_item_wall_s':union_seconds([(i['started_ms'],i['completed_ms']) for i in reasoning]) if reasoning else None,
                        'timing_attribution':'preceding same-turn reasoning items in log order; not a provider compute timer'}
                record['requests'][response].update(timestamp=event.get('timestamp'),usage={key:usage.get(key) for key in TOKEN_KEYS})
            if isinstance(payload.get('turn_token_usage'),dict):
                record['token_snapshot']={key:payload['turn_token_usage'].get(key) for key in TOKEN_KEYS}
        elif event.get('type')=='event_msg' and kind=='item_completed':
            item=payload.get('item',{});item_id=item.get('id')
            if not item_id: continue
            # Strict allowlist: no message text, reasoning, patch bodies or outputs.
            safe={'id':item_id,'type':item.get('type'),'started_ms':payload.get('started_at_ms'),
                  'completed_ms':payload.get('completed_at_ms'),'status':item.get('status')}
            duration=item.get('duration')
            if isinstance(duration,dict): safe['duration_s']=duration.get('secs',0)+duration.get('nanos',0)/1e9
            else:
                a,b=safe['started_ms'],safe['completed_ms']
                safe['duration_s']=(b-a)/1000 if a is not None and b is not None else None
            if item.get('type')=='CommandExecution':
                command=item.get('command',[])
                safe.update(argv=redact_argv(command),
                            cwd=item.get('cwd'),exit_code=item.get('exit_code'))
            elif item.get('type')=='McpToolCall': safe.update(server=item.get('server'),tool=item.get('tool'))
            record['items'][item_id]=safe  # Later snapshots update long-running commands.
    now=datetime.now(timezone.utc).timestamp()*1000
    result=[]
    for tid in order:
        source=turns[tid];items=list(source.pop('items').values());requests=list(source.pop('requests').values())
        source.pop('assigned_reasoning')
        snapshot=source.pop('token_snapshot')
        usage=snapshot
        if usage is None and requests:
            usage={key:sum(r['usage'][key] for r in requests) if all(r['usage'][key] is not None for r in requests) else None for key in TOKEN_KEYS}
        if usage is not None:
            a,b=usage.get('input_tokens'),usage.get('cached_input_tokens')
            usage['uncached_input_tokens']=max(0,a-b) if a is not None and b is not None else None
        def spans(kind): return [(i['started_ms'],i['completed_ms']) for i in items if i['type']==kind]
        commands=[i for i in items if i['type']=='CommandExecution']
        wall=source['reported_duration_s']
        if wall is None and source['started_ms'] is not None: wall=((source['completed_ms'] or now)-source['started_ms'])/1000
        result.append(dict(source,wall_s=wall,usage=usage,model_request_count=len(requests),requests=requests,items=items,
            reasoning_item_wall_s=union_seconds(spans('Reasoning')) if any(a is not None and b is not None for a,b in spans('Reasoning')) else None,
            command_span_union_s=union_seconds(spans('CommandExecution')),
            command_duration_sum_s=sum(c['duration_s'] for c in commands if c['duration_s'] is not None),
            command_count=len(commands),file_change_count=sum(i['type']=='FileChange' for i in items)))
    return result


def current_rollout(session_id=None):
    session_id=session_id or os.environ.get('CODEX_THREAD_ID') or os.environ.get('CODEX_SESSION_ID')
    if not session_id or not re.fullmatch(r'[0-9a-fA-F-]{36}',session_id):
        raise ValueError('Provide --session with the current Codex thread UUID')
    home=Path(os.environ.get('CODEX_HOME',str(Path.home()/'.codex')))
    matches=list((home/'sessions').rglob(f'*{session_id}.jsonl'))
    if len(matches)!=1: raise ValueError('Could not uniquely locate this thread\'s rollout; provide --rollout explicitly')
    return matches[0]


def export(path,folder,*,last=None,start_turn=None,end_turn=None,label='Agent profile'):
    turns=summarize(read_events(path))
    if start_turn:
        ids=[t['turn_id'] for t in turns]
        if start_turn not in ids: raise ValueError('Profile start turn is not in this rollout')
        turns=turns[ids.index(start_turn):]
    if end_turn:
        ids=[t['turn_id'] for t in turns]
        if end_turn in ids: turns=turns[:ids.index(end_turn)+1]
    if last: turns=turns[-last:]
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    report={'label':label,'feature_profile':bool(start_turn),'generated_utc':datetime.now(timezone.utc).isoformat(),'source':str(path),'turns':turns,
        'definitions':{'turn':'One Codex prompt-processing turn; model requests are counted separately.',
            'reasoning_item_wall_s':'Union of recorded Reasoning item spans, not pure model compute time.',
            'tokens':'Recorded usage; cached input is a subset of input, reasoning is a subset of output. Missing telemetry is null.',
            'overlap':'Command duration sums can overlap each other and reasoning; do not add them to wall time.',
            'privacy':'No reasoning text, message content, command output or patches exported. Known credential patterns redacted.',
            'live':'An in-progress turn is a snapshot. Refresh after completion to include the final response and usage.'}}
    (folder/'profile.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with (folder/'commands.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['turn_id','item_id','started_ms','completed_ms','duration_s','status','exit_code','cwd','command'])
        for turn in turns:
            for command in turn['items']:
                if command['type']=='CommandExecution':
                    writer.writerow([turn['turn_id'],command['id'],command['started_ms'],command['completed_ms'],command['duration_s'],
                        command['status'],command['exit_code'],command['cwd'],' '.join(command['argv'])])
    with (folder/'requests.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['turn_id','response_id','timestamp','reasoning_item_wall_s',*TOKEN_KEYS])
        for turn in turns:
            for request in turn['requests']:
                writer.writerow([turn['turn_id'],request['response_id'],request['timestamp'],request['reasoning_item_wall_s'],
                                 *(request['usage'].get(key) for key in TOKEN_KEYS)])
    lines=[f'# {label}','','| Turn | 状态 | 总耗时 s | 记录的推理时段 s | 命令耗时合计 s | 命令数 | 模型请求数 | 输入 token | 缓存输入 | 输出 | 推理 token |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    def number(value): return '不可用' if value is None else f'{value:.2f}' if isinstance(value,float) else str(value)
    for turn in turns:
        usage=turn['usage'] or {}
        values=[turn['turn_id'],turn['status'],turn['wall_s'],turn['reasoning_item_wall_s'],turn['command_duration_sum_s'],turn['command_count'],turn['model_request_count'],
                usage.get('input_tokens'),usage.get('cached_input_tokens'),usage.get('output_tokens'),usage.get('reasoning_output_tokens')]
        lines.append('| '+' | '.join(number(v) for v in values)+' |')
    lines+=['','完整命令、起止时间、退出码见 [commands.csv](commands.csv)；逐次模型请求见 [requests.csv](requests.csv)；详细工具时段见 [profile.json](profile.json)。',
            '','推理时段来自客户端 item 起止记录，并非模型底层纯计算时间。并行命令会重叠，也可能和推理重叠，不能把各列相加。',
            '缓存输入包含在输入 token 中，推理 token 包含在输出 token 中，不能重复相加。进行中的轮次需结束后刷新。',
            '逐次模型请求的推理时段按同轮日志事件顺序归属，不是服务端提供的独立推理计时；交互轮汇总直接使用该轮所有已记录时段。',
            '','未导出思考正文、聊天正文、命令输出或补丁；报告仅保存在本地，未纳入 Git。']
    (folder/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return report


def write_index(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with (root/'features.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['feature','status','turns','turn_wall_sum_s','reasoning_item_wall_s','command_duration_sum_s','commands','model_requests',
                         'input_tokens','cached_input_tokens','output_tokens','reasoning_output_tokens','report'])
        for path in sorted(root.glob('*/profile.json')):
            report=json.loads(path.read_text(encoding='utf-8'))
            if not report.get('feature_profile'): continue
            turns=report['turns']
            def total(key,token=False):
                values=[(t.get('usage') or {}).get(key) if token else t.get(key) for t in turns]
                return sum(values) if values and all(v is not None for v in values) else None
            writer.writerow([report['label'],'completed' if all(t['status']=='completed' for t in turns) else 'snapshot',len(turns),
                total('wall_s'),total('reasoning_item_wall_s'),total('command_duration_sum_s'),total('command_count'),total('model_request_count'),
                total('input_tokens',True),total('cached_input_tokens',True),total('output_tokens',True),total('reasoning_output_tokens',True),str(path.with_name('summary.md'))])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('start','report'))
    parser.add_argument('--session');parser.add_argument('--rollout',type=Path)
    parser.add_argument('--label',default='Feature development');parser.add_argument('--output',type=Path)
    parser.add_argument('--last',type=int);parser.add_argument('--finish',action='store_true')
    args=parser.parse_args()
    if args.last is not None and args.last<1: parser.error('--last must be positive')
    session_key=args.session or os.environ.get('CODEX_THREAD_ID') or os.environ.get('CODEX_SESSION_ID')
    if args.rollout:
        found=re.findall(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}',args.rollout.stem)
        session_key=found[-1] if found else hashlib.sha256(str(args.rollout.resolve()).encode()).hexdigest()[:16]
    if not session_key or not re.fullmatch(r'[0-9a-fA-F-]{16,36}',session_key):
        parser.error('Provide --session when outside the current Codex environment')
    active_path=REPORTS/f'active-{session_key}.json'
    active=json.loads(active_path.read_text(encoding='utf-8')) if active_path.exists() else None
    if args.action=='start':
        rollout=args.rollout or current_rollout(args.session)
        turns=summarize(read_events(rollout))
        if not turns: raise ValueError('No recorded turns in this rollout')
        if active:
            previous_end=active.get('end_turn')
            if previous_end is None and Path(active['rollout'])==rollout and len(turns)>1: previous_end=turns[-2]['turn_id']
            export(Path(active['rollout']),Path(active['folder']),start_turn=active['start_turn'],end_turn=previous_end,label=active['label'])
        folder=args.output or REPORTS/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+turns[-1]['turn_id'][:8])
        active={'rollout':str(rollout),'folder':str(folder),'label':args.label,'start_turn':turns[-1]['turn_id']}
        REPORTS.mkdir(parents=True,exist_ok=True);active_path.write_text(json.dumps(active),encoding='utf-8')
    elif args.last or args.output or active is None:
        rollout=args.rollout or current_rollout(args.session)
        active={'rollout':str(rollout),'folder':str(args.output or REPORTS/'latest'),'label':args.label}
    if args.finish:
        turns=summarize(read_events(Path(active['rollout'])))
        active['end_turn']=turns[-1]['turn_id'];REPORTS.mkdir(parents=True,exist_ok=True);active_path.write_text(json.dumps(active),encoding='utf-8')
    report=export(Path(active['rollout']),Path(active['folder']),last=args.last,start_turn=active.get('start_turn'),end_turn=active.get('end_turn'),label=active['label'])
    write_index(REPORTS)
    print(json.dumps({'folder':active['folder'],'turns':len(report['turns']),'commands':sum(t['command_count'] for t in report['turns']),
                      'in_progress':any(t['status']!='completed' for t in report['turns'])},ensure_ascii=False))


if __name__=='__main__':
    try: main()
    except (OSError,ValueError) as error:
        print(f'Agent profile unavailable: {error}',file=sys.stderr);sys.exit(2)
