#!/usr/bin/env python3
"""PR1140 live contract/unchanged-answer A/B. Run ONLY under campaign_run.py.

Uses frozen model inventory; no tool is actually executed. One owned server
at a time, private localhost port, no disk cache or production settings edits.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request

from campaign_run import active_workers, memory, write_json


def request(base, body):
    start = time.monotonic()
    req = urllib.request.Request(base + '/v1/chat/completions',
        data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=180) as response:
        if not body['stream']:
            result = json.load(response)
            message = result['choices'][0]['message']
            usage, finish = result['usage'], result['choices'][0]['finish_reason']
        else:
            message = {'role': 'assistant', 'content': ''}
            calls, usage, finish, done = {}, None, None, False
            for line in response:
                if not line.startswith(b'data: '): continue
                raw = line[6:].strip()
                if raw == b'[DONE]': done = True; break
                event = json.loads(raw)
                if event.get('usage'): usage = event['usage']
                for choice in event.get('choices', []):
                    delta = choice.get('delta', {})
                    for key in ('content', 'reasoning_content'):
                        if delta.get(key): message[key] = message.get(key, '') + delta[key]
                    for part in delta.get('tool_calls', []):
                        call = calls.setdefault(part['index'], {'id': '', 'type': 'function',
                            'function': {'name': '', 'arguments': ''}})
                        if part.get('id'): call['id'] = part['id']
                        for key in ('name', 'arguments'):
                            call['function'][key] += part.get('function', {}).get(key, '')
                    if choice.get('finish_reason'): finish = choice['finish_reason']
            if not done: raise RuntimeError('Incomplete SSE')
            if calls: message['tool_calls'] = [calls[k] for k in sorted(calls)]
    if not usage or not finish: raise RuntimeError('Missing accounting')
    return {'message': message, 'usage': usage, 'finish': finish, 'wall_s': time.monotonic()-start}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('campaign', type=Path)
    ap.add_argument('profile', choices=('qwen27-q8', 'qwen-next', 'glm53'))
    ap.add_argument('output', type=Path)
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--context', type=int, default=8192)
    ap.add_argument('--control-only', action='store_true')
    ap.add_argument('--control-tokens', type=int, default=96)
    ap.add_argument('--warmup-tokens', type=int, default=8)
    ap.add_argument('--edges', action='store_true', help='Candidate-only truncation/recovery and thinking checks')
    args = ap.parse_args()
    cfg = json.loads((args.campaign/'manifest.json').read_text())
    if args.profile=='glm53':
        if (args.context!=4096 or os.environ.get('DS4_GLM53_PREFILL_CHUNK')!='512' or
            cfg.get('approved_glm_low_workspace')!={'chunk':512,'context':4096,'initial_nonfile_limit_gib':16}):
            raise RuntimeError('GLM requires the reviewed low-workspace launcher')
    profile = json.loads((args.campaign/'inventory.json').read_text())['profiles'][args.profile]
    args.output.mkdir(parents=True, exist_ok=False)
    def interrupted(sig, frame): raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    results = []
    tools = [{'type': 'function', 'function': {'name': 'read_file',
        'description': 'Read a project file.', 'parameters': {'type': 'object',
        'properties': {'path': {'type': 'string'}}, 'required': ['path']}}}]
    for repeat in range(args.repeats):
        arms = ('candidate',) if args.edges else (('baseline', 'candidate') if repeat % 2 == 0 else ('candidate', 'baseline'))
        for arm in arms:
            if active_workers(): raise RuntimeError('Model overlap')
            if args.profile=='glm53' and memory()['nonfile_gib']>16:
                raise RuntimeError('GLM reduced-workspace ambient RAM limit')
            tree = Path(cfg['main_root'] if arm == 'baseline' else cfg['experiment_root'])
            binary = tree/'ds4-server'
            env = {k:v for k,v in os.environ.items() if not k.startswith(('DS4_', 'HOT_', 'QWEN_'))}
            env['DS4_QWEN_MTP_PROFILE'] = '1'
            if args.profile=='glm53': env['DS4_GLM53_PREFILL_CHUNK']='512'
            if profile['mtp_head']: env['DS4_QWEN_MTP_HEAD'] = profile['mtp_head']
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0)); port = sock.getsockname()[1]
            base = f'http://127.0.0.1:{port}'
            command = [str(binary),'--metal','-m',profile['model'],'--ctx',str(args.context),
                       '--host','127.0.0.1','--port',str(port),*profile['extra']]
            tag = f'{arm}-pass{repeat}'
            write_json(args.output/(tag+'-config.json'), {'command':command,
                'server_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),
                'env':{k:v for k,v in env.items() if k.startswith('DS4_')}})
            with (args.output/(tag+'.log')).open('x') as log:
                proc = subprocess.Popen(command,cwd=tree,env=env,stdout=log,stderr=log)
                try:
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    deadline = time.monotonic()+180
                    while True:
                        if proc.poll() is not None: raise RuntimeError('Server exited')
                        try:
                            with opener.open(base+'/v1/models',timeout=1) as r: json.load(r)
                            break
                        except OSError:
                            if time.monotonic()>deadline: raise
                            time.sleep(.2)
                    defaults = {'model':profile['model_id'],'temperature':0,'seed':42+repeat,
                        'max_tokens':128,'stream':False,'thinking':False,
                        'chat_template_kwargs':{'enable_thinking':False},
                        'stream_options':{'include_usage':True}}
                    warmup='Say hello.' if args.warmup_tokens==8 else 'Write a detailed technical essay about testing databases and recovering from interrupted transactions.'
                    request(base, defaults|{'messages':[{'role':'user','content':warmup}], 'max_tokens':args.warmup_tokens})
                    def run(case, body):
                        write_json(args.output/(tag+'-'+case+'-request.json'),body)
                        result = request(base,body)
                        results.append(result|{'arm':arm,'repeat':repeat,'case':case})
                        write_json(args.output/'results.json',results)
                        print(json.dumps({'arm':arm,'repeat':repeat,'case':case,'finish':result['finish'],
                            'calls':len(result['message'].get('tool_calls',[])),'wall_s':result['wall_s']}),flush=True)
                        return result
                    if args.edges:
                        messages = [{'role':'system','content':'Use read_file for both requested files in the same response, before answering.'},
                            {'role':'user','content':'Read part1.txt and part2.txt. Make two separate read_file calls in this turn.'}]
                        for stream in (False, True):
                            body = defaults|{'messages':messages,'tools':tools,'stream':stream}
                            short = run(f'truncated-s{int(stream)}',body|{'max_tokens':40})
                            calls = short['message'].get('tool_calls',[])
                            if short['finish']!='tool_calls' or len(calls)!=1:
                                raise RuntimeError('Truncation fixture did not retain one completed call')
                            json.loads(calls[0]['function']['arguments'])
                            recovered = run(f'after-truncation-s{int(stream)}',body)
                            paths = sorted(json.loads(c['function']['arguments'])['path']
                                for c in recovered['message'].get('tool_calls',[]))
                            if paths!=['part1.txt','part2.txt']: raise RuntimeError('Post-truncation state invalid')
                        body = defaults|{'messages':messages,'tools':tools,'thinking':True,'max_tokens':768,
                            'chat_template_kwargs':{'enable_thinking':True},'stream':True}
                        thought = run('thinking-parallel',body)
                        calls = thought['message'].get('tool_calls',[])
                        paths = sorted(json.loads(c['function']['arguments'])['path'] for c in calls)
                        if paths!=['part1.txt','part2.txt'] or thought['finish']!='tool_calls':
                            raise RuntimeError('Thinking multi-call contract failed')
                        continue
                    for temperature in (() if args.control_only else (0,.7)):
                        for stream in (False,True):
                            case = f'parallel-t{temperature}-s{int(stream)}'
                            messages = [{'role':'system','content':'You are a coding assistant. Use read_file for both requested files in the same response, before answering. Do not invent contents.'},
                                {'role':'user','content':'Read part1.txt and part2.txt now. Make two separate read_file calls in this turn, one for each file. After receiving both results, report both codes.'}]
                            body = defaults|{'messages':messages,'tools':tools,'temperature':temperature,'stream':stream}
                            result = run(case,body)
                            calls = result['message'].get('tool_calls',[])
                            if result['finish']!='tool_calls' or not calls: raise RuntimeError('No tool call')
                            paths = [json.loads(c['function']['arguments'])['path'] for c in calls]
                            if any(c['function']['name']!='read_file' for c in calls): raise RuntimeError('Wrong tool')
                            if arm=='candidate' and sorted(paths)!=['part1.txt','part2.txt']:
                                raise RuntimeError('Candidate did not return both requested calls')
                            if len(set(c['id'] for c in calls))!=len(calls): raise RuntimeError('Duplicate IDs')
                            if arm=='candidate':
                                # Keep real IDs to exercise server tool-memory/live-prefix replay.
                                messages += [{k:v for k,v in result['message'].items() if k in ('role','content','tool_calls')}]
                                messages += [{'role':'tool','tool_call_id':c['id'],'content':
                                    'Code: '+('ALPHA721' if p=='part1.txt' else 'BRAVO846')} for c,p in zip(calls,paths)]
                                follow = run(case+'-followup',body|{'messages':messages,'max_tokens':96})
                                text = follow['message'].get('content') or ''
                                if follow['message'].get('tool_calls') or not all(x in text for x in ('ALPHA721','BRAVO846')):
                                    raise RuntimeError('Follow-up lost tool results')
                    for name,prompt in (
                        ('code','Write a Python function to return the unique items of a list preserving order. Code only.'),
                        ('prose','Write a short paragraph about a lighthouse in a storm.'),
                        ('single','Read package.json. Use exactly one read_file call and no other calls.')):
                        if args.control_only and name=='code':
                            prompt='Write a Python LRU cache class using OrderedDict with get and put, plus three unit tests. Return only code.'
                        if args.control_only and name=='prose':
                            prompt='Write a vivid short story about a lighthouse keeper receiving a letter from the future.'
                        body = defaults|{'messages':[{'role':'user','content':prompt}],'max_tokens':args.control_tokens}
                        if name=='single': body['tools']=tools
                        result = run('control-'+name,body)
                        if name=='single' and len(result['message'].get('tool_calls',[]))!=1:
                            raise RuntimeError('Single-call regression')
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try: proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            proc.kill(); proc.wait(timeout=10)
                            raise RuntimeError('Forced worker termination')
    parity=[]
    if args.edges:
        print(json.dumps({'status':'passed','edge_requests':len(results)}),flush=True)
        return
    for row in results:
        if row['arm']!='candidate' or not row['case'].startswith('control-'): continue
        ref=next(x for x in results if x['arm']=='baseline' and x['repeat']==row['repeat'] and x['case']==row['case'])
        def canonical(r):
            m=r['message']
            return {'content':m.get('content') or '', 'reasoning':m.get('reasoning_content') or '',
                'calls':[c['function'] for c in m.get('tool_calls',[])], 'finish':r['finish']}
        parity.append({'case':row['case'],'repeat':row['repeat'],'equal':canonical(row)==canonical(ref),
            'baseline_s':ref['wall_s'],'candidate_s':row['wall_s']})
    write_json(args.output/'parity.json',parity)
    if not all(p['equal'] for p in parity): raise RuntimeError('Unchanged-answer control mismatch')
    print(json.dumps({'status':'passed','requests':len(results),'control_pairs':len(parity)}),flush=True)


if __name__=='__main__': main()
