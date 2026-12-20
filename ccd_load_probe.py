"""Bounded admin-operated test workload. Never launches on import or rerun."""
import concurrent.futures as cf
import json
import math
import threading
import time
from collections import Counter
from datetime import datetime, timezone

import requests

STAGES=(10,50,100,250,550,1100)
MAX_WORKERS=20
MAX_RATE=20
P95_LIMIT_MS=5000
MAX_SECONDS=1200
RPC_PREFIX='ccd_admin_load_'

def percentile(values,p):
    if not values: return None
    vals=sorted(values)
    return round(vals[max(0,math.ceil(p*len(vals))-1)],1)

def summarize(rows):
    result=[]
    for phase in ('allocate','submit'):
        for game in ('cs','hse'):
            rr=[r for r in rows if r['phase']==phase and r['game']==game]
            if not rr: continue
            ok=[r for r in rr if r['ok']]
            result.append({'operation':phase+' '+game.upper(),'requests':len(rr),'successful':len(ok),'failed':len(rr)-len(ok),
                           'p50_ms':percentile([r['ms'] for r in ok],.50),'p95_ms':percentile([r['ms'] for r in ok],.95),
                           'max_ms':round(max((r['ms'] for r in ok),default=0),1) if ok else None,
                           'server_p95_ms':percentile([r['server_ms'] for r in ok if r.get('server_ms') is not None],.95),
                           'decoded_mb':round(sum(r['bytes'] for r in rr)/1_000_000,3)})
    return result

class Transport:
    def __init__(self,base,key):
        if not (base.startswith('https://') and base.endswith('.supabase.co')): raise ValueError('Expected Supabase project URL')
        self.url=base+'/rest/v1/rpc/'
        self.headers={'apikey':key,'Authorization':'Bearer '+key,'Accept':'application/json'}
        self.local=threading.local()
        self.sessions=[]
        self.lock=threading.Lock()
    def __call__(self,operation,args):
        if operation not in ('begin','step','finish','status','cancel'): raise ValueError('Invalid RPC')
        if not hasattr(self.local,'session'):
            self.local.session=requests.Session()
            with self.lock: self.sessions.append(self.local.session)
        start=time.monotonic()
        with self.local.session.post(self.url+RPC_PREFIX+operation+'_v480',json=args,headers=self.headers,timeout=(5,12),allow_redirects=False) as response:
            size=len(response.content)
            try: payload=response.json()
            except ValueError: payload=None
            return response.status_code,payload,size,(time.monotonic()-start)*1000
    def close(self):
        for session in self.sessions: session.close()

def run_probe(call,players,workers=5,rate=5,progress=lambda *_:None):
    if players not in STAGES or not 1<=workers<=MAX_WORKERS or not 1<=rate<=MAX_RATE:
        raise ValueError('Benchmark stage or limits invalid')
    planned=4*players
    if planned/rate>MAX_SECONDS: raise ValueError('Select a faster rate or smaller stage to stay within the run window')
    start=time.monotonic()
    report={'version':'4.8.0','started_at':datetime.now(timezone.utc).isoformat(),'players':players,
            'workers':workers,'rate_limit_rps':rate,'planned':planned,'attempted':0,'successful':0,'failed':0,
            'cleaned':False,'skipped':planned,'operations':[],'error_counts':{},'stop_reason':None,'passed':False}
    rows=[]
    run_id=None
    error_counts=Counter()
    def request(phase,player,game):
        t=time.monotonic()
        out={'phase':phase,'game':game,'ok':False,'bytes':0,'server_ms':None,'error':None}
        try:
            code,payload,size,ms=call('step',{'p_run':run_id,'p_player':player,'p_game':game,'p_phase':phase})
            out.update(bytes=size,ms=ms)
            if code!=200: out['error']='HTTP '+str(code)
            elif not isinstance(payload,dict) or payload.get('ok') is not True or payload.get('phase')!=phase or payload.get('game')!=game or payload.get('player')!=player:
                out['error']='Unexpected response'
            elif phase=='allocate' and (not isinstance(payload.get('items'),list) or len(payload['items'])!=(6 if game=='cs' else 2)):
                out['error']='Incomplete allocation'
            elif phase=='submit' and (not isinstance(payload.get('score'),int) or not 0<=payload['score']<=1000):
                out['error']='Invalid probe score'
            else:
                out['ok']=True
                if isinstance(payload.get('server_ms'),(int,float)): out['server_ms']=payload['server_ms']
        except requests.Timeout: out['error']='Timeout'
        except Exception as exc: out['error']=type(exc).__name__
        out.setdefault('ms',(time.monotonic()-t)*1000)
        return out
    def consume(f):
        try: row=f.result()
        except Exception as exc: raise RuntimeError('Probe worker failed') from exc
        rows.append(row)
        if not row['ok']: error_counts[row['error']]+=1
        if row['error'] in ('HTTP 429','HTTP 502','HTTP 503','HTTP 504'):
            report['stop_reason']='Server throttling or unavailability'
        if sum(error_counts.values())>=3: report['stop_reason']=report['stop_reason'] or 'Three failed requests; stopped ramp'
        if len(rows)>=10 and sum(error_counts.values())/len(rows)>=.10:
            report['stop_reason']=report['stop_reason'] or 'Failure rate reached 10%'
        if sum(r['ms']>P95_LIMIT_MS for r in rows[-10:])>=3:
            report['stop_reason']=report['stop_reason'] or 'Repeated requests above 5 seconds'
    try:
        code,opened,_,_=call('begin',{'p_players':players})
        if code!=200 or not isinstance(opened,dict) or not opened.get('run_id'):
            message=opened.get('message','Check SQL installation and disabled test events') if isinstance(opened,dict) else 'Unexpected server response'
            raise RuntimeError('Benchmark start rejected: '+str(message)[:250])
        run_id=opened['run_id']
        next_launch=time.monotonic()
        last_display=0
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            for phase in ('allocate','submit'):
                if report['stop_reason']: break
                jobs=iter((p,g) for p in range(1,players+1) for g in ('cs','hse'))
                inflight=set()
                exhausted=False
                while not exhausted or inflight:
                    # Observe completed requests before launching additional ones.
                    done={f for f in inflight if f.done()}
                    for f in done: inflight.remove(f);consume(f)
                    now=time.monotonic()
                    if now-last_display>=.5:
                        progress(len(rows),planned,phase,sum(error_counts.values()))
                        last_display=now
                    if now-start>=MAX_SECONDS: report['stop_reason']=report['stop_reason'] or '20-minute benchmark limit reached'
                    if report['stop_reason']: exhausted=True
                    if not exhausted and len(inflight)<workers and now>=next_launch:
                        try: player,game=next(jobs)
                        except StopIteration: exhausted=True
                        else:
                            inflight.add(pool.submit(request,phase,player,game))
                            # Do not catch up after delays, ever.
                            next_launch=time.monotonic()+1/rate
                            continue
                    if inflight:
                        remaining=max(0,min(.1,next_launch-time.monotonic())) if not exhausted and len(inflight)<workers else .1
                        cf.wait(inflight,timeout=max(.005,remaining),return_when=cf.FIRST_COMPLETED)
                    elif not exhausted: time.sleep(max(.005,min(.1,next_launch-time.monotonic())))
                if error_counts and not report['stop_reason']:
                    report['stop_reason']='Stage had failures; did not advance to another request phase'
                progress(len(rows),planned,phase,sum(error_counts.values()))
    except Exception as exc:
        report['stop_reason']=report['stop_reason'] or (str(exc)[:300] if isinstance(exc,RuntimeError) else type(exc).__name__)
    finally:
        if run_id:
            try:
                status,clean,_,_=call('finish',{'p_run':run_id})
                if status==200 and isinstance(clean,dict) and clean.get('cleaned') is True:
                    report['cleaned']=True
                    report['database_counts']={'allocations':clean.get('allocations'),'submissions':clean.get('submissions')}
                else: report['cleanup_warning']='Cleanup not confirmed; use benchmark recovery.'
            except Exception: report['cleanup_warning']='Cleanup not confirmed; use benchmark recovery.'
    report['attempted']=len(rows)
    report['successful']=sum(r['ok'] for r in rows)
    report['failed']=len(rows)-report['successful']
    report['skipped']=planned-len(rows)
    report['operations']=summarize(rows)
    report['error_counts']=dict(error_counts)
    report['decoded_mb']=round(sum(r['bytes'] for r in rows)/1_000_000,3)
    report['duration_s']=round(time.monotonic()-start,1)
    counts=report.get('database_counts',{})
    report['passed']=(report['successful']==planned and report['cleaned'] and not report['stop_reason']
        and counts.get('allocations')==2*players and counts.get('submissions')==2*players
        and len(report['operations'])==4 and all((r['p95_ms'] or 0)<=P95_LIMIT_MS for r in report['operations']))
    if not report['passed'] and not report['stop_reason']:
        report['stop_reason']='Row counts, cleanup or latency acceptance criteria not met'
    return report
