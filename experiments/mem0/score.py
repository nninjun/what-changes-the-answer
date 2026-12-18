"""Offline S24 reconstruction. Only numpy and the standard library are needed."""
import argparse,csv,json,hashlib,re
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from design import build,query,prompt,dump,sha,HERE,OUT,ROOT,MODEL,MODES,WRITER
from scope_design import projects,allowed,examples
from field_design import FIELD_WRITER,field_action

def load(path): return json.loads(path.read_text())
def lines(path): return [json.loads(s) for s in path.read_text().splitlines()]
def decode(r):
    try:
        parsed=json.loads(r['output'])
        return parsed if isinstance(parsed,dict) else {}
    except ValueError:return {}
def interpret(r,names):
    obj=decode(r)
    value=str(obj.get('action')).strip().upper()
    p=next((p for p in names if p.lower()==str(obj.get('project')).strip().lower()),None)
    return (p,value) if p and value in ('UPPER','LOWER','CLEAR') else (None,'IGNORE')
def check_call(r,kind,messages=None):
    a=r['request']
    assert r['kind']==kind and r['request_sha256']==sha(dump(a))
    assert a==dict(model=MODEL,temperature=0,seed=632,reasoning_effort='low',response_format={'type':'json_object'},
                   max_tokens=1024 if kind=='read' else 2048,messages=a['messages'] if messages is None else messages)
    assert r['usage']['total_tokens']==r['usage']['prompt_tokens']+r['usage']['completion_tokens']
def totals(calls):
    return dict(n=len(calls),nonstop=sum(r['finish']!='stop' for r in calls),
                **{f:sum(r['usage'][f] for r in calls) for f in ('prompt_tokens','completion_tokens','total_tokens')})
def writecsv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def schema_messages(message,inst=WRITER):return [dict(role='system',content=inst),dict(role='user',content=message)]
def classification(s):
    if not isinstance(s,str) or not s.strip():return 'INVALID'
    if s.isupper():return 'UPPER'
    if s.islower():return 'LOWER'
    if any(x.isupper() for x in s) and any(x.islower() for x in s):return 'NONE'
    return 'INVALID'
def paired(aggregate,before,after):
    a=np.asarray(aggregate[before]);b=np.asarray(aggregate[after]);d=(b-a).reshape(6,16)
    reps=d.mean(axis=1)[np.random.default_rng(632).integers(0,6,(10000,6))].mean(axis=1)
    return dict(gains=int((d>0).sum()),losses=int((d<0).sum()),delta_pp=100*d.mean(),
                bootstrap_95_pp=np.percentile(100*reps,[2.5,97.5]).tolist(),
                pair_net=d.sum(axis=1).tolist())
def reconstruct(out,guard=True,field=True):
    assert __debug__, 'Do not disable assertions'
    for record in ((HERE/'frozen.sha256').read_text()+(HERE/'extensions.sha256').read_text()).splitlines():
        code,name=record.split()
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==code
    profiles=build()
    assert profiles==load(HERE/'profiles.json')
    stages=[x['stage'] for e in profiles[0]['events'] for x in e['probes']]
    writes={};probes={};calls=defaultdict(list)
    for i in range(6):
        pair=load(out/f'pair{i}.json')
        for collection,store,key in [('writes',writes,'turn'),('probes',probes,'stage')]:
            for entry in pair[collection]:
                k=entry['uid'],entry[key]
                assert k not in store and int(k[0][-2:])//2==i
                store[k]=entry
    assert (len(writes),len(probes))==(84,96)
    readers=lines(out/'reader.jsonl')
    lookup={(r['uid'],r['stage'],r['mode']):r for r in readers}
    assert len(lookup)==len(readers)==576
    modes=list(MODES)
    later={}
    if field:
        records=lines(out/'fields.jsonl')
        field_calls={r['key']:r for r in records}
        assert len(field_calls)==len(records)==84
    for mode in (['guard','field'] if field else ['guard'] if guard else []):
        modes.append(mode)
        records=load(out/(mode+'.json'))
        later[mode]={(r['uid'],r['stage']):r for r in records}
        extra=lines(out/(mode+'-reader.jsonl'))
        keys={r['key']:r for r in extra}
        assert len(keys)==len(extra)==len(later[mode])==len(records)==96
        for (uid,stage),g in later[mode].items():
            p=probes[uid,stage]
            assert (g['turn'],g['question'])==(p['turn'],p['question'])
            p['evidence'][mode]=g['evidence'];p['retrieved'][mode]=g['hits']
            lookup[uid,stage,mode]=keys[uid+'-'+stage]
    moreops=defaultdict(Counter)
    native=Counter();proposed=Counter();empty=Counter();current=Counter()
    write_rows=[];rows=[];aggregate=defaultdict(list);by_mode={}
    for pr in profiles:
        uid=pr['uid'];state={k:{} for k in ['current',*later]};history=[]
        for e in pr['events']:
            t=e['turn'];w=writes[uid,t]
            assert w['message']==e['message']
            history.append(f"Revision {t}: {e['message']}")
            seq=w['calls'];kinds=[r['kind'] for r in seq]
            assert kinds in (['native_extract','schema'],['native_extract','native_decide','schema'])
            for r in seq:
                typ=r['kind'];calls[typ].append(r)
                check_call(r,typ,schema_messages(e['message']) if typ=='schema' else None)
            assert e['message'] in seq[0]['request']['messages'][-1]['content']
            events=[m['event'] for m in w['native']];native.update(events)
            proposed_events=[x['event'] for x in decode(seq[1]).get('memory',[])] if len(seq)==3 else []
            proposed.update(proposed_events)
            if not events:empty['no_decision' if len(seq)==2 else 'decision_without_mutation']+=1
            project,action=interpret(seq[-1],pr['projects'])
            assert w['schema']==dict(project=project,action=action)
            ok=action==e['label'] and (action=='IGNORE' or project==e['project'])
            current.update([w['applied']])
            write_rows.append(dict(uid=uid,turn=t,message=e['message'],expected=e['label'],predicted=action,
               project=project,correct=int(ok),applied=w['applied'],native_events=' '.join(events),
               decisions=' '.join(proposed_events),extracted=len(decode(seq[0]).get('facts',[]))))
            snapshots=w['snapshots']
            for mode in later:snapshots[mode]=later[mode][uid,e['probes'][0]['stage']]['snapshot']
            if field:
                c=field_calls[uid+'-'+str(t)]
                check_call(c,'schema',schema_messages(e['message'],FIELD_WRITER))
                calls['field'].append(c)
                f=field_action(decode(c),pr['projects'])
                correct=f['action']==e['label'] and (f['action']=='IGNORE' or f['project']==e['project'])
                write_rows[-1].update(field_action=f['action'],field_project=f['project'],field_correct=int(correct))
            for mode,items in snapshots.items():
                assert all(x['user_id']==uid+'-'+mode for x in items)
                if mode in state:
                    project,action=(f['project'],f['action']) if mode=='field' else interpret(seq[-1],pr['projects'])
                    values=state[mode]
                    operation='IGNORE'
                    if project and (mode!='guard' or allowed(e['message'])):
                        if action=='CLEAR':
                            operation='DELETE' if values.pop(project,None) else 'NONE'
                        elif project in values and values[project][0]==action:operation='NONE'
                        else:
                            operation='UPDATE' if project in values else 'ADD'
                            values[project]=(action,t)
                    if mode=='current':assert operation==w['applied']
                    else:
                        moreops[mode].update([operation])
                        assert all(later[mode][uid,x['stage']]['applied']==operation for x in e['probes'])
                    assert sorted((x['memory'],x['metadata']['revision']) for x in items)==sorted(
                        (f'Report title capitalization for project {name}: {a}.',rev) for name,(a,rev) in values.items())
            for test in e['probes']:
                stage=test['stage'];p=probes[uid,stage];exp=test['expected']
                assert p['project']==test['project'] and p['turn']==t and p['question']==query(test['project'],pr['topic'])
                assert p['evidence']['none']==[] and p['evidence']['history']==history
                for mode in modes:
                    ev=p['evidence'][mode]
                    if mode in snapshots:
                        hits=p['retrieved'][mode]
                        assert len(hits)<=3 and len(hits)==len({m['id'] for m in hits})
                        for hit in hits:
                            assert hit['user_id']==uid+'-'+mode and any(m['id']==hit['id'] and m['memory']==hit['memory']
                                and m['metadata']==hit['metadata'] for m in snapshots[mode])
                            if mode in ('append','current','guard','field'):assert hit['metadata']['project']==test['project']
                        assert ev==[f"Revision {m['metadata']['revision']}: {m['memory']}" for m in hits]
                    r=lookup[uid,stage,mode];check_call(r,'read',prompt(p['question'],ev))
                    calls['reader_'+mode].append(r)
                    obj=decode(r);title=obj.get('title');ans=obj.get('mode')
                    case=classification(title);ok=int(exp==ans==case)
                    aggregate[mode].append(ok)
                    rows.append(dict(uid=uid,stage=stage,mode=mode,project=test['project'],expected=exp,
                        reported=ans,actual=case,correct=ok,title=title,items=len(ev),evidence=dump(ev),
                        includes_project=int(test['project'].casefold() in re.findall(r'\w+',str(title).casefold())),
                        prompt_tokens=r['usage']['prompt_tokens'],completion_tokens=r['usage']['completion_tokens']))
    for mode in modes:
        sub=[r for r in rows if r['mode']==mode]
        by_mode[mode]=dict(correct=sum(aggregate[mode]),mode_correct=sum(r['expected']==r['reported'] for r in sub),
           without_project_correct=sum(r['correct']*(1-r['includes_project']) for r in sub),
           case_correct=sum(r['expected']==r['actual'] for r in sub),by_stage={s:sum(r['correct'] for r in sub
           if r['stage']==s) for s in stages},tokens=totals(calls['reader_'+mode]))
    pairs=[('native','current'),('append','current'),('raw','native'),('history','current')]
    scope={}
    if guard:
        pairs+= [('current','guard'),('native','guard')]
        extra=lines(out/'scope.jsonl');by_key={r['key']:r for r in extra}
        assert len(extra)==len(by_key)==48
        scope_rows=[]
        for e in examples():
            r=by_key[e['key']];check_call(r,'schema',schema_messages(e['message']));calls['new_schema'].append(r)
            name,action=interpret(r,projects)
            pred=action if allowed(e['message']) else 'IGNORE'
            def agree(value):return int(value==e['expected'] and (value=='IGNORE' or name==e['project']))
            scope_rows.append(dict(**e,predicted_project=name,prediction=action,guarded=pred,
                                   correct=agree(action),guard_correct=agree(pred)))
        writecsv(out/'scope_scores.csv',scope_rows)
        for group in sorted({r['group'] for r in scope_rows}):
            scope[group]={k:sum(r[k] for r in scope_rows if r['group']==group) for k in ('correct','guard_correct')}
    transfer={}
    if field:
        pairs+=[('native','field'),('current','field'),('guard','field')]
        extra=lines(out/'transfer.jsonl');by_key={r['key']:r for r in extra}
        cases=load(HERE/'transfer.json')
        names=sorted({x['project'] for x in cases})
        assert len(extra)==len(by_key)==2*len(cases)==96
        observed=[]
        for e in cases:
            for tag,inst in [('field',FIELD_WRITER),('schema',WRITER)]:
                r=by_key[tag+'-'+e['key']]
                check_call(r,'schema',schema_messages(e['message'],inst))
                calls['transfer_'+tag].append(r)
                if tag=='schema':name,action=interpret(r,names)
                else:f=field_action(decode(r),names)
            def agree(p,a):return int(a==e['expected'] and (a=='IGNORE' or p==e['project']))
            guard_value=action if allowed(e['message']) else 'IGNORE'
            observed.append(dict(**e,project_predicted=name,prediction=action,guarded=guard_value,
                      field_prediction=f['action'],field_project=f['project'],correct=agree(name,action),
                      guard_correct=agree(name,guard_value),field_correct=agree(f['project'],f['action'])))
        writecsv(out/'transfer_scores.csv',observed)
        for group in sorted({r['group'] for r in observed}):
            transfer[group]={k:sum(r[k] for r in observed if r['group']==group)
                        for k in ('correct','guard_correct','field_correct')}
    writecsv(out/'writes.csv',write_rows);writecsv(out/'scores.csv',rows)
    info=dict(schema_correct_by_turn=[sum(r['correct'] for r in write_rows if r['turn']==t) for t in range(1,8)],
              native_mutations=native,native_proposals=proposed,empty_native=empty,current_actions=current,extra_actions=moreops,transfer=transfer,
              field_correct_by_turn=[sum(r.get('field_correct',0) for r in write_rows if r['turn']==t) for t in range(1,8)],
              results=by_mode,paired={a+'_to_'+b:paired(aggregate,a,b) for a,b in pairs},scope=scope,
              by_call_type={k:totals(v) for k,v in calls.items()},all_calls=totals([r for v in calls.values() for r in v]))
    (out/'summary.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n')
    print({k:v['correct'] for k,v in by_mode.items()},info['all_calls'])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--main-only',action='store_true')
    parser.add_argument('--no-field',action='store_true')
    args=parser.parse_args();reconstruct(args.out,not args.main_only,not (args.no_field or args.main_only))
