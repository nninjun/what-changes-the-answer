"""Secondary paired replay with an explicit write-scope gate."""
from pathlib import Path
import json,tempfile,random,argparse
from concurrent.futures import ThreadPoolExecutor
from design import OUT,WRITER,build,prompt,dump
from run import CACHE,db,Encoder,request,lines,append_line
from scope_design import allowed,examples

def active(bank,uid,state,w,lexical):
    pred=w['schema']
    p,value=pred['project'],pred['action']
    if not p or (lexical and not allowed(w['message'])):return 'IGNORE'
    prior=state.get(p)
    meta=dict(project=p,revision=w['turn'])
    text=f'Report title capitalization for project {p}: {value}.'
    if value=='CLEAR':
        if not prior:return 'NONE'
        bank.delete(prior[0]);del state[p]
        return 'DELETE'
    if prior:
        if value==prior[1]:return 'NONE'
        bank.update(prior[0],text,metadata=meta)
        state[p]=prior[0],value
        return 'UPDATE'
    item,=bank.add(text,user_id=uid,metadata=meta,infer=False)['results']
    state[p]=item['id'],value
    return 'ADD'

def replay(out,fields=None):
    mode='guard' if fields is None else 'field'
    encoder=Encoder()
    records=[]
    for i in range(6):
        pair=json.loads((out/f'pair{i}.json').read_text())
        states={}
        with tempfile.TemporaryDirectory(dir=CACHE) as temp:
            bank=db(Path(temp),encoder)
            try:
                for w in pair['writes']:
                    profile=w['uid']
                    uid=profile+'-'+mode
                    if fields is not None:w=dict(w,schema=fields[profile,w['turn']])
                    state=states.setdefault(uid,{})
                    action=active(bank,uid,state,w,fields is None)
                    rows=bank.get_all(user_id=uid)['results']
                    assert sorted(m['id'] for m in rows)==sorted(m[0] for m in state.values())
                    for p in pair['probes']:
                        if p['uid']!=profile or p['turn']!=w['turn']:continue
                        hits=bank.search(p['question'],user_id=uid,filters={'project':p['project']},
                                         limit=3,rerank=False)['results']
                        assert len(hits)==int(p['project'] in state)
                        assert all(x['user_id']==uid and x['metadata']['project']==p['project'] for x in hits)
                        evidence=[f"Revision {x['metadata']['revision']}: {x['memory']}" for x in hits]
                        records.append(dict(uid=profile,turn=p['turn'],stage=p['stage'],applied=action,
                           snapshot=rows,hits=hits,evidence=evidence,question=p['question']))
            finally:
                bank.close();bank.vector_store.client.close()
    assert len(records)==96
    (out/(mode+'.json')).write_text(dump(records)+'\n')

def batch(path,jobs,stage):
    random.Random(632).shuffle(jobs)
    done={r['key']:r for r in lines(path)}
    for key,messages in jobs:
        if key in done:assert done[key]['request']['messages']==messages
    def run_one(job):return dict(key=job[0],**request(job[1],stage))
    with ThreadPoolExecutor(4) as pool:
        for row in pool.map(run_one,[j for j in jobs if j[0] not in done]):
            append_line(path,row)
    print(stage,len(lines(path)),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    out=parser.parse_args().out
    batch(out/'scope.jsonl',[(s['key'],[dict(role='system',content=WRITER),dict(role='user',content=s['message'])])
                              for s in examples()],'schema')
    if not (out/'guard.json').exists(): replay(out)
    records=json.loads((out/'guard.json').read_text())
    batch(out/'guard-reader.jsonl',[(x['uid']+'-'+x['stage'],prompt(x['question'],x['evidence']))
                                    for x in records],'read')
