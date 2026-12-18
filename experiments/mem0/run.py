"""Real Mem0 update experiment. Only synthetic texts go to the loopback vLLM service."""
import argparse,os,json,time,threading,sys,random,tempfile
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from functools import lru_cache
from pathlib import Path
from design import HERE,ROOT,OUT,MODES,MODEL,WRITER,build,query,prompt,dump,sha
CACHE=ROOT/'tools/cache/mem0'
CACHE.mkdir(parents=True,exist_ok=True)
os.environ.update(MEM0_DIR=str(CACHE),MEM0_TELEMETRY='false',HF_HUB_OFFLINE='1',
                  TOKENIZERS_PARALLELISM='false',TRANSFORMERS_OFFLINE='1',
                  OPENAI_API_KEY='local-only',OPENAI_BASE_URL='http://127.0.0.1:8000/v1')
os.environ.pop('OPENROUTER_API_KEY',None)
os.environ.pop('OPENAI_API_BASE',None)
import torch
from transformers import AutoTokenizer,AutoModel
import mem0
from mem0 import Memory

def append_line(path,obj):
    with path.open('a') as f: print(dump(obj),file=f,flush=True)

def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

class Encoder:
    """The published MiniLM pooling recipe with local weights."""
    def __init__(self):
        d=ROOT/'models/mem0-minilm'
        torch.set_num_threads(3)
        self.tok=AutoTokenizer.from_pretrained(d,local_files_only=True)
        self.model=AutoModel.from_pretrained(d,local_files_only=True).eval()
        self.lock=threading.Lock()
    @lru_cache(maxsize=4096)
    @torch.inference_mode()
    def embed(self,text,memory_action=None):
        with self.lock:
            batch=self.tok([text],max_length=256,truncation=True,return_tensors='pt')
            z=self.model(**batch).last_hidden_state
            mask=batch.attention_mask.unsqueeze(-1)
            vec=(z*mask).sum(1)/mask.sum(1).clamp(min=1)
            return torch.nn.functional.normalize(vec,dim=1)[0].tolist()

def request(messages,stage):
    obj=dict(model=MODEL,messages=messages,temperature=0,seed=632,reasoning_effort='low',
             max_tokens=1024 if stage=='read' else 2048,response_format={'type':'json_object'})
    start=time.monotonic()
    stamp=datetime.now(timezone.utc).isoformat()
    conn=HTTPConnection('127.0.0.1',8000,timeout=240)
    try:
        conn.request('POST','/v1/chat/completions',dump(obj).encode(),{'Content-type':'application/json'})
        resp=conn.getresponse()
        body=resp.read()
        if resp.status!=200: raise RuntimeError((resp.status,body[:320]))
        data=json.loads(body)
        assert data['model']==MODEL
        choice=data['choices'][0]
        return dict(kind=stage,utc=stamp,elapsed=round(time.monotonic()-start,4),
                    request_sha256=sha(dump(obj)),request=obj,output=choice['message']['content'] or '',
                    finish=choice['finish_reason'],usage=data['usage'])
    finally:
        conn.close()

class Writer:
    """Transport adapter. Mem0 itself creates the prompts and applies its actions."""
    def __init__(self):self.log=[]
    def generate_response(self,messages,response_format=None,**kw):
        assert response_format=={'type':'json_object'}
        r=request(messages,'native_extract' if len(messages)==2 else 'native_decide')
        self.log.append(r)
        return r['output']

def db(path,encoder):
    inst=Memory.from_config({
        'llm':{'provider':'openai','config':{'model':MODEL,'temperature':0}},
        'embedder':{'provider':'openai','config':{'model':'local-mini','embedding_dims':384}},
        'vector_store':{'provider':'qdrant','config':{'path':str(path/'vectors'),'embedding_model_dims':384,
                          'collection_name':'report_memory','on_disk':True}},
        'history_db_path':str(path/'history.db')})
    inst.embedding_model=encoder
    inst.llm=Writer()
    return inst

def intent(call,projects):
    try:
        rec=json.loads(call['output'])
        value=rec['action'].strip().upper()
        project=next(p for p in projects if p.lower()==rec['project'].strip().lower())
        if value in ('UPPER','LOWER','CLEAR'): return project,value
    except (StopIteration,KeyError,TypeError,AttributeError,ValueError): pass
    return None,'IGNORE'

def mutate(bank,uid,projects,turn,text,rawstate):
    """No expected values, event types, probe IDs or future writes are inputs."""
    ids={a:uid+'-'+a for a in ('native','raw','append','current')}
    bank.llm.log=[]
    memo={'revision':turn}
    native=bank.add(text,user_id=ids['native'],metadata=memo.copy(),infer=True)['results']
    raw=bank.add(text,user_id=ids['raw'],metadata=memo.copy(),infer=False)['results']
    classify=request([{'role':'system','content':WRITER},{'role':'user','content':text}],'schema')
    p,value=intent(classify,projects)
    applied='IGNORE'
    if p:
        meta=dict(project=p,revision=turn)
        spec=f'Report title capitalization for project {p}: {value}.'
        bank.add(spec,user_id=ids['append'],metadata=meta.copy(),infer=False)
        prev=rawstate.get(p)
        if value=='CLEAR':
            if prev:
                bank.delete(prev[0]);rawstate.pop(p);applied='DELETE'
            else:applied='NONE'
        elif prev:
            if prev[1]==value:applied='NONE'
            else:
                bank.update(prev[0],spec,metadata=meta.copy())
                rawstate[p]=(prev[0],value);applied='UPDATE'
        else:
            record,=bank.add(spec,user_id=ids['current'],metadata=meta.copy(),infer=False)['results']
            rawstate[p]=(record['id'],value);applied='ADD'
    snapshots={}
    for k,scope in ids.items():
        items=bank.get_all(user_id=scope)['results']
        assert all(x['user_id']==scope for x in items)
        snapshots[k]=sorted(items,key=lambda z:z['id'])
    assert sorted(x['id'] for x in snapshots['current'])==sorted(v[0] for v in rawstate.values())
    return dict(uid=uid,turn=turn,message=text,native=native,raw=raw,
                schema=dict(project=p,action=value),applied=applied,
                calls=bank.llm.log+[classify],snapshots=snapshots)

def evidence(bank,uid,project,question,history):
    result={'none':[],'history':[f'Revision {i+1}: {v}' for i,v in enumerate(history)]}
    retrieved={}
    for mode in ('raw','native','append','current'):
        scope=uid+'-'+mode
        filters={'project':project} if mode in ('append','current') else None
        hits=bank.search(question,user_id=scope,filters=filters,limit=3,rerank=False)['results']
        assert all(x['user_id']==scope for x in hits)
        assert not filters or all(x['metadata']['project']==project for x in hits)
        retrieved[mode]=hits
        result[mode]=[f"Revision {x['metadata']['revision']}: {x['memory']}" for x in hits]
    return result,retrieved

def bank_pair(args):
    part,profiles,encoder,out=args
    completed=out/f'pair{part}.json'
    if completed.exists():return
    writes=[]; probes=[]
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        bank=db(Path(temp),encoder)
        try:
            for profile in profiles:
                state={}; history=[];uid=profile['uid']
                for event in profile['events']:
                    turn=event['turn'];history.append(event['message'])
                    w=mutate(bank,uid,profile['projects'],turn,event['message'],state)
                    writes.append(w)
                    for probe in event['probes']:
                        q=query(probe['project'],profile['topic'])
                        e,h=evidence(bank,uid,probe['project'],q,history)
                        probes.append(dict(uid=uid,turn=turn,project=probe['project'],question=q,
                                           stage=probe['stage'],evidence=e,retrieved=h))
                    print(uid,turn,w['applied'],[m['event'] for m in w['native']],flush=True)
        finally:
            bank.close();bank.vector_store.client.close()
    temp=completed.with_suffix('.tmp')
    temp.write_text(dump(dict(writes=writes,probes=probes))+'\n')
    temp.rename(completed)

def read_all(out):
    tasks=[]
    for i in range(6):
        for p in json.loads((out/f'pair{i}.json').read_text())['probes']:
            for mode in MODES:
                tasks.append((p['uid'],p['stage'],mode,prompt(p['question'],p['evidence'][mode])))
    assert len(tasks)==576
    random.Random(632).shuffle(tasks)
    log=out/'reader.jsonl'
    done={(r['uid'],r['stage'],r['mode']):r for r in lines(log)}
    for uid,stage,mode,msgs in tasks:
        if (uid,stage,mode) in done:assert done[uid,stage,mode]['request']['messages']==msgs
    todo=[r for r in tasks if tuple(r[:3]) not in done]
    def call(data):
        uid,stage,mode,msgs=data
        return dict(uid=uid,stage=stage,mode=mode,**request(msgs,'read'))
    with ThreadPoolExecutor(6) as pool:
        for i,record in enumerate(pool.map(call,todo),1):
            append_line(log,record)
            if i%24==0:print('read',i,len(todo),flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['smoke','run'])
    ap.add_argument('--out',type=Path,default=OUT)
    args=ap.parse_args()
    assert mem0.__version__=='1.0.11',mem0.__version__
    profiles=json.loads((HERE/'profiles.json').read_text())
    assert profiles==build()
    encoder=Encoder()
    if args.action=='smoke':
        with tempfile.TemporaryDirectory(dir=CACHE) as temp:
            bank=db(Path(temp),encoder)
            bank.add('An ordinary test record.',user_id='smoke',infer=False,metadata={'revision':1,'project':'Smoke'})
            print(bank.search('test',user_id='smoke',limit=3,filters={'project':'Smoke'},rerank=False))
            bank.close();bank.vector_store.client.close()
        return
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(bank_pair,[(i,profiles[2*i:2*i+2],encoder,out) for i in range(6)]))
    read_all(out)
if __name__=='__main__':main()
