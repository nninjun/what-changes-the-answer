"""One scoped classification call per write. Additional classification-only transfer task."""
from pathlib import Path
import argparse,json
from design import OUT,HERE,WRITER,build,prompt
from scope_run import batch,replay,lines
from field_design import FIELD_WRITER,field_action

def task(key,inst,message):
    return key,[dict(role='system',content=inst),dict(role='user',content=message)]
def main(out):
    profiles=build()
    jobs=[task(p['uid']+'-'+str(e['turn']),FIELD_WRITER,e['message']) for p in profiles for e in p['events']]
    batch(out/'fields.jsonl',jobs,'schema')
    predictions={r['key']:r for r in lines(out/'fields.jsonl')}
    intents={}
    for p in profiles:
        for e in p['events']:
            key=p['uid']+'-'+str(e['turn'])
            try:obj=json.loads(predictions[key]['output'])
            except ValueError:obj={}
            intents[p['uid'],e['turn']]=field_action(obj,p['projects'])
    if not (out/'field.json').exists(): replay(out,intents)
    records=json.loads((out/'field.json').read_text())
    batch(out/'field-reader.jsonl',[(x['uid']+'-'+x['stage'],prompt(x['question'],x['evidence']))
                                    for x in records],'read')
    cases=json.loads((HERE/'transfer.json').read_text())
    assert len(cases)==len({x['key'] for x in cases})==48
    jobs=[task(tag+'-'+e['key'],inst,e['message']) for e in cases for tag,inst in [('schema',WRITER),('field',FIELD_WRITER)]]
    batch(out/'transfer.jsonl',jobs,'schema')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    main(parser.parse_args().out)
