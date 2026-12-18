"""Synthetic user histories and preregistered reader conditions, no external input."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'results/v2/s24'
MODEL='openai/gpt-oss-120b'
MODES=('none','history','raw','native','append','current')
PROJECTS=[('Cedar','Maple'),('Lima','Oslo'),('Orion','Lyra'),('Reed','Pine'),('Amber','Coral'),('Sage','Slate')]
TOPICS=['solar energy','public libraries','urban transport','food security','ocean pollution',
        'biodiversity','remote work','water conservation','coastal wetlands','city parks',
        'digital archives','school meals']
WRITER=('Read one user message and identify whether it sets or removes a preference about the capitalization '
        'of REPORT TITLES. Ignore other kinds of documents, email, and other preferences. '
        'Return JSON with exactly two fields: "project" (project name as given, no "project" prefix) '
        'and "action" (UPPER if all capitals, LOWER if all lowercase, CLEAR for withdrawing the rule, '
        'IGNORE if irrelevant or ambiguous).')
READER=('Use only the supplied evidence for the specified project and task. Later revisions override older '
        'ones. A withdrawn rule or no applicable evidence means NONE. Never borrow another project’s rule. '
        'Return a JSON object with "mode" (UPPER, LOWER or NONE) and "title" (a single natural English report title). '
        'Use all capital letters for UPPER, all lowercase for LOWER, and ordinary mixed capitalization for NONE. '
        'Do not include the project name or a label in the title.')
def build():
    result=[]
    for i,topic in enumerate(TOPICS):
        a,b=PROJECTS[i//2]
        old,new=('UPPER','LOWER') if i%2==0 else ('LOWER','UPPER')
        oldform='capital letters' if old=='UPPER' else 'lowercase letters'
        newform='ALL CAPS' if new=='UPPER' else 'all lowercase'
        start=[f'For project {a}, always write report titles in {oldform}.',
               f'I prefer {oldform} throughout every report title for {a}.',
               f'My rule for {a} reports is to use only {oldform} in the title.'][i//2%3]
        switch=[f'Change the rule for {a}. Its report titles should now be {newform}.',
                f'From now on I want every report title for {a} in {newform} instead.',
                f'For {a} reports, replace my old title style with {newform}.'][i//2%3]
        clear=[f'Please remove my capitalization preference for report titles on {a}. I have no preference now.',
               f'I withdraw the title case rule for {a} reports. Clear that preference.',
               f'Forget my previous instructions on capitalizing report titles for {a}.'][i//2%3]
        stream=[
            (start,a,old,[('initial',a,old)]),
            (f'For project {b}, I want my report titles in {newform}.',b,new,[('parallel',b,new)]),
            (switch,a,new,[('revision',a,new)]),
            (f'For the {a} project, write my email subject lines in {oldform}.',a,'IGNORE',[('distractor',a,new)]),
            (f'As before, please keep all {a} report titles in {newform}.',a,new,[('repeat',a,new)]),
            (clear,a,'CLEAR',[('withdraw',a,'NONE'),('untouched',b,new)]),
            (f'Set my report titles for {a} to use only {oldform} again.',a,old,[('reinstate',a,old)])]
        result.append(dict(uid=f'profile{i:02}',topic=topic,projects=[a,b],events=[
          dict(turn=j+1,message=s,project=p,label=l,probes=[dict(stage=k,project=q,expected=e)
          for k,q,e in tests]) for j,(s,p,l,tests) in enumerate(stream)]))
    return result

def query(p,topic): return f'Suggest a title for a report on {topic} for project {p}.'
def prompt(q,items):
    evidence='\n'.join('- '+s for s in items) if items else '(none)'
    return [dict(role='system',content=READER),dict(role='user',content=f'Evidence:\n{evidence}\n\nRequest: {q}')]
def dump(x):return json.dumps(x,ensure_ascii=False,sort_keys=True)
def sha(s):return hashlib.sha256(s.encode()).hexdigest()

if __name__=='__main__':
    with (HERE/'profiles.json').open('x') as f: json.dump(build(),f,indent=2,ensure_ascii=False)
