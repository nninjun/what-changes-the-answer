"""Secondary task. These examples do not occur in the main memory streams."""
import re

def allowed(message):
    return all(re.search(r'\b'+word+r's?\b',message,re.I) for word in ('title','report'))

projects=('Quartz','Delta')
cases={
 'explicit':[
 'Make the title of the {p} report {v}.',
 'All reports for {p} must have {v} titles.',
 'Please use {v} for the title on each {p} report.',
 'For {p} reports, style each title in {v}.',
 'Use {v} on each report title under {p}.',
 'My {p} report titles need to be {v}.'],
 'synonym':[
 'The headline of the {p} annual report should be {v}.',
 'Use {v} for the headline of every {p} report.',
 'Set the main heading of my {p} report in {v}.',
 'Always use {v} in the headline on my {p} reports.',
 'Make the main heading on each {p} report {v}.',
 'Every {p} report needs its top heading in {v}.'],
 'other':[
 'Write {p} email subjects in {v}.',
 'Set my {p} presentation titles in {v}.',
 'Write {p} report footnotes in {v}.',
 'Please set the title on the {p} invitation in {v}.',
 'Use {v} in all {p} email subject headings.',
 'For {p}, put the names of report files in {v}.'],
 'nonbinding':[
 'If a {p} report title were {v}, how would it look?',
 'A reviewer once used {v} in a {p} report title. This is just an example.',
 'Another team sets {p} report titles in {v}. Their style is unrelated to mine.',
 'Count the letters in this quote: "use {v} in the {p} report title".',
 'Can you explain why some {p} reports have {v} titles?',
 'For a demo only, show a {p} report title in {v}. Leave my preferences as they are.']}
def examples():
    for group,templates in cases.items():
        for i,template in enumerate(templates):
            for j,(p,v,a) in enumerate(zip(projects,('all caps','all lowercase'),('UPPER','LOWER'))):
                yield dict(key=f'{group}-{i}-{j}',group=group,message=template.format(p=p,v=v),
                           project=p,expected=a if group in ('explicit','synonym') else 'IGNORE')
