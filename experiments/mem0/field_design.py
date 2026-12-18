"""Semantic field writer, specified before checking the transfer test."""
FIELD_WRITER=(
  'Extract persistent author preferences from one message. Return a JSON object with these fields: '
  'project (project name alone), document (REPORT, EMAIL, OTHER or UNKNOWN), '
  'part (TITLE, BODY, SUBJECT, OTHER or UNKNOWN), and choice (UPPER, LOWER, CLEAR or PASS). '
  'Report headlines and main headings count as titles. Separate the object being styled from objects merely mentioned. '
  'CLEAR cancels an existing capitalization rule. Use PASS for a one-off, question, quotation, description of someone else, '
  'example, conditional, ambiguity, or lack of a case instruction. Return only the JSON.')
def field_action(obj,projects):
    def get(k):return str(obj.get(k,'')).strip().upper()
    project=next((p for p in projects if p.upper()==get('project')),None)
    if project and get('document')=='REPORT' and get('part')=='TITLE' and get('choice') in ('UPPER','LOWER','CLEAR'):
        return dict(project=project,action=get('choice'))
    return dict(project=None,action='IGNORE')
