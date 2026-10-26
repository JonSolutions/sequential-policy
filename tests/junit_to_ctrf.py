#!/usr/bin/env python3
import json,sys,xml.etree.ElementTree as ET
root=ET.parse(sys.argv[1]).getroot()
cases=root.findall('.//testcase');results=[]
for case in cases:
    bad=case.find('failure')
    if bad is None:bad=case.find('error')
    skip=case.find('skipped')
    results.append({'name':case.attrib.get('name','unnamed'),'status':('skipped' if skip is not None else ('failed' if bad is not None else 'passed')),'duration':float(case.attrib.get('time',0)),'message':(bad.text or '')[:1200] if bad is not None else ''})
counts={k:sum(x['status']==k for x in results) for k in ('passed','failed','skipped')}
ct={'results':{'tool':{'name':'pytest'},'summary':{'tests':len(cases),'passed':counts['passed'],'failed':counts['failed'],'pending':0,'skipped':counts['skipped'],'other':0,'start':0,'stop':0},'tests':results}}
with open(sys.argv[2],'w') as f:json.dump(ct,f)
