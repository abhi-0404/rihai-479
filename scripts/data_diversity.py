"""Dataset-level before/after: wording and layout diversity of original vs improved training notes.

Usage: uv run --offline python scripts/data_diversity.py
"""
import json, re, sys
from collections import Counter
def notes(p):
    out=[]
    for l in open(p,encoding='utf-8'):
        pr=json.loads(l)['prompt']
        out.append(pr.split('Case note:\n',1)[1].rsplit('\n\nJSON:',1)[0])
    return out
lab=re.compile(r'^\s*[^:\n]{2,40}:\s*\S', re.M)
def m(ns, idx=None):
    if idx is not None: ns=[ns[i] for i in idx]
    form=sum(len(lab.findall(n))>=3 for n in ns)/len(ns)
    tri=Counter(); tot=0; uni=Counter()
    for n in ns:
        w=re.findall(r'\w+', n.lower()); uni.update(w)
        t=list(zip(w,w[1:],w[2:])); tri.update(t); tot+=len(t)
    lens=sorted(len(n) for n in ns)
    return dict(form=round(form,3), tri_ratio=round(len(tri)/tot,3), distinct_tri=len(tri), vocab=len(uni), med_chars=lens[len(lens)//2], lines=round(sum(n.count('\n')+1 for n in ns)/len(ns),2))
a=notes('data/main/train_template_only.jsonl'); b=notes('data/main/train_final_v2.jsonl')
rw=[i for i in range(len(a)) if a[i]!=b[i]]
print('all original', m(a)); print('all improved', m(b))
print('rewritten rows only: original', m(a,rw)); print('rewritten rows only: improved', m(b,rw))
