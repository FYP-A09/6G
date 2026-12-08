import json,re,collections
G=json.load(open('screened_groups.json'))
E1=re.compile(r'\b(survey|review|tutorial|overview|vision|perspective|roadmap|position paper|state[- ]of[- ]the[- ]art|open (issues|challenges)|challenges and|opportunities|a primer|lessons|what|why|toward|towards)\b',re.I)
SURV=re.compile(r'\b(survey|review|tutorial|overview|primer|state[- ]of[- ]the[- ]art)\b',re.I)
CTRL=re.compile(r'allocat|admission|scal(e|ing)\b|orchestrat|placement|provision|resource|schedul|partition|sharing|configur|control|management|offload|pricing|reservation',re.I)
M={'DT':r'digital[ -]twin','MARL':r'multi-?agent|multiagent|maddpg|mappo|qmix','RL':r'reinforcement learning|\bdrl\b|\bdqn\b|actor-critic|\bppo\b|\bddpg\b|\btd3\b|q-learning',
   'FC':r'forecast|predict|anticipat','GNN':r'graph neural|\bgnn|graph convolution|graph attention|spatio-?temporal|spatiotemporal','SSL':r'self-supervised|contrastive|foundation model|pre-?train|large language model|\bllm'}
M={k:re.compile(v,re.I) for k,v in M.items()}
rows=[]; exc=collections.Counter()
for g in G:
    srcs=sorted(set(x[0] for x in g)); t=g[0][2]; a=max((x[3] for x in g),key=len); y=min(x[4] for x in g)
    ids={x[0]:x[1] for x in g}
    if SURV.search(t): exc['E1 survey/review/tutorial']+=1; continue
    if len(a)>200 and not CTRL.search(t+' '+a): exc['E2 no resource-management task']+=1; continue
    tags=[k for k,m in M.items() if m.search(t+' '+a)]
    rows.append({'srcs':srcs,'ids':ids,'title':t,'year':y,'tags':tags,'abstract':a})
print('excluded',exc,'included screening',len(rows))
c=collections.Counter(); 
for r in rows:
    for t in r['tags']: c[t]+=1
print(c)
print('with arXiv',sum('arXiv' in r['srcs'] for r in rows))
print('with abstract',sum(len(r['abstract'])>200 for r in rows))
core=[r for r in rows if ('DT' in r['tags'] or 'MARL' in r['tags'] or ('FC' in r['tags'] and 'RL' in r['tags']) or 'GNN' in r['tags'] or 'SSL' in r['tags'])]
print('core',len(core),'core arXiv',sum('arXiv' in r['srcs'] for r in core))
json.dump(rows,open('screened_included.json','w'))
print(collections.Counter(r['year'] for r in rows))
