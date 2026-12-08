import json,re,collections
ax=json.load(open('arxiv_search.json')); cr=json.load(open('crossref_search.json'))
SL=re.compile(r'\b(network|ran|radio access network|e2e|end-to-end|o-ran|5g|6g|core|transport|radio|spectrum)[ -]slic|\bnetwork slices?\b|\bslic(e|es|ing)\b.*\b(5g|6g|b5g|ran|o-ran|wireless|cellular|radio|nfv|sdn|telecom|base stations?|gnb|enb|urllc|embb|mmtc|sla)\b|\b(5g|6g|b5g|ran|o-ran|wireless|cellular|radio|urllc|embb|mmtc)\b.*\bslic(e|es|ing)\b',re.I)
MED=re.compile(r'\b(mri|tomograph|medical|patient|segmentation|ct scan|ct images|radiolog|lesion|tumou?r|brain|cardiac|histolog)',re.I)
M={'DT':r'digital[ -]twin','MARL':r'multi-?agent|multiagent|maddpg|mappo|qmix|cooperative agents',
   'RL':r'reinforcement learning|\bdrl\b|\bdqn\b|actor-critic|\bppo\b|\bddpg\b|\bsac\b|\btd3\b|q-learning',
   'FC':r'forecast|predict|anticipat|proactive','GNN':r'graph neural|\bgnn|graph convolution|graph attention|spatio-?temporal|spatiotemporal',
   'SSL':r'self-supervised|contrastive|foundation model|pre-?train|large language model|\bllm'}
M={k:re.compile(v,re.I) for k,v in M.items()}
def norm(t): return re.sub(r'[^a-z0-9]','',t.lower())[:90]
raw=collections.Counter(); recs={}
def add(src,r,rid):
    txt=r['title']+' '+r.get('abstract','')
    ok=bool(SL.search(txt)) and not MED.search(txt) and any(m.search(txt) for m in M.values())
    return ok
allraw=[]
for k,v in ax.items():
    for r in v['records']:
        allraw.append(('arXiv',r['id'],r['title'],r['abstract'],int(r['published'][:4]),r.get('doi',''),r))
for k,v in cr.items():
    g=k.split('_')[0]
    for r in v['records']:
        if r['year'] is None or not (2017<=r['year']<=2026): continue
        allraw.append((g,r['doi'],r['title'],r['abstract'],r['year'],r['doi'],r))
# raw unique per source
per=collections.defaultdict(set)
for s,i,*_ in allraw: per[s].add(i)
print('raw unique per source',{s:len(v) for s,v in per.items()}, 'total',sum(len(v) for v in per.values()))
# dedupe within and across sources
seen={}; dup=0; inel=0; kept=[]
uniq={}
for s,i,t,a,y,doi,r in allraw:
    key=(s,i)
    if key in uniq: continue
    uniq[key]=(s,i,t,a,y,doi,r)
print('raw unique (source,id)',len(uniq))
# automation filter
passed=[];fail=0
for key,(s,i,t,a,y,doi,r) in uniq.items():
    if add(s,{'title':t,'abstract':a},i): passed.append((s,i,t,a,y,doi,r))
    else: fail+=1
print('automation-ineligible',fail,'passed',len(passed))
# cross-source dedupe by doi and title
groups={}
for s,i,t,a,y,doi,r in passed:
    k1=norm(t)
    k2=(doi or '').lower()
    gid=None
    for k in (k2,k1):
        if k and k in groups: gid=groups[k]; break
    if gid is None: gid=len(set(groups.values()))+1000000 if groups else 0
    if gid is None: gid=0
    for k in (k2,k1):
        if k: groups.setdefault(k,gid)
    seen.setdefault(gid,[]).append((s,i,t,a,y,doi,r))
print('after cross-source dedupe',len(seen),'duplicates removed',len(passed)-len(seen))
bysrc=collections.Counter(s for s,*_ in passed); print('passed by source',bysrc)
json.dump([[list(x[:6]) for x in v] for v in seen.values()],open('screened_groups.json','w'))
