import urllib.request, urllib.parse, time, json, re, sys, html
UA={'User-Agent':'survey-literature-search/1.0 (academic use)'}
QS={'DT':'network slicing digital twin','MARL':'network slicing multi-agent reinforcement learning',
    'RL':'network slicing deep reinforcement learning','FC':'network slicing traffic forecasting prediction',
    'GNN':'network slicing graph neural network spatio-temporal','SSL':'network slicing self-supervised contrastive foundation model pre-trained'}
GROUPS={'IEEE':'prefix:10.1109','ACM':'prefix:10.1145','Other':None}
def get(url):
    for a in range(5):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(url,headers=UA),timeout=120))
        except Exception as e: print('retry',e,file=sys.stderr); time.sleep(5*(a+1))
    raise SystemExit('fail')
out={}
for g,pf in GROUPS.items():
  for k,q in QS.items():
    flt='from-pub-date:2017-01-01,until-pub-date:2026-12-31'
    if pf: flt+=','+pf
    recs=[];cursor='*'
    while len(recs)<1000:
        url='https://api.crossref.org/works?'+urllib.parse.urlencode({'query.bibliographic':q,'filter':flt,'rows':1000,'sort':'score','order':'desc',
              'select':'DOI,title,abstract,type,container-title,issued,author,publisher'})
        m=get(url)['message']
        items=m['items']
        for it in items:
            if g=='Other' and (it['DOI'].startswith('10.1109/') or it['DOI'].startswith('10.1145/')): continue
            recs.append({'doi':it['DOI'].lower(),'title':html.unescape(re.sub('<[^>]+>','',' '.join(it.get('title',[''])))),
               'abstract':html.unescape(re.sub('<[^>]+>',' ',it.get('abstract',''))),'type':it.get('type'),
               'venue':' '.join(it.get('container-title',[''])),'year':(it.get('issued',{}).get('date-parts',[[None]])[0][0]),
               'authors':[(a.get('given','')+' '+a.get('family','')).strip() for a in it.get('author',[])],'publisher':it.get('publisher','')})
        cursor=None
        if not items or not cursor: break
        time.sleep(1)
    out[g+'_'+k]={'query':q,'filter':flt,'records':recs}
    print(g,k,len(recs),flush=True)
json.dump(out,open('crossref_search.json','w'))
