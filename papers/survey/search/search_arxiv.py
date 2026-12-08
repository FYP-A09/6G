import urllib.request, urllib.parse, time, json, re, sys
import xml.etree.ElementTree as ET
NS={'a':'http://www.w3.org/2005/Atom','arxiv':'http://arxiv.org/schemas/atom','os':'http://a9.com/-/spec/opensearch/1.1/'}
SL='(abs:"network slicing" OR abs:"RAN slicing" OR ti:"network slicing" OR ti:"RAN slicing" OR abs:"slice allocation" OR abs:"inter-slice")'
Q={
 'DT':  SL+' AND (abs:"digital twin" OR ti:"digital twin")',
 'MARL':SL+' AND (abs:"multi-agent" OR abs:"multiagent" OR abs:MADDPG OR abs:MAPPO)',
 'RL':  SL+' AND (abs:"reinforcement learning")',
 'FC':  SL+' AND (abs:forecast OR abs:forecasting OR abs:"traffic prediction" OR abs:"demand prediction" OR abs:predictive)',
 'GNN': SL+' AND (abs:"graph neural" OR abs:"spatio-temporal" OR abs:spatiotemporal OR abs:"graph convolutional")',
 'SSL': SL+' AND (abs:"self-supervised" OR abs:contrastive OR abs:"foundation model" OR abs:pretraining OR abs:"pre-training" OR abs:"pre-trained")',
}
DATE=' AND submittedDate:[201701010000 TO 202612082359]'
out={}
for k,q in Q.items():
    recs=[];start=0
    while True:
        url='https://export.arxiv.org/api/query?'+urllib.parse.urlencode({'search_query':q+DATE,'start':start,'max_results':1000})
        for att in range(4):
            try:
                x=urllib.request.urlopen(url,timeout=90).read();break
            except Exception as e:
                print('retry',e,file=sys.stderr);time.sleep(10)
        root=ET.fromstring(x)
        tot=int(root.find('os:totalResults',NS).text)
        ents=root.findall('a:entry',NS)
        for e in ents:
            aid=e.find('a:id',NS).text.split('/abs/')[-1]
            aid=re.sub(r'v\d+$','',aid)
            recs.append({'id':aid,'title':' '.join(e.find('a:title',NS).text.split()),
              'abstract':' '.join(e.find('a:summary',NS).text.split()),
              'published':e.find('a:published',NS).text[:10],
              'authors':[a.find('a:name',NS).text for a in e.findall('a:author',NS)],
              'journal_ref':(e.find('arxiv:journal_ref',NS).text if e.find('arxiv:journal_ref',NS) is not None else ''),
              'doi':(e.find('arxiv:doi',NS).text if e.find('arxiv:doi',NS) is not None else ''),
              'comment':(e.find('arxiv:comment',NS).text if e.find('arxiv:comment',NS) is not None else '')})
        start+=len(ents)
        time.sleep(3.5)
        if start>=tot or not ents: break
    out[k]={'query':q+DATE,'total':tot,'records':recs}
    print(k,tot,len(recs))
json.dump(out,open('arxiv_search.json','w'))
