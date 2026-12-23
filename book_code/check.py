"""Checks for the code listings in the book. Run: python check.py"""
import asyncio,time,numpy as np,jwt,math
from chunker import chunk
from topk import top_k; from bm25 import BM25; from rrf import rrf; from ttl import TTLCache; from bucket import TokenBucket
from gather import run_all,Retryable; from kmeans import kmeans; from topp import sample; from nms import nms
W=list('abcdefghij'); assert [''.join(c) for c in chunk(W,4,1)]==['abcd','defg','ghij']; assert chunk([],4,1)==[]; assert chunk(['a'],4,1)==[['a']]
for n in range(1,40):
  for s in range(1,8):
    for o in range(s):
      c=chunk(list(range(n)),s,o); assert sorted(set(sum(c,[])))==list(range(n)); assert all(len(x)>o or len(c)==1 for x in c),(n,s,o,c)
r=np.random.default_rng(0); D=r.normal(size=(500,16)); q=r.normal(size=16); s=(D/np.linalg.norm(D,axis=1,keepdims=True))@(q/np.linalg.norm(q)); assert [i for i,_ in top_k(q,D,7)]==list(np.argsort(-s)[:7]); assert len(top_k(q,D[:3],9))==3
docs=[x.split() for x in ['error e4012 card rejected','card shipping takes days','shipping is slow today']]; b=BM25(docs); assert max(range(3),key=lambda i:b.score(['e4012'],i))==0
assert rrf([['a','b','c'],['b','c','a']])[0]=='b'
t=[0.]; c=TTLCache(2,10,lambda:t[0]); c.put(1,1);c.put(2,2);c.get(1);c.put(3,3); assert c.get(2) is None and c.get(1)==1; t[0]=11; assert c.get(1) is None
t=[0.]; k=TokenBucket(5,10,lambda:t[0]); assert sum(k.allow() for _ in range(20))==10; t[0]=1; assert sum(k.allow() for _ in range(20))==5
n={}
async def call(i):
    n[i]=n.get(i,0)+1
    if i==3: raise Retryable
    if i%5==0 and n[i]<2: raise Retryable
    return i*2
o=asyncio.run(run_all(range(12),call,limit=3,base=.001)); assert o[4]==8 and o[5]==10 and isinstance(o[3],Retryable) and n[3]==4
X=np.r_[r.normal(0,.1,(50,2)),r.normal(5,.1,(50,2))]; C,l=kmeans(X,2); assert sorted(C[:,0].round())==[0,5]
L=np.array([3.,2,1,-5]); g=np.random.default_rng(0); S=[sample(L,1,.9,g) for _ in range(4000)]; assert set(S)=={0,1}|({2} if False else set()) or print(set(S)); assert sample(L,0,.9,g)==0
p=np.exp(L)/np.exp(L).sum(); print(p, set(S))
B=np.array([[0,0,10,10],[1,1,10,10],[20,20,30,30]],float); assert nms(B,np.array([.8,.9,.7]))==[1,2]
import memory; assert memory.recall('u1')==["Prefers answers in English"]; memory.forget('u1','language'); assert memory.recall('u1')==[]
from evalagent import evaluate
import random; random.seed(1)
def run(i,e): e['x']= random.random()<.7
print(evaluate([{'input':'','make_env':dict,'check':lambda e:e['x']}]*400,run))
from fastapi.testclient import TestClient
import auth,jobs
T=TestClient(auth.app); tok=lambda **k: {'Authorization':'Bearer '+jwt.encode({'sub':'u','tenant':'a','aud':'rag-api','exp':time.time()+60,**k},auth.KEY)}
import warnings; warnings.filterwarnings('ignore')
assert T.get('/ask?q=x').status_code in(401,403); assert T.get('/ask?q=x',headers=tok(exp=1)).status_code==401
R=[T.get('/ask?q=x',headers=tok()) for _ in range(14)]; print([x.status_code for x in R],R[0].json()); assert R[-1].status_code==429
J=TestClient(jobs.app)
with J:
    a=J.post('/reports?topic=x',headers={'Idempotency-Key':'k'}); b2=J.post('/reports?topic=x',headers={'Idempotency-Key':'k'}); assert a.status_code==202 and a.json()==b2.json(); assert J.get('/reports/none').status_code==404
async def m():
    jobs.queue=asyncio.Queue(10); jobs.jobs['z']={}; jobs.queue.put_nowait(('z','t'));tr=[]
    async def w(x):
        tr.append(1)
        if len(tr)<2: raise ValueError
        return 'R'
    k=asyncio.create_task(jobs.worker(w)); await jobs.queue.join(); k.cancel(); return jobs.jobs['z']
print(asyncio.run(m()))
import grpo; assert np.allclose(grpo.rewards,[1,.1,0,1]); print(grpo.advantages(grpo.rewards).round(2))
import cost; print(cost.base,cost.better)
from drift import psi; from gate import release_gate; from burn import *; from promote import *
r=np.random.default_rng(0); a=r.normal(size=20000)
print('psi',round(psi(a,r.normal(size=5000)),3),round(psi(a,r.normal(.5,1,5000)),3),round(psi(a,r.normal(.2,1,5000)),3))
c=(r.random(400)<.85).astype(float); n=c.copy(); i=r.choice(400,40,False); n[i]=0
print(release_gate(c,c),release_gate(c,n)); print(release_gate(c[:50],(r.random(50)<.82).astype(float)))
assert should_page((200,10000),(20,1000),.999) and not should_page((200,10000),(0,1000),.999)
print(burn_rate(200,10000,.999))
R=Registry(); v1=R.register(ModelVersion('m','a1','d1',{'lr':1},{'f1':.8})); v2=R.register(ModelVersion('m','a2','d1',{'lr':1},{'f1':.7})); v3=R.register(ModelVersion('m','a3','d1',{'lr':1},{'f1':.85}))
R.promote(v1,'ana',{'f1':.75}); 
try: R.promote(v2,'ana',{'f1':.75}); assert 0
except ValueError as e: print(e)
R.promote(v3,'ana',{'f1':.75}); assert R.rollback('bo')==v1; print(R.log)
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider; from opentelemetry.sdk.trace.export import SimpleSpanProcessor; from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
x=InMemorySpanExporter(); p=TracerProvider(); p.add_span_processor(SimpleSpanProcessor(x)); trace.set_tracer_provider(p)
from tracing import answer
print(answer('q',lambda q:[{'id':'a','score':.8}],lambda q,d:('ok',100,5),'m1')); print([(s.name,dict(s.attributes)) for s in x.get_finished_spans()])
print('OK')
