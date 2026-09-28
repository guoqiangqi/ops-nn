"""Offline max-plus experiment, not a measured or cycle-accurate simulator.
No score fitting: constants copied from v4. See REPORT.md for dependency assumptions.
"""
import json, math, csv, hashlib
from pathlib import Path
from collections import defaultdict
D=Path(__file__).resolve().parent
SOURCE=Path('/home/s00940320/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4/m1_study_20260917/results/m1_search_candidates.json')
CASES=json.loads(SOURCE.read_text())
def align(n,a):return (n+a-1)//a*a

class Core:
 def __init__(self,row,tiles,hbm=992,l2=3200,latency=True,infinite=False,fullnbarrier=False,l0cdb=False,allcold=False,cache_override=None):
  self.row=row;self.tiles=tiles;self.hbm=hbm;self.l2=l2;self.latency=latency
  w=row['tiling_words'];self.K=w[2];self.BK=w[5];self.KL=w[6];self.SK=w[7];self.UBK=w[19];self.L1=w[26];self.UB=w[28];self.cache=0 if allcold else w[27];self.cores=len(row['cores'])
  if cache_override is not None:self.cache=cache_override
  self.infinity=infinite;self.barrier=fullnbarrier;self.cdb=l0cdb
  self.res=defaultdict(float);self.busy=defaultdict(float);self.wait=defaultdict(float);self.count=defaultdict(int);self.events=[]
  self.bi=[0.]*self.L1;self.aa=[0.]*self.L1;self.scale=[0.,0.];self.scidx=0
  self.ui=[[0.]*self.UB for _ in range(2)];self.uo=[[0.]*self.UB for _ in range(2)];self.uiidx=[0,0]
  self.l0a=[0.,0.];self.l0b=[0.,0.];self.l0idx=0;self.cfree=[0.]*(2 if l0cdb else 1)
  self.astream=[0.,0.];self.cstream=0.;self.stage=0;self.fixlast=0.;self.pending={};self.splitmode=False
 def event(self,engine,duration,deps=(),label=''):
  start=max([self.res[engine],*deps]);end=start+duration;self.res[engine]=end;self.busy[engine]+=duration
  self.events.append((engine,label,start,end));return end
 def issue(self,t,count=1):
  return self.event('aic_scalar',22.8*count,[t],'operand/MMAD issue')
 def dma(self,engine,t,nbytes,warm,rate,share):
  # Service consumes engine/shared-bandwidth time; completion latency consumes
  # credits without occupying the initiation resource for the whole round trip.
  bw=self.l2 if warm else self.hbm
  end=self.event(engine,32+max(nbytes/rate,nbytes/(bw/share)),[t],'warm' if warm else 'cold')
  self.count[engine+('_warm' if warm else '_cold')]+=1
  self.count[engine+'_bytes']+=nbytes
  return end+((400 if warm else 800) if self.latency else 0)
 def producer(self,a,kl,k0,n,l1slot):
  offset=0 if a==0 else min(kl,self.UBK)
  kk=min(kl,self.UBK) if a==0 else max(0,kl-self.UBK)
  free=0 if self.infinity else self.bi[l1slot]
  self.wait['AIV_L1_credit']+=max(0,free-self.astream[a])
  begin=max(self.astream[a],free)
  if kk==0:
   end=self.event(f'av{a}_scalar',21,[begin],'empty slice');self.astream[a]=end;return end
  slot=self.uiidx[a]%self.UB;self.uiidx[a]+=1
  issue=self.event(f'av{a}_scalar',167 if kl<=self.UBK else 169,[begin],'stage issue')
  inp=0 if self.infinity else self.ui[a][slot]
  self.wait['UB_input_credit']+=max(0,inp-issue)
  packed=align(n,16)*align(kk,32)/2
  ready=self.dma(f'av{a}_mte2',max(issue,inp),packed,k0+offset<self.cache,32,2*self.cores)
  out=0 if self.infinity else self.uo[a][slot]
  vf=self.event(f'av{a}_vf',align(n,16)*align(kk,32)/96,[ready,out],'unpack')
  self.ui[a][slot]=vf # packed slot released after VF read completes
  copy=self.event(f'av{a}_mte3',align(n,16)*align(kk,64)/128,[vf],'converted B')
  self.uo[a][slot]=copy # converted UB slot released after MTE3 reads it
  # Nonblocking pipe dependencies can be enqueued before prior DMA completes.
  # The cross-core FREE wait above remains an explicit issue-stream dependency.
  self.astream[a]=issue
  return copy
 def load_l0(self,t,m,n,k,a_ready,b_ready,s_ready,slot):
  issued=self.issue(t,4)
  free=max(self.l0a[slot],self.l0b[slot])
  ready=max(a_ready,b_ready,s_ready)
  self.wait['L0_pingpong']+=max(0,free-max(issued,ready))
  done=self.event('aic_mte1',(align(m,16)+align(n,16))*align(k,64)*1.03125/256,[issued,ready,free],'A+B+MXscale')
  return done,issued
 def compute(self,t,loaded,m,n,k,cfree):
  issued=self.issue(t,1)
  end=self.event('cube',32+align(m,16)*align(n,16)*align(k,64)/8192,[issued,loaded,cfree],'MMAD')
  return end,issued
 def run(self):
  for ti,(_,_,m,n) in enumerate(self.tiles):
   cslot=ti%len(self.cfree);cfree=self.cfree[cslot]
   if self.barrier:
    for a in range(2):self.astream[a]=max(self.astream[a],self.fixlast)
    self.cstream=max(self.cstream,self.fixlast)
   window_ready=0.;window_end=0
   for k0 in range(0,self.K,self.KL):
    kl=min(self.KL,self.K-k0);slot=self.stage%self.L1
    br=[self.producer(a,kl,k0,n,slot) for a in range(2)]
    bready=max(br)+16 # existing handoff protocol floor, once per stage
    # A and both MX scale descriptors are issued before the B-ready wait.
    if k0>=window_end:
     cols=align(min(self.SK,self.K-k0),64)//32
     scale_t=max(self.cstream,self.scale[self.scidx])
     sa=self.dma('aic_mte2',scale_t,m*cols,True,128,self.cores)
     sb=self.dma('aic_mte2',scale_t,align(n,16)*cols,True,128,self.cores)
     window_ready=max(sa,sb);window_end=k0+self.SK
    aready=self.dma('aic_mte2',max(self.cstream,self.aa[slot]),m*kl,True,128,self.cores)
    split=self.BK==128 and self.KL==256 and self.SK%256==0 and n==256 and self.K%256==0 and kl==256
    merge=self.BK==128 and self.KL==256 and self.SK%256==0 and n<=128 and kl==256
    if split != self.splitmode:
     # Match SwitchSplitNL0Mode's wait on all aliasing A/B consumers.
     self.res['aic_mte1']=max(self.res['aic_mte1'],*self.l0a,*self.l0b)
     self.splitmode=split
    if split:
     aidx=self.l0idx;at=self.issue(self.cstream,2)
     al=self.event('aic_mte1',align(m,16)*256*1.03125/256,[at,aready,window_ready,self.l0a[aidx]],'prefeed A+scaleA')
     self.wait['converted_B_ready']+=max(0,bready-at)
     t=max(at,bready);last_load=al;last_compute=0
     for frag in range(2):
      t=self.issue(t,2)
      bl=self.event('aic_mte1',128*256*1.03125/256,[t,bready,window_ready,self.l0b[frag]],'split B+scaleB')
      end,t=self.compute(t,max(al,bl),m,128,256,cfree)
      self.l0b[frag]=end;last_load=max(last_load,bl);last_compute=end
     self.l0a[aidx]=last_compute;self.l0idx^=1
    else:
     self.wait['converted_B_ready']+=max(0,bready-self.cstream)
     t=max(self.cstream,bready);last_load=0
     step=256 if merge else self.BK
     for ko in range(0,kl,step):
      kk=min(step,kl-ko);lidx=self.l0idx
      ld,t=self.load_l0(t,m,n,kk,aready,bready,window_ready,lidx)
      end,t=self.compute(t,ld,m,n,kk,cfree)
      self.l0a[lidx]=end;self.l0b[lidx]=end;self.l0idx^=1;last_load=max(last_load,ld)
    # MTE1 releases shared L1 credits, even if the final MMAD is still running.
    self.bi[slot]=last_load;self.aa[slot]=last_load
    self.cstream=t;self.stage+=1
    self.scale[self.scidx]=last_load
    if k0+kl>=window_end or k0+kl>=self.K:self.scidx^=1
   # One accumulator is reused across N tasks; only the next MMAD is blocked.
   # Keep v4's padded internal Fixpipe payload estimate, plus descriptor start.
   self.fixlast=self.event('fixpipe',32+align(m,16)*align(n,16)*2/128,[self.res['cube'],self.cstream],'C store')
   self.cfree[cslot]=self.fixlast
  return {'cycles':max(self.fixlast,max(self.res.values())),'stages':self.stage,'busy':dict(self.busy),'wait':dict(self.wait),'count':dict(self.count),'events':self.events}

def evaluate(row,**kw):
 # Translate N coordinates only through the actual supplied SWAT core lists.
 # Cores with identical ordered (M,N) extents have identical local dependency graphs.
 groups={}
 for i,tiles in enumerate(row['cores']):groups.setdefault(tuple((t[2],t[3]) for t in tiles),(i,tiles))
 results=[]
 for i,tiles in groups.values():
  x=Core(row,tiles,**kw).run();x['core']=i;results.append(x)
 best=max(results,key=lambda x:x['cycles']);best['unique_core_schedules']=len(groups)
 return best

if __name__=='__main__':
 profiles={'PR':{},'DT':{'hbm':2240},'PR_no_latency':{'latency':False},'PR_infinite_B_credits':{'infinite':True},'PR_per_N_barrier':{'fullnbarrier':True},'PR_L0C_DB':{'l0cdb':True},'PR_cold':{'allcold':True},'PR_common_prefix3072':{'cache_override':3072},'PR_common_prefix3584':{'cache_override':3584}}
 allrows={}
 for name,kw in profiles.items():
  rows=[]
  for i,row in enumerate(CASES):
   if name.startswith('PR_common_prefix') and i not in [2,10,14]:continue
   r=evaluate(row,**kw);events=r.pop('events');r.update(id=i,tiling=row['tiling_words'],bulk_score=row['score']['cycles']);rows.append(r)
   if name=='PR' and i in [2,10,14]:
    with (D/f'events_C{i:02}.csv').open('w') as f:
     w=csv.writer(f);w.writerow(['engine','event','start_cycles','end_cycles']);w.writerows(events)
  rows.sort(key=lambda r:r['cycles']);allrows[name]=rows
  print(name,[(r['id'],round(r['cycles'],1)) for r in rows],flush=True)
 (D/'results.json').write_text(json.dumps(allrows,indent=2)+'\n')
 with (D/'ranking.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['profile','rank','candidate','BN','BK','KL','SK','L1','UB','cacheK','cycles','relative_to_original_N256'])
  for profile,rows in allrows.items():
   baseline=next(r for r in rows if r['id']==14)['cycles']
   for rank,r in enumerate(rows,1):
    t=r['tiling'];w.writerow([profile,rank,r['id'],t[4],t[5],t[6],t[7],t[26],t[28],t[27],r['cycles'],r['cycles']/baseline-1])
 (D/'manifest.json').write_text(json.dumps({'source':str(SOURCE),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'candidate_count':len(CASES),'profiles':profiles,'production_edits':False,'NPU_actions':False,'scope':'Uncalibrated max-plus dependencies; no absolute performance prediction'},indent=2)+'\n')
