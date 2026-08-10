import subprocess, os
import numpy as np
import torch

torch.manual_seed(7); np.random.seed(7)
BIN="/tmp/opencode/m_in.bin"; YBIN="/tmp/opencode/m_y.bin"
ENV=os.environ.copy()
ENV["LD_LIBRARY_PATH"]="/usr/local/Ascend/cann-9.0.0/opp/vendors/custom_nn/op_api/lib:/usr/local/Ascend/cann-9.0.0/lib64:"+ENV.get("LD_LIBRARY_PATH","")
ENV["ASCEND_HOME_PATH"]="/usr/local/Ascend/cann-9.0.0"; ENV["ASCEND_OPP_PATH"]="/usr/local/Ascend/cann-9.0.0/opp"

def split_groups(M,gn):
    if gn==1: return [M]
    e=sorted(np.random.choice(range(1,M),gn-1,replace=False))
    return [int(x) for x in np.diff([0]+e+[M])]

def golden(x,ws,asc,qs,qo,gi,mode,clamp,alpha,gbias,actleft,qmode):
    M,H2=x.shape; H=H2//2; y=torch.zeros(M,H,dtype=torch.int32); off=0
    for g in range(len(gi)):
        n=gi[g]; xs=x[off:off+n].to(torch.float32)
        res=xs*ws[g].to(torch.float32)*asc[off:off+n].to(torch.float32).unsqueeze(1)
        if mode==1:
            st=res[...,::2]; ot=res[...,1::2]
        else:
            o=torch.chunk(res,2,dim=-1); st,ot=(o[0],o[1]) if actleft else (o[1],o[0])
        if mode==1 or mode==2:
            ot=ot.clamp(min=-clamp,max=clamp); st=st.clamp(min=None,max=clamp); st=st*torch.sigmoid(alpha*st); out=st*(ot+gbias)
        elif mode==3:
            ot=ot.clamp(min=-clamp,max=clamp); st=st*torch.sigmoid(alpha*st); st=st.clamp(min=None,max=clamp); out=st*(ot+gbias)
        else:
            out=torch.nn.functional.silu(st)*ot
        if qmode==0: out=out/qs[g].to(torch.float32)+qo[g].to(torch.float32)
        else:
            out=out*qs[g].to(torch.float32); mx=torch.abs(out).amax(-1); mx=torch.where(mx==0,torch.ones_like(mx),mx); out=out*(127.0/mx).unsqueeze(1)
        out=torch.clamp(out,-128,127).round(); y[off:off+n]=out.to(torch.int32); off+=n
    return y

def run(mode,qmode,M,H2,clamp,actleft,gn):
    H=H2//2; gi=split_groups(M,gn)
    x=np.random.randint(-100,101,(M,H2)).astype(np.int32)
    ws=(np.random.rand(gn,H2).astype(np.float32)*1.5+0.5)
    asc=(np.random.rand(M).astype(np.float32)*1.5+0.5)
    qs=(np.random.rand(gn,H).astype(np.float32)*(4 if qmode==0 else 1)+(1 if qmode==0 else 0.5))
    qo=(np.random.rand(gn,H).astype(np.float32)*2)
    with open(BIN,"wb") as f:
        f.write(x.tobytes());f.write(ws.tobytes());f.write(asc.tobytes());f.write(qs.tobytes());f.write(qo.tobytes());np.array(gi,dtype=np.int64).tobytes()
    args=["/tmp/opencode/test_cfg",str(mode),str(qmode),str(M),str(H2),str(clamp),"1.702","1.0",str(int(actleft)),str(gn)]+[str(s) for s in gi]+[BIN,YBIN]
    r=subprocess.run(args,env=ENV,capture_output=True,text=True,timeout=180)
    if r.returncode!=0: return None,f"rc={r.returncode} {r.stdout[-150:]}{r.stderr[-150:]}"
    y_npu=np.fromfile(YBIN,dtype=np.int8).astype(np.int32).reshape(M,H)
    y_ref=golden(torch.from_numpy(x),torch.from_numpy(ws),torch.from_numpy(asc),torch.from_numpy(qs),torch.from_numpy(qo),gi,mode,clamp,1.702,1.0,actleft,qmode).numpy()
    diff=np.abs(y_ref.astype(np.int32)-y_npu)
    return (int(diff.max()),float((diff==0).mean()*100),float((diff<=1).mean()*100)),None

# 矩阵: mode3 quant×group×actleft×clamp 全组合 (shape [16,2048])
cfgs=[]
for qm in (0,1):
  for gn in (1,2,4,8):
    for al in (True,False):
      for cl in (7.0,16.0):
        cfgs.append((3,qm,16,2048,cl,al,gn))
# 形变
cfgs+=[(3,0,8,2048,16.0,True,1),(3,1,32,4096,16.0,False,8),(3,0,24,4096,5.5,True,4),(3,1,16,2048,3.2,False,2)]
# 回归
cfgs+=[(0,0,16,2048,16.0,True,4),(1,0,16,2048,7.0,True,4),(1,1,16,4096,5.5,False,4)]

print(f"共 {len(cfgs)} 组配置  (mode3 矩阵 {len(cfgs)-3} + 回归 3)")
print(f"{'mode':>4}{'qm':>2}{'M':>4}{'H2':>5}{'clamp':>6}{'al':>6}{'gn':>3} | {'maxd':>5}{'exact%':>8}{'<=1%':>7} 判定")
nfail=0
for c in cfgs:
    mode,qm,M,H2,cl,al,gn=c
    res,err=run(mode,qm,M,H2,cl,al,gn)
    if err: print(f"{mode:>4}{qm:>2}{M:>4}{H2:>5}{cl:>6}{str(al):>6}{gn:>3} | ERROR {err}"); nfail+=1; continue
    md,ex,le=res; ok=md<=1; nfail+=0 if ok else 1
    print(f"{mode:>4}{qm:>2}{M:>4}{H2:>5}{cl:>6.1f}{str(al):>6}{gn:>3} | {md:>5}{ex:>7.1f}%{le:>6.1f}% {'PASS' if ok else 'FAIL'}")
print(f"\n=== 总: {len(cfgs)-nfail}/{len(cfgs)} PASS (atol=1,rtol=0) ===")
