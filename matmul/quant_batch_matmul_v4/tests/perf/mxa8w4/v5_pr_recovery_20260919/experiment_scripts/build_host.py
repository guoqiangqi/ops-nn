import argparse,hashlib,json,shlex,shutil,subprocess
from pathlib import Path
R=Path(__file__).parent;NN=Path('/home/s00940320/ops-nn');B=NN/'build';NAME='quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.cpp'
p=argparse.ArgumentParser();p.add_argument('variant');a=p.parse_args();out=R/a.variant
base=Path('/home/s00940320/mxa8w4_v5_950pr_20260919/install/vendors/custom_nn');pkg=out/'package';assert not pkg.exists();shutil.copytree(base,pkg,symlinks=True)
entry=next(x for x in json.loads((B/'compile_commands.json').read_text()) if x['file'].endswith(NAME));cmd=shlex.split(entry['command']);cmd.insert(1,'-I'+str(NN/'matmul/quant_batch_matmul_v4/op_host/op_tiling/arch35'));cmd[cmd.index('-o')+1]=str(out/'host_solver.o');cmd[cmd.index('-c')+1]=str(out/NAME)
with (out/'host_compile.log').open('w') as f:subprocess.run(cmd,cwd=entry['directory'],stdout=f,stderr=subprocess.STDOUT,check=True)
link=shlex.split((B/'CMakeFiles/cann-ops-nn-custom_linux-x86_64_ascendc_cust_opmaster.dir/link.txt').read_text());link=[str(out/'host_solver.o') if x.endswith(NAME+'.o') else x for x in link];lib=pkg/'op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64/libcust_opmaster_rt2.0.so';link[link.index('-o')+1]=str(lib)
with (out/'host_link.log').open('w') as f:subprocess.run(link,cwd=B,stdout=f,stderr=subprocess.STDOUT,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();changes=[]
for f in pkg.rglob('*'):
 if f.is_file() and sha(f)!=sha(base/f.relative_to(pkg)):changes.append(str(f.relative_to(pkg)))
assert changes==['op_impl/ai_core/tbe/op_tiling/liboptiling.so','op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64/libcust_opmaster_rt2.0.so'] or sorted(changes)==sorted(['op_impl/ai_core/tbe/op_tiling/liboptiling.so','op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64/libcust_opmaster_rt2.0.so']),changes
(out/'host_build.json').write_text(json.dumps(dict(compile=cmd,link=link,host_sha256=sha(lib),changed_files=changes,source_sha256=sha(out/NAME)),indent=2)+'\n');print(pkg)
