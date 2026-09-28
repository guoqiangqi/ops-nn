import hashlib,json,shutil
from pathlib import Path
R=Path(__file__).parent;NN=Path('/home/s00940320/ops-nn')
base=Path('/home/s00940320/mxa8w4_pr_recovery_20260919/single_row_service/package');out=R/'candidate/package';out.parent.mkdir(exist_ok=True)
assert not out.exists();shutil.copytree(base,out,symlinks=True)
lib=Path('op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64/libcust_opmaster_rt2.0.so')
shutil.copy2(NN/'build/libcust_opmaster_rt2.0.so',out/lib)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
changed=[str(p.relative_to(out)) for p in out.rglob('*') if p.is_file() and sha(p)!=sha(base/p.relative_to(out))]
assert sorted(changed)==sorted([str(lib),'op_impl/ai_core/tbe/op_tiling/liboptiling.so']),changed
stem='quant_batch_matmul_v4_weight_quant_mx_swat_tiling_';d=NN/'matmul/quant_batch_matmul_v4/op_host/op_tiling/arch35'
manifest=dict(baseline_package=str(base),candidate_package=str(out),baseline_commit='54f19f192',ops_tensor_commit='d759c02d24ec8992c514229524431cff94fff5cd',changed_files=changed,baseline_host_sha256=sha(base/lib),candidate_host_sha256=sha(out/lib),source_sha256={str(p.relative_to(NN)):sha(p) for p in d.glob(stem+'*') if p.suffix in ['.h','.cpp']})
(R/'package_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(manifest)
