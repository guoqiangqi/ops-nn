from pathlib import Path
import shutil,json,subprocess,os
R=Path(__file__).parent;old=Path('/home/s00940320/mxa8w4_search_fix_20260917/r7');new=R/'manual_n64';shutil.copy2(old/'probe.cpp',new/'probe.cpp')
for i,c in enumerate(json.load((old/'compile_commands.json').open())):
 argv=[x.replace(str(old),str(new)) for x in c['argv']]
 with (new/f'cpu_compile_{i}.log').open('w') as f:subprocess.run(argv,stdout=f,stderr=subprocess.STDOUT,check=True)
(new/'request.tsv').write_text('MAIN01 1 7168 36864 bf16 1 0 auto 0 0 0 0 0 0 0\n');env=dict(os.environ,PROBE_HBM_BYTES_PER_CYCLE='992',PROBE_L2_BYTES_PER_CYCLE='3200',PROBE_CORE_FREQ_GHZ='1.65',PROBE_VECTOR_FREQ_GHZ='1.65')
p=subprocess.run([str(new/'probe'),'32','253952','524288','65536','65536','262144','134217728',str(new/'request.tsv')],env=env,capture_output=True,text=True,check=True);(new/'auto.jsonl').write_text(p.stdout);a=json.loads(p.stdout);b=next(r for r in json.load((R/'m1_search_candidates.json').open()) if r['variant']=='N64_K512_KL1024_44');assert a['tiling_words']==b['tiling_words'];assert a['cores']==b['cores'];out=dict(all_30_words_equal=True,swat_tiles_equal=True,tiling_words=a['tiling_words']);(new/'tiling_equality.json').write_text(json.dumps(out,indent=2));print(out)
