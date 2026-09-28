from pathlib import Path
import json,shutil,subprocess,os
R=Path(__file__).parent;old=Path('/home/s00940320/mxa8w4_search_fix_20260917/r7');new=R/'model_diagnostics';new.mkdir(exist_ok=True);shutil.copytree(old/'source',new/'source');shutil.copy2(old/'probe.cpp',new/'probe.cpp')
p=next((new/'source').rglob('*swat_tiling_solver.cpp'));s=p.read_text();s='#include <cstdio>\n'+s
needle='    score.cycles = pipelineCycles(ubBufferNum_);';extra='''
    if (!minimumAivWork && shape_.m == 1UL) {
        std::fprintf(stderr, "MODEL n=%llu k=%llu kl=%llu tiles=%llu stages=%.0f total=%.1f cube=%.1f aiv=%.1f aicFeed=%.1f memory=%.1f depth=%.1f fillDrain=%.1f stageTransition=%.1f firstL0=%.1f fixpipe=%.1f\\n",
            (unsigned long long)runInfo_.baseN, (unsigned long long)runInfo_.baseK,
            (unsigned long long)kL1, (unsigned long long)work.maxTileCount,
            stageCount, score.cycles, cube, aiv, aicFeed, memory,
            depthBound(ubBufferNum_, model_.hbmBytesPerCycle), fillDrain, stageTransition,
            invariant->firstL0Cycles, invariant->fixpipeCycles);
    }
''';assert s.count(needle)==1;p.write_text(s.replace(needle,needle+extra))
cmds=json.load((old/'compile_commands.json').open())
for i,c in enumerate(cmds):
 argv=[s.replace(str(old),str(new)) for s in c['argv']]
 with (new/f'compile_{i}.log').open('w') as f:subprocess.run(argv,stdout=f,stderr=subprocess.STDOUT,check=True)
lines=['V4 1 7168 36864 bf16 1 0 manual 16 256 128 256 7168 4 4','N64 1 7168 36864 bf16 1 0 manual 16 64 512 1024 7168 4 4','N96 1 7168 36864 bf16 1 0 manual 16 96 320 640 7680 4 4']
(new/'request.tsv').write_text('\n'.join(lines)+'\n');env=dict(os.environ,PROBE_HBM_BYTES_PER_CYCLE='992',PROBE_L2_BYTES_PER_CYCLE='3200',PROBE_CORE_FREQ_GHZ='1.65',PROBE_VECTOR_FREQ_GHZ='1.65')
with (new/'result.jsonl').open('w') as o,(new/'model.log').open('w') as e:subprocess.run([str(new/'probe'),'32','253952','524288','65536','65536','262144','134217728',str(new/'request.tsv')],env=env,stdout=o,stderr=e,check=True)
print((new/'model.log').read_text())
