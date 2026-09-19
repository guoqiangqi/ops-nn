import json,sys
from pathlib import Path
R=Path(__file__).parent;variant=sys.argv[1];out={}
for profile in ['PR','DT','DT9582']:
 a=[json.loads(l) for l in (R/'baseline/matrix'/f'{profile}.jsonl').read_text().splitlines()]
 b=[json.loads(l) for l in (R/variant/'matrix'/f'{profile}.jsonl').read_text().splitlines()]
 assert len(a)==len(b)==5639
 assert all(x['tag']==y['tag'] and y['valid'] and y['exact_cover'] and y['scheduler_aic_aiv_equal'] for x,y in zip(a,b))
 out[profile]=dict(total=len(a),changed=[dict(tag=x['tag'],old=x['tiling_words'],new=y['tiling_words']) for x,y in zip(a,b) if x['tiling_words']!=y['tiling_words']],score_changed=[x['tag'] for x,y in zip(a,b) if x['score']!=y['score']])
 print(profile,len(out[profile]['changed']),len(out[profile]['score_changed']))
(R/variant/'matrix/comparison.json').write_text(json.dumps(out,indent=2)+'\n')
