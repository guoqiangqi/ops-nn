import json,subprocess
from pathlib import Path
R=Path(__file__).parent
for variant in ['baseline','candidate']:
 O=R/variant
 cmd=next(x['argv'] for x in json.loads((O/'commands.json').read_text()) if str(O/'probe.cpp') in x['argv'])
 cmd=[str(R/'host_bench.cpp') if x==str(O/'probe.cpp') else str(O/'host_bench') if x==str(O/'probe') else x for x in cmd]
 with (O/'host_bench_build.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
