#!/usr/bin/env bash
set -eo pipefail
source /home/sunduiyang/mxa8w4-dt/env.sh
experiment_root=/home/sunduiyang/mxa8w4-dt
suite_root=/home/sunduiyang/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4/v4
archive_root="$suite_root/results_950dt"
python3 "$experiment_root/analyze_results.py" --full "$experiment_root/full" --focus "$experiment_root/focus" --cases "$suite_root/cases583.json" --output "$archive_root" > "$experiment_root/logs/analyze_full_focus.log"
python3 "$experiment_root/analyze_extended.py" "$experiment_root/extended" "$archive_root/extended" > "$experiment_root/logs/analyze_extended.log"
mkdir "$archive_root/environment"
python3 - <<'PY'
import gzip,json,shutil
from pathlib import Path
r=Path('/home/sunduiyang/mxa8w4-dt');dst=Path('/home/sunduiyang/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4/v4/results_950dt/environment')
p=r/'manifest.json';m=json.loads(p.read_text());m['stage']='All formal focus/full/extended measurements completed; results archived';p.write_text(json.dumps(m,indent=2))
for name in ['manifest.json','requirements.lock','env.sh','Ascend950DT_9582.ini','device_initial.json','torch_device.json','extended_cases_950dt.json','run_baselines.sh','run_extended.sh','resume_focus.py','resume_full.py','analyze_results.py','analyze_extended.py','make_workbook.py','make_report.py','archive_results.sh']:
 shutil.copy2(r/name,dst/name)
for name in ['build_v4_final.log','install_v4.log','focus.log','focus_resume.log','full.log','full_resume.log']:
 with (r/'logs'/name).open('rb') as f,gzip.open(dst/(name+'.gz'),'wb') as g:shutil.copyfileobj(f,g)
for directory in (r/'logs').glob('startup_failure_*'):
 if directory.is_dir():shutil.copytree(directory,dst/directory.name)
PY
python3 "$experiment_root/make_workbook.py" "$archive_root"
python3 "$experiment_root/make_report.py" "$archive_root" "$suite_root/REPORT_950DT.md"
cp "$experiment_root/verify_950dt_results.py" "$suite_root/verify_950dt_results.py"
python3 - <<'PY'
import hashlib,json
from pathlib import Path
root=Path('/home/sunduiyang/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4/v4/results_950dt')
entries=[]
for p in sorted(root.rglob('*')):
 if p.is_file() and p!=root/'artifacts.json':
  with p.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
  entries.append(dict(path=str(p.relative_to(root)),size=p.stat().st_size,sha256=digest))
(root/'artifacts.json').write_text(json.dumps(entries,indent=2))
PY
python3 "$suite_root/verify_950dt_results.py" | tee "$experiment_root/logs/verify_950dt_results.log"
