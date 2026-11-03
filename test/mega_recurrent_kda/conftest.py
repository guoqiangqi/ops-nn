"""Pinned installed SDK/CANN provenance and external pytest evidence."""
import fcntl,hashlib,importlib.metadata,json,os,sys,time
from pathlib import Path
import pytest

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.dont_write_bytecode=True
RUN=Path(os.environ['MKDA_RUN_DIR']).resolve()
assert not RUN.is_relative_to(REPO.resolve()),'Test evidence must remain outside the repository'
RUN.mkdir(parents=True,exist_ok=True)
REPORTS=[];FROZEN={};STARTED=time.time();PACKAGE_RECORD=None;PACKAGE_SHA=None
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def pytest_configure(config):
 global FROZEN,PACKAGE_RECORD,PACKAGE_SHA
 config.addinivalue_line('markers','interception: complete operator rejection and atomicity checks')
 config.addinivalue_line('markers','functional: exactly ten representative Mega/Commit cases')
 config.addinivalue_line('markers','npu: requires real Ascend device execution')
 assert sys.executable=='/opt/conda/envs/wjf/bin/python'
 import cannbotdsl,torch,torch_npu
 dist=importlib.metadata.distribution('cannbot-dsl');assert dist.version=='0.8.0'
 assert Path(cannbotdsl.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
 assert Path(os.environ['ASCEND_HOME_PATH']).resolve()==Path('/home/w00947517/Ascend921/cann-9.2.1').resolve()
 PACKAGE_RECORD=Path(dist._path)/'RECORD';PACKAGE_SHA=digest(PACKAGE_RECORD)
 paths=[p for p in HERE.rglob('*') if p.is_file() and p.suffix in ('.py','.json','.sh')]
 paths += [REPO/rel for rel in ['samples/mega_recurrent_kda/mega_recurrent_kda.py','samples/mega_recurrent_kda/_kda_guards.py','samples/commit_recurrent_kda/commit_recurrent_kda.py']]
 FROZEN={str(p.relative_to(REPO)):digest(p) for p in paths}
 (RUN/'provenance.json').write_text(json.dumps(dict(python=sys.executable,package=dist.version,package_import=cannbotdsl.__file__,
  package_record_sha256=PACKAGE_SHA,torch=torch.__version__,torch_npu=torch_npu.__version__,
  cann_env='/home/w00947517/Ascend921/cann-9.2.1/set_env.sh',ascend_home=os.environ['ASCEND_HOME_PATH'],
  repo=str(REPO),command=sys.argv,source_sha256=FROZEN,ttk_used=False,performance_collected=False,seed=3),indent=2))

def pytest_collection_finish(session):
 selected=[dict(nodeid=item.nodeid,kind='FUNCTIONAL' if item.get_closest_marker('functional') else 'INTERCEPTION',requires_npu=item.get_closest_marker('npu') is not None) for item in session.items]
 (RUN/'selected.json').write_text(json.dumps(selected,indent=2))

@pytest.fixture(scope='session')
def npu_session():
 import torch,torch_npu
 lock=Path('/var/lock/cannbot-ci/npu-test.lock.device-0');lock.parent.mkdir(parents=True,exist_ok=True)
 with lock.open('a') as handle:
  fcntl.flock(handle,fcntl.LOCK_EX)
  torch.npu.set_device(0);torch.npu.init()
  assert torch.npu.is_available()
  yield
  torch.npu.synchronize()

@pytest.fixture(autouse=True)
def require_real_npu_only_when_marked(request):
 if request.node.get_closest_marker('npu'):request.getfixturevalue('npu_session')

def pytest_runtest_logreport(report):
 if report.when=='call' or report.failed:
  error=report.longreprtext if report.failed else None
  environment=bool(error and any(word in error for word in ('TsdOpen','507033','rtGetDevice','drvGetDevice')))
  REPORTS.append(dict(nodeid=report.nodeid,phase=report.when,outcome=report.outcome,error=error,
    failure_kind='ENVIRONMENT_ERROR' if environment else 'TEST_FAILURE' if report.failed else None))
  (RUN/'results.json').write_text(json.dumps(REPORTS,indent=2))

def pytest_sessionfinish(session,exitstatus):
 unchanged=all((REPO/rel).exists() and digest(REPO/rel)==sha for rel,sha in FROZEN.items())
 package_unchanged=PACKAGE_RECORD is not None and digest(PACKAGE_RECORD)==PACKAGE_SHA
 if not unchanged or not package_unchanged:session.exitstatus=1
 (RUN/'completed.json').write_text(json.dumps(dict(exit_code=int(session.exitstatus),source_unchanged=unchanged,
  package_unchanged=package_unchanged,passed=sum(r['outcome']=='passed' for r in REPORTS),
  failed=sum(r['outcome']=='failed' for r in REPORTS),seconds=time.time()-STARTED,ttk_used=False,performance_collected=False),indent=2))
