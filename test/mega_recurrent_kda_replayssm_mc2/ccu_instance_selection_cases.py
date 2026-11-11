"""Compile/run the production selector against deterministic query callbacks."""
from pathlib import Path
import ctypes
import subprocess

ROOT = Path(__file__).resolve().parent
source = (ROOT / 'mega_recurrent_kda_replayssm_mc2.cpp').read_text()
block = source.split('// BEGIN BORROWED_INSTANCE_SELECTION\n', 1)[1].split('// END BORROWED_INSTANCE_SELECTION', 1)[0]
test = r'''
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <iostream>
using HcclResult=int;
using HcclComm=void*;
using CcuInsHandle=uint64_t;
constexpr int HCCL_SUCCESS=0,HCCL_E_UNAVAIL=7,HCCL_E_NOT_SUPPORT=5;
static void Check(int code,const char* label){if(code)throw std::runtime_error(std::string(label)+" status="+std::to_string(code));}
''' + block + r'''
static int assignedCalls=0,legacyCalls=0,assignedStatus=0,legacyStatus=0;
static uint32_t assignedCount=1,legacyCount=1;
static uint64_t assignedHandle=101,legacyHandle=202;
static int Assigned(void*,uint64_t* h,uint32_t* n){++assignedCalls;h[0]=assignedHandle;*n=assignedCount;return assignedStatus;}
static int Legacy(void*,uint64_t* h,uint32_t* n){++legacyCalls;h[0]=legacyHandle;*n=legacyCount;return legacyStatus;}
static void Reset(){assignedCalls=legacyCalls=assignedStatus=legacyStatus=0;assignedCount=legacyCount=1;assignedHandle=101;legacyHandle=202;}
static int cases=0;
static void Failure(QueryCcuInstance a,const char* text){bool failed=false;try{SelectBorrowedInstance(nullptr,a,Legacy);}catch(const std::runtime_error& e){failed=true;assert(std::string(e.what()).find(text)!=std::string::npos);}assert(failed);++cases;}
int main(){
 Reset();auto s=SelectBorrowedInstance(nullptr,Assigned,Legacy);assert(s.handle==101 && std::string(s.query)=="HcclCommQueryAssignedCcuIns");assert(assignedCalls==1 && legacyCalls==0);++cases;
 Reset();s=SelectBorrowedInstance(nullptr,nullptr,Legacy);assert(s.handle==202 && assignedCalls==0 && legacyCalls==1);++cases;
 for(int status:{HCCL_E_UNAVAIL,HCCL_E_NOT_SUPPORT}){Reset();assignedStatus=status;s=SelectBorrowedInstance(nullptr,Assigned,Legacy);assert(s.handle==202 && assignedCalls==1 && legacyCalls==1);++cases;}
 for(int status:{1,2,4,15}){Reset();assignedStatus=status;Failure(Assigned,"query assigned CCU instance status=");assert(legacyCalls==0);}
 for(uint32_t count:{0u,2u}){Reset();assignedCount=count;Failure(Assigned,"assigned CCU query returned invalid instance set");assert(legacyCalls==0);}
 Reset();assignedHandle=0;Failure(Assigned,"assigned CCU query returned invalid instance set");assert(legacyCalls==0);
 Reset();legacyCount=0;Failure(nullptr,"legacy CCU query returned invalid instance set");
 Reset();legacyHandle=0;Failure(nullptr,"legacy CCU query returned invalid instance set");
 Reset();legacyStatus=15;Failure(nullptr,"query legacy caller CCU instance status=15");
 // A valid assigned handle is authoritative; a later budget failure must not
 // cause the selector to query/create an alternate communicator-owned handle.
 Reset();assignedHandle=16;s=SelectBorrowedInstance(nullptr,Assigned,Legacy);assert(s.handle==16 && legacyCalls==0);++cases;
 assert(cases==15);std::cout<<"SELECTOR_CASES_PASSED "<<cases<<std::endl;
}
'''
path = ROOT / 'selector-test.cpp'
path.write_text(test)
subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror', str(path), '-o', str(ROOT / 'selector-test')], check=True)
subprocess.run([str(ROOT / 'selector-test')], check=True)
# Use the production provider-scoped resolver with LOCAL dependencies. A weak
# upper-layer stub must neither mask a real API nor masquerade as an absent API.
resolver=source.split('// BEGIN ASSIGNED_QUERY_RESOLUTION\n',1)[1].split('// END ASSIGNED_QUERY_RESOLUTION',1)[0]
for label,anchor,present in [('modern','LegacyAnchorModern',True),('absent','LegacyAnchorAbsent',False)]:
 dependency=f'extern "C" int {anchor}(){{return 100;}}\n'
 if present:dependency+='extern "C" int HcclCommQueryAssignedCcuIns(){return 101;}\n'
 (ROOT/f'{label}-symbol.cpp').write_text(dependency)
 caller='#include <dlfcn.h>\n#include <stdexcept>\n'+resolver+f'\nextern "C" int {anchor}();\n'
 caller+='extern "C" __attribute__((weak)) int HcclCommQueryAssignedCcuIns(){return -99;}\n'
 caller+=f'extern "C" int ProbeLocalLookup(){{auto f=reinterpret_cast<int(*)()>(ResolveAssignedQuery(reinterpret_cast<const void*>(&{anchor})));return f?f():-1;}}\n'
 (ROOT/f'{label}-caller.cpp').write_text(caller)
 subprocess.run(['g++','-shared','-fPIC',str(ROOT/f'{label}-symbol.cpp'),'-o',str(ROOT/f'lib{label}-symbol.so')],check=True)
 subprocess.run(['g++','-shared','-fPIC',str(ROOT/f'{label}-caller.cpp'),f'-L{ROOT}','-Wl,--no-as-needed',f'-l{label}-symbol','-ldl',f'-Wl,-rpath,{ROOT}','-o',str(ROOT/f'{label}-caller.so')],check=True)
 local=ctypes.CDLL(str(ROOT/f'{label}-caller.so'),mode=ctypes.RTLD_LOCAL)
 assert local.ProbeLocalLookup()==(101 if present else -1)
print('OPTIONAL_SYMBOL_PROVIDER_AND_WEAK_STUB_CASES_PASSED 2',flush=True)
