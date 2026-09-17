import json,subprocess,shutil,difflib,os,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
R=Path('/home/s00940320/mxa8w4_search_fix_20260917/r7')
P=Path('/home/s00940320/ops-nn')
rel=Path('matmul/quant_batch_matmul_v4/op_host/op_tiling/arch35/quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.cpp')
original={ext:(P/rel.with_suffix(ext)).read_text() for ext in ['.cpp','.h']}
cpp=original['.cpp']; h=original['.h']
def sub(a,b):
 global cpp
 assert cpp.count(a)==1,(a[:100],cpp.count(a))
 cpp=cpp.replace(a,b)
h=h.replace('        uint64_t maxWeightN = 0UL;','        uint64_t maxWeightN = 0UL;\n        // Largest actual SWAT fragment, for the one-time M1 stream startup.\n        uint64_t maxSingleWeightN = 0UL;')
sub('    uint64_t scheduled = 0UL;\n    uint64_t coreIdx = 0UL;','    uint64_t scheduled = 0UL;\n    uint64_t coreIdx = 0UL;\n    uint64_t maxSingleWeightN = 0UL;')
sub('        auto& c = work[core];\n        c.tileCount += count;','        auto& c = work[core];\n        if (count != 0UL) {\n            maxSingleWeightN = std::max(maxSingleWeightN, Align(n, BLOCK_CUBE_SIZE));\n        }\n        c.tileCount += count;')
sub('    GeometryWork result;\n    result.usedCores = cores;','    GeometryWork result;\n    result.maxSingleWeightN = maxSingleWeightN;\n    result.usedCores = cores;')
sub('    float fillDrain = 0.0F;\n    if (!minimumAivWork)', '''    float fillDrain = 0.0F;
    float aicBoundary = 0.0F;
    const bool singleRowStream = shape_.m == 1UL && weightNz_ && !hasBias_;
    if (!minimumAivWork)''')
sub('''            work.maxTileCount * (N_TILE_TRANSITION_CYCLES + scaleWindows * NUM_TWO * DMA_START_CYCLES);

    }''','''            work.maxTileCount * (N_TILE_TRANSITION_CYCLES + scaleWindows * NUM_TWO * DMA_START_CYCLES);

        if (singleRowStream) {
            // AIV UB/L1 credits persist across N tasks; the first converted
            // slice fills this producer stream once, not once per N task.
            // Use an actual SWAT fragment upper bound, including merged tails.
            const float firstN = static_cast<float>(work.maxSingleWeightN);
            const float firstSlice = firstN * std::min(shape_.k, runInfo_.kBubSize);
            const float vectorStartup = firstSlice / INT4_PACK_NUM / AIV_MTE2_BYTES_PER_CYCLE +
                firstSlice / model_.vectorElementsPerCycle + firstSlice / AIV_MTE3_BYTES_PER_CYCLE;
            const float aScaleStartup = std::min(shape_.k, kL1) + (1.0F + firstN) *
                Align(std::min(shape_.k, runInfo_.tileShapeScaleKL1), K_ALIGN_SIZE_MX_L1) /
                    matmul_v4::MX_GROUP_SIZE;
            const float firstL0 = (BLOCK_CUBE_SIZE + firstN) *
                (std::min(Align(shape_.k, K_ALIGN_SIZE_MX_L1), runInfo_.baseK) * 1.03125F) /
                    MTE1_BYTES_PER_CYCLE;
            fillDrain = std::max(vectorStartup, aScaleStartup / AIC_MTE2_BYTES_PER_CYCLE) + firstL0;
            // Scale windows and L0C/Fixpipe boundaries still serialize the AIC
            // consumer. They may overlap independent AIV conversion/GM reads.
            // Retain the existing empirical N-transition proxy unchanged; it
            // is not measured hardware latency. Scale bytes below constrain a
            // local AIC pipe; GM traffic already contains them and is unchanged.
            const float scaleBytes = static_cast<float>(work.maxActivationM + work.maxWeightN) *
                Align(shape_.k, K_ALIGN_SIZE_MX_L1) / matmul_v4::MX_GROUP_SIZE;
            aicBoundary = invariant->fixpipeCycles + scaleBytes / AIC_MTE2_BYTES_PER_CYCLE +
                work.maxTileCount * (N_TILE_TRANSITION_CYCLES + scaleWindows * NUM_TWO * DMA_START_CYCLES);
        }
    }''')
sub('''        return std::max(cube, producer) + fillDrain + exposedStage;''','''        // AIC boundaries cannot overlap the same consumer's compute/feed,
        // but the independent persistent B producer can run during them.
        const float consumer = singleRowStream ? std::max(cube, aicFeed) + aicBoundary : cube;
        return std::max(consumer, producer) + fillDrain + exposedStage;''')
sub('''            if (CeilDiv(totalBlocks, platform_.aicNum) > rounds) {
                break;
            }''','''            // M1 has one continuous B stream across N. More N waves need not
            // mean more KL handoffs, so retain the existing finite N boundary
            // candidates and let their resource/work lower bounds rank them.
            const bool singleRowStream = shape_.m == 1UL && weightNz_ && !hasBias_;
            if (!singleRowStream && CeilDiv(totalBlocks, platform_.aicNum) > rounds) {
                break;
            }''')
patch=''
for ext,data in [('.cpp',cpp),('.h',h)]:
 patch+=''.join(difflib.unified_diff(original[ext].splitlines(True),data.splitlines(True),fromfile='a/'+str(rel.with_suffix(ext)),tofile='b/'+str(rel.with_suffix(ext))))
(D/'m1_stream_model.patch').write_text(patch)
for variant in ['baseline','candidate']:
 O=D/variant;O.mkdir(exist_ok=True)
 shutil.copytree(R/'source',O/'source',dirs_exist_ok=True)
 shutil.copyfile(R/'probe.cpp',O/'probe.cpp')
 for ext in ['.cpp','.h']:
  (O/'source'/rel.with_suffix(ext)).write_text(original[ext] if variant=='baseline' else cpp if ext=='.cpp' else h)
 commands=[]
 for i,row in enumerate(json.loads((R/'compile_commands.json').read_text())):
  cmd=[x.replace(str(R),str(O)) for x in row['argv']];commands.append({'argv':cmd})
  out=subprocess.run(cmd,capture_output=True);(O/f'compile{i}.log').write_bytes(out.stdout+out.stderr)
  assert out.returncode==0,(variant,i,out.stderr[-3000:])
 (O/'compile_commands.json').write_text(json.dumps(commands,indent=2))
 print('compiled',variant,flush=True)
manifest={'production_commit':subprocess.check_output(['git','-C',str(P),'rev-parse','HEAD']).decode().strip(),'dependency_snapshot':str(R),'NPU_actions':False,'source_sha256':{ext:hashlib.sha256(data.encode()).hexdigest() for ext,data in original.items()}}
(D/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
