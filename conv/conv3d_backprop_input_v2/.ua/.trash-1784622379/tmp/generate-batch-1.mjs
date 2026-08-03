import fs from 'fs';
import path from 'path';

const ua = path.resolve('.ua');
const input = JSON.parse(fs.readFileSync(path.join(ua, 'tmp/ua-file-analyzer-input-1.json'), 'utf8'));
const extracted = JSON.parse(fs.readFileSync(path.join(ua, 'tmp/ua-file-extract-results-1.json'), 'utf8'));

const filePurpose = p => {
  const n = path.basename(p);
  if (p.startsWith('examples/')) return '演示 Conv3DBackpropInputV2 ACLNN 接口的端到端调用，负责构造张量、初始化运行环境、执行反向输入计算并校验运行结果。';
  if (n.includes('inner_product_tiling.cpp')) return '实现 Conv3D 反向输入的通用 inner-product tiling 主流程，涵盖形状与数据类型分析、策略选择、知识库查询、基础块搜索、工作空间计算及 tiling 数据落盘。';
  if (n.includes('kernel_split_fullLoad_tiling.cpp')) return '实现 kernel-split 场景下的全载 tiling 策略，在 L0/L1 容量约束内调整基础块并计算 K 方向步长。';
  if (n.includes('kernel_split_tiling.cpp')) return '实现 kernel-split tiling 策略的能力判定、H/HW 切分选择、基础块收缩、工作空间计算和运行参数生成。';
  if (n.includes('fullLoad_tiling.cpp')) return '实现常规全载 tiling 策略，评估适用性并计算基础 M/N/K、单核任务和 K 步长。';
  if (n.includes('small_shape_tiling.cpp')) return '实现小 shape 专用 tiling 策略，针对低计算量场景调整单核负载与 L0 缓冲区配置。';
  if (n.includes('tiling.h')) return '声明对应 tiling 策略类及其能力判断、切分和参数生成接口，供 host 侧策略调度使用。';
  if (n.includes('common.h')) return '定义 arch35 host tiling 共用常量、辅助类型和基础约束，为各 tiling 策略共享参数语义。';
  if (n.includes('tiling_data')) return '定义 host 与 device kernel 之间传递的 Conv3D 反向输入 tiling 数据结构和寄存宏。';
  if (n.includes('init_output')) return '提供 device 侧输出张量初始化逻辑，在计算前按任务切分清零或准备输出缓冲区。';
  if (n.includes('vec_transpose')) return '实现 device 侧向量转置与数据搬运辅助逻辑，用于适配 Conv3D 反向输入的数据布局。';
  if (n.includes('kernel_split_block')) return '实现 kernel-split 路径的 device 计算块，组织切分卷积的载入、矩阵计算与结果写回。';
  if (n.includes('rowc_block')) return '实现 RowC 路径的 device 计算块，按输出通道与空间维度调度数据搬运和矩阵计算。';
  if (n.includes('block_base')) return '定义 Conv3D 反向输入 device 计算块的公共基类能力，封装地址计算、流水同步和共享状态。';
  if (n.includes('arch35')) return '作为 arch35 kernel 聚合入口，连接 tiling 数据、实现配置及不同计算路径。';
  if (n.includes('config_base')) return '定义 Conv3D 反向计算的基础编译期配置、模板参数和硬件相关常量。';
  if (n.includes('common_func')) return '提供 Conv3D 反向计算 kernel 共用的地址、切分、边界和数据搬运辅助逻辑。';
  if (n.includes('_config')) return '定义 Conv3D 反向输入 kernel 的编译期配置与类型组合。';
  if (n.includes('_impl')) return '聚合 Conv3D 反向输入 kernel 的具体实现依赖，形成实现层入口。';
  if (n.includes('_intf')) return '声明 Conv3D 反向输入 kernel 的对外模板接口并衔接实现层。';
  return '汇总 Conv3D 反向输入 kernel 的核心声明与实现入口，供 arch35 调度代码引用。';
};

const functionSummary = n => {
  if (/IsCapable/.test(n)) return '依据 shape、格式、数据类型和硬件资源约束判断当前 tiling 策略是否适用。';
  if (/Do(Op|LibApi)Tiling/.test(n)) return '执行该策略的 tiling 主流程，完成基础块规划并生成运行所需参数。';
  if (/GetShape|ShapeAttrs|PublicShape/.test(n)) return '读取并规范化输入 shape、格式及卷积属性，为后续切分决策建立统一参数。';
  if (/Tiling(Data|RunInfo|Condition)|SetCommon/.test(n)) return '将计算得到的切分方案和运行信息写入 tiling 数据结构。';
  if (/Workspace/.test(n)) return '根据切分模式和并行任务数量计算或更新 workspace 容量。';
  if (/BaseM|BaseN|BaseK|BaseMNK|BasicBlock/.test(n)) return '搜索并调整基础 M/N/K 计算块，使其满足片上存储与并行度约束。';
  if (/L1|L0|LoadB|FullLoad/.test(n)) return '评估片上 L0/L1 缓冲区容量与加载策略，修正 ping-pong 或全载配置。';
  if (/KernelSplit|SplitK/.test(n)) return '分析并配置 kernel 或 K 维切分模式，生成相应分段与并行信息。';
  if (/Dtype|Format|C04|VecTrans/.test(n)) return '分析数据类型与格式组合，选择兼容的 C04 或向量转置优化路径。';
  if (/Print/.test(n)) return '输出 tiling 输入、运行参数或最终摘要，辅助调试与问题定位。';
  if (/Translate/.test(n)) return '在知识库返回结构与本算子 tiling 数据结构之间转换运行参数。';
  if (/Repo|Knowledge/.test(n)) return '构造知识库查询参数并尝试复用已知高性能 tiling 方案。';
  if (/Init|Reset/.test(n)) return '初始化或重置 tiling 计算所需的内部状态与基础参数。';
  if (/Check|Legal|Valid|Aligned|Equal|Match/.test(n)) return '校验候选 tiling 参数是否满足形状、对齐、容量和硬件执行约束。';
  if (/Shrink|Adjust|Update|Apply/.test(n)) return '在资源或合法性约束下收缩、调整并更新候选 tiling 参数。';
  if (/SetSingleCore|SetRun/.test(n)) return '计算并记录单核任务量、核间切分和最终运行信息。';
  if (n === 'main') return '初始化示例参数并驱动 ACLNN Conv3D 反向输入测试流程。';
  if (/Test/.test(n)) return '创建输入输出张量并调用 ACLNN 接口执行 Conv3D 反向输入示例。';
  return `实现 ${n} 对应的 tiling 辅助计算或运行参数处理逻辑。`;
};

const complexity = lines => lines > 200 ? 'complex' : lines >= 50 ? 'moderate' : 'simple';
const fnComplexity = f => (f.endLine - f.startLine + 1) > 80 ? 'complex' : (f.endLine - f.startLine + 1) >= 25 ? 'moderate' : 'simple';
const results = new Map(extracted.results.map(x => [x.path, x]));
const perFile = [];

for (const bf of [...input.batchFiles].sort((a,b) => a.path.localeCompare(b.path))) {
  const r = results.get(bf.path);
  const fileId = `file:${bf.path}`;
  const nodes = [{
    id:fileId, type:'file', name:path.basename(bf.path), filePath:bf.path,
    summary:filePurpose(bf.path),
    tags: bf.path.startsWith('examples/') ? ['示例','aclnn','端到端验证'] : bf.path.startsWith('op_host/') ? ['tiling','host侧','arch35'] : ['kernel','device侧','arch35'],
    complexity:complexity(r.nonEmptyLines),
    languageNotes: bf.path.endsWith('.h') ? '采用 C++ 模板与头文件内联实现组织 Ascend C 编译期特化。' : '采用 C++ 实现 host 侧 tiling 策略与硬件资源约束搜索。'
  }];
  const edges = [];
  const exported = new Set((r.exports || []).map(e => e.name));
  for (const f of (r.functions || [])) {
    const len=f.endLine-f.startLine+1;
    if (len < 10 && !exported.has(f.name)) continue;
    const id=`function:${bf.path}:${f.name}`;
    nodes.push({id,type:'function',name:f.name,filePath:bf.path,lineRange:[f.startLine,f.endLine],summary:functionSummary(f.name),tags:['tiling','策略函数','arch35'],complexity:fnComplexity(f)});
    edges.push({source:fileId,target:id,type:'contains',direction:'forward',weight:1.0});
    if(exported.has(f.name)) edges.push({source:fileId,target:id,type:'exports',direction:'forward',weight:0.8});
  }
  for (const target of input.batchImportData[bf.path] || []) edges.push({source:fileId,target:`file:${target}`,type:'imports',direction:'forward',weight:0.7});
  perFile.push({path:bf.path,nodes,edges});
}

const nodeCount=perFile.reduce((n,x)=>n+x.nodes.length,0), edgeCount=perFile.reduce((n,x)=>n+x.edges.length,0);
const parts=Math.ceil(Math.max(nodeCount/60,edgeCount/120));
const groupSize=Math.ceil(perFile.length/parts);
for(let i=0;i<parts;i++){
  const group=perFile.slice(i*groupSize,(i+1)*groupSize);
  const graph={nodes:group.flatMap(x=>x.nodes),edges:group.flatMap(x=>x.edges)};
  fs.writeFileSync(path.join(ua,`intermediate/batch-1-part-${i+1}.json`),JSON.stringify(graph,null,2)+'\n');
}
console.log(JSON.stringify({parts,nodeCount,edgeCount,partCounts:Array.from({length:parts},(_,i)=>{const g=perFile.slice(i*groupSize,(i+1)*groupSize);return {nodes:g.flatMap(x=>x.nodes).length,edges:g.flatMap(x=>x.edges).length};})}));
