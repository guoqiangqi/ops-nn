const fs = require('fs');
const path = require('path');

const ua = process.argv[2];
const commit = process.argv[3];
const read = (name) => JSON.parse(fs.readFileSync(path.join(ua, 'intermediate', name), 'utf8'));
const graph = read('assembled-graph.json');
const layers = read('layers.json');
const tour = read('tour.json');
const finalGraph = {
  version: '1.0.0',
  project: {
    name: 'conv3d_backprop_input_v2-arch35',
    languages: ['c', 'cpp', 'csv'],
    frameworks: ['Ascend C'],
    description: 'Conv3DBackpropInputV2 的 arch35 实现，包含 Host tiling 策略、Device Kernel 计算与数据搬运、ACLNN 示例和系统测试数据。',
    analyzedAt: new Date().toISOString(),
    gitCommitHash: commit,
  },
  nodes: graph.nodes,
  edges: graph.edges,
  layers,
  tour,
};
const ids = new Set(finalGraph.nodes.map(n => n.id));
const issues = [];
for (const [i, n] of finalGraph.nodes.entries()) {
  if (!n.id || !n.type || !n.name || !n.summary || !Array.isArray(n.tags) || !n.tags.length) issues.push(`invalid node ${i}`);
}
for (const [i, e] of finalGraph.edges.entries()) {
  if (!ids.has(e.source) || !ids.has(e.target)) issues.push(`dangling edge ${i}`);
}
const fileTypes = new Set(['file','config','document','service','pipeline','table','schema','resource','endpoint']);
const fileIds = finalGraph.nodes.filter(n => fileTypes.has(n.type)).map(n => n.id);
const assigned = new Map();
for (const layer of layers) {
  if (!layer.id || !layer.name || !layer.description || !Array.isArray(layer.nodeIds)) issues.push(`invalid layer ${layer.id || '?'}`);
  for (const id of layer.nodeIds || []) {
    if (!ids.has(id)) issues.push(`layer dangling ${id}`);
    if (assigned.has(id)) issues.push(`layer duplicate ${id}`);
    assigned.set(id, layer.id);
  }
}
for (const id of fileIds) if (!assigned.has(id)) issues.push(`unassigned file ${id}`);
for (let i = 0; i < tour.length; i++) {
  const step = tour[i];
  if (step.order !== i + 1 || !step.title || !step.description || !Array.isArray(step.nodeIds) || !step.nodeIds.length) issues.push(`invalid tour step ${i}`);
  for (const id of step.nodeIds || []) if (!ids.has(id)) issues.push(`tour dangling ${id}`);
}
const stats = {
  totalNodes: finalGraph.nodes.length,
  totalEdges: finalGraph.edges.length,
  totalLayers: layers.length,
  tourSteps: tour.length,
  fileNodes: fileIds.length,
  nodeTypes: finalGraph.nodes.reduce((a,n)=>(a[n.type]=(a[n.type]||0)+1,a),{}),
  edgeTypes: finalGraph.edges.reduce((a,e)=>(a[e.type]=(a[e.type]||0)+1,a),{}),
};
fs.writeFileSync(path.join(ua, 'intermediate', 'assembled-graph.json'), JSON.stringify(finalGraph, null, 2));
fs.writeFileSync(path.join(ua, 'intermediate', 'review.json'), JSON.stringify({issues, warnings: [], stats}, null, 2));
if (issues.length) {
  console.error(JSON.stringify({issues, stats}, null, 2));
  process.exit(2);
}
console.log(JSON.stringify(stats));
