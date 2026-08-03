const fs = require('fs');
const path = require('path');

function die(e) { console.error(e && e.stack || e); process.exit(1); }
function norm(p) { return String(p || '').replace(/\\/g, '/'); }
function commonDir(paths) {
  if (!paths.length) return [];
  const dirs = paths.map(p => norm(p).split('/').slice(0, -1));
  const out = [];
  for (let i = 0; ; i++) {
    const v = dirs[0][i];
    if (v === undefined || !dirs.every(x => x[i] === v)) break;
    out.push(v);
  }
  return out;
}
function groupName(fp, prefix, flat) {
  const parts = norm(fp).split('/');
  const rest = parts.slice(prefix.length);
  if (!flat && rest.length > 1) return rest[0];
  const n = parts.at(-1).toLowerCase();
  if (/(_test|\.test\.|\.spec\.)/.test(n)) return 'test';
  if (/\.(json|ya?ml|toml|ini)$/.test(n)) return 'config';
  if (/\.(md|rst)$/.test(n)) return 'documentation';
  return path.extname(n).slice(1) || 'root';
}
function pattern(g) {
  const rules = {
    api: /^(routes|api|controllers?|endpoints?|handlers?|serializers?)$/,
    service: /^(services?|core|lib|domain|logic|internal|signals|composables|mailers|jobs|channels)$/,
    data: /^(models?|db|data|persistence|repository|entities|entity|migrations|sql|database|schema)$/,
    ui: /^(components?|views?|pages|ui|layouts?|screens)$/,
    middleware: /^(middleware|plugins|interceptors|guards)$/,
    utility: /^(utils?|helpers?|common|shared|tools|pkg|templatetags)$/,
    config: /^(config|constants|env|settings|management|commands)$/,
    test: /^(__tests__|tests?|specs?)$/,
    types: /^(types|interfaces|schemas|contracts|dtos?|request|response)$/,
    documentation: /^(docs|documentation|wiki)$/,
    infrastructure: /^(deploy|deployment|infra|infrastructure|k8s|kubernetes|helm|charts|terraform|tf|docker)$/,
    'ci-cd': /^(\.github|\.gitlab|\.circleci)$/,
    entry: /^(cmd|bin)$/
  };
  for (const [k, r] of Object.entries(rules)) if (r.test(g.toLowerCase())) return k;
  return null;
}
function prepare(assembledPath, outPath) {
  const g = JSON.parse(fs.readFileSync(assembledPath, 'utf8'));
  const types = new Set(['file','config','document','service','pipeline','table','schema','resource','endpoint']);
  const fileNodes = g.nodes.filter(n => types.has(n.type));
  const ids = new Set(fileNodes.map(n => n.id));
  const allEdges = g.edges.filter(e => ids.has(e.source) && ids.has(e.target));
  const importEdges = allEdges.filter(e => e.type === 'imports');
  fs.writeFileSync(outPath, JSON.stringify({fileNodes, importEdges, allEdges}, null, 2), 'utf8');
}
function analyze(inputPath, outputPath) {
  const input = JSON.parse(fs.readFileSync(inputPath, 'utf8'));
  const nodes = input.fileNodes || [], imports = input.importEdges || [], all = input.allEdges || [];
  const byId = new Map(nodes.map(n => [n.id, n]));
  const prefix = commonDir(nodes.map(n => n.filePath));
  const flat = nodes.every(n => norm(n.filePath).split('/').slice(prefix.length).length <= 1);
  const groups = {}, nodeGroup = {}, nodeTypes = {};
  for (const n of nodes) {
    const g = groupName(n.filePath, prefix, flat); nodeGroup[n.id] = g;
    (groups[g] ||= []).push(n.id); (nodeTypes[n.type] ||= []).push(n.id);
  }
  const fanIn = Object.fromEntries(nodes.map(n => [n.id, 0]));
  const fanOut = Object.fromEntries(nodes.map(n => [n.id, 0]));
  const adjacency = Object.fromEntries(nodes.map(n => [n.id, []]));
  const ig = new Map(), internal = {}, involved = {}, deps = new Map();
  for (const g of Object.keys(groups)) { internal[g] = 0; involved[g] = 0; }
  for (const e of imports) {
    if (!byId.has(e.source) || !byId.has(e.target)) continue;
    fanOut[e.source]++; fanIn[e.target]++; adjacency[e.source].push(e.target);
    const a=nodeGroup[e.source], b=nodeGroup[e.target]; involved[a]++; if (b!==a) involved[b]++;
    if (a===b) internal[a]++; else ig.set(`${a}\0${b}`, (ig.get(`${a}\0${b}`)||0)+1);
  }
  const cross = new Map();
  const nonCodeConnections = [];
  for (const e of all) {
    const a=byId.get(e.source), b=byId.get(e.target); if (!a || !b) continue;
    const k=`${a.type}\0${b.type}\0${e.type}`; cross.set(k,(cross.get(k)||0)+1);
    if (a.type !== 'file' || b.type !== 'file') nonCodeConnections.push(e);
  }
  const interGroupImports=[...ig].map(([k,count])=>{const [from,to]=k.split('\0'); return {from,to,count};});
  for (const x of interGroupImports) {
    const rev=ig.get(`${x.to}\0${x.from}`)||0;
    if (x.count>rev) deps.set(`${x.from}\0${x.to}`,{dependent:x.from,dependsOn:x.to});
  }
  const fps=nodes.map(n=>norm(n.filePath));
  const infraFiles=fps.filter(p=>/(^|\/)(Dockerfile[^/]*|docker-compose[^/]*|Jenkinsfile)$|\.tf(vars)?$|(^|\/)(k8s|kubernetes|helm|charts|\.github\/workflows|\.gitlab)(\/|$)/i.test(p));
  const docs=nodes.filter(n=>n.type==='document'||/\.(md|rst)$/i.test(n.filePath));
  const groupsWithDocs=new Set(docs.map(n=>nodeGroup[n.id]));
  const dataPipeline={
    schemaFiles: fps.filter(p=>/\.(sql|graphql|gql|proto|prisma)$/i.test(p)),
    migrationFiles: fps.filter(p=>/(^|\/)migrations?(\/|$)/i.test(p)),
    dataModelFiles: fps.filter(p=>/(^|\/)(models?|entities)(\/|$)/i.test(p)),
    apiHandlerFiles: fps.filter(p=>/(^|\/)(routes?|controllers?|handlers?|api)(\/|$)/i.test(p))
  };
  const result={scriptCompleted:true, commonPrefix:prefix.join('/'), directoryGroups:groups,nodeTypeGroups:nodeTypes,adjacency,
    crossCategoryEdges:[...cross].map(([k,count])=>{const [fromType,toType,edgeType]=k.split('\0');return {fromType,toType,edgeType,count};}),
    nonCodeConnections,interGroupImports,
    intraGroupDensity:Object.fromEntries(Object.keys(groups).map(g=>[g,{internalEdges:internal[g],totalEdges:involved[g],density:involved[g]?internal[g]/involved[g]:0}])),
    patternMatches:Object.fromEntries(Object.keys(groups).map(g=>[g,pattern(g)]).filter(x=>x[1])),
    deploymentTopology:{hasDockerfile:fps.some(p=>/(^|\/)Dockerfile/i.test(p)),hasCompose:fps.some(p=>/docker-compose/i.test(p)),hasK8s:fps.some(p=>/(^|\/)(k8s|kubernetes|helm|charts)(\/|$)/i.test(p)),hasTerraform:fps.some(p=>/\.tf(vars)?$/i.test(p)),hasCI:fps.some(p=>/(^|\/)(\.github\/workflows|\.gitlab|\.circleci)(\/|$)|Jenkinsfile/i.test(p)),infraFiles},
    dataPipeline,
    docCoverage:{groupsWithDocs:groupsWithDocs.size,totalGroups:Object.keys(groups).length,coverageRatio:Object.keys(groups).length?groupsWithDocs.size/Object.keys(groups).length:0,undocumentedGroups:Object.keys(groups).filter(g=>!groupsWithDocs.has(g))},
    dependencyDirection:[...deps.values()],fileStats:{totalFileNodes:nodes.length,filesPerGroup:Object.fromEntries(Object.entries(groups).map(([g,v])=>[g,v.length])),nodeTypeCounts:Object.fromEntries(Object.entries(nodeTypes).map(([t,v])=>[t,v.length]))},fileFanIn:fanIn,fileFanOut:fanOut};
  fs.writeFileSync(outputPath, JSON.stringify(result,null,2),'utf8');
}
try {
  if (process.argv[2] === '--prepare') prepare(process.argv[3], process.argv[4]);
  else analyze(process.argv[2], process.argv[3]);
} catch(e) { die(e); }
