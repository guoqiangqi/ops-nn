const fs = require('fs');

try {
  const input = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
  const nodes = input.nodes || [];
  const edges = input.edges || [];
  const nodeById = new Map(nodes.map(n => [n.id, n]));
  const fanIn = new Map(nodes.map(n => [n.id, 0]));
  const fanOut = new Map(nodes.map(n => [n.id, 0]));
  for (const e of edges) {
    if (fanOut.has(e.source)) fanOut.set(e.source, fanOut.get(e.source) + 1);
    if (fanIn.has(e.target)) fanIn.set(e.target, fanIn.get(e.target) + 1);
  }
  const ranked = (map, key) => [...map].map(([id, value]) => ({id, [key]: value, name: nodeById.get(id)?.name || id})).sort((a,b) => b[key]-a[key] || a.id.localeCompare(b.id)).slice(0,20);
  const fanInRanking = ranked(fanIn, 'fanIn');
  const fanOutRanking = ranked(fanOut, 'fanOut');
  const outValues = [...fanOut.values()].sort((a,b)=>a-b);
  const inValues = [...fanIn.values()].sort((a,b)=>a-b);
  const outCut = outValues[Math.max(0, Math.floor(outValues.length * .9))] || 0;
  const inCut = inValues[Math.max(0, Math.floor(inValues.length * .25))] || 0;
  const entryNames = new Set(['index.ts','index.js','main.ts','main.js','app.ts','app.js','server.ts','server.js','mod.rs','main.go','main.py','main.rs','manage.py','app.py','wsgi.py','asgi.py','run.py','__main__.py','Application.java','Main.java','Program.cs','config.ru','index.php','App.swift','Application.kt','main.cpp','main.c']);
  const entryPointCandidates = nodes.map(n => {
    const path = n.filePath || '';
    const name = n.name || path.split(/[\\/]/).pop() || '';
    let score = 0;
    const isCode = n.type === 'file';
    if (isCode && entryNames.has(name)) score += 3;
    if (isCode && path.split(/[\\/]/).filter(Boolean).length <= 2) score += 1;
    if (isCode && (fanOut.get(n.id)||0) >= outCut) score += 1;
    if (isCode && (fanIn.get(n.id)||0) <= inCut) score += 1;
    if (n.type === 'document' && path === 'README.md') score += 5;
    else if (n.type === 'document' && /\.md$/i.test(name) && path.split(/[\\/]/).filter(Boolean).length === 1) score += 2;
    return {id:n.id, score, name, summary:n.summary || ''};
  }).filter(x => x.score > 0).sort((a,b)=>b.score-a.score || a.id.localeCompare(b.id)).slice(0,5);
  const codeStart = entryPointCandidates.find(x => nodeById.get(x.id)?.type === 'file')?.id || nodes.find(n=>n.type==='file')?.id;
  const allowed = new Set(['imports','calls']);
  const adjacency = new Map(nodes.map(n=>[n.id,[]]));
  for (const e of edges) if (allowed.has(e.type) && adjacency.has(e.source) && nodeById.has(e.target)) adjacency.get(e.source).push(e.target);
  const order = [], depthMap = {}, byDepth = {};
  if (codeStart) {
    const queue = [[codeStart,0]], seen = new Set([codeStart]);
    while (queue.length) {
      const [id,d] = queue.shift(); order.push(id); depthMap[id]=d; (byDepth[d] ||= []).push(id);
      for (const target of adjacency.get(id) || []) if (!seen.has(target)) { seen.add(target); queue.push([target,d+1]); }
    }
  }
  const item = n => ({id:n.id,name:n.name,type:n.type,summary:n.summary || ''});
  const nonCodeFiles = {
    documentation: nodes.filter(n=>n.type==='document').map(item),
    infrastructure: nodes.filter(n=>['service','pipeline','resource'].includes(n.type)).map(item),
    data: nodes.filter(n=>['table','schema','endpoint'].includes(n.type)).map(item),
    config: nodes.filter(n=>n.type==='config').map(item)
  };
  const pairKinds = new Set(edges.filter(e=>allowed.has(e.type)).map(e=>`${e.source}\u0000${e.target}\u0000${e.type}`));
  const pairs = [];
  for (const e of edges) if (allowed.has(e.type) && pairKinds.has(`${e.target}\u0000${e.source}\u0000${e.type}`) && e.source < e.target) pairs.push([e.source,e.target]);
  const clusters = [];
  const used = new Set();
  for (const [a,b] of pairs) {
    if (used.has(`${a}\u0000${b}`)) continue;
    const set = new Set([a,b]); let changed = true;
    while (changed && set.size < 5) { changed=false; for (const n of nodes) if (!set.has(n.id)) { const links=edges.filter(e=>allowed.has(e.type)&&((e.source===n.id&&set.has(e.target))||(e.target===n.id&&set.has(e.source)))).length; if(links>=2){set.add(n.id);changed=true;if(set.size===5)break;} } }
    const arr=[...set]; const edgeCount=edges.filter(e=>arr.includes(e.source)&&arr.includes(e.target)).length;
    clusters.push({nodes:arr,edgeCount}); for(let i=0;i<arr.length;i++)for(let j=i+1;j<arr.length;j++)used.add(`${arr[i]}\u0000${arr[j]}`);
  }
  clusters.sort((a,b)=>b.edgeCount-a.edgeCount);
  const nodeSummaryIndex = Object.fromEntries(nodes.map(n=>[n.id,{name:n.name,type:n.type,summary:n.summary || ''}]));
  const result = {scriptCompleted:true,entryPointCandidates,fanInRanking,fanOutRanking,bfsTraversal:{startNode:codeStart,order,depthMap,byDepth},nonCodeFiles,clusters:clusters.slice(0,10),layers:{count:(input.layers||[]).length,list:input.layers||[]},nodeSummaryIndex,totalNodes:nodes.length,totalEdges:edges.length};
  fs.writeFileSync(process.argv[3], JSON.stringify(result,null,2));
} catch (error) {
  console.error(error.stack || String(error));
  process.exit(1);
}
