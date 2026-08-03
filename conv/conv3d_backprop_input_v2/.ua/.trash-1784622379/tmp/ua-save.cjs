const fs = require('fs');
const path = require('path');
const ua = process.argv[2];
const inter = path.join(ua, 'intermediate');
const graph = JSON.parse(fs.readFileSync(path.join(inter, 'assembled-graph.json'), 'utf8'));
const scan = JSON.parse(fs.readFileSync(path.join(inter, 'scan-result.json'), 'utf8'));
fs.writeFileSync(path.join(ua, 'knowledge-graph.json'), JSON.stringify(graph, null, 2));
fs.writeFileSync(path.join(ua, 'meta.json'), JSON.stringify({
  lastAnalyzedAt: new Date().toISOString(),
  gitCommitHash: graph.project.gitCommitHash,
  version: '1.0.0',
  analyzedFiles: scan.totalFiles,
}, null, 2));
const trash = path.join(ua, `.trash-${Math.floor(Date.now()/1000)}`);
fs.mkdirSync(trash, {recursive: true});
for (const name of fs.readdirSync(inter)) {
  if (name !== 'scan-result.json') fs.renameSync(path.join(inter, name), path.join(trash, name));
}
const tmp = path.join(ua, 'tmp');
if (fs.existsSync(tmp)) fs.renameSync(tmp, path.join(trash, 'tmp'));
console.log(JSON.stringify({graph: path.join(ua, 'knowledge-graph.json'), meta: path.join(ua, 'meta.json'), trash}));
