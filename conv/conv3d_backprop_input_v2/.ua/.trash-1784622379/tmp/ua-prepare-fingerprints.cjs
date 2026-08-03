const fs = require('fs');
const path = require('path');
const projectRoot = process.argv[2];
const ua = path.join(projectRoot, '.ua');
const scan = JSON.parse(fs.readFileSync(path.join(ua, 'intermediate', 'scan-result.json'), 'utf8'));
const graph = JSON.parse(fs.readFileSync(path.join(ua, 'intermediate', 'assembled-graph.json'), 'utf8'));
const sourceFilePaths = scan.files.filter(f => f.fileCategory === 'code').map(f => f.path);
fs.writeFileSync(path.join(ua, 'intermediate', 'fingerprint-input.json'), JSON.stringify({
  projectRoot,
  sourceFilePaths,
  gitCommitHash: graph.project.gitCommitHash,
}, null, 2));
console.log(`Prepared ${sourceFilePaths.length} source paths`);
