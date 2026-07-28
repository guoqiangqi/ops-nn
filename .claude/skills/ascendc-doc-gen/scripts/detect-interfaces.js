#!/usr/bin/env node
'use strict';

/**
 * AscendC interface detector.
 *
 * Usage:
 *   node scripts/detect-interfaces.js <AscendC file or directory> [projectRoot] --output <jsonFile>
 *
 * The detector intentionally follows the same broad interface-discovery rules used by
 * tools/ascendc-preprocess.mjs: documented APIs, basic_api device declarations,
 * reg_compute __simd_callee__ declarations, and simt_api __SIMT_DEVICE_FUNCTIONS_DECL__ declarations.
 */

const fs = require('fs');
const path = require('path');

const API_TYPES = ['adv_api', 'basic_api', 'c_api', 'simt_api'];

function parseArgs(argv) {
  const args = { pretty: true };
  for (let index = 0; index < argv.length; index++) {
    const arg = argv[index];
    if (arg === '--output' || arg === '-o') {
      args.output = argv[++index];
    } else if (arg === '--compact') {
      args.pretty = false;
    } else if (arg === '--help' || arg === '-h') {
      args.help = true;
    } else if (!args.inputPath) {
      args.inputPath = arg;
    } else if (!args.projectRoot) {
      args.projectRoot = arg;
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  return args;
}

function usage() {
  console.log('Usage: node scripts/detect-interfaces.js <AscendC file or directory> [projectRoot] --output <jsonFile> [--compact]');
  console.log('Example: node scripts/detect-interfaces.js D:/work/asc-devkit/include D:/work/asc-devkit --output D:/tmp/ascendc_interfaces.json');
}

function removeComments(source) {
  return source
    .replace(/\/\/.*$/gm, '')
    .replace(/\/\*[\s\S]*?\*\//g, '');
}

function isSourceFile(filePath) {
  return /\.(h|hpp|hh|cpp|cc|cxx)$/i.test(filePath);
}

function relPath(filePath, base) {
  if (!base) return filePath;
  return path.relative(base, filePath).replace(/\\/g, '/');
}

function detectApiTypeFromPath(filePath) {
  const normalized = filePath.replace(/\\/g, '/');
  for (const apiType of API_TYPES) {
    if (normalized.includes(`/include/${apiType}/`) || normalized.endsWith(`/include/${apiType}`)) return apiType;
  }
  return '';
}

function addApiName(names, name) {
  if (isIgnoredApiCandidateName(name)) return;
  names.add(name);
}

function isIgnoredApiCandidateName(name) {
  return [
    '_',
    '__in_pipe__',
    '__out_pipe__',
    '__inout_pipe__',
    'operator',
    'ASSERT',
    'DEBUG_CODE',
    'EXTERN_IMPL_BUFPOOL'
  ].includes(name);
}

function collectSourceFiles(inputPath) {
  const stat = fs.statSync(inputPath);
  if (stat.isFile()) return isSourceFile(inputPath) ? [inputPath] : [];

  const result = [];
  const walk = (dir) => {
    let entries;
    try { entries = fs.readdirSync(dir, { withFileTypes: true }); }
    catch { return; }
    for (const entry of entries) {
      const fullPath = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        if (!['tests', 'test', 'build', 'output', 'outputs'].includes(entry.name.toLowerCase())) walk(fullPath);
      } else if (entry.isFile() && isSourceFile(fullPath)) {
        result.push(fullPath);
      }
    }
  };
  walk(inputPath);
  return result.sort((a, b) => a.localeCompare(b));
}

function parseInterfaceNames(content) {
  const source = removeComments(content);
  const names = new Set();

  const documentedRe = /\/\*(?:\s*!|\*)[\s\S]*?(?:\\brief|@brief)[\s\S]*?\*\/\s*(?:template\s*<[^;{}]*?>\s*)?(?:(?:__aicore__|__simd_callee__|__SIMT_DEVICE_FUNCTIONS_DECL__|static|inline|__in_pipe__\([^)]*\)|__out_pipe__\([^)]*\)|__inout_pipe__\([^)]*\))\s+)*(?:void|bool|auto|int\d+_t|uint\d+_t|float|double|[A-Za-z_][A-Za-z0-9_:<>*&\s]*?)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/g;
  const qualifiedRe = /(?:template\s*<[^;{}]*?>\s*)?(?:(?:__aicore__|__simd_callee__|__SIMT_DEVICE_FUNCTIONS_DECL__|static|inline|__in_pipe__\([^)]*\)|__out_pipe__\([^)]*\)|__inout_pipe__\([^)]*\))\s+)*(?:__aicore__|__simd_callee__|__SIMT_DEVICE_FUNCTIONS_DECL__)\s+(?:(?:static|inline|__in_pipe__\([^)]*\)|__out_pipe__\([^)]*\)|__inout_pipe__\([^)]*\))\s+)*(?:void|bool|auto|int\d+_t|uint\d+_t|float|double|[A-Za-z_][A-Za-z0-9_:<>*&\s]*?)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/g;

  let match;
  while ((match = documentedRe.exec(content)) !== null) addApiName(names, match[1]);
  while ((match = qualifiedRe.exec(source)) !== null) addApiName(names, match[1]);
  return [...names].sort((a, b) => a.localeCompare(b));
}

function detectInterfaces(inputPath, projectRoot) {
  const files = collectSourceFiles(inputPath);
  const byName = new Map();
  const byFile = [];
  const summaryByApiType = new Map();

  for (const filePath of files) {
    let content;
    try { content = fs.readFileSync(filePath, 'utf8'); }
    catch { continue; }

    const names = parseInterfaceNames(content);
    if (names.length === 0) continue;

    const apiType = detectApiTypeFromPath(filePath);
    const fileEntry = {
      path: filePath,
      relativePath: relPath(filePath, projectRoot),
      apiType,
      interfaces: names
    };
    byFile.push(fileEntry);

    summaryByApiType.set(apiType || 'unknown', (summaryByApiType.get(apiType || 'unknown') || 0) + names.length);

    for (const name of names) {
      if (!byName.has(name)) {
        byName.set(name, {
          name,
          apiTypes: new Set(),
          files: []
        });
      }
      const item = byName.get(name);
      if (apiType) item.apiTypes.add(apiType);
      item.files.push({
        path: filePath,
        relativePath: relPath(filePath, projectRoot),
        apiType
      });
    }
  }

  const interfaces = [...byName.values()]
    .map(item => ({
      name: item.name,
      apiTypes: [...item.apiTypes].sort(),
      fileCount: item.files.length,
      files: item.files.sort((a, b) => a.relativePath.localeCompare(b.relativePath))
    }))
    .sort((a, b) => a.name.localeCompare(b.name));

  const summary = {
    filesScanned: files.length,
    filesWithInterfaces: byFile.length,
    interfaceCount: interfaces.length,
    byApiType: Object.fromEntries([...summaryByApiType.entries()].sort((a, b) => a[0].localeCompare(b[0])))
  };

  return { summary, interfaces, files: byFile };
}

function main() {
  try {
    const args = parseArgs(process.argv.slice(2));
    if (args.help || !args.inputPath) {
      usage();
      process.exit(args.help ? 0 : 1);
    }

    const inputPath = path.resolve(args.inputPath);
    if (!fs.existsSync(inputPath)) throw new Error(`Input path does not exist: ${inputPath}`);

    const projectRoot = args.projectRoot ? path.resolve(args.projectRoot) : undefined;
    const outputPath = path.resolve(args.output || 'ascendc_interfaces.json');

    const detected = detectInterfaces(inputPath, projectRoot);
    const report = {
      schemaVersion: 1,
      kind: 'ascendc_interface_detection',
      generatedAt: new Date().toISOString(),
      inputPath,
      projectRoot: projectRoot || '',
      ...detected
    };

    fs.mkdirSync(path.dirname(outputPath), { recursive: true });
    fs.writeFileSync(outputPath, JSON.stringify(report, null, args.pretty ? 2 : 0) + '\n', 'utf8');

    console.log(`接口检测完成: ${outputPath}`);
    console.log(`扫描文件数: ${report.summary.filesScanned}`);
    console.log(`含接口文件数: ${report.summary.filesWithInterfaces}`);
    console.log(`接口数: ${report.summary.interfaceCount}`);
  } catch (error) {
    console.error(`错误: ${error instanceof Error ? error.message : String(error)}`);
    process.exit(1);
  }
}

main();