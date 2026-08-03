import fs from "node:fs";
import path from "node:path";

const [scanPath, importPath, outputPath] = process.argv.slice(2);
const scan = JSON.parse(fs.readFileSync(scanPath, "utf8"));
const imports = JSON.parse(fs.readFileSync(importPath, "utf8"));
const languages = [...new Set(Object.keys(scan.stats.byLanguage))].sort();
const result = {
  name: "conv3d_backprop_input_v2",
  description:
    "Conv3DBackpropInputV2 是一个面向 Ascend 平台的 3D 卷积输入梯度算子工程，包含算子 Host 与 Kernel 实现，以及测试和示例。注意：该项目包含超过 100 个源文件；为加快后续分析，可考虑将范围缩小到子目录。",
  languages,
  frameworks: [],
  files: scan.files,
  totalFiles: scan.totalFiles,
  filteredByIgnore: scan.filteredByIgnore,
  estimatedComplexity: scan.estimatedComplexity,
  importMap: imports.importMap,
};
fs.mkdirSync(path.dirname(outputPath), { recursive: true });
fs.writeFileSync(outputPath, `${JSON.stringify(result, null, 2)}\n`, "utf8");

const check = JSON.parse(fs.readFileSync(outputPath, "utf8"));
if (check.totalFiles !== check.files.length) throw new Error("totalFiles mismatch");
if (JSON.stringify(check.files) !== JSON.stringify(scan.files)) throw new Error("files changed");
if (JSON.stringify(check.importMap) !== JSON.stringify(imports.importMap)) throw new Error("importMap changed");
process.stdout.write(JSON.stringify({
  totalFiles: check.totalFiles,
  categories: scan.stats.byCategory,
  languages: check.languages,
  complexity: check.estimatedComplexity,
  importEntries: Object.keys(check.importMap).length,
}));
