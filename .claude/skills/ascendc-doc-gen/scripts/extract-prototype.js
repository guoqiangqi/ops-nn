#!/usr/bin/env node

/**
 * AscendC 函数原型提取与格式化脚本
 *
 * 从 include/ 目录的头文件中提取目标 API 的 __aicore__ inline 函数声明并格式化为文档章节
 *
 * 用法: node extract-prototype.js <代码库根目录> <API名> [API类型]
 * 示例: node extract-prototype.js ./asc-devkit ReduceSum adv_api
 */

const fs = require('fs');
const path = require('path');

const API_TYPES = ['adv_api', 'basic_api', 'c_api', 'simt_api'];

function removeComments(source) {
    source = source.replace(/\/\/.*$/gm, '');
    source = source.replace(/\/\*[\s\S]*?\*\//g, '');
    return source;
}

function normalizeSpaces(str) {
    return str.replace(/\s+/g, ' ').trim();
}

function escapeRegExp(str) {
    return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function isApiHeaderFile(filePath) {
    return /\.(h|hpp|hh)$/i.test(filePath);
}

function hasApiSignature(content, apiName) {
    const source = removeComments(content);
    const name = escapeRegExp(apiName);
    const re = new RegExp(
        `(?:template\\s*<[\\s\\S]*?>\\s*)?(?:(?:__aicore__|__simd_callee__|__SIMT_DEVICE_FUNCTIONS_DECL__)\\s+)?(?:inline\\s+)?` +
        `(?:void|bool|auto|int\\d+_t|uint\\d+_t|float|double|[A-Za-z_][A-Za-z0-9_:<>*&\\s]*)\\s+${name}\\s*\\(`,
        'm'
    );
    return re.test(source);
}

function findClosingParen(source, openParenIdx) {
    let depth = 1;
    let closeParenIdx = openParenIdx + 1;
    while (closeParenIdx < source.length && depth > 0) {
        if (source[closeParenIdx] === '(') depth++;
        if (source[closeParenIdx] === ')') depth--;
        closeParenIdx++;
    }
    return depth === 0 ? closeParenIdx - 1 : -1;
}

function parseAscendcSignaturesFromContent(content) {
    const source = removeComments(content);
    const results = [];

    function addSignature({ templateParams = '', qualifiers = '', returnType, funcName, openParenIdx }) {
        const closeParenIdx = findClosingParen(source, openParenIdx);
        if (closeParenIdx === -1) return;
        const rawParams = source.slice(openParenIdx + 1, closeParenIdx).trim();
        const afterParen = source.slice(closeParenIdx + 1).trimStart();
        const isDefinition = afterParen.startsWith('{') || afterParen.startsWith(':');
        const key = `${templateParams}|${qualifiers}|${returnType}|${funcName}|${normalizeSpaces(rawParams)}`;

        if (!results.find(r => r.key === key)) {
            results.push({
                funcName,
                returnType: normalizeSpaces(returnType),
                qualifiers: normalizeSpaces(qualifiers),
                templateParams: normalizeSpaces(templateParams),
                rawParams: normalizeSpaces(rawParams),
                isDefinition,
                key
            });
        }
    }

    const templateFuncRegex = /template\s*<([^>]*)>\s*((?:(?:__aicore__|__simd_callee__|__SIMT_DEVICE_FUNCTIONS_DECL__|static|inline|__in_pipe__\([^)]*\)|__out_pipe__\([^)]*\)|__inout_pipe__\([^)]*\))\s+)*)\s*([A-Za-z_][A-Za-z0-9_:<>*&]*|void|bool|auto|int\d+_t|uint\d+_t|float|double)\s+(\w+)\s*\(/g;
    let match;
    while ((match = templateFuncRegex.exec(source)) !== null) {
        const openParenIdx = source.indexOf('(', match.index + match[0].length - 1);
        addSignature({
            templateParams: match[1].trim(),
            qualifiers: match[2].trim(),
            returnType: match[3],
            funcName: match[4],
            openParenIdx
        });
    }

    const plainFuncRegex = /(?:^|[;{}]\s*|\n\s*)((?:(?:__aicore__|__simd_callee__|__SIMT_DEVICE_FUNCTIONS_DECL__|static|inline|__in_pipe__\([^)]*\)|__out_pipe__\([^)]*\)|__inout_pipe__\([^)]*\))\s+)*)\s*([A-Za-z_][A-Za-z0-9_:<>*&]*|void|bool|auto|int\d+_t|uint\d+_t|float|double)\s+(\w+)\s*\(/gm;
    let plainMatch;
    while ((plainMatch = plainFuncRegex.exec(source)) !== null) {
        const before = source.slice(Math.max(0, plainMatch.index - 200), plainMatch.index);
        if (/template\s*<[^;{}]*>\s*$/.test(before)) continue;
        const openParenIdx = source.indexOf('(', plainMatch.index + plainMatch[0].length - 1);
        addSignature({
            qualifiers: plainMatch[1].trim(),
            returnType: plainMatch[2],
            funcName: plainMatch[3],
            openParenIdx
        });
    }

    return results;
}

function formatSignature(sig) {
    const lines = [];

    if (sig.templateParams) {
        lines.push(`template <${sig.templateParams}>`);
    }

    const prefix = sig.qualifiers ? sig.qualifiers + ' ' : '';
    const parts = [prefix + sig.returnType + ' ' + sig.funcName + '('];

    if (!sig.rawParams || sig.rawParams === 'void') {
        parts.push(')');
    } else {
        const params = sig.rawParams.split(',').map(p => normalizeSpaces(p));
        if (params.length <= 2) {
            parts[0] += params.join(', ') + ')';
        } else {
            parts.push(params.map((p, i) => `    ${p}${i < params.length - 1 ? ',' : ''}`).join('\n'));
            parts.push(')');
        }
    }

    lines.push(parts.join('\n'));
    return lines.join('\n');
}

function collectHeaderFiles(dir, results) {
    if (!fs.existsSync(dir)) return;
    const entries = fs.readdirSync(dir, { withFileTypes: true });
    for (const entry of entries) {
        const fullPath = path.join(dir, entry.name);
        if (entry.isDirectory()) {
            collectHeaderFiles(fullPath, results);
        } else if (isApiHeaderFile(fullPath)) {
            results.push(fullPath);
        }
    }
}

function findApiHeaderFiles(rootDir, apiName, apiType) {
    const lowerName = apiName.toLowerCase();
    const searchDirs = apiType
        ? [path.join(rootDir, 'include', apiType)]
        : [path.join(rootDir, 'include')];

    const candidates = [];
    for (const dir of searchDirs) collectHeaderFiles(dir, candidates);

    const nameMatched = [];
    const contentMatched = [];
    for (const filePath of candidates) {
        if (path.basename(filePath).toLowerCase().includes(lowerName)) {
            nameMatched.push(filePath);
        }
        const content = fs.readFileSync(filePath, 'utf8');
        if (hasApiSignature(content, apiName)) {
            contentMatched.push(filePath);
        }
    }

    return Array.from(new Set([...nameMatched, ...contentMatched]));
}

function buildPrototypeSection(rootDir, apiName, apiType) {
    const headerFiles = findApiHeaderFiles(rootDir, apiName, apiType);

    if (headerFiles.length === 0) {
        return null;
    }

    const allSigs = [];
    const seen = new Set();

    for (const filePath of headerFiles) {
        const content = fs.readFileSync(filePath, 'utf8');
        const sigs = parseAscendcSignaturesFromContent(content)
            .filter(sig => sig.funcName === apiName);

        for (const sig of sigs) {
            if (!seen.has(sig.key)) {
                seen.add(sig.key);
                allSigs.push({ ...sig, sourceFile: filePath });
            }
        }
    }

    if (allSigs.length === 0) {
        return null;
    }

    return allSigs.map(sig => {
        const code = formatSignature(sig);
        return '```cpp\n' + code + '\n```';
    }).join('\n\n');
}

function main() {
    const args = process.argv.slice(2);

    if (args.length < 2) {
        console.error('用法: node extract-prototype.js <代码库根目录> <API名> [API类型]');
        console.error('示例: node extract-prototype.js ./asc-devkit ReduceSum adv_api');
        console.error('API类型: adv_api, basic_api, c_api, simt_api（可选，自动扫描所有类型）');
        process.exit(1);
    }

    const rootDir = args[0];
    const apiName = args[1];
    const apiType = args[2] || null;

    const result = buildPrototypeSection(rootDir, apiName, apiType);

    if (result) {
        console.log(result);
    } else {
        console.error('未找到函数签名');
        process.exit(1);
    }
}

main();