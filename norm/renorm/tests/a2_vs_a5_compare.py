#!/usr/bin/env python3
"""A2 vs A5 泛化性能对比 (确定性模式)

A2: Ascend910B3, torch.use_deterministic_algorithms(True)
A5: Ascend950PR_9579, SetAtomicAdd/Max + SyncAll (确定性由算子实现保证)
"""

# A5 测试结果 (Ascend950PR_9579, SetAtomicAdd 方案)
a5 = {
    "orig-case1": 61.99, "orig-case2": 40.60, "orig-case3": 292.04,
    "B-sc19-nb432k": 291.94, "B-sc19-nb100k": 77.54, "B-sc19-nb10k": 53.47,
    "B-sc19-nb1k": 10.00, "B-sc17-nb100k": 76.82, "B-sc32-nb100k": 55.97,
    "B-sc32-nb10k": 13.13, "B-sc64-nb10k": 13.43, "B-sc64-nb10k-p1": 13.11,
    "B-sc128-nb1k": 10.01, "B-sc128-nb1k-p41": 10.30, "B-sc255-nb32k": 55.96,
    "B-sc255-nb10k": 23.71, "B-sc255-nb1k": 10.92, "B-sc512-nb1k": 10.97,
    "B-sc1024-nb1k": 12.47, "B-sc64-nb10k-pinf": 16.87,
    "E-sc8-nb100k": 77.78, "E-sc8-nb10k": 16.34,
    "E-sc16-nb100k": 61.54, "E-sc16-nb10k": 13.95,
    "E-sc131k-nb63": 40.38, "E-sc255-nb100": 32.81, "E-sc1024-nb100": 32.76,
    "E-sc4096-nb10": 8.25, "E-sc16-nb10k-pinf": 17.53,
    "A-bs8-sc19-nb1k": 570.33, "A-bs8-sc255-nb100": 272.53,
    "A-bs4-sc32-nb1k": 521.96, "A-bs16-sc64-nb100": 109.30,
    "A-bs8-sc128-nb100": 183.39,
    "multi-bs8-sc128-nb8": 8.86, "multi-bs64-sc4-nb16": 11.79,
    "multi-bs64-sc32-nb128": 70.57, "multi-bs256-sc128-nb128": 8.54,
}

# A2 测试结果 (Ascend910B3, 确定性模式)
a2 = {
    "orig-case1": 125.04, "orig-case2": 68.02, "orig-case3": 614.71,
    "B-sc19-nb432k": 612.54, "B-sc19-nb100k": 177.36, "B-sc19-nb10k": 50.27,
    "B-sc19-nb1k": 27.60, "B-sc17-nb100k": 172.73, "B-sc32-nb100k": 73.53,
    "B-sc32-nb10k": 32.71, "B-sc64-nb10k": 32.20, "B-sc64-nb10k-p1": 36.11,
    "B-sc128-nb1k": 37.77, "B-sc128-nb1k-p41": 36.84, "B-sc255-nb32k": 114.81,
    "B-sc255-nb10k": 55.03, "B-sc255-nb1k": 34.50, "B-sc512-nb1k": 32.86,
    "B-sc1024-nb1k": 35.55, "B-sc64-nb10k-pinf": 40.61,
    "E-sc8-nb100k": 20514.72, "E-sc8-nb10k": 2089.60,
    "E-sc16-nb100k": 20721.44, "E-sc16-nb10k": 2128.67,
    "E-sc131k-nb63": 72.94, "E-sc255-nb100": 47.12, "E-sc1024-nb100": 45.16,
    "E-sc4096-nb10": 35.00, "E-sc16-nb10k-pinf": 2113.32,
    "A-bs8-sc19-nb1k": 517.66, "A-bs8-sc255-nb100": 370.75,
    "A-bs4-sc32-nb1k": 519.08, "A-bs16-sc64-nb100": 115.87,
    "A-bs8-sc128-nb100": 217.63,
    "multi-bs8-sc128-nb8": 32.98, "multi-bs64-sc4-nb16": 36.37,
    "multi-bs64-sc32-nb128": 79.64, "multi-bs256-sc128-nb128": 25.34,
}

# shape 映射
shapes = {
    "orig-case1": "(1,21,19,9,9,255) p=41 dim=5", "orig-case2": "(9,7,131073) p=6 dim=2",
    "orig-case3": "(15,1,8,20,20,9,19) p=83 dim=-1",
    "B-sc19-nb432k": "(432000,19) p=83", "B-sc19-nb100k": "(100000,19) p=2",
    "B-sc19-nb10k": "(10000,19) p=2", "B-sc19-nb1k": "(1000,19) p=2",
    "B-sc17-nb100k": "(100000,17) p=2", "B-sc32-nb100k": "(100000,32) p=2",
    "B-sc32-nb10k": "(10000,32) p=2", "B-sc64-nb10k": "(10000,64) p=2",
    "B-sc64-nb10k-p1": "(10000,64) p=1", "B-sc128-nb1k": "(1000,128) p=2",
    "B-sc128-nb1k-p41": "(1000,128) p=41", "B-sc255-nb32k": "(32319,255) p=41",
    "B-sc255-nb10k": "(10000,255) p=2", "B-sc255-nb1k": "(1000,255) p=2",
    "B-sc512-nb1k": "(1000,512) p=2", "B-sc1024-nb1k": "(1024,1024) p=2",
    "B-sc64-nb10k-pinf": "(10000,64) p=inf",
    "E-sc8-nb100k": "(100000,8) p=2", "E-sc8-nb10k": "(10000,8) p=2",
    "E-sc16-nb100k": "(100000,16) p=2", "E-sc16-nb10k": "(10000,16) p=2",
    "E-sc131k-nb63": "(63,131073) p=6", "E-sc255-nb100": "(100,255) p=2",
    "E-sc1024-nb100": "(100,1024) p=2", "E-sc4096-nb10": "(10,4096) p=2",
    "E-sc16-nb10k-pinf": "(10000,16) p=inf",
    "A-bs8-sc19-nb1k": "(1000,19,8) p=2", "A-bs8-sc255-nb100": "(100,255,8) p=2",
    "A-bs4-sc32-nb1k": "(1000,32,4) p=2", "A-bs16-sc64-nb100": "(100,64,16) p=2",
    "A-bs8-sc128-nb100": "(100,128,8) p=2",
    "multi-bs8-sc128-nb8": "(2,4,8,128) p=2 dim=2", "multi-bs64-sc4-nb16": "(4,4,4,64) p=2 dim=2",
    "multi-bs64-sc32-nb128": "(8,16,32,64) p=2 dim=2", "multi-bs256-sc128-nb128": "(1,128,256) p=2",
}

# 模板分类
template_map = {}
for k in a2:
    if k.startswith("B-"):
        template_map[k] = "B(SM-TL)"
    elif k.startswith("E-"):
        template_map[k] = "E(BM-VD)"
    elif k.startswith("A-"):
        template_map[k] = "A(SM-CT)"
    elif k.startswith("multi-"):
        template_map[k] = "Multi"
    else:
        template_map[k] = "Orig"

print("=" * 115)
print("A2 vs A5 性能对比 (确定性模式, 按 A5/A2 比值排序)")
print("  A2: Ascend910B3 + torch.use_deterministic_algorithms(True)")
print("  A5: Ascend950PR_9579 + SetAtomicAdd/Max + SyncAll")
print("=" * 115)
print(f"{'Label':<26} {'Template':<10} {'Shape':<32} {'A2(us)':>10} {'A5(us)':>10} {'A5/A2':>8} {'结果':>6}")
print("-" * 115)

results = []
for label in a2:
    a2v = a2[label]
    a5v = a5.get(label, 0)
    ratio = a5v / a2v if a2v > 0 else 0
    status = "A5快" if ratio < 0.9 else ("A5慢" if ratio > 1.1 else "持平")
    results.append((label, template_map.get(label, ""), shapes.get(label, ""), a2v, a5v, ratio, status))

# 按比值排序 (从小到大: A5 越快越在前)
results.sort(key=lambda x: x[5])

for label, tmpl, shape, a2v, a5v, ratio, status in results:
    print(f"{label:<26} {tmpl:<10} {shape:<32} {a2v:>10.2f} {a5v:>10.2f} {ratio:>7.2f}x {status:>6}")

# 汇总
a5_faster = [r for r in results if r[6] == "A5快"]
a5_slower = [r for r in results if r[6] == "A5慢"]
neutral = [r for r in results if r[6] == "持平"]

print()
print("=" * 115)
print(f"汇总: A5更快 {len(a5_faster)} 个 | A5更慢 {len(a5_slower)} 个 | 持平 {len(neutral)} 个 (共 {len(results)} 个)")
print("=" * 115)

if a5_slower:
    print("\nA5 劣化的 shape (A5/A2 > 1.1):")
    print("-" * 115)
    for i, (label, tmpl, shape, a2v, a5v, ratio, _) in enumerate(a5_slower, 1):
        print(f"  {i}. {label:<26} {tmpl:<10} {shape:<32} A2={a2v:>10.2f}us  A5={a5v:>10.2f}us  ratio={ratio:.2f}x")

if a5_faster:
    print(f"\nA5 优势的 shape (A5/A2 < 0.9) — 前 10:")
    print("-" * 115)
    for i, (label, tmpl, shape, a2v, a5v, ratio, _) in enumerate(a5_faster[:10], 1):
        print(f"  {i}. {label:<26} {tmpl:<10} {shape:<32} A2={a2v:>10.2f}us  A5={a5v:>10.2f}us  ratio={ratio:.2f}x")
