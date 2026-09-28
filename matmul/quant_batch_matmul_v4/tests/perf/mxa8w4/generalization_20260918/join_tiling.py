#!/usr/bin/env python3
"""Join measured cases with named CPU tiling fields for offline diagnosis."""
import argparse
import csv
import gzip
import json
from pathlib import Path

# ABI 120: QuantBatchMatmulV4WeightQuantMxSwatTilingData, in declaration order.
FIELDS = '''m n k baseM baseN baseK tileShapeKL1 tileShapeScaleKL1 usedCoreNum
cubeNumBlocksM cubeNumBlocksN iterateOrder mTailTile nTailTile mBaseTailSplitCnt
nBaseTailSplitCnt mTailMain nTailMain nBubSize kBubSize groupSize hasBias
hasX1Scale hasX2Scale weightNz yDtype l1BufferNum weightCachePolicy ubBufferNum reserved'''.split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--cpu', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    measured = json.loads((args.results / 'comparison_cases.json').read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    for profile in ('PR32', 'DT32'):
        probes = {}
        for version in ('v4', 'candidate'):
            with gzip.open(args.cpu / f'{version}_{profile}.jsonl.gz', 'rt') as stream:
                probes[version] = {r['tag']: r for r in map(json.loads, stream)}
        rows = []
        for measurement in measured:
            row = dict(measurement)
            for version, entries in probes.items():
                probe = entries[row['tag']]
                assert probe['abi_bytes'] == 120 and len(probe['tiling_words']) == len(FIELDS)
                for name, value in zip(FIELDS[3:], probe['tiling_words'][3:]):
                    row[f'{version}_tiling_{name}'] = value
                for name, value in probe['work'].items():
                    row[f'{version}_work_{name}'] = value
                for name, value in probe['score'].items():
                    row[f'{version}_model_{name}'] = value
            row['cpu_tiling_changed'] = probes['v4'][row['tag']]['tiling_words'] != probes['candidate'][row['tag']]['tiling_words']
            rows.append(row)
        # Even the DT32 file contains PR device timings. Its name identifies the
        # CPU platform parameters only; no DT performance is inferred here.
        with (args.output / f'PR_measurements_with_{profile}_tiling.csv').open('w', newline='') as stream:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print(f'Joined {len(measured)} PR measurements with both CPU profiles')


if __name__ == '__main__':
    main()
