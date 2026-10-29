#!/usr/bin/env python3
"""Check kernel negative-case expectations against a TTK result CSV.

TTK result rows report per-mode precision in columns named <mode>_precision.
A negative case is expected to be rejected, so the reported value should be
one of the accepted rejection statuses (e.g. INVALID_TILING). Cases tagged
known_gap are reported as GAP: the illegal condition is never constructed,
so the run cannot prove the expectation. GAP is a known test-construction
gap, NOT a pass.
"""

import argparse
import csv
import sys

# Result CSV can contain very large precision_metrics cells.
csv.field_size_limit(sys.maxsize)


def parse_modes(raw):
    modes = [m.strip().lower() for m in raw.split(',') if m.strip()]
    if not modes:
        raise argparse.ArgumentTypeError('--modes must list at least one mode')
    return modes


def load_manifest(path):
    import json
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def load_results(path):
    results = {}
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or reader.fieldnames[0] != 'testcase_name':
            raise SystemExit('result CSV must start with a testcase_name column')
        for row in reader:
            name = (row.get('testcase_name') or '').strip()
            if name:
                results[name] = row
    return results


def status_of(row, mode):
    """Return the per-mode status, or None when the mode did not execute."""
    column = '%s_precision' % mode
    if column not in row:
        return None
    value = (row.get(column) or '').strip()
    if value == '' or value.upper() == '%s_OFF' % mode.upper():
        return None
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Validate kernel negative-case expectations against a TTK result CSV.')
    parser.add_argument('--manifest', required=True,
                        help='path to the negative expectations JSON manifest')
    parser.add_argument('--result', required=True,
                        help='path to the TTK result CSV')
    parser.add_argument('--modes', type=parse_modes, default=['dyn', 'cst', 'bin'],
                        help='comma separated result modes to check (default: dyn,cst,bin)')
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    expectations = manifest.get('expectations', {})
    default_accepted = manifest.get('accepted_status_default', [])
    results = load_results(args.result)

    counts = {'OK': 0, 'GAP': 0, 'MISMATCH': 0, 'MISSING': 0}
    width = max([len(n) for n in expectations] + [len('testcase')])

    print('%-*s  %-8s  %s' % (width, 'testcase', 'verdict', 'detail'))
    print('-' * (width + 2 + 8 + 2 + 60))

    for name, entry in expectations.items():
        accepted = entry.get('accepted_status', default_accepted)
        accepted_upper = {str(s).upper() for s in accepted}

        if entry.get('known_gap'):
            verdict = 'GAP'
            detail = entry.get('gap_reason', 'known gap')
            counts['GAP'] += 1
            print('%-*s  %-8s  %s' % (width, name, verdict, detail))
            continue

        row = results.get(name)
        if row is None:
            verdict = 'MISSING'
            detail = 'not found in result CSV'
            counts['MISSING'] += 1
            print('%-*s  %-8s  %s' % (width, name, verdict, detail))
            continue

        executed = []
        for mode in args.modes:
            status = status_of(row, mode)
            if status is not None:
                executed.append((mode, status))

        if not executed:
            verdict = 'MISMATCH'
            detail = 'no executed mode; cannot confirm rejection'
        else:
            bad = [(mode, status) for mode, status in executed
                   if status.upper() not in accepted_upper]
            if bad:
                verdict = 'MISMATCH'
                detail = ', '.join('%s=%s (want reject)' % pair for pair in bad)
            else:
                verdict = 'OK'
                detail = ', '.join('%s=%s' % pair for pair in executed)

        counts[verdict] += 1
        print('%-*s  %-8s  %s' % (width, name, verdict, detail))

    print('-' * (width + 2 + 8 + 2 + 60))
    print('summary: OK=%d GAP=%d MISMATCH=%d MISSING=%d' % (
        counts['OK'], counts['GAP'], counts['MISMATCH'], counts['MISSING']))
    if counts['GAP']:
        print('warning: %d known gap(s); GAP is a known test-construction gap, '
              'not equivalent to a pass.' % counts['GAP'])

    return 1 if (counts['MISMATCH'] or counts['MISSING']) else 0


if __name__ == '__main__':
    sys.exit(main())
