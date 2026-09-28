# CPU-only arithmetic audit; this does not simulate CANN instructions or unit flags.
import json
from pathlib import Path
A = lambda x: (x + 15) // 16 * 16
TOTAL = 256 * 1024
HALF = TOTAL // 2
checks = 0
boundary = []
for bm in [1, 16, 32, 64, 128, 256, 512]:
    for bn in [1, 16, 63, 64, 65, 128, 176, 240, 256, 512, 1024, 2048]:
        configured = A(bm) * A(bn) * 4
        if configured > TOTAL:
            continue
        fits = configured <= HALF
        phase = 0
        # Alternate M1 tails with full M tiles and uneven N tails. For fits,
        # even the fallback full-M tile must stay within half zero.
        for m, n in [(1, bn), (1, max(1, bn - 1)), (bm, bn), (1, 1), (bm, bn)]:
            footprint = A(m) * A(n) * 4
            eligible = fits and m == 1 and footprint <= HALF
            slot = phase if eligible else 0
            start, end = slot * HALF, slot * HALF + footprint
            assert start % 512 == 0 and end <= TOTAL
            if fits:
                assert end <= (slot + 1) * HALF
            else:
                assert slot == 0 and not eligible
            checks += 1
            if eligible:
                phase ^= 1
        if configured in (HALF, TOTAL):
            boundary.append(dict(bm=bm, bn=bn, footprint=configured, enabled=fits))
result = dict(status='passed', checks=checks, boundaries=boundary,
              scope='Arithmetic address/phase checks only; not device synchronization or numerical verification')
Path(__file__).with_name('address_guard_validation.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
