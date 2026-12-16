"""Offline fixed-output comparison. Read the aggregate CSV produced by the report."""
import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

CASES = ('8000-c1', '8000-c8', '64000-c1', '64000-c8')
MEASURES = ('first_median_s', 'completion_median_s', 'decode_ms_per_token_median',
            'verified_tokens_per_s')
ARMS = ('C_before', 'A', 'C_restore')


def compare(rows):
    cells = defaultdict(dict)
    for r in rows:
        k = (r['case'], r['metric'])
        arm, rep = r['stage'], int(r['repeat'])
        if k[0] not in CASES or k[1] not in MEASURES or arm not in ARMS or rep not in range(3):
            raise ValueError('unknown group')
        if (arm, rep) in cells[k]:
            raise ValueError('duplicate group')
        val = float(r['value']) if r['value'] else None
        if val is not None and (not math.isfinite(val) or val <= 0):
            raise ValueError('invalid value')
        cells[k][arm, rep] = val if r['usable'] == 'yes' else None
    for case in CASES:
        for metric in MEASURES:
            v = cells[case, metric]
            c, a, restored = [[v.get((arm, r)) for r in range(3)] for arm in ARMS]
            def span(seq):
                if None in seq:
                    return ''
                return '%.4f [%.4f, %.4f]' % (statistics.median(seq), min(seq), max(seq))
            def ratios(x, y):
                return [p / q for p, q in zip(x, y)] if None not in x + y else []
            ratio, drift = ratios(c, a), ratios(restored, c)
            flags = [x < .95 if metric == 'verified_tokens_per_s' else x > 1.05 for x in ratio]
            decision = ('unavailable' if not flags else 'regression' if all(flags)
                        else 'inconclusive' if any(flags) else 'within guardrail')
            check = 'unavailable' if not drift else ('drift' if any(x > 1.05 or x < .95 for x in drift) else 'stable')
            yield [case, metric, span(a), span(c), span(restored),
                   ' / '.join('%.4f' % x for x in ratio), decision,
                   ' / '.join('%.4f' % x for x in drift), check]


def write(rows, out):
    w = csv.writer(out, lineterminator='\n')
    w.writerow(['case', 'metric', '1017 median [min, max]', '1214 median [min, max]',
                'return median [min, max]', '1214 over 1017 by repeat', 'screen',
                'return over 1214 by repeat', 'return check'])
    w.writerows(compare(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="path to the study's fixed.csv")
    path = parser.parse_args().path
    try:
        with path.open(newline="") as f:
            write(csv.DictReader(f), sys.stdout)
    except OSError as exc:
        parser.error(str(exc))
