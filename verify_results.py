"""Validate the recorded filter, control and paired flight experiments."""
import csv
import hashlib
import math
from pathlib import Path
from statistics import mean, quantiles

DATA = Path(__file__).resolve().parent / 'src' / 'ppo_results'
LOGS = Path(__file__).resolve().parent / 'docs' / 'data'


def report_filter():
    with (LOGS / 'filter.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = [r for r in csv.DictReader(stream)
                if r['scenario'] == 'random' and r['segment'] == 'main']
    methods = {'difference', 'lowpass', 'kf_arrival', 'kf_timestamp'}
    if len(rows) != len(methods) or {r['method'] for r in rows} != methods:
        raise ValueError('Incomplete random-motion filter comparison')
    print('Random gate: position RMSE (cm), speed RMSE (m/s), 300 ms P95 (cm)')
    for r in rows:
        values = [float(r[k]) for k in ('y_rmse_cm', 'v_rmse_mps', 'p95_300_cm')]
        if not all(math.isfinite(v) and v >= 0 for v in values) or int(r['ticks']) != 23750:
            raise ValueError(f'Bad filter summary: {r["method"]}')
        print(f'  {r["method"]:14} {values[0]:6.2f} {values[1]:7.3f} {values[2]:7.2f}')


def report_trace():
    errors, times, peak = [], [], 0.
    with (LOGS / 'flight_8030.csv').open(encoding='utf-8', newline='') as stream:
        for i, r in enumerate(csv.DictReader(stream)):
            error = math.hypot(*(float(r[k])-float(r['ref_'+k]) for k in 'xyz'))
            if int(r['ms']) != 5*i or not math.isclose(error, float(r['error_m']), abs_tol=2e-8):
                raise ValueError(f'Invalid timestamp or position error at sample {i}')
            forces = [float(r[f'u{j}']) for j in range(1, 5)]
            cost = float(r['solver_ms'])
            if not all(0 <= u <= 13 for u in forces) or not 0 < cost < math.inf:
                raise ValueError(f'Invalid control or timing at sample {i}')
            peak = max(peak, *forces)
            errors.append(100*error)
            times.append(cost)
    if len(errors) != 1800:
        raise ValueError('Expected 1800 control cycles')
    pct = quantiles(times, n=100, method='inclusive')
    rmse = math.sqrt(mean(e*e for e in errors))
    print(f'Seed 8030: 3D RMSE / peak {rmse:.2f} / {max(errors):.2f} cm, peak command {peak:.2f} N')
    print(f'  acados P50 / P95 / P99 (ms): {pct[49]:.3f} / {pct[94]:.3f} / {pct[98]:.3f}')


def load_pairs(filename, expected, digest):
    pairs = {}
    with (DATA / filename).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in ('group', 'seed', 'phase_deg', 'hz'))
            group = pairs.setdefault(key, {})
            method = row['method']
            if method not in ('rule', 'ppo') or method in group:
                raise ValueError(f'Unexpected or duplicate method: {key}, {method}')
            if method == 'ppo' and row['actor_sha256'] != digest:
                raise ValueError(f'Policy mismatch: {key}')
            if row['clear'] not in ('0', '1') or row['contact'] not in ('0', '1'):
                raise ValueError(f'Bad outcome: {key}')
            if not math.isfinite(float(row['g2_margin_cm'])):
                raise ValueError(f'Invalid margin: {key}')
            group[method] = row
    if len(pairs) != expected or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError(f'Expected {expected} complete pairs: {filename}')
    return pairs


def report(label, pairs):
    print(label, len(pairs), 'paired scenarios')
    for method in ('rule', 'ppo'):
        rows = [pair[method] for pair in pairs.values()]
        passed = sum(int(r['clear']) for r in rows)
        contact = sum(int(r['contact']) for r in rows)
        margin = mean(float(r['g2_margin_cm']) for r in rows)
        print(f'  {method:4} clear {passed}/{len(rows)}, contacts {contact}, mean G2 {margin:.3f} cm')
    changes = [int(p['ppo']['clear'])-int(p['rule']['clear']) for p in pairs.values()]
    print('  gained / lost:', changes.count(1), '/', changes.count(-1))
    diff = [float(p['ppo']['g2_margin_cm'])-float(p['rule']['g2_margin_cm']) for p in pairs.values()]
    print('  mean change (cm), improved / equal / decreased:',
          round(mean(diff), 3), sum(d > 0 for d in diff), diff.count(0), sum(d < 0 for d in diff))
    print('  changed timing:', sum(p['ppo']['shift_ms'] != p['rule']['shift_ms'] for p in pairs.values()))


if __name__ == '__main__':
    report_filter()
    report_trace()
    actor = hashlib.sha256((DATA / 'actor.npz').read_bytes()).hexdigest()
    primary = load_pairs('flights.csv', 120, actor)
    extra = load_pairs('random_check.csv', 200, actor)
    if primary.keys() & extra.keys():
        raise ValueError('Repeated scenario between sets')
    print('Actor SHA-256:', actor)
    report('Main', primary)
    report('  random', {k: v for k, v in primary.items() if k[0] == 'random'})
    report('  sine', {k: v for k, v in primary.items() if k[0].startswith('sine')})
    report('Additional random', extra)
