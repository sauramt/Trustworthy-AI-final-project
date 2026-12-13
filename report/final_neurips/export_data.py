"""Export existing experimental records only. Never trains or evaluates a model."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / 'experiments/december_improvements'
hashes = {}


def read(path):
    raw = path.read_bytes()
    hashes[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    return raw.decode()


def record(path):
    return json.loads(read(path))


def history(path):
    return [{k: float(v) for k, v in row.items()}
            for row in csv.DictReader(read(path).splitlines())]


def main():
    data = {'independent': {}, 'histories': {}, 'pilot': {}, 'original': {},
            'checkpoint': {'maxweak': {}, 'early_1se': {}}, 'gate_histories': {}}
    data['protocol'] = record(BASE/'independent_confirmation/protocol.json')
    for seed in range(301, 306):
        run = BASE/f'independent_confirmation/results/seed{seed}'
        data['independent'][str(seed)] = record(run/'results.json')
        data['histories'][str(seed)] = {}
        for method in data['independent'][str(seed)]['results']:
            data['histories'][str(seed)][method] = history(run/f'{method}_epochs.csv')
            record(run/f'{method}_selection.json')
    for seed in range(3):
        data['pilot'][str(seed)] = record(ROOT/f'pilot/results/results_seed{seed}_T3.json')
    for seed in range(2, 7):
        run = BASE/f'results/cifar_854018/confirm_seed{seed}'
        data['original'][str(seed)] = record(run/'results.json')
        data['gate_histories'][str(seed)] = {m: history(run/f'{m}_epochs.csv')
                                             for m in ['D50', 'Dent50', 'Drand50']}
    for seed in range(7, 12):
        for rule in data['checkpoint']:
            run = BASE/f'results/checkpoint_854785/{rule}_seed{seed}'
            data['checkpoint'][rule][str(seed)] = record(run/'results.json')
    data['input_sha256'] = hashes
    # JSON-standard export: NaNs occur only in undefined non-gate diagnostics.
    def clean(x):
        if isinstance(x, dict): return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list): return [clean(v) for v in x]
        if isinstance(x, float) and x != x: return None
        return x
    (HERE/'data.json').write_text(json.dumps(clean(data), indent=2, allow_nan=False)+'\n')
    print(f'Exported {len(hashes)} existing sources; no experiments run.')


if __name__ == '__main__':
    main()
