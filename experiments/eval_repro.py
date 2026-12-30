"""Evaluate the checkpoints produced by `experiments/run_repro.sh`.

For every model directory matching the reproduction tag, and for every requested
epoch, the features are extracted with the repo's own `evaluate.py` and the
readouts used by the paper are reported:

  * nearest subspace (PCA/SVD)  -- the readout used in Table 1 of the paper
  * kNN (cosine, k=10)
  * linear SVM

Two readouts are computed per checkpoint:
  * the default one, which uses the *corrupted* training labels (this is what the
    repo's evaluate.py does),
  * `--clean_readout`, a diagnostic which uses the *true* training labels and
    therefore measures how much of the real class structure the features recovered
    despite the noise.

Results are written to `results/<tag>.json` and appended to `results/summary.csv`.
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_model_dirs(tag):
    pattern = os.path.join(ROOT, 'saved_models', 'sup_*{}'.format(tag))
    return sorted(d for d in glob.glob(pattern) if os.path.isdir(d))


def available_epochs(model_dir):
    ckpt_dir = os.path.join(model_dir, 'checkpoints')
    if not os.path.isdir(ckpt_dir):
        return []
    return sorted(int(f[11:-3]) for f in os.listdir(ckpt_dir) if f.startswith('model-epoch'))


def run_evaluate(model_dir, epoch, extra, tag, test_size=0, n_comp=30):
    cmd = [sys.executable, 'evaluate.py', '--model_dir', model_dir,
           '--epoch', str(epoch), '--svm', '--knn', '--nearsub', '--k', '10',
           '--n_comp', str(n_comp), '--channels_last', '--num_threads', '2',
           '--bs', '250', '--test_size', str(test_size),
           '--reuse_features'] + extra
    print('  [eval] epoch {} {}'.format(epoch, ' '.join(extra)), flush=True)
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stdout[-2000:])
        print(out.stderr[-2000:])
        raise RuntimeError('evaluate.py failed for {}'.format(model_dir))
    log_path = os.path.join(ROOT, 'logs', 'eval_{}_epoch{}_{}.log'.format(
        tag, epoch, 'clean' if '--clean_readout' in extra else 'noisy'))
    with open(log_path, 'w') as f:
        f.write(out.stdout + '\n' + out.stderr)
    return parse(out.stdout)


def parse(stdout):
    res = {}
    patterns = {
        'svm': r'^SVM: ([\d.]+)',
        'knn': r'^kNN: ([\d.]+)',
        'nearsub_pca': r'^PCA: ([\d.]+)',
        'nearsub_svd': r'^SVD: ([\d.]+)',
        'ce_head': r'^CE head test accuracy: ([\d.]+)',
    }
    for key, pat in patterns.items():
        m = re.search(pat, stdout, re.MULTILINE)
        if m:
            res[key] = float(m.group(1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='_repro', help='model dir suffix to evaluate')
    ap.add_argument('--epochs', default='last',
                    help='comma separated list of epochs, or "last", or "all"')
    ap.add_argument('--out', default='results')
    ap.add_argument('--test_size', type=int, default=0,
                    help='subset of the testset used for the readouts (0 = all)')
    ap.add_argument('--n_comp', type=int, default=30,
                    help='number of principal components r_j of the nearest-subspace readout')
    ap.add_argument('--readouts', default='noisy,clean',
                    help='comma separated list of readouts: noisy (corrupted training '
                         'labels, as in the repo) and/or clean (true training labels, '
                         'diagnostic)')
    ap.add_argument('--append', action='store_true',
                    help='append to the existing summary files instead of overwriting')
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, args.out)
    os.makedirs(out_dir, exist_ok=True)
    summary = []
    csv_path = os.path.join(out_dir, 'summary.csv')
    if args.append and os.path.exists(csv_path):
        with open(csv_path) as f:
            summary = [r for r in csv.DictReader(f)]
            for r in summary:
                for k, v in list(r.items()):
                    if k not in ('model', 'loss', 'arch', 'data', 'readout'):
                        try:
                            r[k] = float(v)
                        except (TypeError, ValueError):
                            pass
    for model_dir in find_model_dirs(args.tag):
        with open(os.path.join(model_dir, 'params.json')) as f:
            params = json.load(f)
        epochs = available_epochs(model_dir)
        if not epochs:
            print('no checkpoint in', model_dir)
            continue
        if args.epochs == 'last':
            wanted = [epochs[-1]]
        elif args.epochs == 'all':
            wanted = epochs
        else:
            wanted = [int(e) for e in args.epochs.split(',') if int(e) in epochs]
        print('model:', os.path.basename(model_dir), 'epochs:', wanted, flush=True)
        for epoch in wanted:
            plan = []
            if 'noisy' in args.readouts:
                plan.append(([], 'noisy'))
            if 'clean' in args.readouts:
                plan.append((['--clean_readout'], 'clean'))
            for extra, readout in plan:
                metrics = run_evaluate(model_dir, epoch, extra, args.tag.strip('_'),
                                       test_size=args.test_size, n_comp=args.n_comp)
                row = dict(model=os.path.basename(model_dir), loss=params.get('loss', 'mcr2'),
                           lcr=params.get('lcr', 0.0), arch=params['arch'],
                           data=params['data'], fd=params['fd'], epo=params['epo'],
                           bs=params['bs'], lr=params['lr'], eps=params['eps'],
                           gam1=params['gam1'], gam2=params['gam2'],
                           train_size=params.get('train_size', 0), epoch=epoch,
                           readout=readout, **metrics)
                summary.append(row)
                with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
                    json.dump(summary, f, indent=2, sort_keys=True)
                print('   ->', {k: v for k, v in row.items()
                                if k in ('svm', 'knn', 'nearsub_svd', 'ce_head')}, flush=True)
    # csv
    keys = ['model', 'loss', 'lcr', 'arch', 'data', 'fd', 'epo', 'bs', 'lr', 'eps',
            'gam1', 'gam2', 'train_size', 'epoch', 'readout', 'nearsub_svd',
            'nearsub_pca', 'knn', 'svm', 'ce_head']
    with open(os.path.join(out_dir, 'summary.csv'), 'w') as f:
        f.write(','.join(keys) + '\n')
        for row in summary:
            f.write(','.join(str(row.get(k, '')) for k in keys) + '\n')
    print('wrote', os.path.join(out_dir, 'summary.csv'))


if __name__ == '__main__':
    main()
