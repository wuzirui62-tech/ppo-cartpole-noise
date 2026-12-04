"""Recalculate and plot report results from archived CSVs without retraining."""
import argparse
import csv
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
import statistics as stats
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'results/raw'
DERIVED = ROOT / 'results/derived'
TRAINS = (0., .01, .02, .04)
TESTS = (0., .08, .12, .20, .30, .45)
SEEDS = (1, 2, 3)
MODES = ('iid', 'constant_bias')
TITLES = ('Independent noise', 'Persistent bias')


def read(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write(path, columns, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)


def validate(values, archived, label):
    if not isclose(values, float(archived), rel_tol=1e-11, abs_tol=1e-11):
        raise ValueError(f'{label}: rebuilt {values}; archived {archived}')


def save(fig, out, name):
    for ext in ('pdf','png'):
        fig.savefig(out / f'{name}.{ext}', dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('rebuilt'))
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    initial = read(RAW/'initial/episode_returns.csv')
    ikeys = [(float(r['train_noise_std_rad']), int(r['training_seed']),
              float(r['test_noise_std_rad']), int(r['evaluation_seed'])) for r in initial]
    if set(ikeys) != set(product(TRAINS, SEEDS, (0., .01, .02, .04, .08), range(10000,10030))) or len(ikeys) != 1800:
        raise ValueError('Initial evaluation has missing or duplicate runs')
    if any(float(r['episode_return']) != 500 for r in initial):
        raise ValueError('Initial return ceiling does not match the archive claim')
    zero = []
    for s in SEEDS:
        v = [float(r['episode_return']) for key,r in zip(ikeys,initial) if key[:3] == (0.,s,0.)]
        zero.append((s,len(v),stats.mean(v),min(v),max(v)))
    write(out/'initial_clean_control_at_zero_noise.csv', ['Training seed','Episodes','Mean','Minimum','Maximum'], zero)

    raw = read(RAW/'extended/episodes.csv')
    grouped = defaultdict(list)
    seen = set()
    for r in raw:
        k = (float(r['train_sd']),int(r['train_seed']),r['mode'],float(r['test_sd']))
        run = (*k,int(r['episode_seed']))
        if run in seen:
            raise ValueError(f'Duplicate episode {run}')
        seen.add(run)
        grouped[k].append(float(r['episode_return']))
    if seen != set(product(TRAINS, SEEDS, MODES, TESTS, range(20000,20060))):
        raise ValueError('Extended evaluation has missing or unexpected runs')
    mean = {k:stats.mean(v) for k,v in grouped.items()}
    summaries = {}
    for t,m,x in product(TRAINS,MODES,TESTS):
        v = [mean[t,s,m,x] for s in SEEDS]
        summaries[t,m,x] = stats.mean(v),stats.stdev(v)
    for r in read(DERIVED/'extended/summary.csv'):
        k = (float(r['train_sd']),r['mode'],float(r['test_sd']))
        for value, column in zip(summaries[k], ('mean_return','sd_across_seeds')):
            validate(value, r[column], (k,column))

    auc = {}
    for t,s,m in product(TRAINS,SEEDS,MODES):
        auc[t,s,m] = sum((b-a)*(mean[t,s,m,a]+mean[t,s,m,b])/2
                          for a,b in zip(TESTS,TESTS[1:])) / .45
    delta = {k:v-auc[0.,k[1],k[2]] for k,v in auc.items()}
    for r in read(DERIVED/'extended/paired_auc.csv'):
        k = (float(r['train_sd']),int(r['train_seed']),r['mode'])
        validate(auc[k],r['normalised_auc'],(k,'auc'))
        validate(delta[k],r['delta_vs_baseline'],(k,'delta'))

    write(out/'extended_return_summary.csv',['train_sd','mode','test_sd','mean_return','sd_across_training_seeds'],
          [(*k,*v) for k,v in sorted(summaries.items())])
    write(out/'extended_paired_auc.csv',['train_sd','train_seed','mode','normalised_auc','delta_vs_baseline'],
          [(*k,v,delta[k]) for k,v in sorted(auc.items())])
    outrows = []
    for t,m in product(TRAINS[1:],MODES):
        v = [delta[t,s,m] for s in SEEDS]
        outrows.append((t,m,*v,stats.mean(v),stats.stdev(v)))
    write(out/'extended_paired_auc_summary.csv',['train_sd','mode','seed_1','seed_2','seed_3','mean_delta','sample_sd'],outrows)

    # The archived plotting script writes to its input directory, so stage copies.
    from shutil import copyfile
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as temp:
        d = Path(temp)
        for s in SEEDS:
            f = f'seed_{s}/training_returns.csv'
            (d/f).parent.mkdir()
            copyfile(RAW/'baseline'/f,d/f)
        subprocess.run([sys.executable,str(ROOT/'src/plot_learning_curves.py'),temp,'20','1','2','3'],check=True)
        for ext in ('pdf','png'):
            copyfile(d/f'clean_baseline_learning_curves.{ext}',out/f'figure_3_baseline_learning_curves.{ext}')

    fig, axes = plt.subplots(1,2,figsize=(7.1,3.3),sharey=True,layout='constrained')
    for ax,m,title in zip(axes,MODES,TITLES):
        for t in TRAINS:
            v,e = zip(*(summaries[t,m,x] for x in TESTS))
            ax.errorbar(TESTS,v,yerr=e,marker='o',capsize=2,label=f'{t:.2f}')
        ax.set(title=title,xlabel='Test noise SD (rad)',ylim=(0,525))
        ax.grid(alpha=.18)
    axes[0].set_ylabel('Mean episode return')
    axes[1].legend(title='Train SD (rad)',fontsize=8)
    save(fig,out,'figure_4_noise_transfer')

    fig, axes = plt.subplots(1,2,figsize=(7.1,3.3),sharey=True,layout='constrained')
    for ax,m,title in zip(axes,MODES,TITLES):
        ts = TRAINS[1:]
        for s in SEEDS:
            ax.scatter([i+(s-2)*.14 for i in range(3)],[delta[t,s,m] for t in ts],label=f'Seed {s}')
        ax.scatter(range(3),[stats.mean(delta[t,s,m] for s in SEEDS) for t in ts],c='black',marker='D',label='Mean')
        ax.axhline(0,color='0.4',ls='--',lw=1)
        ax.set(title=title,xlabel='Training noise SD (rad)',xticks=range(3),xticklabels=[f'{t:.2f}' for t in ts])
        ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Normalised AUC difference vs baseline')
    axes[1].legend(fontsize=8)
    save(fig,out,'figure_5_paired_auc')
    print('Verified 1,800 initial and 8,640 extended rows; archived extended means, SDs and AUCs match.')
    for t,m,*_,avg,sd in outrows:
        if t == .02:
            print(f'{m}: {avg:+.2f} +/- {sd:.2f} (sample SD, three paired seeds)')

if __name__ == '__main__':
    main()
