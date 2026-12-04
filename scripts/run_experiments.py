"""Run the archived CartPole experiments from a new output directory."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
PPO = SRC / 'cleanrl/ppo.py'

def config(name):
    return json.loads((ROOT / 'configs' / (name + '.json')).read_text())

def run(*args, cwd, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    print('Running:', *args, '| Log:', log, flush=True)
    with log.open('x', encoding='utf-8') as f:
        subprocess.run([sys.executable, *map(str, args)], cwd=cwd, stdout=f,
                       stderr=subprocess.STDOUT, check=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['baseline','train','initial','extended'])
    parser.add_argument('--work', default='rerun', type=Path)
    parser.add_argument('--checkpoint-archive', type=Path,
                        help='Optional original checkpoint archive for the extended stage')
    p = parser.parse_args()
    if p.checkpoint_archive and p.stage != 'extended':
        parser.error('--checkpoint-archive is for the extended stage')
    w = p.work.resolve()
    stage = w / p.stage
    stage.mkdir(parents=True, exist_ok=False)
    if p.stage == 'baseline':
        c = config('baseline_reproduction')
        for seed in c['seeds']:
            d = stage / f'seed_{seed}'
            d.mkdir()
            run(SRC/'launch_logged_ppo.py', PPO, d/'training_returns.csv',
                *c['ppo_arguments_excluding_seed'], '--seed', seed, cwd=d, log=d/'training.log')
        run(SRC/'plot_learning_curves.py', stage, c['moving_average_episodes'],
            *c['seeds'], cwd=stage, log=stage/'plot.log')
    if p.stage == 'train':
        for item in config('main_training')['runs']:
            dst = stage / item['checkpoint']
            dst.parent.mkdir(parents=True)
            noise = item['train_noise_std_rad']
            wrapper = [SRC/'train_clean.py'] if noise == 0 else [SRC/'train_with_noise.py', noise]
            run(*wrapper, PPO, dst, *item['args'], cwd=dst.parent, log=dst.parent/'training.log')
    if p.stage == 'initial':
        run(SRC/'evaluate_initial.py', PPO, w/'train/baseline', w/'train/noise_training',
            stage, cwd=stage, log=stage/'evaluation.log')
    if p.stage == 'extended':
        archive = p.checkpoint_archive.resolve() if p.checkpoint_archive else stage/'retrained_checkpoints.zip'
        if not p.checkpoint_archive:
            with ZipFile(archive, 'x', ZIP_DEFLATED) as z:
                for item in config('main_training')['runs']:
                    z.write(w/'train'/item['checkpoint'], item['checkpoint'])
        run(SRC/'evaluate_extended.py', archive, stage, cwd=stage, log=stage/'evaluation.log')

if __name__ == '__main__':
    main()
