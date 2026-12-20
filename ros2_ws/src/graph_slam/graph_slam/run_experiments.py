#!/usr/bin/env python3
"""run_experiments.py - lancia da solo tutte le corse sperimentali. Nessun argomento da riga di comando.

Uso (con ROS 2 caricato e la simulazione SPENTA):
    source /opt/ros/humble/setup.bash
    python3 run_experiments.py

Per cambiare cosa viene eseguito modifica solo la sezione CONFIGURAZIONE qui sotto.
I percorsi si ricavano da soli:
  - nodo, evaluate e log: nella stessa cartella di questo script (log/ accanto allo script)
  - bag: la cartella 'bags/' trovata risalendo le cartelle superiori (es. ~/ros2-dev-env/bags)
"""
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

# ======================== CONFIGURAZIONE ========================
BAG_NAME = 'run2'            # nome della bag dentro bags/ (None = la piu' recente)
SEEDS = 10                   # corse per configurazione (semi 0..SEEDS-1)
NOISE = True                 # True: odometria rumorosa (corse stocastiche); False: 1 sola corsa per config
RATE = 1.0                   # velocita' di riproduzione della bag (1.0 consigliata)
EXTRA = {                    # parametri del nodo uguali per tutte le corse
    'gt_source': 'model_states',
    'map_enable': 'false',
}
RUN_BASELINE = True          # corsa con i parametri di default (tag 'baseline')
SWEEPS = [                   # analisi di sensibilita': (parametro, [valori]); [] per saltarla
    ('kf_dist', [0.01, 0.05, 0.10, 0.40]),
]
SKIP_EXISTING = True         # salta le corse gia' completate (file .done): permette di riprendere
RUN_EVALUATE = True          # alla fine lancia evaluate.py
NODE_STARTUP_S = 4.0         # attesa tra avvio del nodo e avvio della bag
TAIL_S = 3.0                 # attesa dopo la fine della bag prima di chiudere il nodo
# ================================================================

HERE = Path(__file__).resolve().parent
NODE = HERE / 'graph_slam_node.py'
EVALUATE = HERE / 'evaluate.py'
LOG_DIR = HERE / 'log'


def fail(msg):
    sys.exit('ERRORE: ' + msg)


def find_bags_dir():
    for p in [HERE, *HERE.parents]:
        if (p / 'bags').is_dir():
            return p / 'bags'
    cand = Path.home() / 'ros2-dev-env' / 'bags'
    if cand.is_dir():
        return cand
    fail('cartella bags/ non trovata risalendo da ' + str(HERE))


def pick_bag(bags):
    if BAG_NAME:
        bag = bags / BAG_NAME
        if not (bag / 'metadata.yaml').exists():
            fail(f'bag non valida o assente: {bag} (manca metadata.yaml)')
        return bag
    found = sorted((d for d in bags.iterdir() if (d / 'metadata.yaml').exists()),
                   key=lambda d: d.stat().st_mtime)
    if not found:
        fail(f'nessuna bag in {bags}')
    return found[-1]


def bag_info(bag):
    r = subprocess.run(['ros2', 'bag', 'info', str(bag)], capture_output=True, text=True)
    if r.returncode != 0:
        fail('ros2 bag info fallito: ' + r.stderr.strip())
    return r.stdout


def checks(bag):
    if not os.environ.get('ROS_DISTRO') or shutil.which('ros2') is None:
        fail('ROS 2 non caricato: esegui prima  source /opt/ros/humble/setup.bash')
    if not NODE.exists():
        fail(f'nodo non trovato: {NODE}')
    if subprocess.run(['pgrep', '-f', 'gzserver'], capture_output=True).returncode == 0:
        fail('Gazebo e\' ancora in esecuzione: spegni la simulazione (./stop.sh) prima delle corse')
    info = bag_info(bag)
    need = ['/odom', '/scan']
    if EXTRA.get('gt_source') == 'model_states':
        need.append('/gazebo/model_states')
    elif EXTRA.get('gt_source') == 'topic':
        need.append(EXTRA.get('gt_topic', '/ground_truth/odom'))
    missing = [t for t in need if t not in info]
    if missing:
        fail(f'topic assenti nella bag {bag.name}: {missing}')
    m = re.search(r'Duration:\s*([\d.]+)\s*s', info)
    return float(m.group(1)) if m else None


def configs():
    out = []
    if RUN_BASELINE:
        out.append(('baseline', {}))
    for name, vals in SWEEPS:
        for v in vals:
            out.append((f'{name}={v}', {name: v}))
    if not out:
        fail('nessuna configurazione: attiva RUN_BASELINE o definisci SWEEPS')
    return out


def run_one(bag, params, log):
    cmd = [sys.executable, str(NODE), '--ros-args']
    for k, v in params.items():
        cmd += ['-p', f'{k}:={v}']
    cmd += ['-p', f'log_file:={log}']
    node = subprocess.Popen(cmd)
    try:
        time.sleep(NODE_STARTUP_S)
        subprocess.run(['ros2', 'bag', 'play', str(bag), '--clock', '-r', str(RATE)])
        time.sleep(TAIL_S)
    finally:
        node.send_signal(signal.SIGINT)
        try:
            node.wait(timeout=60)
        except subprocess.TimeoutExpired:
            node.kill()
    if not Path(log).exists():
        print(f'  ATTENZIONE: log non creato: {log}')


def main():
    bags = find_bags_dir()
    bag = pick_bag(bags)
    dur = checks(bag)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cfgs = configs()
    n = SEEDS if NOISE else 1
    total = len(cfgs) * n
    print(f'bag: {bag}\nlog: {LOG_DIR}\nconfigurazioni: {[c[0] for c in cfgs]}  semi: {n}  corse: {total}')
    if dur:
        est = total * (dur / RATE + NODE_STARTUP_S + TAIL_S) / 60
        print(f'durata bag {dur:.0f} s -> tempo stimato circa {est:.0f} min')
    done = 0
    cur = None
    try:
        for tag, over in cfgs:
            for seed in range(n):
                log = LOG_DIR / f'{tag}_seed{seed}.csv'
                marker = Path(str(log) + '.done')      # presente solo se la corsa e' terminata regolarmente
                done += 1
                if SKIP_EXISTING and marker.exists():
                    print(f'[{done}/{total}] {tag} seed={seed}: gia\' completata, salto')
                    continue
                print(f'[{done}/{total}] {tag} seed={seed}', flush=True)
                cur = log
                for f in (log, Path(str(log) + '.json'), marker):   # elimina residui di corse interrotte
                    f.unlink(missing_ok=True)
                params = dict(EXTRA)
                if NOISE:
                    params['noise_enable'] = 'true'
                params.update(over)
                params['noise_seed'] = seed
                run_one(bag, params, log)
                if log.exists():
                    marker.touch()
                cur = None
    except KeyboardInterrupt:
        if cur is not None:                              # la corsa in corso e' parziale: va scartata
            for f in (cur, Path(str(cur) + '.json')):
                f.unlink(missing_ok=True)
        print('\ninterrotto: rilancia lo script per riprendere dalle corse non completate')
        return
    if RUN_EVALUATE and EVALUATE.exists():
        subprocess.run([sys.executable, str(EVALUATE)])


if __name__ == '__main__':
    main()
