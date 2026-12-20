#!/usr/bin/env python3
"""evaluate.py - ATE di SLAM e odometria grezza contro il riferimento (allineamento rigido SE(2)).
Il riferimento (colonne x_gt, y_gt) e' la posa di /odom pulita; l'odometria grezza e' il dead reckoning
del nodo, rumoroso solo se noise_enable=true: senza rumore ate_odom e' ~0 e non va interpretato.
Legge tutti i CSV in <cartella dello script>/log/ e scrive i risultati in <log>/results/.
Uso:  python3 evaluate.py            (cartella di default)
      python3 evaluate.py altra/cartella
File attesi: <tag>_seed<N>.csv (da run_experiments.py) oppure qualsiasi .csv del nodo (tag=nome, seed=0)."""
import glob, json, os, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LOG_DIR = Path(__file__).resolve().parent / 'log'


def ate(P, Q):
    """RMSE e massimo degli errori di posizione dopo allineamento SE(2) (Umeyama, senza scala)."""
    mp, mq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ np.diag([1.0, d]) @ U.T
    A = (P - mp) @ R.T + mq
    e = np.linalg.norm(A - Q, axis=1)
    return float(np.sqrt(np.mean(e ** 2))), float(e.max()), A


def load(path):
    df = pd.read_csv(path)
    gt = df[['x_gt', 'y_gt']].to_numpy()
    ok = np.isfinite(gt).all(axis=1)
    if ok.sum() < 3:
        raise ValueError('ground truth assente')
    gt = gt[ok]
    est = df[['x_est', 'y_est']].to_numpy()[ok]
    dr = df[['x_dr', 'y_dr']].to_numpy()[ok]
    a_e, m_e, A_e = ate(est, gt)
    a_d, m_d, A_d = ate(dr, gt)
    meta = json.load(open(str(path) + '.json')) if os.path.exists(str(path) + '.json') else {}
    res = dict(noise=meta.get('params', {}).get('noise_enable'),
               ate_slam=a_e, ate_slam_max=m_e, ate_odom=a_d, ate_odom_max=m_d,
               n_lc=meta.get('n_lc'), step_ms=meta.get('mean_step_ms'), path_m=meta.get('path_m'))
    return res, (A_e, A_d, gt)


def main():
    log = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else LOG_DIR
    out = log / 'results'
    print(f'cartella log: {log}')
    out.mkdir(parents=True, exist_ok=True)
    rows, first = [], {}
    for f in sorted(glob.glob(str(log / '*.csv'))):
        m = re.match(r'(.+)_seed(\d+)\.csv$', os.path.basename(f))
        tag, seed = (m.group(1), int(m.group(2))) if m else (Path(f).stem, 0)
        try:
            res, traj = load(f)
        except Exception as e:
            print(f'saltato {os.path.basename(f)}: {e}')
            continue
        rows.append(dict(tag=tag, seed=seed, **res))
        first.setdefault(tag, traj)
    if not rows:
        sys.exit(f'nessun log valido in {log}')
    df = pd.DataFrame(rows)
    if (df['noise'] == False).any():
        print('ATTENZIONE: corse con noise_enable=false: ate_odom non e\' significativo (riferimento = /odom)')
    df.to_csv(out / 'per_run.csv', index=False)
    agg = df.groupby('tag').agg(
        runs=('seed', 'count'),
        ate_slam_mean=('ate_slam', 'mean'), ate_slam_std=('ate_slam', 'std'),
        ate_odom_mean=('ate_odom', 'mean'), ate_odom_std=('ate_odom', 'std'),
        n_lc_mean=('n_lc', 'mean'), step_ms_mean=('step_ms', 'mean')).reset_index()
    agg.to_csv(out / 'summary.csv', index=False)
    print(agg.to_string(index=False, float_format=lambda v: f'{v:.4f}'))

    for tag, (A_e, A_d, gt) in first.items():
        plt.figure(figsize=(6, 6))
        plt.plot(gt[:, 0], gt[:, 1], 'k-', label='ground truth')
        plt.plot(A_d[:, 0], A_d[:, 1], 'b--', label='odometria grezza')
        plt.plot(A_e[:, 0], A_e[:, 1], 'g-', label='SLAM')
        plt.axis('equal'); plt.legend(); plt.grid(alpha=.3)
        plt.title(tag + ' (prima corsa, allineato SE(2))')
        plt.savefig(out / f'traj_{tag}.png', dpi=150); plt.close()

    try:   # grafico di sensibilita' se i tag sono del tipo parametro=valore
        x = np.array([float(t.split('=')[1]) for t in agg.tag]); o = np.argsort(x); xs = x[o]
        name = agg.tag[0].split('=')[0]
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].errorbar(xs, agg.ate_slam_mean[o], agg.ate_slam_std.fillna(0)[o], marker='o', label='SLAM')
        ax[0].errorbar(xs, agg.ate_odom_mean[o], agg.ate_odom_std.fillna(0)[o], marker='s', label='odometria grezza')
        ax[0].set_xlabel(name); ax[0].set_ylabel('ATE RMSE [m]'); ax[0].legend(); ax[0].grid(alpha=.3)
        ax[1].plot(xs, agg.step_ms_mean[o], marker='o'); ax[1].set_xlabel(name)
        ax[1].set_ylabel('tempo per keyframe [ms]'); ax[1].grid(alpha=.3)
        plt.tight_layout(); plt.savefig(out / 'sensitivity.png', dpi=150)
    except (IndexError, ValueError):
        pass
    print(f'\nrisultati in {out}')


if __name__ == '__main__':
    main()
