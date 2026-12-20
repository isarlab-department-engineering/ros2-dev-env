# Graph SLAM 2D con ICP e GTSAM (TurtleBot3, ROS 2 Humble)

Progetto d'esame di Autonomous Robotics (A.A. 2026/2027), famiglia 3: scan matching + ottimizzazione di pose graph.
Il nodo `graph_slam_node.py` stima la traiettoria del robot e la mappa a partire da `/odom` e `/scan`, usando ICP punto-punto
per gli archi tra keyframe consecutivi, loop closure con gate di accettazione e ottimizzazione incrementale con GTSAM/iSAM2.

## Indice
1. [Contenuto del repository](#1-contenuto-del-repository)
2. [Requisiti e preparazione](#2-requisiti-e-preparazione)
3. [Test interattivo con Gazebo](#3-test-interattivo-con-gazebo)
4. [Riprodurre gli esperimenti](#4-riprodurre-gli-esperimenti)
5. [Risultati prodotti](#5-risultati-prodotti)
6. [Riferimento: parametri e formato dei log](#6-riferimento-parametri-e-formato-dei-log)


---

## 1. Contenuto del repository

Cartella del pacchetto: `ros2-dev-env/ros2_ws/src/graph_slam/graph_slam/`

| File / cartella | Ruolo |
|---|---|
| `graph_slam_node.py` | Nodo ROS 2 (eseguibile anche come script Python) |
| `run_experiments.py` | Lancia in automatico tutte le corse sperimentali su una bag, senza argomenti |
| `evaluate.py` | Calcola ATE, tabelle riassuntive e grafici dai log |
| `log/` | Log delle corse (CSV, JSON, PNG della mappa) e `log/results/` con le analisi |
| `ros2-dev-env/bags/` | Bag registrate (es. `bags/run1`) |

Il world di Gazebo e il launch della simulazione sono quelli forniti dal corso, senza plugin aggiuntivi.

## 2. Requisiti e preparazione

- Ubuntu 22.04 con ROS 2 Humble, Gazebo classic 11 e TurtleBot3 (pacchetti `turtlebot3_*`), oppure il container Docker del corso.
- Python 3.10 con `numpy`, `scipy`, `gtsam`, `pandas` e `matplotlib`:

```bash
pip install numpy scipy gtsam pandas matplotlib
```

- Caricare sempre l'ambiente ROS prima di usare i comandi:

```bash
source /opt/ros/humble/setup.bash
```

### Avvio della simulazione (container Docker del corso)

```bash
./start.sh              # avvia il container
./start_simulation.sh   # compila il bringup, avvia Gazebo con il robot e apre RViz
./stop.sh               # spegne tutto
```

La simulazione parte con Gazebo in background nel container (log in `/tmp/turtlebot3-gazebo.log`). Se `gzserver` non parte
con l'errore `Address already in use`, c'è un altro Gazebo attivo: vedi la sezione [Problemi frequenti](#8-problemi-frequenti).

### Compilazione del pacchetto (solo per usare `ros2 run`)

L'esecuzione come script Python non richiede alcuna compilazione. Per usare `ros2 run graph_slam graph_slam_node`:

```bash
cd ros2-dev-env/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select graph_slam
source install/setup.bash
```

Regole da rispettare, perchè la cartella `ros2_ws` è condivisa tra PC e container:

- compilare nello stesso ambiente in cui poi si usa `install/` (tutto nel container oppure tutto sul PC): i file `install/setup.bash` contengono percorsi assoluti
  diversi (`/home/<utente>/...` sul PC, `/workspace/...` nel container) e mischiare le due build puo' impedire a `start_simulation.sh` di trovare il bringup;
- usare sempre `--symlink-install`: cosi' i file Python installati sono link ai sorgenti e il percorso dei log resta nella cartella `src/`;
- compilare con lo stesso utente dello script di avvio, non come `root`, per non creare `build/`, `install/` e `log/` non scrivibili.

## 3. Test interattivo con Gazebo

Il test interattivo esegue il nodo mentre il robot si muove nel simulatore e mostra il risultato in RViz.

### 3.1 Avviare la simulazione

```bash
./start.sh
./start_simulation.sh
```

Verificare che i topic esistano (da un terminale con ROS caricato, nello stesso ambiente della simulazione):

```bash
ros2 topic list | grep -E "^/(odom|scan)$"
```

### 3.2 Avviare il nodo

Con `use_sim_time=True` impostato di default dal nodo. Due modi equivalenti.

**Come script Python** (non richiede `colcon build`):

```bash
cd ros2-dev-env/ros2_ws/src/graph_slam/graph_slam
source /opt/ros/humble/setup.bash
python3 graph_slam_node.py
```

**Come nodo ROS** (richiede la compilazione della sezione 2):

```bash
source /opt/ros/humble/setup.bash
source ros2-dev-env/ros2_ws/install/setup.bash
ros2 run graph_slam graph_slam_node
```

I parametri si passano allo stesso modo in entrambi i casi (opzioni `--ros-args -p nome:=valore`):

```bash
python3 graph_slam_node.py --ros-args -p noise_enable:=true -p noise_seed:=1 -p map_enable:=true
ros2 run graph_slam graph_slam_node --ros-args -p lc_max_trans:=0.5
```

All'avvio il nodo stampa `graph_slam avviato (use_sim_time=True, riferimento=odom)`. Ogni loop closure accettata compare nel log, per esempio:
`Loop closure 3->63 rmse=0.028 frac=0.95 salto=0.04 m trans=0.30 m`.

### 3.3 Muovere il robot

In un terminale a parte (nell'ambiente della simulazione):

```bash
ros2 run turtlebot3_teleop teleop_keyboard
```

Percorrere l'ambiente con un anello chiuso (tornare su zone già visitate) per generare loop closure.

### 3.4 Visualizzare in RViz

Impostare `Fixed Frame = map` e aggiungere:

| Display | Topic | Cosa mostra |
|---|---|---|
| Map | `/map` | mappa a griglia di occupazione (richiede `map_enable:=true`) |
| Path | `/slam/path` | traiettoria stimata e ottimizzata |
| Path | `/slam/odom_path` | traiettoria dell'odometria grezza (dead reckoning) |
| MarkerArray | `/slam/graph` | archi del grafo: verde = ICP, blu = odometria, rosso = loop closure |
| TF | - | `map -> odom` pubblicato dal nodo, `odom -> base_footprint` da Gazebo |

Stato in tempo reale (JSON con numero di nodi, archi, loop closure, rifiuti, ATE online, tempi):

```bash
ros2 topic echo /slam/status
```

### 3.5 Terminare e raccogliere i risultati

Premere `Ctrl+C` nel terminale del nodo: viene stampato `[graph_slam] log salvato in ...` e vengono scritti, in
`log/singola_run/` (o nella cartella `GRAPH_SLAM_LOG_DIR`, se impostata):

- `graph_slam_log.csv`: traiettoria ottimizzata per keyframe;
- `graph_slam_log.csv.json`: metadati, parametri e costo computazionale;
- `graph_slam_log_map.png`: mappa finale ricostruita dalle pose ottimizzate (bianco libero, nero occupato, grigio ignoto), anche con `map_enable:=false`.

Il nodo salva anche periodicamente (`log_period`, 10 s). Per calcolare l'ATE della corsa:

```bash
python3 evaluate.py log/singola_run
```

I risultati sono scritti in `log/singola_run/results/`.

> L'ATE dell'odometria grezza ha significato solo con `noise_enable:=true`: il riferimento è la `/odom` pulita e senza rumore il dead reckoning coincide con essa.

## 4. Riprodurre gli esperimenti

Gli esperimenti sono eseguiti **offline** riproducendo una bag, cosi' ogni corsa riceve gli stessi dati e le uniche variabili sono i parametri e il seme del rumore.

### 4.1 Ground truth

L'odometria grezza confrontata con la stessa ground truth è il dead reckoning del nodo: con `noise_enable:=true` ad ogni moto relativo viene aggiunto un rumore
campionato dal modello odometrico di Thrun et al. (parametri `a1`-`a4`), con seme `noise_seed` per la ripetibilità.

### 4.2 Registrare la bag (una volta sola)

Con la simulazione avviata (sezione 3.1), muovere il robot lungo un percorso con anelli chiusi e registrare:

```bash
cd ros2-dev-env
ros2 bag record --use-sim-time -o bags/run1 /odom /scan
```

Terminare con `Ctrl+C`. Controllare durata e topic con `ros2 bag info bags/run1`. La bag di riferimento del progetto, `bags/run1`, dura circa 184 s.

### 4.3 Configurare le corse

Tutte le impostazioni sono costanti nella sezione `CONFIGURAZIONE` di `run_experiments.py` (nessun argomento da riga di comando):

| Costante | Significato |
|---|---|
| `BAG_NAME` | nome della bag in `bags/` (`None` = la più recente) |
| `SEEDS` | numero di corse per configurazione (semi `0..SEEDS-1`); l'esame richiede almeno 10 |
| `NOISE` | `True`: odometria rumorosa, corse stocastiche; `False`: una sola corsa per configurazione |
| `RATE` | velocità di riproduzione della bag (1.0 consigliata) |
| `EXTRA` | parametri del nodo comuni a tutte le corse (di default `map_enable: false`, per non influire sul tempo di calcolo) |
| `RUN_BASELINE` | esegue la configurazione con i parametri di default (tag `baseline`) |
| `SWEEPS` | analisi di sensibilità: lista di `(parametro, [valori])`, `[]` per saltarla |
| `SKIP_EXISTING` | salta le corse già completate (file `.done`), permettendo di riprendere dopo un'interruzione |
| `RUN_EVALUATE` | lancia `evaluate.py` alla fine |

Esempio di sweep sulla distanza tra keyframe:

```python
SWEEPS = [('kf_dist', [0.01, 0.05, 0.1, 0.4])]
```

Per un solo parametro alla volta il grafico di sensibilità viene generato in automatico; con più parametri nello stesso `SWEEPS`,
eseguire gli sweep in momenti separati o dividere i log in cartelle diverse.

Ablation delle loop closure (utile per misurare il loro contributo): `SWEEPS = [('lc_enablè, ['false'])]`.

### 4.4 Eseguire

La simulazione deve essere **spenta** (lo script lo verifica e si ferma se trova un `gzserver`). Con ROS caricato:

```bash
cd ros2-dev-env/ros2_ws/src/graph_slam/graph_slam
source /opt/ros/humble/setup.bash
python3 run_experiments.py
```

Per ogni corsa lo script avvia il nodo con i parametri della configurazione e il seme, attende 4 s, riproduce la bag con `--clock`, chiude il nodo con `SIGINT`
e crea il marcatore `<tag>_seed<N>.csv.done`. Il tempo totale stimato viene stampato all'inizio: circa `corse x (durata bag / RATE + 7 s)`;
per 40 corse con la bag da 184 s sono circa 2 ore. Con `Ctrl+C` la corsa in corso viene scartata e rilanciando lo script si riprende dalle corse non complete.

### 4.5 Rifare da zero

Per riprodurre tutto da capo, eliminare i risultati precedenti (altrimenti `SKIP_EXISTING` salta le corse già fatte):

```bash
rm -rf log/*.csv log/*.json log/*.done log/*_map.png log/results
python3 run_experiments.py
```

Dopo aver modificato il nodo o i parametri comuni, cancellare sempre i log precedenti: corse fatte con codice diverso non sono confrontabili.

### 4.6 Solo analisi dei log

```bash
python3 evaluate.py                 # usa log/ accanto allo script
python3 evaluate.py altra/cartella  # cartella diversa
```

### 4.7 Confronto qualitativo della mappa

Le mappe PNG sono in `log/<tag>_seed<N>_map.png` (generate a fine di ogni corsa). Per il confronto qualitativo accostare la mappa a una vista dall'alto del world di Gazebo
(stesso orientamento e scala: il frame `map` coincide con la posa di partenza del robot, quindi la mappa puo' risultare ruotata/traslata rispetto al mondo).

## 5. Risultati prodotti

`evaluate.py` scrive in `log/results/`:

| File | Contenuto |
|---|---|
| `per_run.csv` | una riga per corsa: `tag`, `seed`, `noise`, ATE SLAM e odometria (RMSE e massimo), numero di loop closure, tempo medio per keyframe, lunghezza del percorso |
| `summary.csv` | media e deviazione standard per configurazione: `ate_slam_mean/std`, `ate_odom_mean/std`, `n_lc_mean`, `step_ms_mean` |
| `traj_<tag>.png` | traiettorie della prima corsa di ogni configurazione, allineate alla ground truth |
| `sensitivity.png` | ATE e costo per keyframe in funzione del parametro variato (se i tag sono `parametro=valore`) |

L'ATE è l'RMSE dell'errore di posizione dopo un allineamento rigido SE(2) (Umeyama, senza scala) della traiettoria stimata a quella di riferimento, calcolato ai keyframe.
Lo SLAM e l'odometria grezza sono confrontati con la stessa ground truth.

Il valore ottenuto dipende anche dalla riproduzione della bag (a parità di configurazione e seme le corse differiscono di circa 0.01 m di ATE), quindi
differenze più piccole di questa variabilità non sono significative. Riportare sempre media e deviazione standard su almeno 10 semi.

## 6. Riferimento: parametri e formato dei log



### Parametri

Si passano con `--ros-args -p nome:=valore`. Valori di default tra parentesi.

| Gruppo | Parametri |
|---|---|
| Frame e sensore | `odom_frame` (odom), `map_frame` (map), `lidar_x` (-0.032 m), `scan_step` (2: un raggio ogni 2), `max_range` (3.5 m) |
| Keyframe | `kf_dist` (0.20 m), `kf_angle` (0.25 rad): soglie di moto per creare un nuovo keyframe |
| Arco consecutivo | `edge_mode` (`icp` o `odom`), `icp_max_d` (0.15 m), `icp_max_rmse` (0.08), `icp_min_frac` (0.5), `icp_max_jump` (0.08 m), `icp_max_dth` (0.10 rad) |
| Rumore odometria | `noise_enable` (false), `noise_seed` (42), `a1`, `a2`, `a3` (0.02), `a4` (0.01) |
| Incertezze nel grafo | `sig_icp_xy` (0.03), `sig_icp_th` (0.02), `sig_odom_xy` (0.08), `sig_odom_th` (0.05), `sig_lc_xy` (0.05), `sig_lc_th` (0.03) |
| Loop closure: candidati | `lc_enable` (true), `lc_radius` (0.8 m), `lc_radius_growth` (0.05), `lc_gap` (20 nodi), `lc_every` (3), `lc_ncand` (3) |
| Loop closure: accettazione | `lc_max_rmse` (0.04), `lc_min_frac` (0.6), `lc_max_jump` (1.0 m), `lc_max_dth` (0.5 rad), `lc_max_trans` (0.5 m) |
| Mappa | `map_enable` (true), `map_png` (true), `map_res` (0.05 m), `map_size` (20 m), `map_period` (3 s) |
| Log | `log_file` (cartella `log/singola_run`), `log_period` (10 s) |

Note sui parametri più importanti:

- `lc_radius` decide quali nodi passati sono candidati (in base alle pose stimate); `lc_max_trans` limita la traslazione misurata dall'ICP dopo la scelta del candidato.
  Con i valori di default il limite effettivo della traslazione è dato da `lc_radius` (circa 0.9 m), quindi alzare `lc_max_trans` oltre circa 1 m non cambia nulla se non si alza anche `lc_radius`.
- `kf_dist` è il parametro con l'effetto maggiore sull'accuratezza e sul costo: keyframe troppo fitti (0.01 m) aumentano il costo e peggiorano l'ATE, troppo radi (0.4 m) riducono la sovrapposizione tra scansioni e peggiorano l'ATE.
- `use_sim_time` è `True` di default: per un robot reale passare `-p use_sim_time:=false`.
- `map_enable:=false` disattiva solo la pubblicazione dal vivo di `/map` e i suoi costi; il PNG finale viene comunque scritto.


### Formato del CSV

Una riga per keyframe, con la traiettoria ottimizzata finale:

`i, t, x_est, y_est, th_est, x_dr, y_dr, th_dr, x_gt, y_gt, th_gt`

con `est` = stima dello SLAM, `dr` = odometria grezza (dead reckoning, rumorosa se `noise_enable`), `gt` = riferimento da `/odom`.
Il JSON associato contiene `n_nodes`, `n_edges`, `n_lc`, i contatori dei rifiuti (`rejects`), il tempo medio per keyframe `mean_step_ms`, la lunghezza del percorso `path_m`, l'ATE online e tutti i parametri usati.

