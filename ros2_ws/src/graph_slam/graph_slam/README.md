# Graph SLAM 2D (ICP + GTSAM) - progetto d'esame Autonomous Robotics 2026/2027

Approccio scelto: famiglia 3 della traccia, scan matching (ICP) + pose graph optimization (GTSAM/iSAM2).

## Struttura e corrispondenza con il report

| Blocco del report | Codice (`graph_slam_node.py`) |
|---|---|
| Pre-elaborazione scan | `scan_to_pts` |
| Modello di moto / rumore odometrico | `noisy_rel` |
| Scan matching | `icp` |
| Keyframe e archi consecutivi | `cb_scan`, `add_keyframe` |
| Ottimizzazione del grafo | `add_keyframe` + `refresh` (iSAM2) |
| Data association e loop closure | `try_loop` |
| Localizzazione (TF map->odom) | `update_tmo`, `pub_tf` |
| Mappa | `pub_occ` |
| Valutazione | `ate_now`, `save_log`, `evaluate.py`, `run_experiments.py` |

## Requisiti

ROS 2 Humble, Gazebo classic, TurtleBot3 (`export TURTLEBOT3_MODEL=burger`), `pip install gtsam scipy numpy pandas matplotlib`.

## Esecuzione

```bash
ros2 launch turtlebot3_gazebo turtlebot3_world.launch.py
python3 graph_slam_node.py                       # use_sim_time=True di default
ros2 run turtlebot3_teleop teleop_keyboard
```

In RViz: Fixed Frame `map`; aggiungi `/map`, `/slam/path`, `/slam/odom_path`, `/slam/graph`.
Stato e diagnostica: `ros2 topic echo /slam/status --once --full-length`.

Il nodo pubblica `map -> odom`. `odom -> base_footprint` resta di Gazebo, quindi `base_link` (figlio fisso) e' localizzato nella mappa.

## Ground truth

Il parametro `gt_source` seleziona il riferimento per l'ATE:

- `odom` (default): proxy dall'odometria di Gazebo. Non e' una ground truth vera (slittamento ruote simulato): da usare solo per prove rapide.
- `model_states`: legge `/gazebo/model_states` (richiede il plugin `gazebo_ros_state` nel mondo; verifica il nome del topic con `ros2 topic list`). Il nome del modello e' in `gt_name` (default `burger`).
- `topic`: legge un `nav_msgs/Odometry` su `gt_topic` (es. pubblicato dal plugin `gazebo_ros_p3d` sul `base_footprint` con frame `world`).

Con il rumore attivo (`noise_enable:=true`) l'odometria grezza di confronto e' il dead reckoning dei moti rumorosi (colonne `*_dr` del log); senza rumore coincide con `/odom`. Nei dati reali (rosbag) il rumore non va iniettato.

## Esperimenti richiesti

1. Registra una bag riproducibile (guida il robot una volta):
   ```bash
   ros2 bag record -o bags/run1 /odom /scan /clock /gazebo/model_states
   ```
   Non registrare `/tf` se SLAM era acceso, per non duplicare `map->odom`.
2. N corse con semi diversi (media +- std), parametri di default:
   ```bash
   python3 run_experiments.py --bag bags/run1 --seeds 10 --tag baseline --extra gt_source:=model_states
   ```
3. Analisi di sensibilita' (esempio sulla soglia di distanza delle loop closure):
   ```bash
   python3 run_experiments.py --bag bags/run1 --seeds 10 --sweep lc_max_trans=0.3,0.5,1.0 --extra gt_source:=model_states
   ```
4. Valutazione:
   ```bash
   python3 evaluate.py logs/ --out results
   ```
   Produce `per_run.csv`, `summary.csv` (ATE SLAM e odometria grezza, media e std, loop closure, ms per keyframe), le traiettorie e `sensitivity.png`.

Il nodo crea automaticamente la cartella padre di `log_file` se non esiste. I percorsi relativi sono risolti rispetto alla directory da cui viene avviato il nodo.

L'ATE e' l'RMSE delle posizioni dopo allineamento rigido SE(2) (senza scala) sulla ground truth, calcolato ai keyframe sulla traiettoria ottimizzata finale. Per il confronto qualitativo della mappa, salva `/map` con `ros2 run nav2_map_server map_saver_cli -f results/map` e confrontala con il mondo.

## Parametri principali

`kf_dist`, `kf_angle` (keyframe); `icp_*` (gate archi consecutivi); `lc_*` (loop closure: raggio, rmse, `lc_max_trans`, ...); `sig_*` (incertezze degli archi); `a1..a4`, `noise_enable`, `noise_seed` (rumore odometrico).

## Limiti noti

ICP punto-punto: convergenza locale e degenerazione in ambienti poveri di feature; covarianze degli archi fisse; data association dei loop per sola distanza euclidea tra pose stimate; la mappa si ricostruisce ogni `map_period` secondi e serve alla visualizzazione, non alla navigazione.
