# prompt_log.md

**Progetto:** Laser-based SLAM, Autonomous Robotics A.A. 2026/2027 (Università di Perugia)  
**Approccio:** scan matching con ICP e pose graph (GTSAM/iSAM2), con loop closure  
**Ambiente:** ROS 2 Humble, TurtleBot3 burger in Gazebo, rosbag per le corse ripetibili  
**Tool:** Claude Sonnet 5.5

---

## FASE 1 - Sviluppo del nodo

### [2026-12-15/16] - Nodo graph SLAM iniziale
**Tool:** Claude Sonnet 5.5

**Prompt:**

> vorrei progettare un nodo ros2 che collegandosi ai vari topic presenti come \odom, \scan ecc, possa fare SLAM. Progetta uno scipt che esegua graph slam, tenendo a mente che deve creare anche una trasformazione tra la base_link del robot e la mappa per localizzare il robot all'interno della mappa. Sto usando un Turtlebot3 come robot di test in ambiente simulato su Gazebo. Inoltre vorrei che venga creato un topic di debug per capire se l'algoritmo giri correttamente. Questi sono i vari topic a disposizione: /clicked_point /clock /cmd_vel /imu /joint_states /move_base_simple/goal /odom /parameter_events /performance_metrics /robot_description /rosout /scan /tf /tf_static

**Risposta:** Claude mi ha scritto `graph_slam_node.py`. Come front-end usa un ICP con SVD e kd-tree tra keyframe, mentre il back-end è iSAM2 con `BetweenFactorPose2`. Le loop closure passano da un gate su rmse, frazione di inlier e salto, e hanno un kernel di Huber. Il nodo pubblica `map → odom` e non `map → base_link`, per non creare due genitori per lo stesso frame (REP-105), e aggiunge un rumore opzionale con il modello rot1-trans-rot2. Per il debug ci sono `/slam/status` (un JSON), `/slam/path`, `/slam/odom_path` e `/slam/graph`. Mi ha avvisato che il codice non era stato eseguito e che l'ICP punto-punto soffre nei corridoi lunghi.

**Codice proposto:**
```python
def icp(src, dst, init, tree=None, iters=30, max_d=0.5):
    if tree is None:
        tree = cKDTree(dst)
    x, y, th = init
    rmse, frac = 1e9, 0.0
    for _ in range(iters):
        c, s = math.cos(th), math.sin(th)
        R = np.array([[c, -s], [s, c]])
        sp = src @ R.T + np.array([x, y])
        d, idx = tree.query(sp, distance_upper_bound=max_d)
        m = np.isfinite(d)
        if m.sum() < 20:
            return (x, y, th), 1e9, 0.0
        a, b = sp[m], dst[idx[m]]
        ca, cb = a.mean(0), b.mean(0)
        H = (a - ca).T @ (b - cb)
        U, _, Vt = np.linalg.svd(H)
        Rd = Vt.T @ U.T
        if np.linalg.det(Rd) < 0:
            Vt[1] *= -1
            Rd = Vt.T @ U.T
        td = cb - Rd @ ca
        dth = math.atan2(Rd[1, 0], Rd[0, 0])
        x, y = (Rd @ np.array([x, y]) + td).tolist()
        th = wrap(th + dth)
        rmse = float(np.sqrt(np.mean(d[m] ** 2)))
        frac = float(m.mean())
        if np.linalg.norm(td) < 1e-4 and abs(dth) < 1e-4:
            break
    return (x, y, th), rmse, frac

def noisy_rel(self, rel):          # odometry motion model (rot1, trans, rot2)
    if not self.g('noise_enable'):
        return rel
    a1, a2, a3, a4 = (self.g(k) for k in ('a1', 'a2', 'a3', 'a4'))
    dx, dy = rel.x(), rel.y()
    t = math.hypot(dx, dy)
    r1 = math.atan2(dy, dx) if t > 1e-3 else 0.0
    r2 = wrap(rel.theta() - r1)
    s = lambda v: self.rng.normal(0, math.sqrt(max(v, 1e-12)))
    r1n = r1 - s(a1 * r1 ** 2 + a2 * t ** 2)
    tn  = t  - s(a3 * t ** 2 + a4 * (r1 ** 2 + r2 ** 2))
    r2n = r2 - s(a1 * r2 ** 2 + a2 * t ** 2)
    return gtsam.Pose2(tn * math.cos(r1n), tn * math.sin(r1n), wrap(r1n + r2n))

def update_tmo(self):              # map -> odom
    k = len(self.odom_kf) - 1
    self.T_mo = to_p2(self.est[k]).compose(to_p2(self.odom_kf[k]).inverse())
```
(Restano nel file: `add_keyframe`, `try_loop` con ICP sui candidati vicini ma lontani nel grafo, `pub_tf`, `pub_debug`, `pub_occ`, `main`.)

**Esito:** modificato. Al primo test il nodo non faceva nessuna loop closure e la mappa era piena di errori, quindi sono servite le correzioni della voce successiva.  
**Commit:** non committato

### [2026-12-16] - Nessuna loop closure e mappa piena di errori
**Tool:** Claude Sonnet 5.5

**Prompt:**

> non ha fatto nessun loop closing e la mappa ricostruita è piena di errori

(allegato: screenshot di RViz)

**Risposta:** Claude ha individuato tre problemi distinti. Il primo era l'aspetto a puntini, colpa del rendering e non dello SLAM: campionava ogni raggio con 20 punti, quindi circa 0.17 m di passo su celle da 0.05 m. Il secondo erano le pareti doppie, cioè un errore di rotazione dovuto a gate ICP troppo larghi (`icp_max_jump=0.30` m su keyframe a 0.20 m e nessun controllo sull'angolo). Il terzo era che le pose dei keyframe usavano l'ultimo `/odom` ricevuto e non quello al timestamp della scansione. Mi ha proposto sei correzioni e una prova di controllo con `edge_mode:=odom` contro `icp`, per capire se il colpevole fosse l'ICP.

**Codice proposto:**
```python
# 1. ICP coarse-to-fine
def icp(src, dst, init, tree=None, iters=40, max_d=0.15, start_d=0.5):
    ...
    for k in range(iters):
        md = max(max_d, start_d - 0.04 * k)
        ...
        d, idx = tree.query(sp, distance_upper_bound=md)

# 2. Gate piu' severi sugli archi consecutivi (add_keyframe)
jump = math.hypot(T[0] - rel.x(), T[1] - rel.y())
djth = abs(wrap(T[2] - rel.theta()))
if (rmse < self.g('icp_max_rmse') and frac > self.g('icp_min_frac')
        and jump < 0.08 and djth < 0.10):
    meas = to_p2(T); kind = 'icp'

# 3. Sincronizzazione odom-scan (cb_odom + cb_scan)
self.hist = deque(maxlen=400)
t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
self.hist.append((t, p.position.x, p.position.y, yaw_from_q(p.orientation)))

def odom_at(self, t):             # interpolazione lineare di /odom al tempo della scansione
    h = self.hist
    if not h or t >= h[-1][0]:
        q = h[-1]; return gtsam.Pose2(q[1], q[2], q[3])
    for a, b in zip(h, list(h)[1:]):
        if a[0] <= t <= b[0]:
            u = (t - a[0]) / max(b[0] - a[0], 1e-9)
            return gtsam.Pose2(a[1] + u*(b[1]-a[1]), a[2] + u*(b[2]-a[2]),
                               wrap(a[3] + u*wrap(b[3]-a[3])))
    q = h[0]; return gtsam.Pose2(q[1], q[2], q[3])
# in cb_scan: ts = m.header.stamp.sec + m.header.stamp.nanosec*1e-9 ; O = self.odom_at(ts)

# 4. Occupancy grid con raggi densi (un campione ogni 'res')
o = np.array([x, y]); v = w - o
r = np.linalg.norm(v, axis=1); u = v / np.maximum(r, 1e-6)[:, None]
for k in np.arange(0.0, self.g('max_range'), res):
    mk = k < r - res
    f = o + u[mk] * k
    ...
    np.add.at(logodds, (iy[kk], ix[kk]), -0.1)
```
```bash
# 5. parametri loop closure
-p lc_max_rmse:=0.06 -p lc_min_frac:=0.6 -p lc_radius:=1.0 -p lc_gap:=20
# 6. debug: self.last_lc = dict(j=j, rmse=round(rmse,3), frac=round(frac,2), jump=round(jump,3), ncand=len(cands))
#    -> campo ultimo_tentativo_lc in /slam/status
```

**Esito:** accettato. L'errore è stato corretto.  
**Commit:** non committato


### [2026-12-16] - Riscrittura con le migliorie
**Tool:** Claude Sonnet 5.5

**Prompt:**

> senza cambiare nulla ora la situazione è questa: ros2 topic echo /slam/status --once

(incollato: output JSON di `/slam/status` e log delle loop closure)

> Errore: 0.121 m
> riscrivi il codice con le migliorie di prima

**Risposta:** Prima Claude ha commentato i numeri: 131 archi ICP su 150, `rmse` come unico filtro davvero attivo sulle loop closure, 38 ms per keyframe. Poi mi ha dato il nodo completo con ICP da grossolano a fine, gate su traslazione e angolo, odometria interpolata, raggi densi e i nuovi parametri.

**Codice proposto:** nuovi parametri `P('icp_max_jump', 0.08); P('icp_max_dth', 0.10); P('lc_max_dth', 0.5)`.

**Esito:** accettato. Nella corsa successiva l'ATE rispetto all'odometria è sceso da 0.121 a 0.040 m su 30.5 m, con 20 loop closure e circa 23 ms per keyframe.  
**Commit:** non committato

### [2026-12-16] - Loop closure troppo distanti
**Tool:** Claude Sonnet 5.5

**Prompt:**

> Due loop closure sono distanti, sarebbe meglio evitare loop closing così distanti

(incollato: log delle loop closure e output di `/slam/status`; allegato: screenshot)

**Risposta:** Claude mi ha spiegato che un arco di loop closure dovrebbe collegare pose quasi coincidenti. Con nove cilindri tutti uguali, un match ICP tra punti lontani è poco affidabile, ma `frac` e `rmse` non lo distinguono. Il filtro giusto è sulla traslazione misurata dall'ICP, non sul raggio di ricerca, perché il raggio usa pose stimate che con la deriva si spostano. Mi ha quindi proposto il parametro `lc_max_trans`.

**Codice proposto:**
```python
P('lc_max_trans', 0.5)                      # costruttore
self.rej = {'nocand':0, 'rmse':0, 'frac':0, 'jump':0, 'dist':0, 'ridond':0}

# try_loop, dopo il calcolo di djth
trans = math.hypot(T[0], T[1])
self.last_lc = dict(i=i, j=j, rmse=round(rmse,3), frac=round(frac,2),
                    jump=round(jump,3), dth=round(djth,3), trans=round(trans,3),
                    ncand=len(cands))
if trans > self.g('lc_max_trans'):
    self.rej['dist'] += 1; return
```
```bash
python3 graph_slam_node.py --ros-args -p use_sim_time:=true -p lc_max_trans:=0.5 -p lc_max_rmse:=0.04 -p lc_radius:=0.8
```

**Esito:** accettato. Il parametro resta fisso a 0.5, giusto compromesso.  
**Commit:** Non committato

### [2026-12-16] - Default da riga di comando e use_sim_time
**Tool:** Claude Sonnet 5.5

**Prompt:**

> ora riscrivi il codice in modo tale che i parametri che passo quando eseguo il codice siano il default anche use time simulated

**Risposta:** Claude ha aggiornato i default (`lc_max_trans=0.5`, `lc_max_rmse=0.04`, `lc_radius=0.8`) e ha forzato `use_sim_time=True` nel costruttore. Se serve, un `-p use_sim_time:=...` da terminale lo sovrascrive comunque.

**Codice proposto:**
```python
super().__init__(
    'graph_slam',
    parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
```
(un eventuale `-p use_sim_time:=...` da riga di comando lo sovrascrive.)

**Esito:** accettato.  
**Commit:** e81d78497d6c067ffb2cd159f180ed414c140b74

## FASE 2 - Conformità al PDF e infrastruttura per gli esperimenti

### [2026-12-17] - Verifica del codice contro il PDF d'esame
**Tool:** Claude Sonnet 5.5

**Prompt:**

> controlla che il codice prodotto sia conforme con le specifiche di questo pdf. Verifica punto per punto

(allegato: PDF del corso)

**Risposta:** Mi ha risposto con una tabella requisito per requisito. Era a posto la parte ROS 2, Gazebo e TurtleBot3. Mancavano l'ATE contro una vera ground truth e quello dell'odometria grezza (il mio `ate_rmse_vs_odom` confrontava con l'odometria e partiva dalla prima posa, senza allineamento rigido), le corse ripetute con semi diversi (`noise_seed` era fisso a 42), il logging su file, la sensibilità, il README. Tra i problemi tecnici Claude ha scritto che in simulazione la ground truth deve venire dal simulatore e che `/gazebo/model_states` (o un topic equivalente) non era fra i topic che gli avevo elencato. Ha chiuso chiedendo se mi servisse prima la ground truth da Gazebo o la parte di analisi.

**Codice proposto:** nessuno (analisi).

**Esito:** accettato. Questo elenco ha guidato tutte le modifiche successive.  
**Commit:** <hash>

### [2026-12-17] - Riscrittura per renderlo conforme
**Tool:** Claude Sonnet 5.5

**Prompt:**

> ok riscrivi il codice in modo da renderlo conforme

**Risposta:** Claude ha consegnato cinque file. Il nodo ora salva a ogni keyframe un CSV con stima SLAM, odometria grezza (dead reckoning) e ground truth, più un JSON di riepilogo. Calcola `ate_slam` e `ate_odom_grezza` dopo un allineamento rigido SE2, con il riferimento scelto dal parametro `gt_source`. Qui entra per la prima volta il plugin: `gt_source` ha tre valori (`odom`, `model_states` e `topic`), e Claude spiega che il topic `/gazebo/model_states` esiste solo se nel world è caricato il plugin `gazebo_ros_state`, con `gt_name` (default `burger`) per scegliere il modello. Finché il plugin non è configurato, `gt_source=odom` dà soltanto un ATE indicativo, non quello richiesto dal PDF. Poi `evaluate.py` per ATE (media e deviazione standard), traiettorie e grafico di sensibilità, `run_experiments.py` per le N corse con semi diversi e lo sweep, un README e una prima bozza di questo log. Mi ha ricordato che l'ho solo compilato, non eseguito con ROS.

**Esito:** accettato ma con riserva sull'uso del plugin  
**Commit:** non committato


### [2026-12-17] - Passi per eseguire il tutto e configurazione del plugin
**Tool:** Claude Sonnet 5.5

**Prompt:**

> spiegami in dettaglio quali sono i passi da fare per eseguire il tutto

**Risposta:** Claude mi ha descritto il flusso in sei fasi: preparazione, prova rapida senza ground truth, ground truth da Gazebo, registrazione della bag, corse ripetute con sweep e valutazione. È la prima volta che il plugin viene spiegato concretamente. Per avere la posa vera serve copiare il file `turtlebot3_world.world` del pacchetto `turtlebot3_gazebo`, aggiungere dentro il tag `<world>` il plugin `gazebo_ros_state` (un world plugin, quindi non caricabile dal launch) e lanciare Gazebo con una copia del launch che punti al nuovo `.world`. Il ragionamento era questo: il world standard non pubblica la posa vera, perché `/odom` viene dalle ruote simulate e potrebbe quindi avere una deriva propria, mentre il plugin legge la posa direttamente dal simulatore. Dato che `gazebo_ros_state` va dichiarato dentro il file `.world` e il launch del repository carica solo plugin di sistema, serviva una copia del mondo con il plugin e un launch dedicato, `burger_world_gt.launch.py`.  Poi si verifica con `ros2 topic list` che compaia `/gazebo/model_states` e si controlla che il nome del modello sia `burger`, altrimenti si passa `-p gt_name:=...`. Se il topic non esiste, l'alternativa è `gt_source:=topic` con un plugin `gazebo_ros_p3d`. Nello stesso messaggio Claude ha corretto un errore del suo README: la bag non va registrata con `/clock`, basta `--use-sim-time`, così i timestamp seguono il tempo di Gazebo.

**Codice proposto:**
```xml
<plugin name="gazebo_ros_state" filename="libgazebo_ros_state.so">
  <ros><namespace>/gazebo</namespace></ros>
  <update_rate>30.0</update_rate>
</plugin>
```
```bash
ros2 topic list | grep model_states
ros2 topic echo /gazebo/model_states --once        # il campo name deve contenere burger
python3 graph_slam_node.py --ros-args -p gt_source:=model_states

# con Gazebo acceso, senza SLAM e senza tf
ros2 bag record --use-sim-time -o <ws>/bags/run1 /odom /scan /gazebo/model_states
```

**Esito:** accettato ma in seguito modificato. È la prima configurazione concreta della ground truth con il plugin; viene poi adattata all'ambiente Docker 
e infine sostituita da `/odom`.  
**Commit:** 57bcf850831cdba9dec2aba6ab5b70ed06f22911


## FASE 3 - Esperimenti e debug


### [2026-12-18] - run_experiments.py senza argomenti
**Tool:** Claude Sonnet 5.5

**Prompt:**

> riscrivi l'intero codice run_esperiment in modo tale da prendere subito i percorsi corretti e in modo tale da non dover inserire argomenti da riga di comando

**Risposta:** Claude ha messo tutta la configurazione in cima al file. I percorsi si ricavano dalla posizione dello script e la bag si trova risalendo fino alla cartella `bags`. Prima di partire controlla ROS, la bag e che Gazebo sia spento, poi stampa una stima dei tempi e permette di riprendere dopo un CTRL+C. Guardando il mio avvio ha anche notato che la baseline coincide con il valore di default dello sweep e che il tag `baseline` impedisce di generare `sensitivity.png`.

**Codice proposto:**
```python
BAG_NAME      = 'run1'          # None = bag piu' recente
SEEDS         = 10
NOISE         = True            # False = una sola corsa per configurazione
EXTRA         = ['gt_source:=model_states', 'map_enable:=false']
RUN_BASELINE  = True
SWEEPS        = {'kf_dist': [0.01, 0.05, 0.1, 0.4]}   # versione iniziale: lc_max_trans, poi sostituito da kf_dist
SKIP_EXISTING = True
RUN_EVALUATE  = True
```

**Esito:** accettato. Con la configurazione iniziale erano 40 corse da circa 127 minuti.  
**Commit:** non committato


### [2026-12-18] - Corse interrotte contate come complete
**Tool:** Claude Sonnet 5.5

**Prompt:**

> c'è un altro errore, le corse interrotte vengono contante come valide falsando le medie


**Risposta:** Claude ha segnalato che il nodo salva comunque un CSV parziale e che `SKIP_EXISTING` lo avrebbe considerato una corsa valida, falsando le medie. Ha riscritto la logica: una corsa è completa solo se esiste il file `.csv.done`, e quelle interrotte vengono ripulite.

**Codice proposto:**
```bash
cd ~/ros2-dev-env/ros2_ws/src/graph_slam/graph_slam/log
touch baseline_seed0.csv.done       # per tenere una corsa gia' completa
```

**Esito:** accettato.  
**Commit:** cfebd713970dfce451224187530584227b0c7392

## FASE 4 - Ground truth e consegne

### [2026-12-20] - Ground truth da /odom al posto del plugin
**Tool:** Claude Sonnet 5.5

**Prompt:**

> io voglio che la posa reale reale del robot venga letta solo da odom, togli le altre modalità. Questo ha impatto anche sulle modifiche fatte al world in cui ho aggiunto quel plugin?

**Risposta:** Fino a quel momento il nodo poteva leggere la ground truth da tre fonti e il default era `odom`. Per gli esperimenti ufficiali Claude consigliava `model_states`, perché il plugin dà la posa esatta del simulatore, mentre `/odom` era solo un riferimento di ripiego. Osservando che il world originale era senza plugin, si riconosce che la scelta più coerente è prendere `/odom`. Il plugin `gazebo_ros_diff_drive` del TurtleBot3 può calcolare l'odometria in due modi: con `ENCODER` integra il moto delle ruote, quindi deriva, mentre con `WORLD` legge la posa reale dal simulatore. Nella documentazione del plugin il valore predefinito è `WORLD`: in quel caso `/odom` coincide con la posa vera, senza slittamenti, e in simulazione fa da ground truth. Il riferimento viene dal topic del robot e non dal world, quindi non serve toccare il file origninale del world, e il plugin che avevo aggiunto al mio world può restare o essere tolto senza conseguenze sul nodo.

Claude ha quindi semplificato il nodo. Ha tolto `model_states` e `topic` insieme ai parametri `gt_source`, `gt_topic` e `gt_name`, all'import di `gazebo_msgs`, alle due sottoscrizioni e alla storia `gt_hist`. Il riferimento è ora la posa di `/odom` ai keyframe, e le colonne `x_gt`, `y_gt` e `th_gt` del CSV sono rimaste, così `evaluate.py` non cambia. Mi ha anche fatto notare due condizioni perché il confronto abbia senso. La prima è che `/odom` sia davvero pulita, da verificare nel modello del burger. La seconda è che l'odometria grezza confrontata con lo SLAM è il dead reckoning del nodo, rumoroso solo se `noise_enable=true`: con il rumore spento coincide con il riferimento e il suo ATE è praticamente zero, quindi il confronto non dice niente. Per questo il rumore va iniettato solo in simulazione per testare la robustezza.

**Codice proposto:**
```bash
grep -n -i "odometrySource\|odometry_source" /opt/ros/humble/share/turtlebot3_gazebo/models/turtlebot3_burger/model.sdf
```
Se non compare nessuna riga vale il default `WORLD`; con `world` o `1` va bene, con `encoder` o `0` il riferimento non è esatto.

**Esito:** accettato dopo aver effettivamente controllare che l'odometria fosse senza rumore.  
**Commit:** non committato

### [2026-12-20] - Riscrittura dei file dopo il cambio
**Tool:** Claude Sonnet 5.5

**Prompt:**

> ok ora riscrivi tutti i codici tenendo conto di questo cambiamento

**Risposta:** Claude ha aggiornato nodo, `run_experiments.py` (che ora controlla solo `odom` e `scan` nella bag), `evaluate.py` (che avvisa se trova corse senza rumore), README e prompt log. Mi ha anche detto che il world modificato e il suo launch non servono più. 

**Esito:** accettato. Ho confrontato le modifiche locali prima di sostituire i file.  
**Commit:** 281609e89f092febdd1a20821187878005a24b4a

### [2026-12-20] - Consegne e PNG della mappa
**Tool:** Claude Sonnet 5.5

**Prompt:**

> controlla nel documento pdf se sono state eseguite tutte le consegne, in particolare si deve anche estrarre e generare il file png della mappa ricostruita? Le statistiche vanno fatte sulla mappa ricostruita o sulla traiettoria?

**Risposta:** Claude ha risposto che il PNG non è una consegna formale, ma serve come figura per il confronto qualitativo richiesto, mentre le statistiche (ATE, media e deviazione standard, sensibilità) si fanno sulla traiettoria e non sulla mappa. Mi ha fatto lo stato delle consegne (report e presentazione ancora da fare, N=2 corse insufficienti) e ha aggiunto al nodo l'export automatico del PNG a fine corsa.

**Codice proposto:** nodo aggiornato (funzione di rendering PNG)

**Esito:** accettato. Il rendering è stato verificato solo su scansioni sintetiche, quindi rifaccio le corse.  
**Commit:** 5864553fb76bdaefc2e8e632b59bfef16144e5f7

### [2026-12-20] - README completo
**Tool:** Claude Sonnet 5.5

**Prompt:**

> ok ora scrivi il file README.md in modo che sia esaustivo e comprenda sia come riprodurre gli esperimenti sia l'esecuzione del test interattivo con il graph_slam_node sia script che come nodo ros

**Risposta:** Claude ha scritto un README con preparazione, regole di `colcon build`, test interattivo con RViz e `/slam/status`, esperimenti passo passo, tabelle di topic e parametri, formato di CSV e JSON, problemi frequenti e limiti. Mi ha avvertito che i comandi non sono stati provati con ROS, Gazebo o Docker.

**Codice proposto:** `README.md` completo (allegato). Limite noto: con piu' parametri in `SWEEPS` il grafico di sensibilita' va generato separatamente (usa il nome del primo tag).

**Esito:** accettato. Il grafico di sensibilità con più parametri nello stesso `SWEEPS` non funziona, ma io ne uso uno solo.  
**Commit:** <hash>

---

## Errori dell'AI

Il primo caso è quello dei gate ICP troppo larghi: Claude aveva messo `icp_max_jump=0.30` m su keyframe a 0.20 m e nessun controllo sull'angolo. Il risultato erano pareti e cilindri doppi in RViz, e l'ho scoperto guardando la mappa. Ho risolto stringendo i gate (salto sotto 0.08 m e variazione d'angolo sotto 0.10 rad) e passando a un ICP da grossolano a fine.

Il secondo è la sincronizzazione: il nodo usava l'ultimo `/odom` ricevuto invece di quello al timestamp della scansione, e in rotazione a 5 Hz questo sporcava l'angolo. L'ho corretto interpolando l'odometria con `odom_at(t)`.

Altri casi minori sono il rendering della mappa a puntini (campionamento dei raggi troppo rado), il primo calcolo dell'ATE confrontato con l'odometria e senza allineamento rigido, le loop closure troppo lontane accettate dai gate (risolte con `lc_max_trans`) e l'indicazione errata di registrare `/clock` nella bag, quando basta `--use-sim-time`.

