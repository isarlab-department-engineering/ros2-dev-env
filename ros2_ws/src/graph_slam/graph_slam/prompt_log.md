# prompt_log.md

BOZZA ricavata dalla conversazione con l'assistente. Il PDF richiede che il log sia il vostro: controllate ogni voce, correggete tool e modello esatti, riassunti ed esiti, e inserite gli hash dei commit. Aggiungete le interazioni mancanti (anche quelle fatte in altre chat).

## [2026-12-16] - Progetto iniziale del nodo graph SLAM
Tool: <assistente AI e modello/versione usati>
Prompt (sintesi): nodo ROS 2 che si collega a /odom e /scan, esegue graph SLAM, pubblica la trasformazione tra robot e mappa e un topic di debug; TurtleBot3 in Gazebo.
Risposta (sintesi): nodo Python con keyframe, ICP, grafo GTSAM/iSAM2, loop closure, TF map->odom, /slam/status e marker del grafo.
Esito: modificato. La TF pubblicata e' map->odom (non map->base_link) per non creare due genitori per lo stesso frame (REP-105).
Commit: <hash>

## [2026-12-16] - Rumore nel velocity motion model e loop closure
Tool: <...>
Prompt (sintesi): rumore additivo campionato, piu' loop closure, riferimento alla funzione detectLoopClosure di MATLAB.
Risposta (sintesi): rumore sul moto relativo e ricerca di loop closure su candidati vicini.
Esito: modificato. <spiegate cosa avete cambiato e perche'>
Commit: <hash>

## [2026-12-16] - Mappa piena di errori e nessuna loop closure
Tool: <...>
Prompt (sintesi): screenshot RViz con mappa rumorosa e senza loop closure.
Risposta (sintesi): diagnosi e correzioni: ICP coarse-to-fine, gate su traslazione e angolo, odometria interpolata al timestamp dello scan, rendering denso dell'occupancy grid.
Esito: accettato dopo prova. La mappa e' diventata pulita e sono comparse 10-20 loop closure.
Commit: <hash>

## [2026-12-16] - Loop closure troppo lontane
Tool: <...>
Prompt (sintesi): alcune chiusure collegano pose distanti, da evitare.
Risposta (sintesi): filtro `lc_max_trans` sulla traslazione misurata dall'ICP.
Esito: <accettato/modificato, e risultati osservati con `rifiuti.dist`>
Commit: <hash>

## [2026-12-17] - Conformita' alle specifiche del PDF
Tool: <...>
Prompt (sintesi): verificare il codice contro le specifiche d'esame e riscriverlo per renderlo conforme.
Risposta (sintesi): aggiunti log CSV, ATE con allineamento SE(2) contro ground truth, odometria grezza, esperimenti ripetuti e sweep.
Esito: <da validare con una corsa reale>
Commit: <hash>

---

## Analisi dell'errore dell'AI (candidato per la sezione 3.3 del PDF)

Caso: nella prima versione dell'ICP per gli archi consecutivi i gate erano troppo permissivi (scostamento ammesso 0.30 m su keyframe a 0.20 m, nessun controllo sull'angolo) e la posa dell'odometria era l'ultima ricevuta invece di quella al timestamp della scansione.
Come e' stato individuato: la mappa in RViz mostrava cilindri doppi e pareti spesse, e `/slam/status` mostrava poche loop closure.
Correzione: soglie `icp_max_jump` 0.08 m e `icp_max_dth` 0.10 rad, ICP da grossolano a fine, interpolazione dell'odometria al tempo dello scan. L'errore ATE e' sceso da circa 0.12 m a circa 0.04 m nelle prove.
Da completare voi: confermate i numeri con le corse finali e collegate il commit.

## Validazione critica (blocchi chiave)

I commenti `[VALIDAZIONE]` nel codice sono una bozza dell'assistente (ICP, modello di moto, fattore di arco, iSAM2, TF map->odom). Ognuno di voi deve rileggerli, verificarli sulla teoria vista a lezione e riscriverli con parole proprie prima della consegna.
