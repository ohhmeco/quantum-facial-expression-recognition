# Esecuzione completa sul cluster (SLURM)

Tutto dalla cartella del progetto.

```bash
# 1. sul nodo di LOGIN, una volta sola
module load python            # se il cluster usa i moduli (nome esatto: `module avail python`)
bash cluster/setup_env.sh     # crea .venv, installa i requisiti, esegue i test
bash cluster/prepara_dati.sh  # torch + transformers, scarica BERT e GloVe in data/

# 2. invio di tutto
export SBATCH_PARTITION=...   # solo se il cluster lo richiede
export SBATCH_ACCOUNT=...
bash cluster/lancia_tutto.sh

# 3. controllo
squeue -u $USER
tail -f logs/tesi-immagini_<jobid>_<task>.out
```

`lancia_tutto.sh` invia:
- `jobs_immagini.txt` (25 task, la tesi) come job array, tutti in parallelo;
- `jobs_testo.txt` (6 task, SST-2): prima il task 1 da solo (calcola e salva la cache di
  BERT), poi gli altri 5 quando il primo e' finito;
- alla fine `figure_tesi.py auto`, che scrive tutte le figure in `figure/`.

Risorse per task (in `run_array.sbatch`): 4 CPU, 16 GB, 24 ore. Bastano per tutto; se il
cluster ha limiti piu' bassi, riduci `--time` e rilancia solo i task scaduti:
`sbatch --array=K cluster/run_array.sbatch cluster/jobs_immagini.txt`
(K = numero della riga, senza contare commenti e righe vuote).

Ogni esperimento riscrive `results.csv`/`summary.csv` dopo ogni configurazione: se un task
viene interrotto i risultati parziali restano in `risultati_cluster/<nome>/`.

Se i nodi di calcolo hanno internet puoi saltare `prepara_dati.sh` per BERT:
`export BERT_MODEL=bert-base-uncased` prima di `lancia_tutto.sh`.

L'esecuzione su hardware IBM reale (`esegui_ibm.py`) non passa da SLURM: si lancia dal
login node o dal proprio computer, con l'account IBM Quantum (vedi README principale).
