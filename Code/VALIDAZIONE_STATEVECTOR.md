# Diagnostica senza shot: classificatore Mengoni

Dalla cartella che contiene `Code/`, con Python, NumPy, Qiskit e Qiskit Aer installati:

```bash
python -m unittest Code.test_statevector_pair -v
```

Il test prepara tre vettori sintetici (test, Sad, Happy), genera il **circuito completo** di interferenza con i due loader `grover-rudolph` e `paper-shende`, rimuove soltanto le misurazioni finali, poi calcola la distribuzione esatta via `Statevector`. Esegue cinque casi per encoder, inclusi pareggio e margini piccoli.

Le probabilita' joint attese sono `P(a=0,c=0)=(1+<t|sad>)/4` e `P(a=0,c=1)=(1+<t|happy>)/4`. Il test verifica entrambe, la somma post-selezionata e `P(happy|a=0)`, la probabilita' scartata e la predizione ideale. Tolleranza assoluta `1e-9`: in caso di disaccordo il test fallisce con `AssertionError`.

Nota: la funzione `validate_mengoni_pair_statevector(...)` in `Code/quantum.py` e' richiamabile anche usando tre veri vettori del dataset; il test autonomo non modifica gli esperimenti ne' i CSV. Non dimostra che il risultato a 1024 shot sia accurato: distingue un errore circuitale da un problema di statistica di misura.
