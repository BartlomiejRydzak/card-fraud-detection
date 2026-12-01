# Polecenia do pełnego badania

Otwórz PowerShell w katalogu głównym projektu, czyli tam, gdzie znajduje się `creditcard.csv`. Wklej poniższy blok. Każda ukończona kombinacja zapisuje wyniki i checkpoint w folderze `models`. Po udanym zakończeniu wszystkich uruchomień powstanie wspólny plik XLSX.

Domyślnie skrypty uruchamiają się dla **15 cech**. Aby sterować liczbą cech, dodaj `--features 10`, `--features 15`, `--features 30` albo `--features all` (czyli 10, 15 i 30). Przykłady:

```powershell
.\.venv\bin\python models\imbalanced_classical.py --features 10
.\.venv\bin\python models\imbalanced_neural.py --model FNN --sampling SMOTE --features 30
.\.venv\bin\python models\imbalanced_neural.py --model FNN --sampling SMOTE --features all
```

Poniższa pełna sekwencja nie podaje `--features`, więc wszystkie jej badania są wykonywane dla 15 cech.

```powershell
.\.venv\bin\python models\imbalanced_classical.py
if ($LASTEXITCODE -ne 0) { throw 'Nie powiodła się część klasyczna.' }

.\.venv\bin\python models\imbalanced_neural.py --model FNN --sampling Oryginalne
if ($LASTEXITCODE -ne 0) { throw 'Błąd: FNN / Oryginalne.' }
.\.venv\bin\python models\imbalanced_neural.py --model FNN --sampling SMOTE
if ($LASTEXITCODE -ne 0) { throw 'Błąd: FNN / SMOTE.' }
.\.venv\bin\python models\imbalanced_neural.py --model FNN --sampling ADASYN
if ($LASTEXITCODE -ne 0) { throw 'Błąd: FNN / ADASYN.' }
.\.venv\bin\python models\imbalanced_neural.py --model FNN --sampling Undersampling
if ($LASTEXITCODE -ne 0) { throw 'Błąd: FNN / Undersampling.' }

.\.venv\bin\python models\imbalanced_neural.py --model FNN_Wiekszy --sampling Oryginalne
if ($LASTEXITCODE -ne 0) { throw 'Błąd: FNN_Wiekszy / Oryginalne.' }
.\.venv\bin\python models\imbalanced_neural.py --model FNN_Wiekszy --sampling SMOTE
if ($LASTEXITCODE -ne 0) { throw 'Błąd: FNN_Wiekszy / SMOTE.' }
.\.venv\bin\python models\imbalanced_neural.py --model FNN_Wiekszy --sampling ADASYN
if ($LASTEXITCODE -ne 0) { throw 'Błąd: FNN_Wiekszy / ADASYN.' }
.\.venv\bin\python models\imbalanced_neural.py --model FNN_Wiekszy --sampling Undersampling
if ($LASTEXITCODE -ne 0) { throw 'Błąd: FNN_Wiekszy / Undersampling.' }

.\.venv\bin\python models\imbalanced_neural.py --model 1D-CNN --sampling Oryginalne
if ($LASTEXITCODE -ne 0) { throw 'Błąd: 1D-CNN / Oryginalne.' }
.\.venv\bin\python models\imbalanced_neural.py --model 1D-CNN --sampling SMOTE
if ($LASTEXITCODE -ne 0) { throw 'Błąd: 1D-CNN / SMOTE.' }
.\.venv\bin\python models\imbalanced_neural.py --model 1D-CNN --sampling ADASYN
if ($LASTEXITCODE -ne 0) { throw 'Błąd: 1D-CNN / ADASYN.' }
.\.venv\bin\python models\imbalanced_neural.py --model 1D-CNN --sampling Undersampling
if ($LASTEXITCODE -ne 0) { throw 'Błąd: 1D-CNN / Undersampling.' }

.\.venv\bin\python models\imbalanced_neural.py --model 1D-CNN_Wiekszy --sampling Oryginalne
if ($LASTEXITCODE -ne 0) { throw 'Błąd: 1D-CNN_Wiekszy / Oryginalne.' }
.\.venv\bin\python models\imbalanced_neural.py --model 1D-CNN_Wiekszy --sampling SMOTE
if ($LASTEXITCODE -ne 0) { throw 'Błąd: 1D-CNN_Wiekszy / SMOTE.' }
.\.venv\bin\python models\imbalanced_neural.py --model 1D-CNN_Wiekszy --sampling ADASYN
if ($LASTEXITCODE -ne 0) { throw 'Błąd: 1D-CNN_Wiekszy / ADASYN.' }
.\.venv\bin\python models\imbalanced_neural.py --model 1D-CNN_Wiekszy --sampling Undersampling
if ($LASTEXITCODE -ne 0) { throw 'Błąd: 1D-CNN_Wiekszy / Undersampling.' }

.\.venv\bin\python models\merge_imbalanced_results.py
if ($LASTEXITCODE -ne 0) { throw 'Nie powiodło się scalanie wyników.' }
```

Wynik końcowy: `models\wyniki_niezbalansowanie.xlsx`. Pliki `wyniki_niezbalansowanie_classic.csv` i `wyniki_niezbalansowanie_neural.csv` są nadpisywane wynikami ostatnio wybranego ustawienia cech. Postęp do wznawiania jest przechowywany osobno w plikach `*_checkpoint.csv`, z osobnym checkpointem dla 10, 15, 30 lub `all`. Nie usuwaj plików `*_checkpoint.csv` przed ukończeniem badania; ponowne uruchomienie pomija zapisane kombinacje dla danego ustawienia cech. Dla undersamplingu zapisują się trzy warianty: surowe prawdopodobieństwo z progiem 0,8, surowe prawdopodobieństwo z progiem przeliczonym zgodnie z korektą oraz prawdopodobieństwo po korekcie Dal Pozzolo.
