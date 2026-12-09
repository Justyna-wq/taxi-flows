# Najczęstsze trasy (NYC Yellow Taxi)

## Opis tematu
Jako planista miejski chcę wybrać dzielnicę, godziny i rodzaj dni, żeby zobaczyć, między którymi strefami ludzie jeżdżą najczęściej.

Aplikacja liczy przepływy między strefami i pokazuje najczęstsze trasy z liczbą kursów oraz typowym czasem przejazdu. Użytkownik może porównać różne okna godzinowe (np. rano i wieczorem) oraz uruchomić model KMeans (Spark MLlib) grupujący trasy o podobnym 24-godzinnym rozkładzie ruchu i porównać go z prostym podziałem na ruch poranny i wieczorny.

## Źródło i licencja danych
- **Dane:** NYC TLC Trip Record Data — Yellow Taxi 2024 (`yellow_tripdata_2024-01..12.parquet`) oraz słownik stref (`taxi_zone_lookup.csv`).
- **Źródło:** https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- **Licencja:** NYC Open Data Terms of Use (dane publiczne, bez danych osobowych).

## Szkic architektury
- **Wariant docelowy:** aplikacja poza stosem (interfejs webowy) komunikująca się przez HTTP z usługą `api` w Docker Compose (`compose.app.yml`), która waliduje parametry i uruchamia `spark-submit`.
- **Co liczy Spark:** ETL (RAW → Silver → Gold), parametryzowane agregacje przepływów oraz uczenie/ewaluacja modelu KMeans w MLlib na workerach.
- **Co liczy Python (poza Sparkiem):** prezentacja niewielkich wyników (tabele, wykresy) zwróconych przez API.
- **Warstwy w MinIO:** `raw` (surowe pliki) → `silver` (oczyszczone kursy) → `gold` (zagregowane przepływy godzinowe tras pod zapytania i MLlib).
