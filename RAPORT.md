# Raport końcowy: Analiza najczęstszych tras NYC Taxi

## 1. Cel projektu
Jako planista miejski wybieram dzielnicę, zakres godzin i rodzaj dni (dni robocze vs weekend), aby sprawdzić najczęstsze trasy wraz z typowym czasem przejazdu, porównać szczyt poranny (6:00–10:00) z wieczornym (16:00–20:00) oraz pogrupować trasy według 24-godzinnego rytmu dnia.

## 2. Architektura i optymalizacje

    MinIO (Bronze) -> MinIO (Silver) -> MinIO (Gold: route_hourly)
                                               |
                                  Spark Master + 2 Workers (MLlib KMeans)
                                     /                         \
                   MinIO (models/route_kmeans)          out/ (CSV + JSON)
                                                                |
                                                        Streamlit (:8501)

- **Format Parquet i partycjonowanie** po miesiącach przyspieszają odczyt wybranych okresów.
- **Broadcast Join** dla słownika stref (`taxi_zone_lookup.csv`) ogranicza tasowanie danych (shuffle) w klastrze.
- **VectorAssembler + Normalizer** wyliczają 24-godzinny profil trasy bezpośrednio w silniku JVM Sparka bez narzutu UDF.

## 3. Wyniki modelu KMeans vs Baseline
Dla dni roboczych (miesiące 1–3, 7 526 aktywnych tras) model **KMeans (k=4)** porównanłam z prostym punktem odniesienia (**baseline**: podział na ruch dzienny 6:00–14:59 vs wieczorno-nocny):

| Metryka | KMeans (k=4) | Baseline (rano vs wieczór) | Poprawa |
| :--- | :---: | :---: | :---: |
| **MSE** | **0.001408** | 0.001722 | **18.24%** |
| **RMSE** | **0.03752** | 0.04149 | 9.57% |

Wyodrębnione grupy tras:
- **Grupa 0 (szczyt 8:00, 1 895 tras):** poranne dojazdy (np. Upper East Side North -> Upper East Side South).
- **Grupa 1 (szczyt 22:00, 1 813 tras):** ruch wieczorno-nocny (np. West Village -> TriBeCa/Civic Center).
- **Grupa 2 (szczyt 18:00, 3 511 tras):** popołudniowe powroty (np. Upper East Side South -> Upper East Side North).
- **Grupa 3 (szczyt 6:00, 307 tras):** wczesnoporanne kursy międzydzielnicowe (np. Upper West Side North -> Battery Park City).
