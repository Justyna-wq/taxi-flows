# NYC Taxi Flows — Analiza najczęstszych tras (Spark + MLlib + Streamlit)

Projekt realizujący przetwarzanie danych NYC Yellow Taxi w architekturze **Medallion (Bronze / Silver / Gold)** na klastrze Apache Spark (1 Master + 2 Workers) z magazynem **MinIO (S3)**, modelem **Spark MLlib (KMeans)** oraz interfejsem **Streamlit**.

## Uruchomienie
1. Start klastra i aplikacji webowej:

    docker compose -f compose.yml -f compose.app.yml up -d

2. Panele w przeglądarce:
   - **Streamlit UI:** http://localhost:8501 (wybór parametrów i uruchomienie spark-submit)
   - **Spark Master UI:** http://localhost:8080
   - **MinIO Console:** http://localhost:9001
