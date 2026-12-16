import json
import os
import subprocess
import pandas as pd
import streamlit as st

st.set_page_config(page_title="NYC Taxi — Najczęstsze trasy", layout="wide")
st.title("🚕 NYC Taxi — Najczęstsze trasy (Spark + MLlib)")
st.write("Jako planista miejski wybieram dzielnicę, godziny i rodzaj dni, aby sprawdzić najczęstsze trasy, porównać rano z wieczorem oraz pogrupować trasy według rytmu dnia.")

# 1. PARAMETRY I URUCHOMIENIE SPARKA
with st.sidebar:
    st.header("Parametry dla Sparka")
    months = st.multiselect("Miesiące", list(range(1, 13)), default=[1, 2, 3])
    day_type = st.selectbox("Rodzaj dni", ["weekday", "weekend", "all"])
    k = st.slider("Liczba grup (k)", 2, 6, 4)
    retrain = st.checkbox("Naucz model od nowa (--retrain)", value=False)

    if st.button("Uruchom obliczenia w Sparku", type="primary"):
        if not months:
            st.error("Wybierz przynajmniej jeden miesiąc.")
        else:
            cmd = [
                "/opt/spark/bin/spark-submit",
                "--driver-memory", "1g",
                "--executor-memory", "1800m",
                "--executor-cores", "1",
                "--conf", "spark.cores.max=2",
                "--conf", "spark.sql.shuffle.partitions=8",
                "--conf", "spark.hadoop.fs.s3a.attempts.maximum=3",
                "/src/ml/cluster_routes.py",
                "--months", ",".join(str(m) for m in sorted(months)),
                "--day-type", day_type,
                "--k", str(k),
            ]
            if retrain:
                cmd.append("--retrain")

            with st.spinner("Spark liczy na 2 workerach (podgląd: http://localhost:8080)..."):
                res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                st.success("Gotowe! Wyniki zaktualizowane.")
            else:
                st.error("Błąd uruchomienia Sparka.")
                st.code(res.stderr[-2000:])

if not os.path.exists("/out/routes_gold.csv") or not os.path.exists("/out/ml_summary.json"):
    st.info("Kliknij **Uruchom obliczenia w Sparku** w panelu po lewej, aby wygenerować pierwsze wyniki.")
    st.stop()

df = pd.read_csv("/out/routes_gold.csv")
with open("/out/ml_summary.json", encoding="utf-8") as f:
    ml = json.load(f)

# 2. NAJCZĘSTSZE TRASY + PORÓWNANIE RANO VS WIECZÓR
st.header("1. Najczęstsze trasy i porównanie Rano vs Wieczór")
c1, c2 = st.columns(2)
boroughs = ["Wszystkie"] + sorted(df["pu_borough"].dropna().unique().tolist())
borough = c1.selectbox("Dzielnica początkowa", boroughs)
hours = c2.slider("Zakres godzin", 0, 23, (7, 19))

sub = df if borough == "Wszystkie" else df[df["pu_borough"] == borough]

def top_routes(data, h_min, h_max, n=10):
    part = data[(data["hour"] >= h_min) & (data["hour"] <= h_max)].copy()
    if part.empty:
        return pd.DataFrame()
    part["Trasa"] = part["pu_zone"] + " → " + part["do_zone"]
    return (
        part.groupby("Trasa", as_index=False)
        .agg(Kursy=("trip_count", "sum"), **{"Typowy czas [min]": ("median_duration_min", "mean")})
        .round({"Typowy czas [min]": 1})
        .sort_values("Kursy", ascending=False)
        .head(n)
    )

st.dataframe(top_routes(sub, hours[0], hours[1], 10), use_container_width=True, hide_index=True)

col_m, col_e = st.columns(2)
m_df = top_routes(sub, 6, 10, 5)
e_df = top_routes(sub, 16, 20, 5)
col_m.subheader("Rano (6:00–10:00)")
col_m.metric("Suma kursów (Top 5)", int(m_df["Kursy"].sum()) if not m_df.empty else 0)
col_m.dataframe(m_df, use_container_width=True, hide_index=True)

col_e.subheader("Wieczór (16:00–20:00)")
col_e.metric("Suma kursów (Top 5)", int(e_df["Kursy"].sum()) if not e_df.empty else 0)
col_e.dataframe(e_df, use_container_width=True, hide_index=True)

# 3. MODEL SPARK MLLIB (KMEANS VS BASELINE)
st.header("2. Grupowanie tras według rytmu dnia (KMeans vs Baseline)")
m = ml["metrics"]
k1, k2, k3 = st.columns(3)
k1.metric("Błąd KMeans (MSE)", m["kmeans_mse"])
k2.metric("Błąd Baseline rano/wieczór (MSE)", m["baseline_mse"])
k3.metric("Poprawa względem Baseline", f"{m['mse_improvement_pct']}%")

profiles = pd.DataFrame({f"Grupa {c['cluster']} (szczyt {c['peak_hour']}:00)": c["hourly_profile"] for c in ml["clusters"]})
st.line_chart(profiles)

summary_rows = [
    {
        "Grupa": c["cluster"],
        "Godzina szczytu": f"{c['peak_hour']}:00",
        "Liczba tras": c["routes_count"],
        "Najczęstsza trasa": f"{c['top_routes'][0]['from']} → {c['top_routes'][0]['to']}" if c["top_routes"] else "-",
    }
    for c in ml["clusters"]
]
st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
