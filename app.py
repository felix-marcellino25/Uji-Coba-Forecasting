import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("Prediksi Harga Saham Tesla (TSLA)")

# Load hasil prediksi
pred_df = pd.read_csv("prediksi_tesla.csv")  # atau hasil .toPandas() dari Spark

# Pilihan horizon
horizon = st.selectbox("Pilih horizon prediksi:", [1, 3, 5, 10])
df_selected = pred_df[pred_df['horizon'] == horizon]

# Tampilkan grafik
st.line_chart(df_selected.set_index("date")[["target", "prediction"]])

# Tampilkan metrik evaluasi
st.write("Evaluasi model:")
st.metric("R²", round(df_selected['r2'].mean(), 3))
st.metric("RMSE", round(df_selected['rmse'].mean(), 3))
