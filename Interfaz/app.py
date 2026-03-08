import streamlit as st
import random
import numpy as np
import os
import matplotlib.pyplot as plt
from heatmap.heatmap_real import generate_real_heatmap
from heatmap.render import render_heatmap
from modelo.dataset import generate_dataset
from modelo.model import train_model
from heatmap.tracking import tracking_heatmap
from heatmap.metricas import heatmaps_comparison

def run_pipeline(video,team,dorsal, minutes, show_tracking, tracking_placeholder):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    VIDEOS_DIR = os.path.join(BASE_DIR, "videos")
    video_path = os.path.join(VIDEOS_DIR, video)
    end_frame = minutes * 60 *25
    if video in ["video_partido_1.mp4"]:
        csv_home = "data/partido1_home.csv"
        csv_away = "data/partido1_away.csv"
    else:
        csv_home = "data/partido2_home.csv"
        csv_away = "data/partido2_away.csv"
    heatmap_real = generate_real_heatmap(csv_home, csv_away, team, dorsal, end_frame=end_frame)
    X, y = generate_dataset(dorsal, team)
    with st.spinner("Entrenando el modelo..."):
        model = train_model(X, y)
    with st.spinner("Generando el heatmap del vídeo..."):
        heatmap_video = tracking_heatmap(model, video_path, team, end_frame=end_frame, show_tracking=show_tracking, tracking_placeholder=tracking_placeholder)
        metrics = heatmaps_comparison(heatmap_real, heatmap_video)
    return {"heatmap_real": heatmap_real, "heatmap_video": heatmap_video, "metrics": metrics}

st.set_page_config(page_title="Tracking y mapas de calor", layout="wide")

st.title("Análisis Comparativo de Mapas de Calor en Partidos de Fútbol")

tab1, track, tab2 = st.tabs(["Configuración", "Tracking", "Resultados"])

with tab1:
    st.header("Configuración inicial")
    videos = ["video_partido_1.mp4", "video_partido_2.mp4"]
    video_selected = st.selectbox("Selecciona el vídeo", videos)

    team = st.selectbox("Selecciona el equipo", ["home", "away"])
    dorsales = [str(i) for i in range(1, 26)]
    dorsal = st.selectbox("Selecciona el dorsal", dorsales,index=dorsales.index("8"))
    minutes = range(1,46)
    minute_selected = st.selectbox("Selecciona los minutos a analizar", minutes, index=minutes.index(45))
    show_tracking = st.checkbox("Mostrar tracking en directo", value=False)
    run_button = st.button("Ejecutar el tracking")
    if run_button:
        st.success(f"Ejecutando el tracking para el dorsal {dorsal} del equipo {team} en el vídeo {video_selected}")
        with st.spinner("Ejecutando el pipeline..."):
            results = run_pipeline(video_selected, team, dorsal, minute_selected, show_tracking, st.session_state.get("tracking_placeholder"))
        st.session_state["results"] = results
        st.success("Tracking completado. Ve a la pestaña de Resultados.")
    
with track:
    if show_tracking:
        st.subheader("Tracking en directo")
        st.session_state["tracking_placeholder"] = st.empty()
    else:
        st.session_state["tracking_placeholder"] = None

with tab2:
    st.header("Resultados")
    if "results" not in st.session_state:
        st.info("Ejecuta primero el tracking en la pestaña de Configuración")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Heatmap real")
            title = f"Heatmap real - {dorsal} {team}"
            heatmap = render_heatmap(st.session_state["results"]["heatmap_real"], dorsal,team, title)
            st.pyplot(heatmap)
        with col2:
            st.subheader("Heatmap del vídeo")
            title = f"Heatmap vídeo - {dorsal} {team}"
            heatmap = render_heatmap(st.session_state["results"]["heatmap_video"], dorsal,team, title)
            st.pyplot(heatmap)
        
        st.markdown("---")
        st.subheader("Métricas de comparación")

        m = st.session_state["results"]["metrics"]

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)

        col_m1.metric("Pearson", f"{m['pearson']:.3f}")
        col_m2.metric("MSE", f"{m['mse']:.5f}")
        col_m3.metric("EMD", f"{m['emd']:.5f}")
        col_m4.metric("IoU", f"{m['iou']:.3f}")