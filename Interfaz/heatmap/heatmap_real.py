import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.ndimage import gaussian_filter

#Cargar posiciones del csv
def load_positions(csv_path, player_column):
    raw = pd.read_csv(csv_path, header=None, low_memory=False)
    headers = raw.iloc[2].tolist()
    data = raw.iloc[3:].reset_index(drop=True)
    df = pd.DataFrame(data.values, columns=headers)

    if player_column not in df.columns:
        raise RuntimeError(player_column + " no se encuentra en " + csv_path)

    idx = df.columns.get_loc(player_column)
    x = pd.to_numeric(df.iloc[:, idx], errors="coerce")
    y = pd.to_numeric(df.iloc[:, idx + 1], errors="coerce")
    return list(zip(x, y))

def generate_real_heatmap(csv_home, csv_away, team, dorsal, grid_x=50, grid_y=34,start_frame=0,end_frame=None):
    player_column = f"Player{dorsal}"
    # Cargamos según el equipo objetivo
    if team == "home":
        positions = load_positions(csv_home, player_column)
    elif team == "away":
        positions = load_positions(csv_away, player_column)
    else:
        raise ValueError("team debe ser 'home' o 'away'")

    start_frame = max(0, start_frame)
    if end_frame is None:
        end_frame = len(positions)
    total_frames = len(positions)
    final_end = min(end_frame, total_frames)
    positions = positions[start_frame:final_end]

    valid_positions = [
        (x, y) for x, y in positions
        if not (np.isnan(x) or np.isnan(y))
    ]

    if len(valid_positions) == 0:
        raise RuntimeError(f"El jugador {player_column} no tiene posiciones válidas.")

    if all(x == 0 and y == 0 for x, y in valid_positions):
        raise RuntimeError(
            f"El jugador {player_column} tiene todas las posiciones a (0,0)."
        )

    #Generación del heatmap
    heatmap = np.zeros((grid_y, grid_x), dtype=np.float32)
    for x, y in positions:
        if np.isnan(x) or np.isnan(y):
            continue
        col = int(x * grid_x)
        row = int(y * grid_y)
        col = np.clip(col, 0, grid_x - 1)
        row = np.clip(row, 0, grid_y - 1)
        heatmap[row, col] += 1

    # Normalizar y suavizar
    if heatmap.max() > 0: heatmap /= heatmap.max()
    heatmap = gaussian_filter(heatmap, sigma=1.8)
    if heatmap.max() > 0: heatmap /= heatmap.max()
    return heatmap
