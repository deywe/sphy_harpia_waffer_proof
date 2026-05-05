import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import pandas as pd

# --- Carregamento do Dataset ---
try:
    print("Loading Harpia Wafer Dataset...")
    df = pd.read_parquet("sphy_wafer_dataset.parquet")
    total_frames = len(df)
    print(f"Dataset loaded: {total_frames} frames.")
except Exception as e:
    print(f"Erro: {e}")
    exit()

# --- Setup Visual ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
fig.patch.set_facecolor('#050505')

grid_size = 200 

im1 = ax1.imshow(np.zeros((grid_size, grid_size)), cmap='hot', 
                   extent=[-10, 10, -10, 10], vmin=-1, vmax=2)
ax1.set_title("EUV LITHOGRAPHY\n(STOCHASTIC DRIFT)", color='red', fontsize=12, fontweight='bold')
ax1.axis('off')

im2 = ax2.imshow(np.zeros((grid_size, grid_size)), cmap='viridis', 
                   extent=[-10, 10, -10, 10], vmin=-1, vmax=1)
ax2.set_title("SPHY MOLECULAR MOLDING\n(PHASE RESONANCE)", color='cyan', fontsize=12, fontweight='bold')
ax2.axis('off')

info_text = ax1.text(0, -12, "", color='cyan', fontsize=10, family='monospace', ha='left')

def update(frame):
    if frame >= total_frames: 
        return im1, im2
    
    row = df.iloc[frame]
    
    try:
        # Força a conversão correta dos dados do Parquet
        data_euv = np.array(row['euv_data']).reshape(grid_size, grid_size)
        data_sphy = np.array(row['sphy_data']).reshape(grid_size, grid_size)
        
        im1.set_array(data_euv)
        im2.set_array(data_sphy)
        
        info_text.set_text(f"HARPIA ENGINE | FRAME: {frame:05d} | MODE: SPHY_RESONANCE")
    except Exception as e:
        # Se houver erro de reshape, imprime para debug mas não para a animação
        print(f"Reshape error at frame {frame}: {e}")
    
    return im1, im2

# REMOVEMOS O BLIT PARA EVITAR O ERRO DE 'NONETYPE'
# O interval=50 garante uma visualização suave no seu sistema
ani = FuncAnimation(fig, update, frames=total_frames, interval=50, blit=False)

plt.show()
