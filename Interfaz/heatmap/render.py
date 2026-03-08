import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

def render_heatmap(heatmap, dorsal, team, title, grid_x=50, grid_y=34):
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(np.ones((grid_y, grid_x)),cmap=mcolors.ListedColormap(["#87bd5d"]),extent=[0, grid_x, 0, grid_y],origin='lower')
    hot_cmap = plt.get_cmap("hot")
    colors = hot_cmap(np.arange(hot_cmap.N))
    alphas = (np.linspace(0, 1, hot_cmap.N) ** 0.5) * 0.95
    colors[:, 3] = alphas

    ax.imshow(heatmap,cmap=mcolors.ListedColormap(colors),interpolation="bilinear",extent=[0, grid_x, 0, grid_y],origin="lower")

    # Líneas
    line_props = {"color": "white", "linewidth": 2, "alpha": 0.9}
    ax.plot([grid_x/2, grid_x/2], [0, grid_y], **line_props)
    ax.add_patch(plt.Circle((grid_x/2, grid_y/2), grid_y*0.18, fill=False, **line_props))
    ax.plot([0, 0], [grid_y*0.35, grid_y*0.65], color="white", linewidth=3)
    ax.plot([grid_x, grid_x], [grid_y*0.35, grid_y*0.65], color="white", linewidth=3)

    box_d = grid_x * 0.16; by1 = grid_y * 0.22; by2 = grid_y * 0.78
    ax.plot([box_d, box_d], [by1, by2], **line_props); ax.plot([0, box_d], [by1, by1], **line_props); ax.plot([0, box_d], [by2, by2], **line_props)
    ax.plot([grid_x-box_d, grid_x-box_d], [by1, by2], **line_props); ax.plot([grid_x-box_d, grid_x], [by1, by1], **line_props); ax.plot([grid_x-box_d, grid_x], [by2, by2], **line_props)

    ax.set_title(title, fontsize=14)
    ax.axis("off")
    plt.tight_layout()

    return fig
