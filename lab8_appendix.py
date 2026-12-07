import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

dataset_path = r"spotify_top_1000_tracks.csv"   # <- change to your CSV path if it is somewhere else
df = pd.read_csv(dataset_path, encoding="utf-8")
df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
df["year"] = df["release_date"].dt.year
df = df.dropna(subset=["year"])
df["year"] = df["year"].astype(int)

student_name = "Chyno Mitchel A. Flores"
student_id = "TUPM-26-4356"
id_num = int(student_id[-3:])
color_bar  = f"#{(id_num * 7) % 256:02x}{(id_num * 3) % 256:02x}{(id_num * 5) % 256:02x}"
color_line = f"#{(id_num * 2) % 256:02x}{(id_num * 9) % 256:02x}{(id_num * 4) % 256:02x}"
cmap_color = "plasma"
print(color_bar, color_line)

# Exercise 1: Identify Longest Tracks
longest = df.nlargest(10, "duration_min")[["track_name", "artist", "duration_min"]].reset_index(drop=True)

# Output 1: table
print(longest.to_string(index=False))

# Output 2: horizontal bar chart
plt.figure(figsize=(10, 6))
plt.barh(longest["track_name"], longest["duration_min"], color=color_bar)
plt.gca().invert_yaxis()                      # longest track on top
plt.xlabel("Duration (min)")
plt.ylabel("Track")
plt.title(f"{student_name} ({student_id})\nTop 10 Longest Tracks")
plt.tight_layout()
plt.show()

# Exercise 2: Song Release Trend (bars = yearly count, line = cumulative)
yearly = df.groupby("year").size().rename("count").reset_index()
yearly["cumulative"] = yearly["count"].cumsum()

fig, ax1 = plt.subplots(figsize=(12, 6))
ax1.bar(yearly["year"], yearly["count"], color=color_bar, label="Songs per year")
ax1.set_xlabel("Release Year")
ax1.set_ylabel("Songs released (per year)", color=color_bar)

ax2 = ax1.twinx()                                  # second y-axis for the cumulative line
ax2.plot(yearly["year"], yearly["cumulative"], color=color_line, marker="o", linewidth=2, label="Cumulative total")
ax2.set_ylabel("Cumulative songs", color=color_line)

fig.legend(loc="upper left", bbox_to_anchor=(0.08, 0.92))
plt.title(f"{student_name} ({student_id})\nSong Release Trend: Yearly Count and Cumulative Growth")
plt.tight_layout()
plt.show()
print(yearly.tail())

# Exercise 3: Animated Density Map of Duration vs Popularity
import os
from matplotlib.animation import FuncAnimation, PillowWriter

years = sorted(df["year"].unique())
xmin, xmax = df["duration_min"].min(), df["duration_min"].max()
ymin, ymax = df["popularity"].min(), df["popularity"].max()

fig, ax = plt.subplots(figsize=(8, 6))

def update(frame):
    ax.clear()
    year = years[frame]
    subset = df[df["year"] <= year]               # songs released up to this year (evolves over time)
    ax.hexbin(subset["duration_min"], subset["popularity"], gridsize=20,
              cmap=cmap_color, extent=(xmin, xmax, ymin, ymax), mincnt=1)
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    ax.set_xlabel("Duration (min)")
    ax.set_ylabel("Popularity")
    ax.set_title(f"{student_name} ({student_id})\nDensity of songs up to {year}  (n = {len(subset)})")

ani = FuncAnimation(fig, update, frames=len(years), interval=200, repeat=False)
gif_path = os.path.abspath("hexbin_density_animation.gif")
ani.save(gif_path, writer=PillowWriter(fps=5))
plt.close(fig)
print("GIF saved at:", gif_path)