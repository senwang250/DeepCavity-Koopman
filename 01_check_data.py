
import numpy as np
from pathlib import Path

folder = Path(__file__).resolve().parent

files = [
    "PIV_plane_0p5_first10s.npz",
    "PIV_plane_0p1_first10s.npz"
]

for filename in files:
    print("\n正在读取:", filename)

    path = folder / filename

    with np.load(path, allow_pickle=False) as data:
        print("变量名称:", data.files)

        for key in data.files:
            arr = data[key]
            print(f"{key}: {arr.shape}, {arr.dtype}")

print("\n两个测量面的数据检查完成！")

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==================================================
# 1. Experimental parameters
# ==================================================

L_mm = 100.0
H_mm = 300.0
W_mm = 100.0

U_lid = 819.0       # mm/s
fs_expected = 700.0 # Hz

root = Path(__file__).resolve().parent

files = {
    "Center_z0.5": "PIV_plane_0p5_first10s.npz",
    "NearWall_z0.1": "PIV_plane_0p1_first10s.npz",
}

output_dir = root / "results"
output_dir.mkdir(exist_ok=True)

figure_dir = root / "figures"
figure_dir.mkdir(exist_ok=True)


# ==================================================
# 2. Load PIV data
# ==================================================

datasets = {}

for name, filename in files.items():

    path = root / filename

    print("\n" + "=" * 60)
    print("Dataset:", name)
    print("=" * 60)

    with np.load(path, allow_pickle=False) as data:

        uv = data["uv"]
        x = data["x_mm"]
        y = data["y_mm"]
        valid_frame = data["valid_frame"]
        fs = float(data["fs_hz"])

    N, Npoints, Ncomponents = uv.shape

    print("Number of snapshots:", N)
    print("Number of grid points:", Npoints)
    print("Velocity components:", Ncomponents)
    print("Sampling frequency:", fs, "Hz")
    print("Duration:", N / fs, "s")

    if abs(fs - fs_expected) > 1e-6:
        print("WARNING: Unexpected sampling frequency!")

    if Ncomponents != 2:
        raise ValueError("Expected two velocity components.")

    if x.size != Npoints or y.size != Npoints:
        raise ValueError("Coordinate and velocity sizes differ.")

    # Coordinate ranges
    xmin, xmax = np.min(x), np.max(x)
    ymin, ymax = np.min(y), np.max(y)

    print("\nX range:", xmin, xmax, "mm")
    print("Y range:", ymin, ymax, "mm")

    print("Measured X length:", xmax - xmin, "mm")
    print("Measured Y length:", ymax - ymin, "mm")

    # Relative coordinates for preliminary diagnostics
    x_rel = x - xmin
    y_rel = y - ymin

    x_star = x_rel / L_mm
    y_star = y_rel / H_mm

    # Velocity nondimensionalisation
    uv_star = uv / U_lid

    # Quality control
    finite_values = np.isfinite(uv).all(axis=2)
    frame_quality = finite_values.all(axis=1) & valid_frame

    print("\nValid-frame flags:", np.sum(valid_frame))
    print("Frames with all finite velocities:",
          np.sum(finite_values.all(axis=1)))
    print("Frames passing both checks:",
          np.sum(frame_quality))

    print("NaN count:", np.isnan(uv).sum())
    print("Inf count:", np.isinf(uv).sum())

    # Do not remove flagged frames automatically.
    # A frame flag may represent only partial invalid vectors.

    u = uv[:, :, 0]
    v = uv[:, :, 1]

    print("\nU range (mm/s):",
          np.nanmin(u), np.nanmax(u))

    print("V range (mm/s):",
          np.nanmin(v), np.nanmax(v))

    # Time-mean velocities
    u_mean = np.nanmean(u, axis=0)
    v_mean = np.nanmean(v, axis=0)

    # Fluctuations relative to full 10 s mean
    u_fluc = u - u_mean[None, :]
    v_fluc = v - v_mean[None, :]

    # In-plane turbulence quantities
    uu = np.nanmean(u_fluc**2, axis=0)
    vv = np.nanmean(v_fluc**2, axis=0)
    uv_reynolds = np.nanmean(
        u_fluc * v_fluc, axis=0
    )

    k2d = 0.5 * (uu + vv)

    print("\nSpatial-average statistics:")

    print("Mean u (mm/s):",
          np.mean(u_mean))

    print("Mean v (mm/s):",
          np.mean(v_mean))

    print("Mean 2D TKE (mm2/s2):",
          np.mean(k2d))

    print("Mean Reynolds uv (mm2/s2):",
          np.mean(uv_reynolds))

    # Save compact derived statistics.
    # Original snapshots stay in the NPZ files.
    np.savez_compressed(
        output_dir / f"{name}_statistics.npz",
        x_mm=x,
        y_mm=y,
        x_star=x_star,
        y_star=y_star,
        u_mean=u_mean,
        v_mean=v_mean,
        uu=uu,
        vv=vv,
        uv_reynolds=uv_reynolds,
        k2d=k2d,
        valid_frame=valid_frame,
        frame_quality=frame_quality,
        fs_hz=fs
    )

    datasets[name] = {
        "x": x_rel,
        "y": y_rel,
        "u_mean": u_mean,
        "v_mean": v_mean,
        "k2d": k2d,
        "reynolds": uv_reynolds
    }


# ==================================================
# 3. Plot measurement-grid comparison
# ==================================================

fig, axes = plt.subplots(1, 2, figsize=(10, 6))

for ax, (name, d) in zip(axes, datasets.items()):

    ax.scatter(
        d["x"],
        d["y"],
        s=9
    )

    ax.set_title(name)
    ax.set_xlabel("Relative X (mm)")
    ax.set_ylabel("Relative Y (mm)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    figure_dir / "Fig01_PIV_grid_comparison.png",
    dpi=300
)

plt.close()


# ==================================================
# 4. Preliminary velocity comparison
# ==================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, (name, d) in zip(axes, datasets.items()):

    sc = ax.scatter(
        d["x"],
        d["y"],
        c=d["u_mean"],
        cmap="RdBu_r",
        s=25
    )

    ax.set_title(name)
    ax.set_xlabel("Relative X (mm)")
    ax.set_ylabel("Relative Y (mm)")
    ax.set_aspect("equal")

    plt.colorbar(
        sc,
        ax=ax,
        label="Mean U (mm/s)"
    )

plt.tight_layout()

plt.savefig(
    figure_dir / "Fig02_mean_velocity.png",
    dpi=300
)

plt.close()


# ==================================================
# 5. Finish
# ==================================================

print("\n" + "=" * 60)
print("PIV preprocessing inspection completed.")
print("Statistics saved in:", output_dir)
print("Figures saved in:", figure_dir)
print("=" * 60)
