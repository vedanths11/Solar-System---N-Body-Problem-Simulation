import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from simulation import names, masses, r0, v0
from dynamics import simulate, total_energy
from integrators import rk4, yoshida

# ── Simulations ──────────────────────────────────────────────────────────────
dt    = 1.0
tstep = 365 * 20  # 20 years

print("Running baseline RK4...")
traj_rk4, energy_rk4 = simulate(r0, v0, masses, dt, tstep, rk4)

print("Running baseline Yoshida...")
traj_yos, energy_yos = simulate(r0, v0, masses, dt, tstep, yoshida)

# ── Planet removal ───────────────────────────────────────────────────────────
remove_idx  = 5  # Jupiter
remove_name = names[remove_idx]

mask       = [i for i in range(len(masses)) if i != remove_idx]
masses_red = masses[mask]
r0_red     = r0[mask]
v0_red     = v0[mask]
names_red  = [names[i] for i in mask]

print(f"Running simulation without {remove_name}...")
traj_removed, _ = simulate(r0_red, v0_red, masses_red, dt, tstep, rk4)

# ── Animation (TRUE SCALE + LABELS) ───────────────────────────────────────────
colors = ['yellow', 'gray', 'orange', 'blue', 'red',
          'brown', 'gold', 'cyan', 'darkblue']

plt.style.use('dark_background')
fig, (ax_inner, ax_outer) = plt.subplots(1, 2, figsize=(16, 8))
fig.patch.set_facecolor('black')

for ax in [ax_inner, ax_outer]:
    ax.set_facecolor('black')
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])

# True scaling
ax_inner.set_xlim(-2, 2)
ax_inner.set_ylim(-2, 2)

ax_outer.set_xlim(-35, 35)
ax_outer.set_ylim(-35, 35)

ax_inner.set_title('Inner Solar System (True Scale)', color='white')
ax_outer.set_title('Outer Solar System (True Scale)', color='white')

trail_length = 400
skip = 10

def make_artists(ax):
    trails = [ax.plot([], [], color=colors[i % len(colors)],
                      linewidth=1.2, alpha=0.7)[0]
              for i in range(len(names))]
    dots = [ax.scatter([], [], color=colors[i % len(colors)], s=50)
            for i in range(len(names))]
    return trails, dots

trails_in, dots_in = make_artists(ax_inner)
trails_out, dots_out = make_artists(ax_outer)

# ✅ LABELS
labels_in = [ax_inner.text(0, 0, names[i],
                           color='white', fontsize=8,
                           ha='left', va='bottom')
             for i in range(len(names))]

labels_out = [ax_outer.text(0, 0, names[i],
                            color='white', fontsize=8,
                            ha='left', va='bottom')
              for i in range(len(names))]

title = fig.suptitle('', color='white', fontsize=14)

def init():
    for a in trails_in + dots_in + trails_out + dots_out:
        if hasattr(a, "set_data"):
            a.set_data([], [])
    return (trails_in + dots_in + trails_out + dots_out
            + labels_in + labels_out)

def update(frame):
    idx   = frame * skip
    start = max(0, idx - trail_length)

    for i in range(len(names)):
        x = traj_rk4[start:idx, i, 0]
        y = traj_rk4[start:idx, i, 1]

        xd = traj_rk4[idx, i, 0]
        yd = traj_rk4[idx, i, 1]

        # Trails + dots
        trails_in[i].set_data(x, y)
        dots_in[i].set_offsets([[xd, yd]])

        trails_out[i].set_data(x, y)
        dots_out[i].set_offsets([[xd, yd]])

        # ✅ LABEL POSITION (slight offset)
        offset_inner = 0.05
        offset_outer = 0.5

        labels_in[i].set_position((xd + offset_inner, yd + offset_inner))
        labels_out[i].set_position((xd + offset_outer, yd + offset_outer))

    title.set_text(f"Solar System (True Scale) — Year {idx/365:.1f}")

    return (trails_in + dots_in + trails_out + dots_out
            + labels_in + labels_out + [title])

ani = animation.FuncAnimation(
    fig, update,
    frames=tstep // skip,
    init_func=init,
    interval=20,
    blit=False,
    repeat=False
)

plt.tight_layout()
plt.show()

# ── Planet removal: positional deviation ──────────────────────────────────────
years = np.arange(tstep) / 365

fig2, axes2 = plt.subplots(2, 4, figsize=(16, 8))
fig2.suptitle(f'Positional Deviation Caused by Removing {remove_name}', fontsize=13)
axes2 = axes2.flatten()

plot_bodies = [i for i in range(len(names)) if i != remove_idx]

for plot_i, body_idx in enumerate(plot_bodies):
    red_idx   = mask.index(body_idx)
    baseline  = traj_rk4[:, body_idx, :]
    removed   = traj_removed[:, red_idx, :]
    deviation = np.linalg.norm(baseline - removed, axis=1)

    axes2[plot_i].plot(years, deviation,
                       color=colors[body_idx % len(colors)],
                       linewidth=0.9)

    axes2[plot_i].set_title(names[body_idx])
    axes2[plot_i].set_xlabel('Time (years)')
    axes2[plot_i].set_ylabel('Deviation (AU)')
    axes2[plot_i].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ── Energy plot ───────────────────────────────────────────────────────────────
e0_rk4 = energy_rk4[0]
e0_yos = energy_yos[0]

fig3, ax3 = plt.subplots(figsize=(10, 5))

ax3.plot(years, (energy_rk4 - e0_rk4) / abs(e0_rk4),
         label='RK4', color='red', linewidth=0.8)

ax3.plot(years, (energy_yos - e0_yos) / abs(e0_yos),
         label='Yoshida', color='cyan', linewidth=0.8)

ax3.set_xlabel('Time (years)')
ax3.set_ylabel('Relative Energy Error (E - E₀) / |E₀|')
ax3.set_title('Total Energy Conservation: RK4 vs Yoshida')
ax3.legend()
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ── Convergence test ──────────────────────────────────────────────────────────
print("Running convergence test...")

timesteps  = [4.0, 2.0, 1.0, 0.5, 0.25]
errors_rk4 = []
errors_yos = []

dt_ref = 0.1
n_ref  = int(365 * 10 / dt_ref)

print(f"Running reference solution (dt={dt_ref}, {n_ref} steps)...")
traj_ref, _ = simulate(r0, v0, masses, dt_ref, n_ref, rk4)
ref_pos = traj_ref[-1]

for dt_test in timesteps:
    n = int(365 * 10 / dt_test)
    print(f"Testing dt={dt_test} ({n} steps)...")

    traj_r, _ = simulate(r0, v0, masses, dt_test, n, rk4)
    traj_y, _ = simulate(r0, v0, masses, dt_test, n, yoshida)

    err_r = np.linalg.norm(traj_r[-1] - ref_pos)
    err_y = np.linalg.norm(traj_y[-1] - ref_pos)

    errors_rk4.append(err_r)
    errors_yos.append(err_y)

    print(f"  RK4 error:     {err_r:.2e} AU")
    print(f"  Yoshida error: {err_y:.2e} AU")

dt_arr    = np.array(timesteps)
ref_line  = errors_rk4[2] * (dt_arr / 1.0)**4

fig4, ax4 = plt.subplots(figsize=(8, 6))

ax4.loglog(dt_arr, errors_rk4, 'o-', color='red', label='RK4')
ax4.loglog(dt_arr, errors_yos, 's-', color='cyan', label='Yoshida')
ax4.loglog(dt_arr, ref_line, 'w--', alpha=0.8, label='Order 4 reference')

ax4.set_xlabel('Timestep dt (days)')
ax4.set_ylabel('Position Error (AU)')
ax4.set_title('Convergence Test: RK4 vs Yoshida')
ax4.legend()
ax4.grid(True, which='both', alpha=0.3)

plt.tight_layout()
plt.show()