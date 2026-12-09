import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# 1. Extracted Data: V_D = 0.8 V (Sorted by Gate Voltage)
# =========================================================

# Baseline: N_A = 1.5e18 cm^-3, t_ox = 2.0 nm
vg_base_raw = [
    -0.05,
    -0.1,
    -0.0266666667,
    0.0466666667,
    0.12,
    0.156666667,
    0.175,
    0.184166667,
    0.193333333,
    0.266666667,
    0.34,
    0.413333333,
    0.486666667,
    0.56,
    0.633333333,
    0.706666667,
    0.78,
    0.853333333,
    0.926666667,
    1.0,
]
id_base_raw = [
    1.29894385e-08,
    2.54877385e-09,
    2.77279561e-08,
    2.93951182e-07,
    2.71900257e-06,
    7.13050381e-06,
    1.08932169e-05,
    1.32511798e-05,
    1.5948899e-05,
    4.99324018e-05,
    0.000101485678,
    0.000159683254,
    0.000208198513,
    0.000258456605,
    0.000314366307,
    0.000373388319,
    0.00043415645,
    0.000495896291,
    0.000558096095,
    0.000620452084,
]

# Reference: t_ox = 1.5 nm (Part 2)
vg_1p5_raw = [
    -0.1,
    -0.075,
    -0.05,
    -0.0266666667,
    0.01,
    0.0466666667,
    0.0833333333,
    0.12,
    0.193333333,
    0.211666667,
    0.23,
    0.248333333,
    0.266666667,
    0.34,
    0.413333333,
    0.486666667,
    0.56,
    0.633333333,
    0.706666667,
    0.78,
    0.853333333,
    0.926666667,
    0.963333333,
    0.981666667,
    0.990833333,
    1.0,
]
id_1p5_raw = [
    1.00466243e-08,
    2.33208895e-08,
    5.40415701e-08,
    1.18075584e-07,
    3.98657411e-07,
    1.30373259e-06,
    3.96358274e-06,
    1.05372304e-05,
    4.36570137e-05,
    5.63784494e-05,
    7.06134563e-05,
    8.61496741e-05,
    0.000102762136,
    0.000174135739,
    0.000233989132,
    0.00029475162,
    0.000362804998,
    0.000434588394,
    0.000508238225,
    0.000582823351,
    0.000657728798,
    0.000732530933,
    0.000769708161,
    0.000788190976,
    0.00079739742,
    0.00080659257,
]

# Optimized: N_A = 2e18 cm^-3, t_ox = 1.5 nm
vg_opt_raw = [
    -0.1,
    -0.0266666667,
    0.0466666667,
    0.12,
    0.193333333,
    0.266666667,
    0.34,
    0.413333333,
    0.486666667,
    0.56,
    0.633333333,
    0.706666667,
    0.78,
    0.853333333,
    0.926666667,
    1.0,
]
id_opt_raw = [
    6.78688304e-11,
    8.37750139e-10,
    1.03216671e-08,
    1.25561893e-07,
    1.41771982e-06,
    1.11607434e-05,
    4.33093726e-05,
    9.57859797e-05,
    0.000142423605,
    0.000190168097,
    0.000247301914,
    0.000309675103,
    0.000375150366,
    0.000442555095,
    0.000511159706,
    0.000580154052,
]


def sort_xy(vg, id_curr):
  order = np.argsort(vg)
  return np.array(vg)[order], np.array(id_curr)[order]


def extract_metrics(vg, id_curr, i_cc=1e-6):
  i_off = id_curr[0]  # at V_G = -0.1 V
  i_on = id_curr[-1]  # at V_G = 1.0 V
  ratio = i_on / i_off
  vth_cc = np.interp(np.log10(i_cc), np.log10(id_curr), vg)
  gm = np.gradient(id_curr, vg)
  idx_max = np.argmax(gm)
  vth_lin = vg[idx_max] - id_curr[idx_max] / gm[idx_max]
  return {
      "i_off": i_off,
      "i_on": i_on,
      "ratio": ratio,
      "vth_cc": vth_cc,
      "vth_lin": vth_lin,
  }


configs = [
    (
        r"Baseline ($N_A = 1.5\times 10^{18}\ \mathrm{cm}^{-3}$, $t_{\mathrm{ox}} = 2.0\ \mathrm{nm}$)",
        "Base\n1.5e18, 2nm",
        *sort_xy(vg_base_raw, id_base_raw),
        "o",
    ),
    (
        r"Reference ($t_{\mathrm{ox}} = 1.5\ \mathrm{nm}$)",
        "Ref\ntox=1.5nm",
        *sort_xy(vg_1p5_raw, id_1p5_raw),
        "s",
    ),
    (
        r"Optimized ($N_A = 2\times 10^{18}\ \mathrm{cm}^{-3}$, $t_{\mathrm{ox}} = 1.5\ \mathrm{nm}$)",
        "Opt\n2e18, 1.5nm",
        *sort_xy(vg_opt_raw, id_opt_raw),
        "^",
    ),
]

metrics = {
    label: extract_metrics(vg, id_c) for label, _, vg, id_c, _ in configs
}
base_cc = metrics[configs[0][0]]["vth_cc"]
base_lin = metrics[configs[0][0]]["vth_lin"]

# =========================================================
# 2. Print Table to Console
# =========================================================
print(
    f"{'Configuration':<58} {'I_off (A)':>12} {'I_on (A)':>12}"
    f" {'Ion/Ioff':>12} {'Vth_1uA':>10} {'dVth_1uA':>10} {'dVth_lin':>10}"
)
print("-" * 130)
for label, _, _, _, _ in configs:
  m = metrics[label]
  print(
      f"{label:<58} {m['i_off']:>12.4e} {m['i_on']:>12.4e}"
      f" {m['ratio']:>12.4e} {m['vth_cc']:>10.4f}"
      f" {m['vth_cc']-base_cc:>+10.4f} {m['vth_lin']-base_lin:>+10.4f}"
  )


# =========================================================
# 3. Save Fitted 600x600 px Table Image (2.0 in x 2.0 in @ 300 dpi)
# =========================================================
columns = ["Config", "I_off", "I_on", "Ion/Ioff", "dVth"]

table_rows = []
for _, short_name, _, _, _ in configs:
  full_label = [c[0] for c in configs if c[1] == short_name][0]
  m = metrics[full_label]
  dv_cc = m["vth_cc"] - base_cc
  table_rows.append([
      short_name,
      f"{m['i_off']:.2e} A",
      f"{m['i_on']:.2e} A",
      f"{m['ratio']:.2e}\n(10^{np.log10(m['ratio']):.2f})",
      f"{dv_cc:+.2f} V",
  ])

fig_tbl, ax_tbl = plt.subplots(figsize=(2.0, 2.0), dpi=300)
fig_tbl.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.04)
ax_tbl.axis("off")

ax_tbl.text(
    0.5,
    0.94,
    r"Part 5 Summary ($V_D = 0.8\ \mathrm{V}$)",
    ha="center",
    va="center",
    fontsize=5.2,
    fontweight="bold",
    color="#1e293b",
    transform=ax_tbl.transAxes,
)

tbl = ax_tbl.table(
    cellText=table_rows,
    colLabels=columns,
    colWidths=[0.25, 0.19, 0.19, 0.22, 0.15],
    cellLoc="center",
    loc="center",
    bbox=[0.0, 0.02, 1.0, 0.85],
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(3.8)

header_bg = "#1e3a5f"
row_colors = ["#ffffff", "#f4f7fb", "#e6f4ea"]
border_color = "#cbd5e1"

for (r_idx, c_idx), cell in tbl.get_celld().items():
  cell.set_edgecolor(border_color)
  cell.set_linewidth(0.4)
  cell.PAD = 0.015
  txt = cell.get_text()
  txt.set_clip_on(True)
  if r_idx == 0:
    cell.set_facecolor(header_bg)
    txt.set_color("white")
    txt.set_fontweight("bold")
  else:
    cell.set_facecolor(row_colors[r_idx - 1])
    txt.set_color("#0f172a")
    if r_idx == 3:
      txt.set_fontweight("bold")

fig_tbl.savefig("part5_summary_table.png", dpi=300, facecolor="white")
plt.show()
plt.close(fig_tbl)


# =========================================================
# 4. Plot & Save Transfer Characteristics Graph (V_D = 0.8 V)
# =========================================================
fig, ax = plt.subplots(figsize=(9.5, 6.2))

for label, _, vg, id_c, marker in configs:
  ax.plot(
      vg,
      id_c,
      marker=marker,
      markersize=5,
      linewidth=1.8,
      label=label,
  )

ax.set_yscale("log")
ax.set_xlabel(r"Gate Voltage, $V_G$ (V)", fontsize=12)
ax.set_ylabel(r"Drain Current, $I_D$ (A) [Log Scale]", fontsize=12)
ax.set_title(
    r"Part 5 Optimization: $I_D$ - $V_G$ Comparison ($V_D = 0.8\ \mathrm{V}$)",
    fontsize=13.5,
)

ax.text(
    0.03,
    0.95,
    r"$V_D = 0.8\ \mathrm{V}$",
    transform=ax.transAxes,
    fontsize=10.5,
    va="top",
    bbox=dict(
        boxstyle="round,pad=0.3",
        facecolor="white",
        alpha=0.85,
        edgecolor="gray",
    ),
)

ax.legend(loc="lower right", fontsize=9.5)
ax.grid(True, which="both", ls="--")
fig.tight_layout()

# Save BEFORE show so the saved image is not blank
fig.savefig("part5_id_vg_optimization_vd_0.8V.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)