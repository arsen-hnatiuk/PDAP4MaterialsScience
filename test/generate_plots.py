"""
Generate plots that appear in the paper.
The hard-coded vaules were taken directly from the experimental results.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

results_dir = Path("plots")
results_dir.mkdir(parents=True, exist_ok=True)

data_sets = [
    "Band gap",
    "Bulk modulus",
    "Cohesive energy",
    "Lattice constant",
    "SF driving force",
    "Thermal conductivity",
]
property_names = [
    "band_gap",
    "bulk_modulus",
    "cohesive_energy",
    "lattice_constant",
    "SF Driving Force",
    "log kappa_L",
]
data_paths = [
    "data/band_gap/clean_band_gap.csv",
    "data/hi_sisso/clean_bulk_modulus.csv",
    "data/hi_sisso/clean_cohesive_energy.csv",
    "data/hi_sisso/clean_lattice_constant.csv",
    "data/sf_driving_force/clean_sf_driving_force.csv",
    "data/thermal_conductivity/clean_thermal_conductivity.csv",
]
true_stds = []
# Compute ground truth standard deviation
for i, data_set in enumerate(data_sets):
    df = pd.read_csv(data_paths[i], index_col=0)
    full_target = df[property_names[i]].to_numpy()
    true_stds.append(np.std(full_target))

# Simple experiment standardized RMSE
sisso_means = np.array([0.139, 0.112, 0.371, 0.0467, 0.261, 0.270])
standardized_sisso_means = sisso_means / true_stds
sisso_stds = np.array([0.0217, 0.00751, 0.0259, 0.00457, 0.0545, 0.115])
standardized_sisso_stds = sisso_stds / true_stds
pdap_means = np.array([0.133, 0.099, 0.175, 0.0256, 0.248, 0.262])
standardized_pdap_means = pdap_means / true_stds
pdap_stds = np.array([0.0178, 0.00963, 0.0586, 0.0034, 0.0459, 0.0989])
standardized_pdap_stds = pdap_stds / true_stds
ind = np.arange(len(data_sets))
width = 0.2
fig, ax = plt.subplots(figsize=(6, 4))
sisso_bar = ax.bar(
    ind - width / 2,
    standardized_sisso_means,
    width,
    yerr=standardized_sisso_stds,
    label="SISSO",
    color="tab:orange",
)
pdap_bar = ax.bar(
    ind + width / 2,
    standardized_pdap_means,
    width,
    yerr=standardized_pdap_stds,
    label="PDAP",
    color="tab:blue",
)
ax.set_ylabel("Standardized RMSE")
ax.set_xticks(ind)
ax.set_xticklabels(data_sets, rotation=45, ha="right")
ax.set_ylim(0, 0.75)
ax.legend(loc="upper center")
plt.savefig(results_dir / "direct_rmses.png", bbox_inches="tight")
plt.close()

# Hierarchical experiment standardized RMSE
sisso_means = np.array([0.133, 0.113, 0.322, 0.0458, 0.231, 0.236])
standardized_sisso_means = sisso_means / true_stds
sisso_stds = np.array([0.0188, 0.0110, 0.0129, 0.00958, 0.00987, 0.0553])
standardized_sisso_stds = sisso_stds / true_stds
sisso_m_means = np.array([0.129, 0.0897, 0.233, 0.0344, 0.550, 0.183])
standardized_sisso_m_means = sisso_m_means / true_stds
sisso_m_stds = np.array([0.0231, 0.00778, 0.0277, 0.00233, 0.508, 0.0404])
standardized_sisso_m_stds = sisso_m_stds / true_stds
pdap_means = np.array([0.132, 0.0939, 0.146, 0.0251, 0.271, 0.194])
standardized_pdap_means = pdap_means / true_stds
pdap_stds = np.array([0.0205, 0.00679, 0.0155, 0.00150, 0.0613, 0.0192])
standardized_pdap_stds = pdap_stds / true_stds
ind = np.arange(len(data_sets))
width = 0.2
fig, ax = plt.subplots(figsize=(6, 4))
sisso_bar = ax.bar(
    ind - width,
    standardized_sisso_means,
    width,
    yerr=standardized_sisso_stds,
    label="SISSO",
    color="tab:orange",
)
sisso_m_bar = ax.bar(
    ind,
    standardized_sisso_m_means,
    width,
    yerr=standardized_sisso_m_stds,
    label=r"SISSO$(m)$",
    color="tab:green",
)
pdap_bar = ax.bar(
    ind + width,
    standardized_pdap_means,
    width,
    yerr=standardized_pdap_stds,
    label="PDAP",
    color="tab:blue",
)
ax.set_ylabel("Standardized RMSE")
ax.set_xticks(ind)
ax.set_xticklabels(data_sets, rotation=45, ha="right")
ax.set_ylim(0, 0.75)
ax.legend(loc="upper center")
plt.savefig(results_dir / "hierarchical_rmses.png", bbox_inches="tight")
plt.close()
