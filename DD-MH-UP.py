

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

from scipy.spatial.distance import cdist


migration = pd.read_csv(
    "Sample size of Indian_migration_data.csv"
)

print(migration.columns)


state_col = None
sample_col = None

for c in migration.columns:
    if "last residence" in c.lower():
        state_col = c
        break

if state_col is None: # Fallback for state_col if 'last residence' not found
    for c in migration.columns:
        if "residence" in c.lower() or "state" in c.lower():
            state_col = c
            break

for c in migration.columns:
    if "sample size of population" in c.lower():
        sample_col = c
        break

if sample_col is None: # Fallback for sample_col if specific one not found
    for c in migration.columns:
        if "sample" in c.lower():
            sample_col = c
            break

print("State Column:", state_col)
print("Sample Column:", sample_col)


up_data = migration[
    migration[state_col]
    .astype(str)
    .str.contains(
        "Uttar Pradesh",
        case=False,
        na=False
    )
]

mh_data = migration[
    migration[state_col]
    .astype(str)
    .str.contains(
        "Maharashtra",
        case=False,
        na=False
    )
]

N_UP = int(
    up_data[sample_col]
    .fillna(0)
    .sum()
)

N_MH = int(
    mh_data[sample_col]
    .fillna(0)
    .sum()
)

print("UP Sample Nodes:", N_UP)
print("MH Sample Nodes:", N_MH)



AREA = 200

dT = 2.0

sigma = 1.5


def create_gnmn(N):

    # ---------------------------------
    # Random geometric positions
    # ---------------------------------

    positions = np.random.uniform(
        0,
        AREA,
        (N,2)
    )


    D = cdist(
        positions,
        positions
    )


    A = np.zeros((N,N))

    mask = D <= dT

    A[mask] = np.exp(
        -(D[mask]**2)
        /
        (2*sigma**2)
    )

    np.fill_diagonal(A,0)

  

    degree = np.sum(
        A > 0,
        axis=1
    )

    return A, degree



A_UP, degree_UP = create_gnmn(N_UP)

A_MH, degree_MH = create_gnmn(N_MH)


plt.figure(figsize=(10,6))

bins = np.arange(
    0,
    max(
        degree_UP.max(),
        degree_MH.max()
    ) + 2
)


hist_up, edges = np.histogram(
    degree_UP,
    bins=bins,
    density=True
)

centers_up = (
    edges[:-1] + edges[1:]
)/2

plt.plot(
    centers_up,
    hist_up,
    marker='o',
    linewidth=2,
    label='Uttar Pradesh'
)


hist_mh, edges = np.histogram(
    degree_MH,
    bins=bins,
    density=True
)

centers_mh = (
    edges[:-1] + edges[1:]
)/2

plt.plot(
    centers_mh,
    hist_mh,
    marker='s',
    linewidth=2,
    label='Maharashtra'
)

plt.xlabel(
    'Degree (k)',
    fontsize=14
)

plt.ylabel(
    'P(k)',
    fontsize=14
)

plt.title(
    'Degree Distribution of GNMN',
    fontsize=16
)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    'GNMN_Degree_Distribution.png',
    dpi=600
)

plt.show()


