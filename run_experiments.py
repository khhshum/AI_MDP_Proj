"""Generate experiment artifacts (plots + metrics CSV) for the report."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Reactor import Reactor
from ControlModule import ControlModule
from DemandGenerator import generate_demand
from Metrics import MAE, MSE, R2, Corr

ASSETS = "report_assets"
os.makedirs(ASSETS, exist_ok=True)

# A single, fixed demand curve so all reactors are compared on equal footing.
np.random.seed(0)
DEMAND = generate_demand(n_samples=512)
np.save(os.path.join(ASSETS, "demand.npy"), DEMAND)

# Plot the demand once
plt.figure(figsize=(8, 4))
plt.plot(DEMAND, color="black")
plt.title("Synthetic power-demand curve (512 samples)")
plt.xlabel("Time"); plt.ylabel("Power (0-1)"); plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(ASSETS, "demand.png"), dpi=120)
plt.close()


def load_reactor(path):
    with open(path) as f:
        d = json.load(f)
    return Reactor(model=d["model"],
                   effective_section=float(d["effective_section"]),
                   neutron_flux=float(d["neutron_flux"]),
                   core_volume=float(d["core_volume"]),
                   fision_energy=float(d["fision_energy"]),
                   probabilities=dict(d["probabilities"]))


def run_reactor(reactor, label, gamma=0.9, seed=42):
    np.random.seed(seed)
    probs = np.array([reactor.probabilities["decrease"],
                      reactor.probabilities["maintain"],
                      reactor.probabilities["increase"]], dtype=np.float64)
    response = ControlModule.control_loop(demand=DEMAND, probs=probs,
                                           n_states=100, n_actions=3, gamma=gamma)
    metrics = {
        "MAE": float(MAE(DEMAND, response)),
        "MSE": float(MSE(DEMAND, response)),
        "R2":  float(R2(DEMAND, response)),
        "Corr":float(Corr(DEMAND, response)),
    }

    # Demand vs response plot
    plt.figure(figsize=(8, 4))
    plt.plot(DEMAND, label="Demand", color="black")
    plt.plot(response, label="Response", color="tab:orange", alpha=0.85)
    plt.title(f"Demand vs. Response — {label} ({reactor.model})")
    plt.xlabel("Time"); plt.ylabel("Power (0-1)"); plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS, f"{label}_response.png"), dpi=120)
    plt.close()

    # Radar plot of action precision
    labels = ["D", "M", "I"]
    angles = np.linspace(0, 2*np.pi, 3, endpoint=False).tolist()
    values = [probs[0,1], probs[1,1], probs[2,1]]
    values += values[:1]; angles += angles[:1]; labels += labels[:1]
    fig, ax = plt.subplots(figsize=(4,4), subplot_kw=dict(polar=True))
    ax.plot(angles, values, color="green"); ax.fill(angles, values, alpha=0.3, color="green")
    ax.plot(angles, [1,1,1,1], color="gray", alpha=0.4); ax.fill(angles, [1,1,1,1], alpha=0.1, color="gray")
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(labels[:-1])
    ax.set_ylim(0,1); ax.set_title(f"Action precision — {label}")
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS, f"{label}_radar.png"), dpi=120)
    plt.close()

    return metrics


# Custom reactors used to probe extreme regimes
CUSTOM = {
    "RIDEAL": {
        "model": "RBMK-IDEAL",
        "effective_section": 17.6, "neutron_flux": 5e13,
        "core_volume": 9.42e6, "fision_energy": 3.2e-11,
        "probabilities": {"decrease":[0.0,1.0,0.0],
                          "maintain":[0.0,1.0,0.0],
                          "increase":[0.0,1.0,0.0]},
    },
    "RNOISY": {
        "model": "RBMK-NOISY",
        "effective_section": 17.6, "neutron_flux": 5e13,
        "core_volume": 9.42e6, "fision_energy": 3.2e-11,
        "probabilities": {"decrease":[0.34,0.33,0.33],
                          "maintain":[0.34,0.33,0.33],
                          "increase":[0.33,0.33,0.34]},
    },
}
for name, spec in CUSTOM.items():
    path = os.path.join(ASSETS, f"{name}.json")
    with open(path, "w") as f:
        json.dump(spec, f)


REACTORS = [
    ("R0", "Reactors/R0.json"),
    ("R1", "Reactors/R1.json"),
    ("R2", "Reactors/R2.json"),
    ("R3", "Reactors/R3.json"),
    ("RIDEAL", os.path.join(ASSETS, "RIDEAL.json")),
    ("RNOISY", os.path.join(ASSETS, "RNOISY.json")),
]

results = {}
for label, path in REACTORS:
    r = load_reactor(path)
    m = run_reactor(r, label)
    results[label] = {"model": r.model, **m}
    print(label, m)

with open(os.path.join(ASSETS, "metrics.json"), "w") as f:
    json.dump(results, f, indent=2)


# MDP topology illustration (compact: a few states + transitions)
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.set_xlim(-0.5, 6.5); ax.set_ylim(-1.5, 1.5); ax.axis("off")
states = [0, 1, 2, 3, 4]
labels_s = ["s-2", "s-1", "s", "s+1", "s+2"]
xs = list(range(5))
for x, lab in zip(xs, labels_s):
    circle = plt.Circle((x, 0), 0.3, fill=False, lw=1.6)
    ax.add_patch(circle)
    ax.text(x, 0, lab, ha="center", va="center", fontsize=10)

def arrow(x1, x2, color, label, dy):
    ax.annotate("", xy=(x2-0.32 if x2>x1 else x2+0.32, dy),
                xytext=(x1+0.32 if x2>x1 else x1-0.32, dy),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.5))
    ax.text((x1+x2)/2, dy+0.12, label, ha="center", color=color, fontsize=8)

# From s (=2): outcomes for each action
arrow(2, 0, "tab:blue",   "d:-2", -0.6)
arrow(2, 1, "tab:blue",   "d:-1", -0.9)
# self-loop for d:0 / m:0 / i:0
ax.annotate("", xy=(2, 0.35), xytext=(2.4, 0.7),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.2,
                            connectionstyle="arc3,rad=0.4"))
ax.text(2.55, 0.95, "d:0 / m:0 / i:0", color="black", fontsize=8)
arrow(2, 1, "tab:green", "m:-1", -0.4)
arrow(2, 3, "tab:green",  "m:+1",  0.4)
arrow(2, 3, "tab:red",    "i:+1",  0.7)
arrow(2, 4, "tab:red",    "i:+2",  1.0)
ax.set_title("Outgoing transitions from a generic non-boundary state s")
plt.tight_layout()
plt.savefig(os.path.join(ASSETS, "mdp_topology.png"), dpi=140)
plt.close()

# Heatmap of cost matrix for a sample demand
R_mat = ControlModule.generate_R(demand_t=0.33, n_states=100, n_actions=3)
C_mat = -R_mat
fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
for k, (a, name) in enumerate(zip(range(3), ["decrease","maintain","increase"])):
    im = axes[k].imshow(C_mat[a], aspect="auto", cmap="viridis")
    axes[k].set_title(f"C[{name}] (d={0.33})")
    axes[k].set_xlabel("s'"); axes[k].set_ylabel("s")
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
plt.savefig(os.path.join(ASSETS, "cost_matrix.png"), dpi=120, bbox_inches="tight")
plt.close()

print("Done.")
