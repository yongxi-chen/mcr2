"""Node-level geometry diagnostics, oracle gain table and telescope check."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from paper2.hierarchical_model import coding_rate_split_gain
from shared.coding_rate import coding_rate, weighted_second_moment

EPS_LIST = (0.5, 1.0, 2.0)


def node_summary(X, eps: float = 1.0) -> dict:
    X = np.asarray(X, dtype=float)
    M = weighted_second_moment(X)
    eig = np.linalg.eigvalsh(M)[::-1]
    return {
        "n_samples": int(len(X)),
        "mean": [float(v) for v in X.mean(axis=0)],
        "coding_rate": coding_rate(X, epsilon=eps),
        "second_moment_eigenvalues": [float(v) for v in eig],
        "top3_eigenvalues": [float(v) for v in eig[:3]],
    }


def _branch_entropy(sizes) -> float:
    sizes = np.asarray(sizes, dtype=float)
    p = sizes / sizes.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def main():
    root = Path(__file__).resolve().parents[1]
    ds_path = root / "data" / "synthetic" / "easy_v1" / "hier_4cluster_8d.npz"
    out_dir = root / "results" / "paper2"
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(ds_path, allow_pickle=True)
    X, coarse, fine = d["X"], d["coarse"], d["fine"]
    eps = 1.0

    masks = {
        "root": np.ones(len(X), dtype=bool),
        "A": coarse == 0,
        "B": coarse == 1,
        "A1": fine == 0,
        "A2": fine == 1,
        "B1": fine == 2,
        "B2": fine == 3,
    }
    nodes = {name: node_summary(X[m], eps) for name, m in masks.items()}
    n = len(X)

    def split_pair(node_name, labels_of_node):
        idx = masks[node_name]
        return coding_rate_split_gain(X[idx], labels_of_node[idx], eps)

    delta_root = split_pair("root", coarse)
    delta_a = split_pair("A", fine)
    delta_b = split_pair("B", fine)

    p_a = masks["A"].sum() / n
    p_b = masks["B"].sum() / n
    delta_tree = (
        delta_root["delta"]
        + p_a * delta_a["delta"]
        + p_b * delta_b["delta"]
    )
    leaf_rates = {name: nodes[name]["coding_rate"] for name in ("A1", "A2", "B1", "B2")}
    p_leaves = {name: masks[name].sum() / n for name in ("A1", "A2", "B1", "B2")}
    rhs = nodes["root"]["coding_rate"] - sum(
        p_leaves[name] * leaf_rates[name] for name in leaf_rates
    )
    abs_diff = abs(delta_tree - rhs)
    telescope_ok = bool(abs_diff < 1e-10)
    if not telescope_ok:
        raise AssertionError(f"telescope identity failed: |diff|={abs_diff}")

    out = {
        "dataset": ds_path.name,
        "epsilon": eps,
        "nodes": nodes,
        "split_gains": {"root": delta_root, "A": delta_a, "B": delta_b},
        "probabilities": {
            "p_A": float(p_a),
            "p_B": float(p_b),
            **{f"p_{k}": float(v) for k, v in p_leaves.items()},
        },
        "telescope_check": {
            "delta_tree_identity": float(delta_tree),
            "R_root_minus_leaf_weighted": float(rhs),
            "abs_diff": float(abs_diff),
            "passed": telescope_ok,
        },
    }
    (out_dir / "node_diagnostics.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    # Oracle gain table over several epsilons (true labels known).
    oracle_rows = []
    for eps_val in EPS_LIST:
        dr = coding_rate_split_gain(X[masks["root"]], coarse, eps_val)
        da = coding_rate_split_gain(X[masks["A"]], fine[masks["A"]], eps_val)
        db = coding_rate_split_gain(X[masks["B"]], fine[masks["B"]], eps_val)
        h_root = _branch_entropy([masks["A"].sum(), masks["B"].sum()])
        h_a = _branch_entropy([masks["A1"].sum(), masks["A2"].sum()])
        h_b = _branch_entropy([masks["B1"].sum(), masks["B2"].sum()])
        rows = [
            ("root", 1.0, h_root, dr["delta"]),
            ("A", float(p_a), h_a, da["delta"]),
            ("B", float(p_b), h_b, db["delta"]),
        ]
        for node, p_v, h_v, delta_v in rows:
            oracle_rows.append(
                {
                    "epsilon": float(eps_val),
                    "node": node,
                    "p_v": float(p_v),
                    "H_v": float(h_v),
                    "delta_v": float(delta_v),
                    "p_v_delta_v": float(p_v * delta_v),
                    "delta_minus_H": float(delta_v - h_v),
                }
            )
    oracle_table = {
        "dataset": ds_path.name,
        "labels": "true generating hierarchy (oracle)",
        "epsilons": list(EPS_LIST),
        "rows": oracle_rows,
        "total_leaf_label_entropy": float(np.log(4.0)),
    }
    (out_dir / "oracle_gain_table.json").write_text(
        json.dumps(oracle_table, indent=2), encoding="utf-8"
    )

    lines = [
        "# Paper 2 node diagnostics (easy_v1 hierarchy, epsilon=1.0)",
        "",
        "| Node | n | Coding rate | Max eig | 2nd eig | Mean (first 2 dims) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, s in nodes.items():
        lines.append(
            f"| {name} | {s['n_samples']} | {s['coding_rate']:.4f} | "
            f"{s['top3_eigenvalues'][0]:.4f} | {s['top3_eigenvalues'][1]:.4f} | "
            f"({s['mean'][0]:.3f}, {s['mean'][1]:.3f}) |"
        )
    lines += [
        "",
        f"Telescope check: |diff| = {abs_diff:.2e} "
        f"({'PASSED' if telescope_ok else 'FAILED'})",
    ]
    (out_dir / "node_diagnostics.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    olines = [
        "# Paper 2 oracle gain table (true generating labels)",
        "",
        "| eps | Node | p_v | H_v | Delta_v | p_v*Delta_v | Delta_v - H_v |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in oracle_rows:
        olines.append(
            f"| {r['epsilon']} | {r['node']} | {r['p_v']:.3f} | "
            f"{r['H_v']:.4f} | {r['delta_v']:.6f} | "
            f"{r['p_v_delta_v']:.6f} | {r['delta_minus_H']:.6f} |"
        )
    olines += [
        "",
        f"Four-leaf total label entropy H(C_leaf) = ln(4) = {np.log(4.0):.4f}.",
    ]
    (out_dir / "oracle_gain_table.md").write_text(
        "\n".join(olines) + "\n", encoding="utf-8"
    )

    print("\n".join(olines))
    print(f"telescope |diff|={abs_diff:.2e}, saved diagnostics and oracle table")


if __name__ == "__main__":
    main()
