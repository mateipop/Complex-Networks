"""
Complex Networks - Part 1: Dataset Analysis
Network: infect-dublin (contact network from Dublin)
Covers all requirements from the project slides:
  1. Network description (nodes, links, meaning)
  2. Properties: min/max/avg degree, diameter, connected components,
     shortest paths, average clustering coefficient
  3. Visualization
  4. Distributions: degree, clustering coefficient, betweenness centrality,
     connected component sizes
  5. Most important nodes (centrality measures)
  6. Network type identification
All three networks analysed: original, Erdos-Renyi (random), Barabasi-Albert (scale-free)
"""

import networkx as nx
import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless backend – no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import Counter
import warnings

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# 0. CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
EDGE_FILE = "./infect-dublin/infect-dublin.edges"  # path to the edges file
OUTPUT_DIR = "./results"  # directory for saved figures / report

COLORS = {
    "original": "#2196F3",  # blue
    "random": "#4CAF50",  # green
    "scale_free": "#FF5722",  # deep orange
}


# ──────────────────────────────────────────────────────────────────────────────
# 1. LOAD THE REAL NETWORK
# ──────────────────────────────────────────────────────────────────────────────
def load_network(path: str) -> nx.Graph:
    """Load an undirected graph from a plain-text edge list (space-separated)."""
    G = nx.Graph()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            G.add_edge(int(parts[0]), int(parts[1]))
    return G


# ──────────────────────────────────────────────────────────────────────────────
# 2. BUILD ARTIFICIAL NETWORKS
# ──────────────────────────────────────────────────────────────────────────────
def build_random_network(n: int, m: int) -> nx.Graph:
    """Erdos-Renyi G(n,p) with expected number of edges ≈ m."""
    p = (2 * m) / (n * (n - 1))
    return nx.erdos_renyi_graph(n, p, seed=42)


def build_scale_free_network(n: int, m_param: int) -> nx.Graph:
    """Barabasi-Albert model; m_param edges added per new node.
    Tune m_param so total edges ≈ target."""
    return nx.barabasi_albert_graph(n, m_param, seed=42)


# ──────────────────────────────────────────────────────────────────────────────
# 3. COMPUTE PROPERTIES
# ──────────────────────────────────────────────────────────────────────────────
def largest_cc(G: nx.Graph) -> nx.Graph:
    """Return the largest connected component as a subgraph."""
    lcc = max(nx.connected_components(G), key=len)
    return G.subgraph(lcc).copy()


def compute_properties(G: nx.Graph, label: str) -> dict:
    """Compute all required network properties."""
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")

    n = G.number_of_nodes()
    m = G.number_of_edges()
    degrees = [d for _, d in G.degree()]

    # Connected components
    ccs = list(nx.connected_components(G))
    num_cc = len(ccs)
    lcc_size = max(len(c) for c in ccs)

    # Degree stats
    deg_min = min(degrees)
    deg_max = max(degrees)
    deg_avg = np.mean(degrees)

    print(f"  Nodes              : {n}")
    print(f"  Edges              : {m}")
    print(f"  Min degree         : {deg_min}")
    print(f"  Max degree         : {deg_max}")
    print(f"  Average degree     : {deg_avg:.4f}")
    print(f"  Connected comps    : {num_cc}")
    print(f"  Largest CC size    : {lcc_size}")

    # Diameter & avg shortest path – computed on LCC only
    Glcc = largest_cc(G)
    diameter = nx.diameter(Glcc)
    avg_path = nx.average_shortest_path_length(Glcc)
    print(f"  Diameter (LCC)     : {diameter}")
    print(f"  Avg shortest path  : {avg_path:.4f}")

    # Clustering coefficient
    avg_cc = nx.average_clustering(G)
    print(f"  Avg clustering coef: {avg_cc:.4f}")

    props = {
        "label": label,
        "n": n,
        "m": m,
        "deg_min": deg_min,
        "deg_max": deg_max,
        "deg_avg": deg_avg,
        "num_cc": num_cc,
        "lcc_size": lcc_size,
        "diameter": diameter,
        "avg_path": avg_path,
        "avg_cc": avg_cc,
    }
    return props


# ──────────────────────────────────────────────────────────────────────────────
# 4. IMPORTANT NODES
# ──────────────────────────────────────────────────────────────────────────────
def top_nodes(G: nx.Graph, label: str, top_k: int = 10):
    """Print and return top-k nodes by degree, betweenness, closeness, eigenvector."""
    print(f"\n  --- Top {top_k} nodes by centrality ({label}) ---")

    deg_c = nx.degree_centrality(G)
    bet_c = nx.betweenness_centrality(G, normalized=True)
    clo_c = nx.closeness_centrality(G)
    try:
        eig_c = nx.eigenvector_centrality(G, max_iter=500)
    except nx.PowerIterationFailedConvergence:
        eig_c = {n: 0 for n in G.nodes()}

    def top(cent_dict):
        return sorted(cent_dict, key=cent_dict.get, reverse=True)[:top_k]

    for name, cent in [
        ("Degree", deg_c),
        ("Betweenness", bet_c),
        ("Closeness", clo_c),
        ("Eigenvector", eig_c),
    ]:
        nodes = top(cent)
        vals = [f"{n}({cent[n]:.3f})" for n in nodes]
        print(f"    {name:12s}: {', '.join(vals)}")

    return deg_c, bet_c, clo_c, eig_c


# ──────────────────────────────────────────────────────────────────────────────
# 5. VISUALISATION
# ──────────────────────────────────────────────────────────────────────────────
def visualize_network(G: nx.Graph, label: str, color: str, filename: str):
    """Draw the network with node size ~ degree."""
    fig, ax = plt.subplots(figsize=(10, 8))
    # Use spring layout; subsample for very large graphs
    Gv = G if G.number_of_nodes() <= 600 else largest_cc(G)
    pos = nx.spring_layout(Gv, seed=42, k=0.5)
    degrees = dict(Gv.degree())
    node_size = [20 + 5 * degrees[n] for n in Gv.nodes()]
    nx.draw_networkx(
        Gv,
        pos,
        ax=ax,
        node_size=node_size,
        node_color=color,
        edge_color="#aaaaaa",
        alpha=0.85,
        with_labels=False,
        width=0.4,
    )
    ax.set_title(f"Network Visualization – {label}", fontsize=14, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(filename, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved visualization → {filename}")


# ──────────────────────────────────────────────────────────────────────────────
# 6. DISTRIBUTION PLOTS
# ──────────────────────────────────────────────────────────────────────────────
def plot_distributions(G: nx.Graph, label: str, color: str, filename: str):
    """4-panel plot: degree dist, CC dist, betweenness dist, CC size dist."""
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(f"Distributions – {label}", fontsize=15, fontweight="bold")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.35)

    # --- Degree distribution (log-log) ---
    ax1 = fig.add_subplot(gs[0, 0])
    degrees = [d for _, d in G.degree()]
    cnt = Counter(degrees)
    ks, ps = zip(*sorted(cnt.items()))
    ps_norm = [p / G.number_of_nodes() for p in ps]
    ax1.loglog(ks, ps_norm, "o", color=color, markersize=5, alpha=0.8)
    ax1.set_xlabel("Degree k", fontsize=11)
    ax1.set_ylabel("P(k)", fontsize=11)
    ax1.set_title("Degree Distribution (log-log)", fontsize=12)
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)

    # --- Clustering coefficient distribution ---
    ax2 = fig.add_subplot(gs[0, 1])
    cc_vals = list(nx.clustering(G).values())
    ax2.hist(cc_vals, bins=30, color=color, edgecolor="white", alpha=0.85)
    ax2.set_xlabel("Clustering Coefficient", fontsize=11)
    ax2.set_ylabel("Count", fontsize=11)
    ax2.set_title("Clustering Coefficient Distribution", fontsize=12)
    ax2.grid(True, linestyle="--", alpha=0.4)

    # --- Betweenness centrality distribution ---
    ax3 = fig.add_subplot(gs[1, 0])
    bet = list(nx.betweenness_centrality(G, normalized=True).values())
    ax3.hist(bet, bins=30, color=color, edgecolor="white", alpha=0.85)
    ax3.set_xlabel("Betweenness Centrality", fontsize=11)
    ax3.set_ylabel("Count", fontsize=11)
    ax3.set_title("Betweenness Centrality Distribution", fontsize=12)
    ax3.grid(True, linestyle="--", alpha=0.4)

    # --- Connected component size distribution ---
    ax4 = fig.add_subplot(gs[1, 1])
    cc_sizes = sorted([len(c) for c in nx.connected_components(G)], reverse=True)
    ax4.bar(range(len(cc_sizes)), cc_sizes, color=color, edgecolor="white", alpha=0.85)
    ax4.set_xlabel("Component index (largest first)", fontsize=11)
    ax4.set_ylabel("Size (nodes)", fontsize=11)
    ax4.set_title("Connected Component Size Distribution", fontsize=12)
    ax4.grid(True, linestyle="--", alpha=0.4)

    plt.savefig(filename, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved distributions → {filename}")


# ──────────────────────────────────────────────────────────────────────────────
# 7. COMPARISON SUMMARY TABLE
# ──────────────────────────────────────────────────────────────────────────────
def print_summary_table(all_props: list):
    header = (
        f"{'Property':<28} {'Original':>14} {'Random (ER)':>14} {'Scale-Free (BA)':>16}"
    )
    print("\n" + "=" * len(header))
    print("  SUMMARY COMPARISON TABLE")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    rows = [
        ("Nodes", "n", "d"),
        ("Edges", "m", "d"),
        ("Min degree", "deg_min", "d"),
        ("Max degree", "deg_max", "d"),
        ("Avg degree", "deg_avg", ".3f"),
        ("Connected components", "num_cc", "d"),
        ("Largest CC size", "lcc_size", "d"),
        ("Diameter (LCC)", "diameter", "d"),
        ("Avg shortest path", "avg_path", ".4f"),
        ("Avg clustering coef", "avg_cc", ".4f"),
    ]
    for row_label, key, fmt in rows:
        vals = [p[key] for p in all_props]
        formatted = [f"{v:{fmt}}" for v in vals]
        print(
            f"  {row_label:<26} {formatted[0]:>14} {formatted[1]:>14} {formatted[2]:>16}"
        )
    print("=" * len(header))


# ──────────────────────────────────────────────────────────────────────────────
# 8. NETWORK TYPE IDENTIFICATION
# ──────────────────────────────────────────────────────────────────────────────
def identify_network_type(G: nx.Graph, props: dict):
    """Heuristic identification: random / small-world / scale-free."""
    print("\n  --- Network Type Identification (original network) ---")

    # Power-law check via log-log slope of degree distribution
    degrees = [d for _, d in G.degree() if d > 0]
    cnt = Counter(degrees)
    ks = np.array(sorted(cnt.keys()), dtype=float)
    ps = np.array([cnt[k] for k in ks.astype(int)], dtype=float)
    ps /= ps.sum()
    log_k = np.log10(ks[ks > 0])
    log_p = np.log10(ps[ks > 0])
    slope, intercept = np.polyfit(log_k, log_p, 1)

    # Erdos-Renyi baselines
    n, m = props["n"], props["m"]
    p_er = 2 * m / (n * (n - 1))
    cc_random = p_er
    avg_path_random = np.log(n) / np.log(n * p_er) if n * p_er > 1 else float("inf")

    print(f"  Degree distribution power-law exponent (γ) ≈ {-slope:.2f}")
    print(f"    (scale-free networks typically have 2 < γ < 3)")
    print(
        f"  Avg clustering  actual={props['avg_cc']:.4f}  random_baseline={cc_random:.4f}"
    )
    print(
        f"  Avg path length actual={props['avg_path']:.4f}  random_baseline={avg_path_random:.4f}"
    )

    is_sf = 2 < -slope < 3.5
    is_sw = (props["avg_cc"] > 5 * cc_random) and (
        props["avg_path"] < 2 * avg_path_random
    )

    if is_sf:
        verdict = "SCALE-FREE  (power-law degree distribution)"
    elif is_sw:
        verdict = "SMALL-WORLD (high clustering, short paths)"
    else:
        verdict = "RANDOM-LIKE (no clear power-law or small-world signature)"

    print(f"\n  ➤  Verdict: {verdict}")
    print(
        """
  Interpretation for infect-dublin:
    This is a human contact network (face-to-face interactions recorded
    in Dublin). Such networks typically exhibit small-world properties
    (high clustering due to social groups / households) and may show
    a heterogeneous degree distribution due to super-spreaders.
    The network type classification above is data-driven.
"""
    )


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main():
    import os

    print("\n" + "#" * 65)
    print("  Complex Networks – Part 1: Dataset Analysis")
    print("  Dataset: infect-dublin (face-to-face contact network)")
    print("#" * 65)

    # ── Load real network ──────────────────────────────────────────────────
    G_real = load_network(EDGE_FILE)
    n = G_real.number_of_nodes()
    m = G_real.number_of_edges()
    print(f"\nLoaded: {n} nodes, {m} edges")

    # ── Build artificial networks ──────────────────────────────────────────
    G_rand = build_random_network(n, m)

    # For BA: find m_param such that edges ≈ m
    # BA graph with param k gives ≈ k*(n - k) edges; solve for k
    m_param = max(1, round(m / n))
    G_sf = build_scale_free_network(n, m_param)
    # Fine-tune: report actual counts
    print(
        f"Erdos-Renyi   : {G_rand.number_of_nodes()} nodes, "
        f"{G_rand.number_of_edges()} edges (target ≈ {m})"
    )
    print(
        f"Barabasi-Albert: {G_sf.number_of_nodes()} nodes, "
        f"{G_sf.number_of_edges()} edges (target ≈ {m})"
    )

    networks = [
        (G_real, "Original (infect-dublin)", COLORS["original"]),
        (G_rand, "Random (Erdos-Renyi)", COLORS["random"]),
        (G_sf, "Scale-Free (Barabasi-Albert)", COLORS["scale_free"]),
    ]

    # ── 1. Descriptions & 2. Properties ───────────────────────────────────
    all_props = []
    for G, label, color in networks:
        props = compute_properties(G, label)
        all_props.append(props)

    print_summary_table(all_props)

    # ── 3. Visualizations ─────────────────────────────────────────────────
    print("\n[Generating visualizations ...]")
    for G, label, color in networks:
        slug = label.split("(")[0].strip().replace(" ", "_").lower()
        visualize_network(G, label, color, os.path.join(OUTPUT_DIR, f"viz_{slug}.png"))

    # ── 4. Distributions ──────────────────────────────────────────────────
    print("\n[Generating distribution plots ...]")
    for G, label, color in networks:
        slug = label.split("(")[0].strip().replace(" ", "_").lower()
        plot_distributions(
            G, label, color, os.path.join(OUTPUT_DIR, f"dist_{slug}.png")
        )

    # ── 5. Important nodes ────────────────────────────────────────────────
    print("\n[Computing centrality measures ...]")
    for G, label, color in networks:
        top_nodes(G, label, top_k=10)

    # ── 6. Network type ───────────────────────────────────────────────────
    identify_network_type(G_real, all_props[0])

    print("\n✓ All analyses complete.")
    print("  Output files saved:")
    for G, label, color in networks:
        slug = label.split("(")[0].strip().replace(" ", "_").lower()
        print(f"    viz_{slug}.png")
        print(f"    dist_{slug}.png")


if __name__ == "__main__":
    main()
