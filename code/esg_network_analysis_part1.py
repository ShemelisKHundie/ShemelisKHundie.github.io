# ============================================================================
# ESG NETWORK ANALYSIS: COMPLETE PIPELINE + EXTERNAL VALIDATION SUITE
# OUTPUTS SAVED TO DOCDOC2\VALIDATION2
# ============================================================================
# APPLIED FIXES:
#   FIX 1 — Future_Market_Return renamed to Future_MarketCap_Growth
#   FIX 2 — Restricted-subsample diagnostic added (Section 14.G)
#   FIX 3 — Louvain seeded with random_state=42 at all call sites
#   FIX 4 — ESG Penalty outcome relabeled to reflect Combined Score overlap
# ============================================================================
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import spearmanr, kruskal, linregress
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist, squareform
from statsmodels.tsa.stattools import grangercausalitytests, adfuller
from statsmodels.stats.multitest import multipletests
from scipy.optimize import minimize_scalar
import powerlaw
import community as community_louvain
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import random
import itertools
import os
import warnings
from fa2_modified import ForceAtlas2
from collections import defaultdict
import plotly.graph_objects as go
from linearmodels.panel import PanelOLS

warnings.filterwarnings('ignore')
random.seed(42)
np.random.seed(42)

# ============================================================================
# 0. LOAD AND PREPARE DATA
# ============================================================================
file_path = r"D:\New Volume SH\Innovation and Network Analysis\NetworkAnalysis\esg_full_balanced.csv"
OUTPUT_DIR = r"C:\Users\Lenovo\Downloads\NetworkAnalysis\DOCDOC2\VALIDATION2_R1"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df_raw = pd.read_csv(file_path)

df_clean = df_raw[['Code', 'Company Common Name', 'GICS Sector Name', 'year', 'ESG Score']].copy()
df_clean = df_clean.dropna(subset=['ESG Score'])
df_clean['Firm_ID'] = df_clean['Code'].astype(str) + "_" + df_clean['Company Common Name']

esg_wide = df_clean.pivot(index='Firm_ID', columns='year', values='ESG Score')
esg_wide = esg_wide.reindex(sorted(esg_wide.columns), axis=1).sort_index()
min_years = 8
esg_wide = esg_wide.loc[esg_wide.dropna(thresh=min_years).index]
esg_wide = esg_wide.interpolate(method='linear', axis=1, limit_direction='both')

firm_ids = esg_wide.index.tolist()
years = esg_wide.columns.tolist()
sector_map = df_clean.groupby('Firm_ID')['GICS Sector Name'].first()

cont_raw = df_raw[['Code', 'Company Common Name', 'year', 'ESG Controversies Score']].copy()
cont_raw = cont_raw.dropna(subset=['ESG Controversies Score'])
cont_raw['Firm_ID'] = cont_raw['Code'].astype(str) + "_" + cont_raw['Company Common Name']
cont_wide = cont_raw.pivot(index='Firm_ID', columns='year', values='ESG Controversies Score')
cont_wide = cont_wide.reindex(sorted(cont_wide.columns), axis=1).sort_index()
cont_wide = cont_wide.loc[cont_wide.index.intersection(esg_wide.index)]
cont_wide = cont_wide.dropna(thresh=5).interpolate(method='linear', axis=1, limit_direction='both')

size_raw = df_raw[['Code', 'Company Common Name', 'year', 'Market Capitalisation', 'Common Equity - Total']].copy()
size_raw['Firm_ID'] = size_raw['Code'].astype(str) + "_" + size_raw['Company Common Name']
size_wide_mcap = size_raw.pivot(index='Firm_ID', columns='year', values='Market Capitalisation')
size_wide_equity = size_raw.pivot(index='Firm_ID', columns='year', values='Common Equity - Total')

print("=" * 80)
print(f"Data loaded: {len(firm_ids)} firms, {len(years)} years ({years[0]}-{years[-1]})")
print(f"Talk = ESG Score (raw); Walk = ESG Controversies Score")
print(f"Output directory: {OUTPUT_DIR}\n")

# ============================================================================
# 1. STATIC NETWORK (k=5)
# ============================================================================
def build_static_network(esg_df, k_neighbors=5):
    idx = list(esg_df.index)
    n = esg_df.shape[0]
    X = esg_df.values
    rho, _ = spearmanr(X, axis=1)
    sim = rho[:n, :n]
    G = nx.Graph()
    G.add_nodes_from(idx)
    for i in range(n):
        sim_row = sim[i].copy()
        sim_row[i] = -np.inf
        k = min(k_neighbors, n-1)
        neigh_idx = np.argpartition(sim_row, -k)[-k:]
        for j in neigh_idx:
            G.add_edge(idx[i], idx[j], weight=float(sim[i, j]))
    return G

G_static = build_static_network(esg_wide, k_neighbors=5)
print(f"Static network: {G_static.number_of_nodes()} nodes, {G_static.number_of_edges()} edges")
# ============================================================================
# MODULARITY BOOTSTRAP 95% CI  (NEW)
# ============================================================================
print("\nComputing modularity bootstrap 95% CI...")

n_boot = 500
boot_mods = []
rng_boot = np.random.default_rng(42)
firm_array = np.array(firm_ids)
n_sample = int(0.8 * len(firm_array))

for b in range(n_boot):
    sample_idx = rng_boot.choice(len(firm_array), size=n_sample, replace=False)
    sample_firms = list(firm_array[sample_idx])
    subgraph = G_static.subgraph(sample_firms).copy()
    if subgraph.number_of_edges() == 0:
        continue
    part_b = community_louvain.best_partition(
        subgraph, weight='weight', resolution=1.0,
        random_state=int(rng_boot.integers(0, 2**31)))
    mod_b = community_louvain.modularity(part_b, subgraph, weight='weight')
    boot_mods.append(mod_b)

boot_mods = np.array(boot_mods)
mod_ci_lower = float(np.percentile(boot_mods, 2.5))
mod_ci_upper = float(np.percentile(boot_mods, 97.5))
mod_ci_mean  = float(np.mean(boot_mods))
mod_ci_std   = float(np.std(boot_mods))

print(f"  Modularity bootstrap mean:  {mod_ci_mean:.4f} (sd {mod_ci_std:.4f})")
print(f"  Modularity bootstrap 95% CI: [{mod_ci_lower:.4f}, {mod_ci_upper:.4f}]")
print(f"  Replications used: {len(boot_mods)}")

pd.DataFrame({
    'Metric': ['Modularity_bootstrap_mean', 'Modularity_bootstrap_sd',
               'Modularity_bootstrap_CI_lower', 'Modularity_bootstrap_CI_upper',
               'N_bootstrap_replications'],
    'Value': [mod_ci_mean, mod_ci_std, mod_ci_lower, mod_ci_upper, len(boot_mods)]
}).to_csv(os.path.join(OUTPUT_DIR, 'modularity_bootstrap.csv'), index=False)

# ============================================================================
# SAVE TABLE 1: STATIC TOPOLOGY SUMMARY
# ============================================================================
print("\nSaving static topology summary...")

# Calculate missing basic stats
density = nx.density(G_static)
trans = nx.transitivity(G_static)
max_kcore = max(nx.core_number(G_static).values())
assort = nx.degree_assortativity_coefficient(G_static, weight='weight')
avg_clust = nx.average_clustering(G_static, weight='weight')

pd.DataFrame([{
    'Nodes': G_static.number_of_nodes(),
    'Edges': G_static.number_of_edges(),
    'Density': round(density, 4),
    'Avg_Clustering': round(avg_clust, 4),
    'Transitivity': round(trans, 4),
    'Max_k_core': max_kcore,
    'Assortativity': round(assort, 4)
}]).to_csv(os.path.join(OUTPUT_DIR, 'static_topology_summary.csv'), index=False)

print(f"Nodes: {G_static.number_of_nodes()}")
print(f"Edges: {G_static.number_of_edges()}")
print(f"Density: {density:.4f}")
print(f"Transitivity: {trans:.4f}")
print(f"Max k-core: {max_kcore}")
# ============================================================================
# CONSENSUS LOUVAIN ARI  (NEW)
# ============================================================================
print("\nComputing consensus Louvain ARI...")

n_runs = 100
partitions = []
rng_louvain = np.random.default_rng(42)

for r in range(n_runs):
    part_r = community_louvain.best_partition(
        G_static, weight='weight', resolution=1.0,
        random_state=int(rng_louvain.integers(0, 2**31)))
    partitions.append(part_r)

# Build co-classification matrix
n_nodes = len(firm_ids)
co_matrix = np.zeros((n_nodes, n_nodes))
for p in partitions:
    for i in range(n_nodes):
        for j in range(i+1, n_nodes):
            if p[firm_ids[i]] == p[firm_ids[j]]:
                co_matrix[i, j] += 1
                co_matrix[j, i] += 1
co_matrix /= n_runs

# Consensus via average-linkage hierarchical clustering on dissimilarity
dist_matrix = 1 - co_matrix
np.fill_diagonal(dist_matrix, 0)
link = linkage(dist_matrix[np.triu_indices(n_nodes, k=1)], method='average')
consensus_labels = fcluster(link, t=0.5, criterion='distance')
consensus_dict = {firm_ids[i]: int(consensus_labels[i]) for i in range(n_nodes)}

# ARI between consensus and each individual run
aris = [adjusted_rand_score(
            [p[f] for f in firm_ids],
            [consensus_dict[f] for f in firm_ids])
        for p in partitions]
consensus_ari_mean = float(np.mean(aris))
consensus_ari_std  = float(np.std(aris))
consensus_ari_min  = float(np.min(aris))
consensus_ari_max  = float(np.max(aris))

print(f"  Consensus Louvain ARI: mean {consensus_ari_mean:.4f} (sd {consensus_ari_std:.4f})")
print(f"  ARI range: [{consensus_ari_min:.4f}, {consensus_ari_max:.4f}]")
print(f"  Number of runs: {n_runs}")

# Save consensus partition
pd.DataFrame(
    list(consensus_dict.items()),
    columns=['Firm', 'ConsensusCommunity']
).to_csv(os.path.join(OUTPUT_DIR, 'consensus_louvain_partition.csv'), index=False)

pd.DataFrame({
    'Metric': ['Consensus_ARI_mean', 'Consensus_ARI_sd',
               'Consensus_ARI_min', 'Consensus_ARI_max',
               'N_Louvain_runs'],
    'Value': [consensus_ari_mean, consensus_ari_std,
              consensus_ari_min, consensus_ari_max, n_runs]
}).to_csv(os.path.join(OUTPUT_DIR, 'consensus_louvain_ari.csv'), index=False)
# ============================================================================
# SAVE MAIN PARTITION & CENTRALITY METRICS (FOR TABLE 4 & TABLE 5)
# ============================================================================
print("\nSaving main partition and centrality metrics...")

# 1. Main Partition (Seeded at 42)
partition_main = community_louvain.best_partition(
    G_static, weight='weight', resolution=1.0, random_state=42)

pd.DataFrame(
    list(partition_main.items()),
    columns=['Firm', 'Community']
).to_csv(os.path.join(OUTPUT_DIR, 'communities.csv'), index=False)

# 2. Centrality Metrics (For Table 4)
def centrality_metrics(G):
    deg = nx.degree_centrality(G)
    wdeg = {n: sum(d['weight'] for _,_,d in G.edges(n, data=True)) for n in G.nodes()}
    bet = nx.betweenness_centrality(G, weight='weight')
    clo = {}
    for comp in nx.connected_components(G):
        sub = G.subgraph(comp)
        sub_clo = nx.closeness_centrality(sub, distance='weight')
        clo.update(sub_clo)
    try:
        eig = nx.eigenvector_centrality(G, weight='weight', max_iter=1000)
    except:
        eig = {n: 0 for n in G.nodes()}
    pr = nx.pagerank(G, weight='weight')
    return pd.DataFrame({
        'Degree': deg, 'WeightedDegree': wdeg, 'Betweenness': bet,
        'Closeness': clo, 'Eigenvector': eig, 'PageRank': pr
    })

centrality_df = centrality_metrics(G_static)
centrality_df.to_csv(os.path.join(OUTPUT_DIR, 'centrality_metrics.csv'))

print("Saved: communities.csv and centrality_metrics.csv")

# ============================================================================
# ROBUSTNESS CHECK: VARYING k
# ============================================================================
k_values = [5, 7, 10, 12, 15]
results_k = []
for k in k_values:
    G = build_static_network(esg_wide, k_neighbors=k)
    # FIX 3: Louvain seeded
    part = community_louvain.best_partition(
        G, weight='weight', resolution=1.0, random_state=42)
    deg_cent = nx.degree_centrality(G)
    results_k.append({
        'k': k,
        'edges': G.number_of_edges(),
        'density': nx.density(G),
        'avg_degree': 2*G.number_of_edges()/G.number_of_nodes(),
        'n_communities': len(set(part.values())),
        'modularity': community_louvain.modularity(part, G, weight='weight'),
        'partition': part,
        'degree_ranks': {firm: rank for rank, (firm, d) in
                         enumerate(sorted(deg_cent.items(), key=lambda x: x[1], reverse=True))}
    })

baseline_deg_ranks = results_k[k_values.index(10)]['degree_ranks']
for res in results_k:
    ari = adjusted_rand_score(
        list(results_k[k_values.index(10)]['partition'].values()),
        list(res['partition'].values())
    )
    res['ARI_vs_k10'] = ari
    ranks_baseline = [baseline_deg_ranks[f] for f in firm_ids]
    ranks_this = [res['degree_ranks'][f] for f in firm_ids]
    res['spearman_degree_vs_k10'], _ = spearmanr(ranks_baseline, ranks_this)

summary_df = pd.DataFrame([{
    'k': r['k'],
    'edges': r['edges'],
    'density': r['density'],
    'avg_degree': r['avg_degree'],
    'n_communities': r['n_communities'],
    'modularity': r['modularity'],
    'ARI_vs_k10': r['ARI_vs_k10'],
    'spearman_degree_vs_k10': r['spearman_degree_vs_k10']
} for r in results_k])
summary_df.to_csv(os.path.join(OUTPUT_DIR, 'robustness_k_sensitivity.csv'), index=False)
print("\nRobustness check saved.")

# ============================================================================
# 2. CENTRALITY & COMMUNITY (STATIC)
# ============================================================================
def centrality_metrics(G):
    deg = nx.degree_centrality(G)
    wdeg = {n: sum(d['weight'] for _,_,d in G.edges(n, data=True)) for n in G.nodes()}
    bet = nx.betweenness_centrality(G, weight='weight')
    clo = {}
    for comp in nx.connected_components(G):
        sub = G.subgraph(comp)
        sub_clo = nx.closeness_centrality(sub, distance='weight')
        clo.update(sub_clo)
    try:
        eig = nx.eigenvector_centrality(G, weight='weight', max_iter=1000)
    except:
        eig = {n: 0 for n in G.nodes()}
    pr = nx.pagerank(G, weight='weight')
    return pd.DataFrame({
        'Degree': deg, 'WeightedDegree': wdeg, 'Betweenness': bet,
        'Closeness': clo, 'Eigenvector': eig, 'PageRank': pr
    })

centrality_df = centrality_metrics(G_static)
centrality_df.to_csv(os.path.join(OUTPUT_DIR, 'centrality_metrics.csv'))

# FIX 3: Louvain seeded
partition = community_louvain.best_partition(
    G_static, weight='weight', resolution=1.0, random_state=42)
mod = community_louvain.modularity(partition, G_static, weight='weight')
comm_df = pd.DataFrame(list(partition.items()), columns=['Firm', 'Community'])
comm_df.to_csv(os.path.join(OUTPUT_DIR, 'communities.csv'), index=False)

density = nx.density(G_static)
avg_clust = nx.average_clustering(G_static, weight='weight')
trans = nx.transitivity(G_static)
max_kcore = max(nx.core_number(G_static).values())
print(f"Transitivity: {trans:.4f}, Max k-core: {max_kcore}")

# ============================================================================
# 3. SECTORAL HETEROGENEITY
# ============================================================================
sector_deg = {}
for firm in firm_ids:
    sec = sector_map.get(firm, 'Unknown')
    deg = centrality_df.loc[firm, 'Degree']
    sector_deg.setdefault(sec, []).append(deg)
sector_deg = {sec: vals for sec, vals in sector_deg.items() if len(vals) >= 3}
deg_lists = list(sector_deg.values())
h_stat, p_kw = kruskal(*deg_lists)
print(f"Sectoral heterogeneity: H={h_stat:.3f}, p={p_kw:.4f}")

# ============================================================================
# 4. POWER-LAW TEST
# ============================================================================
degrees = [d for _, d in G_static.degree() if d > 0]
if len(degrees) > 0:
    fit = powerlaw.Fit(degrees, discrete=True)
    alpha = fit.power_law.alpha
    try:
        p_lognorm = fit.distribution_compare('power_law', 'lognormal')[1]
    except:
        p_lognorm = np.nan
    try:
        p_exp = fit.distribution_compare('power_law', 'exponential')[1]
    except:
        p_exp = np.nan
    print(f"Power-law exponent gamma = {alpha:.2f}")
    print(f"p vs lognormal: {p_lognorm}; p vs exp: {p_exp}")
else:
    alpha, p_lognorm, p_exp = np.nan, np.nan, np.nan
# ============================================================================
# SAVE SECTION 3 & 4 RESULTS
# ============================================================================
print("\nSaving Sectoral Heterogeneity and Power-Law Results...")

# Save Kruskal-Wallis
pd.DataFrame([{
    'Test': 'Kruskal-Wallis',
    'H_statistic': h_stat,
    'p_value': p_kw
}]).to_csv(os.path.join(OUTPUT_DIR, 'sectoral_heterogeneity.csv'), index=False)

# Save Power-Law
if len(degrees) > 0:
    pd.DataFrame([{
        'Statistic': ['Power_law_alpha', 'x_min', 'p_vs_lognormal', 'p_vs_exponential'],
        'Value': [alpha, fit.power_law.xmin, p_lognorm, p_exp]
    }]).to_csv(os.path.join(OUTPUT_DIR, 'power_law_fit_stats.csv'), index=False)

    # Generate CCDF Plot
    fig, ax = plt.subplots(figsize=(6, 4))
    fit.plot_ccdf(ax=ax, linewidth=2, label='Empirical')
    fit.power_law.plot_ccdf(ax=ax, linestyle='--', label='Power law')
    fit.lognormal.plot_ccdf(ax=ax, linestyle='-.', label='Lognormal')
    ax.set_xlabel('Degree')
    ax.set_ylabel('P(X>=x)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'degree_ccdf.png'), dpi=150)
    plt.close()

# ============================================================================
# 5. MODEL COMPARISON (5 models)
# ============================================================================
def network_stats_vector(G):
    if G.number_of_edges() == 0:
        return np.array([0, 0, 0, 0, 0])
    deg = np.array([d for n, d in G.degree()])
    mean_deg = np.mean(deg)
    std_deg = np.std(deg)
    clust = nx.average_clustering(G, weight='weight')
    largest = max(nx.connected_components(G), key=len)
    subG = G.subgraph(largest)
    if subG.number_of_nodes() > 1:
        path_len = nx.average_shortest_path_length(subG, weight='weight')
    else:
        path_len = 0
    assort = nx.degree_assortativity_coefficient(G, weight='weight')
    return np.array([mean_deg, std_deg, clust, path_len, assort])

obs_stats = network_stats_vector(G_static)
n = G_static.number_of_nodes()
p_er = 2 * G_static.number_of_edges() / (n * (n-1))

def er_sim(n, p, n_sim=100):
    stats = []
    for _ in range(n_sim):
        G = nx.erdos_renyi_graph(n, p)
        mapping = {i: firm_ids[i] for i in range(n)}
        G = nx.relabel_nodes(G, mapping)
        stats.append(network_stats_vector(G))
    return np.array(stats)

k_ws = int(round(2 * G_static.number_of_edges() / n))
orig_clust = obs_stats[2]
best_p = 0.1
best_dist = np.inf
for p_test in [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]:
    G_test = nx.watts_strogatz_graph(n, k_ws, p_test)
    if G_test.number_of_edges() > 0:
        if abs(nx.average_clustering(G_test) - orig_clust) < best_dist:
            best_dist = abs(nx.average_clustering(G_test) - orig_clust)
            best_p = p_test

def ws_sim(n, k, p, n_sim=100):
    stats = []
    for _ in range(n_sim):
        G = nx.watts_strogatz_graph(n, k, p)
        mapping = {i: firm_ids[i] for i in range(n)}
        G = nx.relabel_nodes(G, mapping)
        stats.append(network_stats_vector(G))
    return np.array(stats)

scaler = StandardScaler()
X = scaler.fit_transform(esg_wide.T).T
dists = pdist(X, metric='euclidean')
observed_edges = G_static.number_of_edges()
def loss(r):
    prop = np.mean(dists < r)
    expected = prop * n * (n-1) / 2
    return abs(expected - observed_edges)
res = minimize_scalar(loss, bounds=(np.percentile(dists,5), np.percentile(dists,95)), method='bounded')
radius = res.x

def geo_sim(X, radius, n_sim=100):
    stats = []
    for _ in range(n_sim):
        idx = np.random.permutation(n)
        X_perm = X[idx]
        dists_perm = pdist(X_perm, metric='euclidean')
        adj = squareform(dists_perm < radius)
        np.fill_diagonal(adj, 0)
        G = nx.from_numpy_array(adj)
        mapping = {i: firm_ids[i] for i in range(n)}
        G = nx.relabel_nodes(G, mapping)
        stats.append(network_stats_vector(G))
    return np.array(stats)

block_id = [partition[f] for f in firm_ids]
n_blocks = len(set(block_id))
prob_mat = np.zeros((n_blocks, n_blocks))
for i in range(n_blocks):
    nodes_i = [idx for idx, bid in enumerate(block_id) if bid == i]
    for j in range(n_blocks):
        nodes_j = [idx for idx, bid in enumerate(block_id) if bid == j]
        if i == j:
            total = len(nodes_i) * (len(nodes_i)-1) / 2
            if total > 0:
                edges = 0
                for u in nodes_i:
                    for v in nodes_i:
                        if u < v and G_static.has_edge(firm_ids[u], firm_ids[v]):
                            edges += 1
                prob_mat[i,j] = edges / total
        else:
            total = len(nodes_i) * len(nodes_j)
            if total > 0:
                edges = 0
                for u in nodes_i:
                    for v in nodes_j:
                        if G_static.has_edge(firm_ids[u], firm_ids[v]):
                            edges += 1
                prob_mat[i,j] = edges / total

def sbm_sim(block_id, prob_mat, n_sim=100):
    stats = []
    for _ in range(n_sim):
        adj = np.zeros((n, n))
        for i in range(n):
            for j in range(i+1, n):
                bi = block_id[i]
                bj = block_id[j]
                if np.random.rand() < prob_mat[bi, bj]:
                    adj[i, j] = 1
                    adj[j, i] = 1
        G = nx.from_numpy_array(adj)
        mapping = {i: firm_ids[i] for i in range(n)}
        G = nx.relabel_nodes(G, mapping)
        stats.append(network_stats_vector(G))
    return np.array(stats)

mean_deg = obs_stats[0]
m = max(1, int(round(mean_deg / 2)))
def ba_sim(n, m, n_sim=100):
    stats = []
    for _ in range(n_sim):
        G = nx.barabasi_albert_graph(n, m)
        mapping = {i: firm_ids[i] for i in range(n)}
        G = nx.relabel_nodes(G, mapping)
        stats.append(network_stats_vector(G))
    return np.array(stats)

n_sim = 100
results_model = {}
results_model['Erdos-Renyi'] = er_sim(n, p_er, n_sim)
results_model['Watts-Strogatz'] = ws_sim(n, k_ws, best_p, n_sim)
results_model['Geometric'] = geo_sim(X, radius, n_sim)
results_model['SBM'] = sbm_sim(block_id, prob_mat, n_sim)
results_model['Barabasi-Albert'] = ba_sim(n, m, n_sim)

comp_rows = []
for name, sim_arr in results_model.items():
    mean_vec = np.mean(sim_arr, axis=0)
    std_vec = np.std(sim_arr, axis=0)
    dist = np.sqrt(np.sum((obs_stats - mean_vec)**2))
    comp_rows.append({
        'Model': name,
        'Distance': dist,
        'MeanDegree': f"{mean_vec[0]:.3f} ({std_vec[0]:.3f})",
        'StdDegree': f"{mean_vec[1]:.3f} ({std_vec[1]:.3f})",
        'AvgClustering': f"{mean_vec[2]:.3f} ({std_vec[2]:.3f})",
        'AvgPathLength': f"{mean_vec[3]:.3f} ({std_vec[3]:.3f})",
        'Assortativity': f"{mean_vec[4]:.3f} ({std_vec[4]:.3f})"
    })
comp_df = pd.DataFrame(comp_rows).sort_values('Distance')
obs_row = pd.DataFrame([{
    'Model': 'Observed',
    'Distance': np.nan,
    'MeanDegree': f"{obs_stats[0]:.3f}",
    'StdDegree': f"{obs_stats[1]:.3f}",
    'AvgClustering': f"{obs_stats[2]:.3f}",
    'AvgPathLength': f"{obs_stats[3]:.3f}",
    'Assortativity': f"{obs_stats[4]:.3f}"
}])
final_comp = pd.concat([obs_row, comp_df], ignore_index=True)
final_comp.to_csv(os.path.join(OUTPUT_DIR, 'all_models_comparison.csv'), index=False)
print("\nMaster model comparison saved.")

# ============================================================================
# 6. HYPOTHESIS TESTS FOR SBM
# ============================================================================
sbm_stats = results_model['SBM']
p_vals = []
for i in range(5):
    sim_vals = sbm_stats[:, i]
    obs = obs_stats[i]
    left = np.mean(sim_vals <= obs)
    right = np.mean(sim_vals >= obs)
    p = 2 * min(left, right)
    p_vals.append(p)
hyp_df = pd.DataFrame({
    'Statistic': ['Mean degree', 'Std degree', 'Avg clustering', 'Avg path length', 'Assortativity'],
    'Observed': obs_stats,
    'SBM_mean': np.mean(sbm_stats, axis=0),
    'SBM_std': np.std(sbm_stats, axis=0),
    'p_value': p_vals,
    'Significant': [p < 0.05 for p in p_vals]
})
hyp_df.to_csv(os.path.join(OUTPUT_DIR, 'sbm_hypothesis_tests.csv'), index=False)

# ============================================================================
# 7. TEMPORAL COMMUNITY STABILITY & YEARLY NETWORKS (TALK)
# ============================================================================
def build_yearly_network(year, k_neighbors=5):
    scores = esg_wide[year].values.reshape(-1,1)
    scaler = StandardScaler()
    scores_scaled = scaler.fit_transform(scores).flatten()
    dist = pdist(scores_scaled.reshape(-1,1), metric='euclidean')
    sim = 1/(1+squareform(dist))
    G = nx.Graph()
    G.add_nodes_from(firm_ids)
    n_nodes = len(firm_ids)
    for i in range(n_nodes):
        sim_row = sim[i]
        neigh = np.argsort(sim_row)[-k_neighbors-1:-1]
        for j in neigh:
            if i != j:
                G.add_edge(firm_ids[i], firm_ids[j], weight=sim[i,j])
    return G

yearly_nets = {year: build_yearly_network(year) for year in years}
yearly_partitions = {}
jaccard_stability = []
for t in range(len(years)-1):
    y1, y2 = years[t], years[t+1]
    # FIX 3: Louvain seeded (both calls)
    comm1 = community_louvain.best_partition(
        yearly_nets[y1], weight='weight', resolution=1.0, random_state=42)
    comm2 = community_louvain.best_partition(
        yearly_nets[y2], weight='weight', resolution=1.0, random_state=42)
    yearly_partitions[y1] = comm1
    yearly_partitions[y2] = comm2
    sets1 = {c: set([n for n,cc in comm1.items() if cc==c]) for c in set(comm1.values())}
    sets2 = {c: set([n for n,cc in comm2.items() if cc==c]) for c in set(comm2.values())}
    used2 = set()
    total_jacc = 0
    for c1, s1 in sets1.items():
        best_j = 0
        best_c2 = None
        for c2, s2 in sets2.items():
            if c2 in used2:
                continue
            j = len(s1 & s2) / len(s1 | s2) if len(s1 | s2) > 0 else 0
            if j > best_j:
                best_j = j
                best_c2 = c2
        total_jacc += best_j
        if best_c2 is not None:
            used2.add(best_c2)
    stability = total_jacc / len(sets1)
    jaccard_stability.append(stability)
for year, G in yearly_nets.items():
    if year not in yearly_partitions:
        # FIX 3: Louvain seeded
        yearly_partitions[year] = community_louvain.best_partition(
            G, weight='weight', resolution=1.0, random_state=42)
stab_df = pd.DataFrame({'Year1': years[:-1], 'Year2': years[1:], 'Jaccard': jaccard_stability})
stab_df.to_csv(os.path.join(OUTPUT_DIR, 'temporal_community_stability.csv'), index=False)
# ============================================================================
# SAVE YEARLY NETWORK DESCRIPTORS (FOR TABLE 6)
# ============================================================================
print("\nSaving yearly network descriptors...")
yearly_stats = []
for yr, G in yearly_nets.items():
    largest_cc = max(nx.connected_components(G), key=len)
    sub = G.subgraph(largest_cc)
    path_len = nx.average_shortest_path_length(sub, weight='weight') if sub.number_of_nodes() > 1 else 0

    mod = community_louvain.modularity(yearly_partitions[yr], G, weight='weight')

    yearly_stats.append({
        'Year': int(yr),
        'Nodes': G.number_of_nodes(),
        'Edges': G.number_of_edges(),
        'Density': round(nx.density(G), 4),
        'Avg_Clustering': round(nx.average_clustering(G, weight='weight'), 4),
        'Avg_Path_Length': round(path_len, 4),
        'Modularity': round(mod, 4)
    })

pd.DataFrame(yearly_stats).to_csv(os.path.join(OUTPUT_DIR, 'yearly_network_descriptors.csv'), index=False)
print("Yearly descriptors saved.")
# ============================================================================
# SAVE COMMUNITY MEAN TRAJECTORIES (FOR SECTION 3.5)
# ============================================================================
print("\nSaving community mean trajectories...")

# 1. Create Firm_ID for df_raw (it was missing)
df_raw['Firm_ID'] = df_raw['Code'].astype(str) + "_" + df_raw['Company Common Name']

# 2. Calculate percentiles on the raw data
df_raw['esg_pct'] = df_raw.groupby('year')['ESG Score'].rank(pct=True)
df_raw['controv_pct'] = df_raw.groupby('year')['ESG Controversies Score'].rank(pct=True)

# 3. Merge with the main partition (the 5 communities)
comm_df = pd.DataFrame(list(partition.items()), columns=['Firm_ID', 'Community'])
df_raw_comm = df_raw.merge(comm_df, on='Firm_ID', how='inner')

# 4. Group by Community and Year
traj = df_raw_comm.groupby(['Community', 'year'])[['esg_pct', 'controv_pct']].mean().reset_index()
traj.columns = ['Community', 'Year', 'Mean_ESG_percentile', 'Mean_Controversy_percentile']

# 5. Save to CSV
traj.to_csv(os.path.join(OUTPUT_DIR, 'community_mean_trajectories.csv'), index=False)
print("Community mean trajectories saved.")

# --- CONFIGURATION ---
OUTPUT_DIR = r"C:\Users\Lenovo\Downloads\NetworkAnalysis\DOCDOC2\VALIDATION2_R1"

# ============================================================================
# GENERATE PLOTS FOR SECTION 3.5 (PUBLICATION QUALITY, NO SEABORN)
# ============================================================================
print("Generating publication-quality Figure 3...")

# 1. Setup the figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# 2. Define a beautiful, colorblind-friendly palette
colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3']

# 3. Plot ESG Trajectories (Left Panel)
for i, c in enumerate(sorted(traj['Community'].unique())):
    sub = traj[traj['Community'] == c]
    ax1.plot(sub['Year'], sub['Mean_ESG_percentile'], marker='o',
             markersize=8, linewidth=2.5, color=colors[i], label=f'Community {c}')

ax1.axhline(0.5, color='gray', linestyle=':', linewidth=2, alpha=0.7)
ax1.set_title('Mean ESG Percentile Trajectories', fontsize=16, fontweight='bold', pad=15)
ax1.set_xlabel('Year', fontsize=14)
ax1.set_ylabel('Mean ESG Percentile', fontsize=14)
ax1.set_ylim(0, 1)
ax1.set_xticks(range(2013, 2025, 2))
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# 4. Plot Controversy Trajectories (Right Panel)
for i, c in enumerate(sorted(traj['Community'].unique())):
    sub = traj[traj['Community'] == c]
    ax2.plot(sub['Year'], sub['Mean_Controversy_percentile'], marker='s',
             markersize=8, linewidth=2.5, linestyle='--', color=colors[i])

ax2.axhline(0.5, color='gray', linestyle=':', linewidth=2, alpha=0.7)
ax2.set_title('Mean Controversy Percentile Trajectories', fontsize=16, fontweight='bold', pad=15)
ax2.set_xlabel('Year', fontsize=14)
ax2.set_ylabel('Mean Controversy Percentile', fontsize=14)
ax2.set_ylim(0, 1)
ax2.set_xticks(range(2013, 2025, 2))
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

# 5. Add a shared legend below the plots
handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=5,
           bbox_to_anchor=(0.5, -0.05), fontsize=12, frameon=False)

# 6. Format and Save
plt.tight_layout()
plt.subplots_adjust(bottom=0.15)
save_path = os.path.join(OUTPUT_DIR, 'community_mean_trajectories_Figure3.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Figure 3 saved to: {save_path}")
# ============================================================================
# ============================================================================
# 8. GRANGER CAUSALITY (FDR corrected)
# ============================================================================
def granger_network_fdr(esg_wide, max_lag=2, alpha=0.05,
                        spearman_thresh=0.2, min_obs=None, fdr_method='fdr_bh'):
    firms = list(esg_wide.index)
    n = len(firms)
    if n < 2:
        raise ValueError("esg_wide must contain at least two firms.")
    demeaned = esg_wide.sub(esg_wide.mean(axis=1), axis=0).T
    if min_obs is None:
        min_obs = max(30, max_lag + 5)
    rho_mat, _ = spearmanr(demeaned, axis=0)
    if rho_mat.ndim == 1 or rho_mat.shape[0] != n:
        rho_mat = spearmanr(demeaned.T)[0]
    all_pvals = []
    series_orig = [demeaned.iloc[:, i].dropna().values for i in range(n)]
    series_diff = [np.diff(s) if len(s) >= 2 else np.array([]) for s in series_orig]
    def make_stationary(s_orig, s_diff):
        try:
            if len(s_orig) < 3:
                return s_diff
            p = adfuller(s_orig, autolag='AIC')[1]
            if p <= 0.05:
                return s_orig
            else:
                return s_diff
        except:
            return s_diff if len(s_diff) > 0 else s_orig
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if abs(rho_mat[i, j]) < spearman_thresh:
                continue
            x_raw = series_orig[i]
            y_raw = series_orig[j]
            x_diff = series_diff[i]
            y_diff = series_diff[j]
            x = make_stationary(x_raw, x_diff)
            y = make_stationary(y_raw, y_diff)
            L = min(len(x), len(y))
            if L <= 0:
                continue
            x = x[-L:]
            y = y[-L:]
            if len(x) < min_obs or len(y) < min_obs or len(x) <= max_lag:
                continue
            data = pd.DataFrame({'y': y, 'x': x}).dropna()
            if len(data) <= max_lag:
                continue
            try:
                test_res = grangercausalitytests(data[['y', 'x']], maxlag=max_lag, verbose=False)
                pvals = []
                for lag in range(1, max_lag + 1):
                    res = test_res.get(lag)
                    if res is None:
                        continue
                    p = res[0].get('ssr_ftest')[1]
                    pvals.append(p)
                if not pvals:
                    continue
                min_p = float(np.min(pvals))
                all_pvals.append((i, j, min_p))
            except:
                continue
    if not all_pvals:
        return nx.DiGraph(), []
    p_list = [t[2] for t in all_pvals]
    rejected, adj_pvals, _, _ = multipletests(p_list, alpha=alpha, method=fdr_method)
    G = nx.DiGraph()
    edge_data = []
    for (src_idx, tgt_idx, raw_p), keep, adj_p in zip(all_pvals, rejected, adj_pvals):
        src = firms[src_idx]
        tgt = firms[tgt_idx]
        edge_data.append({'Source': src, 'Target': tgt, 'raw_p_value': raw_p, 'adjusted_p_value': adj_p})
        if keep:
            G.add_edge(src, tgt, weight=-np.log10(max(adj_p, 1e-300)), raw_p=raw_p, adj_p=adj_p)
    return G, edge_data

G_causal_fdr, edges_fdr_df = granger_network_fdr(esg_wide, max_lag=2, alpha=0.05)
print(f"Granger edges (FDR): {G_causal_fdr.number_of_edges()}")
if G_causal_fdr.number_of_edges() > 0:
    edges_fdr_df = pd.DataFrame(edges_fdr_df)
    edges_fdr_df.to_csv(os.path.join(OUTPUT_DIR, 'granger_edges_fdr_corrected.csv'), index=False)

# ============================================================================
# 9. STATIC NETWORK VISUALISATION
# ============================================================================
forceatlas2 = ForceAtlas2(
    outboundAttractionDistribution=True,
    edgeWeightInfluence=1.0,
    jitterTolerance=1.0,
    barnesHutOptimize=True,
    barnesHutTheta=1.2,
    scalingRatio=2.0,
    strongGravityMode=False,
    gravity=1.0,
    verbose=False
)
pos_static = forceatlas2.forceatlas2_networkx_layout(G_static, pos=None, iterations=2000)
plt.figure(figsize=(16, 14))
node_colors = [partition[n] for n in G_static.nodes()]
nx.draw_networkx_nodes(G_static, pos_static, node_size=80, node_color=node_colors, cmap='tab10', alpha=0.9)
nx.draw_networkx_edges(G_static, pos_static, edge_color='lightgray', alpha=0.5, width=0.5)
unique_comms = sorted(set(partition.values()))
patches = [mpatches.Patch(color=plt.cm.tab10(i/10), label=f'Community {c}') for i, c in enumerate(unique_comms)]
plt.legend(handles=patches, loc='upper right', fontsize=8)
plt.title('ESG Similarity Network (TALK) - ForceAtlas2 Layout', fontsize=14)
plt.axis('off')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'network_communities_forceatlas2.png'), dpi=300)
plt.close()

# ============================================================================
# 10. YEARLY NETWORK GRID
# ============================================================================
cols = 4
rows = (len(years) + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(16, 12))
axes = axes.flatten()
for idx, year in enumerate(years):
    G = build_yearly_network(year)
    pos = forceatlas2.forceatlas2_networkx_layout(G, pos=None, iterations=1500)
    nx.draw_networkx_nodes(G, pos, ax=axes[idx], node_size=15, node_color='steelblue', alpha=0.7)
    nx.draw_networkx_edges(G, pos, ax=axes[idx], edge_color='gray', alpha=0.3, width=0.3)
    axes[idx].set_title(str(year), fontsize=10)
    axes[idx].axis('off')
for i in range(len(years), len(axes)):
    axes[i].axis('off')
plt.suptitle("Yearly ESG Similarity Networks (TALK) - ForceAtlas2", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'yearly_networks_forceatlas2.png'), dpi=150)
plt.close()

# ============================================================================
# 11. DYNAMIC DENSITY PLOT
# ============================================================================
densities = [nx.density(build_yearly_network(year)) for year in years]
plt.figure(figsize=(10, 5))
plt.plot(years, densities, marker='o', linestyle='-', color='steelblue')
plt.xlabel('Year')
plt.ylabel('Network Density')
plt.title('Evolution of ESG Similarity Network Density (TALK)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'dynamic_density_over_time.png'), dpi=150)
plt.close()

# ============================================================================
# 12. EXPORT TO GEPHI
# ============================================================================
G_static_comm = G_static.copy()
for n in G_static_comm.nodes():
    G_static_comm.nodes[n]['community'] = int(partition[n])
    G_static_comm.nodes[n]['sector'] = sector_map.get(n, 'Unknown')
nx.write_gexf(G_static_comm, os.path.join(OUTPUT_DIR, 'esg_static_communities.gexf'))

for year, G in yearly_nets.items():
    part = yearly_partitions[year]
    G_year = G.copy()
    for n in G_year.nodes():
        G_year.nodes[n]['community'] = int(part[n])
        G_year.nodes[n]['sector'] = sector_map.get(n, 'Unknown')
    nx.write_gexf(G_year, os.path.join(OUTPUT_DIR, f'esg_yearly_communities_{year}.gexf'))
print("GEXF files saved.")

# ============================================================================
# 13. TRANSITION ANALYSIS (aligned labels)
# ============================================================================
aligned_partitions = {}
aligned_partitions[years[0]] = yearly_partitions[years[0]]
for t in range(1, len(years)):
    prev = years[t - 1]
    curr = years[t]
    prev_part = aligned_partitions[prev]
    curr_part = yearly_partitions[curr]
    prev_labels = set(prev_part.values())
    curr_labels = set(curr_part.values())
    overlap = {}
    for pl in prev_labels:
        for cl in curr_labels:
            overlap[(pl, cl)] = sum(1 for f in firm_ids if prev_part[f] == pl and curr_part[f] == cl)
    used_curr = set()
    mapping = {}
    items = sorted(overlap.items(), key=lambda x: x[1], reverse=True)
    for (pl, cl), cnt in items:
        if pl not in mapping and cl not in used_curr:
            mapping[pl] = cl
            used_curr.add(cl)
    aligned_curr = {}
    reverse_map = {cl: pl for pl, cl in mapping.items()}
    for f in firm_ids:
        cl = curr_part[f]
        if cl in reverse_map:
            aligned_curr[f] = reverse_map[cl]
        else:
            aligned_curr[f] = max(prev_labels) + 1 + cl
    aligned_partitions[curr] = aligned_curr

stay_proportions = []
ari_values = []
for t in range(1, len(years)):
    prev = years[t - 1]
    curr = years[t]
    part1 = aligned_partitions[prev]
    part2 = aligned_partitions[curr]
    stay = sum(1 for f in firm_ids if part1[f] == part2[f])
    stay_proportions.append(stay / len(firm_ids))
    ari = adjusted_rand_score(list(yearly_partitions[prev].values()), list(yearly_partitions[curr].values()))
    ari_values.append(ari)

stay_df = pd.DataFrame({'Year1': years[:-1], 'Year2': years[1:], 'ProportionStaying': stay_proportions})
stay_df.to_csv(os.path.join(OUTPUT_DIR, 'community_stay_proportions_corrected.csv'), index=False)

ari_df = pd.DataFrame({'Year1': years[:-1], 'Year2': years[1:], 'AdjustedRandIndex': ari_values})
ari_df.to_csv(os.path.join(OUTPUT_DIR, 'community_ari_values.csv'), index=False)
# ============================================================================
# GENERATE FIGURE 4: STABILITY AND ARI TREND PLOT
# ============================================================================
print("\nGenerating Figure 4 (Stability and ARI Trend)...")

fig, ax1 = plt.subplots(figsize=(10, 5))

# Left Axis: Stay Proportion
color1 = 'steelblue'
ax1.set_xlabel('Year Transition', fontsize=12)
ax1.set_ylabel('Proportion of Firms Staying', color=color1, fontsize=12)
ax1.plot(years[1:], stay_proportions, 'o-', color=color1, linewidth=2, markersize=8, label='Stay Proportion')
ax1.tick_params(axis='y', labelcolor=color1)
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.spines['top'].set_visible(False)

# Right Axis: Adjusted Rand Index
ax2 = ax1.twinx()
color2 = 'darkorange'
ax2.set_ylabel('Adjusted Rand Index (ARI)', color=color2, fontsize=12)
ax2.plot(years[1:], ari_values, 's--', color=color2, linewidth=2, markersize=8, label='ARI')
ax2.tick_params(axis='y', labelcolor=color2)
ax2.spines['top'].set_visible(False)

# Formatting
plt.title('Community Stability and ARI Trend (2013–2024)', fontsize=14, fontweight='bold')
fig.tight_layout()

# Save
save_path = os.path.join(OUTPUT_DIR, 'stability_and_ari_trend.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Figure 4 saved to: {save_path}")
# ============================================================================
switch_count = {f: 0 for f in firm_ids}
for t in range(1, len(years)):
    prev = years[t - 1]
    curr = years[t]
    part1 = aligned_partitions[prev]
    part2 = aligned_partitions[curr]
    for f in firm_ids:
        if part1[f] != part2[f]:
            switch_count[f] += 1
switch_df = pd.DataFrame(list(switch_count.items()), columns=['Firm', 'NumSwitches']).sort_values('NumSwitches', ascending=False)
switch_df.to_csv(os.path.join(OUTPUT_DIR, 'firm_community_switches_corrected.csv'), index=False)

switch_sector = switch_df.merge(sector_map.rename('GICS_Sector').reset_index(), left_on='Firm', right_on='Firm_ID', how='left')
sector_summary = switch_sector.groupby('GICS_Sector').agg(
    NumFirms=('Firm', 'count'),
    MeanSwitches=('NumSwitches', 'mean'),
    MedianSwitches=('NumSwitches', 'median'),
    StdSwitches=('NumSwitches', 'std')
).reset_index().sort_values('MeanSwitches', ascending=False)
sector_summary.to_csv(os.path.join(OUTPUT_DIR, 'sector_community_stability.csv'), index=False)

node_labels = []
node_map = {}
for i, year in enumerate(years):
    part = aligned_partitions[year]
    comms = sorted(set(part.values()))
    for c in comms:
        label = f"{year}\nComm {c}"
        idx = len(node_labels)
        node_labels.append(label)
        node_map[(i, c)] = idx
sources, targets, values = [], [], []
for t in range(1, len(years)):
    part_t = aligned_partitions[years[t - 1]]
    part_t1 = aligned_partitions[years[t]]
    trans_count = defaultdict(int)
    for f in firm_ids:
        trans_count[(part_t[f], part_t1[f])] += 1
    for (c_t, c_t1), cnt in trans_count.items():
        sources.append(node_map[(t - 1, c_t)])
        targets.append(node_map[(t, c_t1)])
        values.append(cnt)
fig = go.Figure(data=[go.Sankey(node=dict(label=node_labels, pad=15, thickness=20),
                                link=dict(source=sources, target=targets, value=values))])
fig.update_layout(title="Firm transitions between communities (aligned labels)")
fig.write_html(os.path.join(OUTPUT_DIR, "community_alluvial_corrected.html"))

comm_stats = {}
for year in years:
    part = yearly_partitions[year]
    counts = list(part.values())
    unique, sizes = np.unique(counts, return_counts=True)
    comm_stats[year] = {'num_communities': len(unique), 'mean_size': np.mean(sizes), 'sizes': sizes}
comm_summary_df = pd.DataFrame([{'Year': y, 'num_communities': d['num_communities']} for y, d in comm_stats.items()])
comm_summary_df.to_csv(os.path.join(OUTPUT_DIR, 'community_count_and_sizes.csv'), index=False)

modularities = {year: community_louvain.modularity(yearly_partitions[year], yearly_nets[year], weight='weight') for year in years}
mod_df = pd.DataFrame(list(modularities.items()), columns=['Year', 'Modularity'])
mod_df.to_csv(os.path.join(OUTPUT_DIR, 'yearly_modularity.csv'), index=False)
# ============================================================================
# GENERATE PLOT: COMMUNITY COUNT & MODULARITY OVER TIME
# ============================================================================
print("\nGenerating Community Count & Modularity plot...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

# Left Panel: Number of Communities
ax1.plot(comm_summary_df['Year'], comm_summary_df['num_communities'], 'o-', color='teal', markersize=6)
ax1.set_title('Number of communities', fontsize=14)
ax1.set_xlabel('Year')
ax1.set_ylabel('Communities')

# Right Panel: Modularity
ax2.plot(mod_df['Year'], mod_df['Modularity'], 'o-', color='crimson', markersize=6)
ax2.set_title('Modularity', fontsize=14)
ax2.set_xlabel('Year')
ax2.set_ylabel('Modularity')

plt.tight_layout()
save_path = os.path.join(OUTPUT_DIR, 'community_count_modularity.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Plot saved to: {save_path}")
# ============================================================================
# 14. EXTERNAL VALIDATION SUITE
# ============================================================================
print("\n" + "=" * 80)
print("EXTERNAL VALIDATION SUITE: Multiple Outcomes + Robustness")
print("=" * 80)

def build_walk_network(year, k_neighbors=5):
    if year not in cont_wide.columns:
        return None
    scores = cont_wide[year].values.reshape(-1, 1)
    scaler = StandardScaler()
    scores_scaled = scaler.fit_transform(scores).flatten()
    dist = pdist(scores_scaled.reshape(-1, 1), metric='euclidean')
    sim = 1 / (1 + squareform(dist))
    G = nx.Graph()
    firms = cont_wide.index.tolist()
    G.add_nodes_from(firms)
    n_nodes = len(firms)
    for i in range(n_nodes):
        sim_row = sim[i]
        neigh = np.argsort(sim_row)[-k_neighbors-1:-1]
        for j in neigh:
            if i != j:
                G.add_edge(firms[i], firms[j], weight=sim[i, j])
    return G

if 'yearly_walk_nets' not in locals():
    yearly_walk_nets = {year: build_walk_network(year) for year in years if year in cont_wide.columns}
print(f"Built {len(yearly_walk_nets)} yearly WALK networks.")

panel_list = []
for year in yearly_walk_nets.keys():
    if year not in yearly_nets:
        continue
    G_talk = yearly_nets[year]
    G_walk = yearly_walk_nets[year]
    firms = list(set(G_talk.nodes()) & set(G_walk.nodes()))
    if len(firms) < 3:
        continue
    try:
        cent_talk = nx.eigenvector_centrality(G_talk.subgraph(firms), weight='weight', max_iter=1000)
        cent_walk = nx.eigenvector_centrality(G_walk.subgraph(firms), weight='weight', max_iter=1000)
    except:
        continue
    t_vals = np.array([cent_talk[f] for f in firms])
    w_vals = np.array([cent_walk[f] for f in firms])
    if t_vals.max() == t_vals.min() or w_vals.max() == w_vals.min():
        continue
    t_norm = (t_vals - t_vals.min()) / (t_vals.max() - t_vals.min())
    w_norm = (w_vals - w_vals.min()) / (w_vals.max() - w_vals.min())
    for i, f in enumerate(firms):
        panel_list.append({
            'Firm_ID': f,
            'Year': int(year),
            'Decoupling': abs(t_norm[i] - w_norm[i])
        })

panel_df = pd.DataFrame(panel_list)
panel_df = panel_df.drop_duplicates(subset=['Firm_ID', 'Year'])

mcap_long = size_wide_mcap.reset_index().melt(id_vars='Firm_ID', var_name='Year', value_name='MarketCap')
mcap_long['Year'] = mcap_long['Year'].astype(int)
panel_df = panel_df.merge(mcap_long, on=['Firm_ID', 'Year'], how='inner')
panel_df['Log_MarketCap'] = np.log(panel_df['MarketCap'] + 1)

equity_long = size_wide_equity.reset_index().melt(id_vars='Firm_ID', var_name='Year', value_name='Equity')
equity_long['Year'] = equity_long['Year'].astype(int)
panel_df = panel_df.merge(equity_long, on=['Firm_ID', 'Year'], how='left')
panel_df['Log_Equity'] = np.log(panel_df['Equity'] + 1)

comb_raw = df_raw[['Code', 'Company Common Name', 'year', 'ESG Combined Score']].copy()
comb_raw['Firm_ID'] = comb_raw['Code'].astype(str) + "_" + comb_raw['Company Common Name']
comb_wide = comb_raw.pivot(index='Firm_ID', columns='year', values='ESG Combined Score')
comb_wide = comb_wide.reindex(sorted(comb_wide.columns), axis=1).sort_index()
comb_wide = comb_wide.loc[comb_wide.index.intersection(panel_df['Firm_ID'].unique())]
comb_long = comb_wide.reset_index().melt(id_vars='Firm_ID', var_name='Year', value_name='Combined_Score')
comb_long['Year'] = comb_long['Year'].astype(int)
panel_df = panel_df.merge(comb_long, on=['Firm_ID', 'Year'], how='left')

panel_df = panel_df.sort_values(['Firm_ID', 'Year'])

# FIX 1: DV renamed to reflect market-cap growth (was Future_Market_Return)
panel_df['MarketCap_t1'] = panel_df.groupby('Firm_ID')['Log_MarketCap'].shift(-1)
panel_df['MarketCap_t2'] = panel_df.groupby('Firm_ID')['Log_MarketCap'].shift(-2)
panel_df['Future_MarketCap_Growth'] = (panel_df['MarketCap_t2'] - panel_df['Log_MarketCap']) / 2

panel_df['Combined_t1'] = panel_df.groupby('Firm_ID')['Combined_Score'].shift(-1)
panel_df['Combined_t2'] = panel_df.groupby('Firm_ID')['Combined_Score'].shift(-2)
panel_df['ESG_Penalty'] = panel_df[['Combined_t1', 'Combined_t2']].mean(axis=1) - panel_df['Combined_Score']

panel_df['Equity_t1'] = panel_df.groupby('Firm_ID')['Log_Equity'].shift(-1)
panel_df['Equity_t2'] = panel_df.groupby('Firm_ID')['Log_Equity'].shift(-2)
panel_df['Equity_Growth'] = (panel_df['Equity_t2'] - panel_df['Log_Equity']) / 2

panel_df['Past_Return_t1'] = panel_df.groupby('Firm_ID')['Log_MarketCap'].pct_change().shift(1)
panel_df['Past_Return_t2'] = panel_df.groupby('Firm_ID')['Log_MarketCap'].pct_change().shift(2)
panel_df['Past_Return_Avg'] = panel_df[['Past_Return_t1', 'Past_Return_t2']].mean(axis=1)

panel_df['Volatility'] = panel_df.groupby('Firm_ID')['Log_MarketCap'].rolling(3, min_periods=2).std().reset_index(0, drop=True)
panel_df['Volatility'] = panel_df.groupby('Firm_ID')['Volatility'].shift(1)

# FIX 1: dropna updated to new DV name
panel_df = panel_df.dropna(subset=['Future_MarketCap_Growth', 'ESG_Penalty', 'Equity_Growth', 'Decoupling'])
panel_df['Sector'] = panel_df['Firm_ID'].map(sector_map).fillna('Unknown')

print(f"Full panel: {panel_df.shape[0]} obs, {panel_df['Firm_ID'].nunique()} firms, {panel_df['Year'].nunique()} years.")

def run_panel_fe(data, dependent, exog_vars, label):
    panel_idx = data.set_index(['Firm_ID', 'Year'])
    model = PanelOLS(
        dependent=panel_idx[dependent],
        exog=panel_idx[exog_vars],
        entity_effects=True,
        time_effects=True,
        check_rank=False
    )
    res = model.fit(cov_type='clustered', cluster_entity=True)
    dec_coef = res.params.get('Decoupling', np.nan)
    dec_p = res.pvalues.get('Decoupling', np.nan)
    return {
        'label': label,
        'decoupling_coef': dec_coef,
        'p_value': dec_p,
        'n_obs': int(res.nobs),
        'r2_within': res.rsquared_within,
        'model': res
    }

# FIX 1: All three Market Return specs renamed to Market-Cap Growth
# FIX 4: ESG Penalty spec relabeled to reflect Combined Score overlap
specs = []
specs.append(run_panel_fe(panel_df, 'Future_MarketCap_Growth',
                          ['Decoupling', 'Log_MarketCap', 'Log_Equity'],
                          'Market-Cap Growth (Baseline)'))
specs.append(run_panel_fe(panel_df, 'Future_MarketCap_Growth',
                          ['Decoupling', 'Log_MarketCap', 'Log_Equity', 'Past_Return_Avg'],
                          'Market-Cap Growth (w/ Momentum)'))
specs.append(run_panel_fe(panel_df, 'Future_MarketCap_Growth',
                          ['Decoupling', 'Log_MarketCap', 'Log_Equity', 'Past_Return_Avg', 'Volatility'],
                          'Market-Cap Growth (w/ Momentum & Volatility)'))
specs.append(run_panel_fe(panel_df, 'ESG_Penalty',
                          ['Decoupling', 'Combined_Score', 'Log_MarketCap'],
                          'Change in ESG Combined Score'))
specs.append(run_panel_fe(panel_df, 'Equity_Growth',
                          ['Decoupling', 'Log_Equity', 'Log_MarketCap'],
                          'Equity Growth (Delta Log Equity)'))

# ============================================================================
# FIX 2: RESTRICTED-SUBSAMPLE DIAGNOSTIC (NEW BLOCK)
# Purpose: distinguish whether the volatility-induced loss of significance
# is driven by the sample reduction (555 -> 415) or by the volatility control
# ============================================================================
print("\n" + "=" * 80)
print("RESTRICTED-SUBSAMPLE DIAGNOSTIC (volatility sample)")
print("=" * 80)
vol_sample = panel_df.dropna(subset=['Volatility']).copy()
print(f"Volatility sample: {len(vol_sample)} obs, {vol_sample['Firm_ID'].nunique()} firms")

restricted_specs = []
restricted_specs.append(run_panel_fe(vol_sample, 'Future_MarketCap_Growth',
                                     ['Decoupling', 'Log_MarketCap', 'Log_Equity'],
                                     'Baseline (restricted to volatility sample)'))
restricted_specs.append(run_panel_fe(vol_sample, 'Future_MarketCap_Growth',
                                     ['Decoupling', 'Log_MarketCap', 'Log_Equity', 'Past_Return_Avg'],
                                     'Momentum (restricted to volatility sample)'))
restricted_specs.append(run_panel_fe(vol_sample, 'Future_MarketCap_Growth',
                                     ['Decoupling', 'Log_MarketCap', 'Log_Equity', 'Past_Return_Avg', 'Volatility'],
                                     'Momentum + Volatility (restricted)'))

restricted_df = pd.DataFrame([{
    'Specification': r['label'],
    'Decoupling_Coefficient': r['decoupling_coef'],
    'p_value': r['p_value'],
    'N_obs': r['n_obs'],
    'R2_within': r['r2_within']
} for r in restricted_specs])
restricted_df.to_csv(os.path.join(OUTPUT_DIR, 'validation_restricted_subsample.csv'), index=False)
print(restricted_df.round(4).to_string(index=False))
# ============================================================================
# END FIX 2
# ============================================================================

# Sector splits
sector_results = []
for sec in panel_df['Sector'].dropna().unique():
    sub = panel_df[panel_df['Sector'] == sec]
    if len(sub) >= 30:
        # FIX 1: DV renamed
        res = run_panel_fe(sub, 'Future_MarketCap_Growth',
                           ['Decoupling', 'Log_MarketCap', 'Log_Equity'],
                           f'Sector: {sec}')
        sector_results.append(res)

all_results = specs + sector_results

res_df = pd.DataFrame([{
    'Specification': r['label'],
    'Decoupling_Coefficient': r['decoupling_coef'],
    'p_value': r['p_value'],
    'N_obs': r['n_obs'],
    'R2_within': r['r2_within']
} for r in all_results])
res_df.to_csv(os.path.join(OUTPUT_DIR, 'validation_all_specifications.csv'), index=False)

print("\n" + "=" * 60)
print("SUMMARY OF ALL VALIDATION SPECIFICATIONS")
print("=" * 60)
print(res_df.round(4).to_string(index=False))

for r in all_results:
    label_clean = r['label'].replace(' ', '_').replace('/', '_').replace('(', '').replace(')', '')
    with open(os.path.join(OUTPUT_DIR, f'validation_{label_clean}.txt'), 'w') as f:
        f.write(str(r['model']))

print("\n" + "=" * 60)
print("DIAGNOSTIC: ESG Controversies Score Variance Components")
print("=" * 60)
cont_wide_sub = cont_wide.loc[panel_df['Firm_ID'].unique()]
within_std = cont_wide_sub.std(axis=1).mean()
between_std = cont_wide_sub.mean(axis=1).std()
total_std = cont_wide_sub.values.flatten().std()
print(f"Average within-firm std:      {within_std:.2f}")
print(f"Between-firm std:             {between_std:.2f}")
print(f"Total std:                    {total_std:.2f}")
prop_between = (between_std**2)/(total_std**2) if total_std > 0 else 0
print(f"Proportion of variance due to between-firm: {prop_between:.2%}")

# FIX 1: main result lookup uses new spec label
main = res_df[res_df['Specification'] == 'Market-Cap Growth (Baseline)'].iloc[0]
main_coef = main['Decoupling_Coefficient']
main_p = main['p_value']

if main_p < 0.05:
    if main_coef > 0:
        validation_status = "VALIDATED (positive) - market-cap growth higher for high-decoupling firms"
    else:
        validation_status = "VALIDATED (negative) - market-cap growth lower for high-decoupling firms"
else:
    validation_status = "NOT VALIDATED"

# FIX 1: robustness lookup uses new spec label
robust_specs = res_df[res_df['Specification'].str.startswith('Market-Cap Growth (w/')]
if len(robust_specs) > 0:
    robust_sig = (robust_specs['p_value'] < 0.05).all()
    robust_sign = (robust_specs['Decoupling_Coefficient'] > 0).all()
else:
    robust_sig = False
    robust_sign = False

print("\n" + "=" * 80)
print("FINAL SUMMARY STATISTICS")
print("=" * 80)
print(f"Number of firms:                         {len(firm_ids)}")
print(f"Number of years:                         {len(years)}")
print(f"Static network density:                  {density:.4f}")
print(f"Average clustering:                      {avg_clust:.4f}")
print(f"Transitivity:                            {trans:.4f}")
print(f"Maximum k-core:                          {max_kcore}")
print(f"Number of Louvain communities:           {len(set(partition.values()))}")
print(f"Modularity:                              {mod:.4f}")
print(f"Sectoral heterogeneity:                  p = {p_kw:.4f}")
print(f"Power-law exponent gamma:                {alpha:.2f}")
best_dist = comp_df.loc[comp_df['Model']=='SBM', 'Distance'].values[0] if 'SBM' in comp_df['Model'].values else np.nan
print(f"Best fitting model:                      SBM (distance = {best_dist:.4f})")
print(f"Mean temporal community stability:       {np.mean(jaccard_stability):.3f}")
print(f"Granger causal edges (FDR):              {G_causal_fdr.number_of_edges()}")

print("\nEXTERNAL VALIDATION SUMMARY:")
print(f"  Main outcome (market-cap growth) coefficient: {main_coef:.4f} (p={main_p:.4f})")
print(f"  Validation status:              {validation_status}")
if robust_sig:
    print("  Robustness:                     All robustness checks remain significant.")
else:
    print("  Robustness:                     Some robustness checks lose significance - interpret with caution.")
if robust_sign:
    print("  Direction:                      Consistently positive across specifications.")
else:
    print("  Direction:                      Not consistently positive - may be fragile.")

print(f"\nAll outputs saved to: {OUTPUT_DIR}")
# ============================================================================
# GENERATE FIGURE 7: SECTOR SWITCHES (BAR CHART & BOXPLOT)
# ============================================================================
import matplotlib.pyplot as plt
import pandas as pd
import os

print("\nGenerating Figure 7 plots (Bar Chart and Boxplot)...")

# --- 1. Load the data ---
sector_sw = pd.read_csv(os.path.join(OUTPUT_DIR, 'sector_community_stability.csv'))
sector_sw = sector_sw.sort_values('MeanSwitches', ascending=False)

# Prepare data for boxplot
switches = pd.read_csv(os.path.join(OUTPUT_DIR, 'firm_community_switches_corrected.csv'))
# Use df_raw which is already in memory to get sectors
df_raw['Firm_ID'] = df_raw['Code'].astype(str) + "_" + df_raw['Company Common Name']
sector_map = df_raw.groupby('Firm_ID')['GICS Sector Name'].first()
switches['Sector'] = switches['Firm'].map(sector_map)

# Sort sectors for the boxplot to match the bar chart
sectors_ordered = sector_sw['GICS_Sector'].tolist()
data_to_plot = [switches[switches['Sector'] == sec]['NumSwitches'].values for sec in sectors_ordered]

# ============================================================================
# PLOT 1: BAR CHART
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(sector_sw['GICS_Sector'], sector_sw['MeanSwitches'], color='#4C72B0', width=0.7)

# Add data labels
for bar in bars:
    height = bar.get_height()
    ax.annotate(f'{height:.1f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom', fontsize=10)

ax.set_title('Sector-level community stability', fontsize=14, fontweight='bold')
ax.set_ylabel('Mean switches', fontsize=12)
plt.xticks(rotation=45, ha='right', fontsize=11)
ax.set_ylim(0, max(sector_sw['MeanSwitches']) + 2)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
save_path_bar = os.path.join(OUTPUT_DIR, 'sector_switches_Figure7_bar.png')
plt.savefig(save_path_bar, dpi=300, bbox_inches='tight')
plt.close()
print(f"Bar chart saved to: {save_path_bar}")

# ============================================================================
# PLOT 2: BOXPLOT
# ============================================================================
fig, ax = plt.subplots(figsize=(12, 6))
bp = ax.boxplot(data_to_plot, patch_artist=True,
                medianprops=dict(color='darkorange', linewidth=2))

for patch in bp['boxes']:
    patch.set_facecolor('lightsteelblue')
    patch.set_edgecolor('black')

ax.set_title('Switch distribution by sector', fontsize=14, fontweight='bold')
ax.set_ylabel('Switches', fontsize=12)
ax.set_xticklabels(sectors_ordered, rotation=45, ha='right', fontsize=11)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
save_path_box = os.path.join(OUTPUT_DIR, 'sector_switches_Figure7_box.png')
plt.savefig(save_path_box, dpi=300, bbox_inches='tight')
plt.close()
print(f"Boxplot saved to: {save_path_box}")
# ============================================================================
