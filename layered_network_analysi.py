# ============================================================================
# MULTIPLEX LAYERED NETWORK ANALYSIS — REVISED (Option A)
# - All hyperparameters selected by bootstrap stability (independent of modularity)
# - Seeded Louvain, seeded QAP, add-one correction
# - Size-adjusted controversies in both main and unbalanced branches
# - Canonical statistics export as single source of truth
# ============================================================================
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.spatial.distance import pdist, squareform
from sklearn.linear_model import LinearRegression
from sklearn.metrics import adjusted_rand_score
import community as community_louvain
from scipy.stats import spearmanr, zscore
from scipy.cluster.hierarchy import linkage, fcluster
import os
import warnings
from collections import defaultdict
from fa2_modified import ForceAtlas2
from tslearn.metrics import dtw
from openpyxl.utils import get_column_letter

warnings.filterwarnings('ignore')
np.random.seed(42)

# ============================================================================
# 0. CONFIGURATION
# ============================================================================
CSV_PATH = r"D:\New Volume SH\Innovation and Network Analysis\NetworkAnalysis\esg_full_balanced.csv"
OUTPUT_DIR = r"D:\New Volume SH\Innovation and Network Analysis\NetworkAnalysis\DOCDOC2\Layered"
os.makedirs(OUTPUT_DIR, exist_ok=True)

ESG_COL          = 'ESG Score'
CONTROV_COL      = 'ESG Controversies Score'
EQUITY_COL       = 'Common Equity - Total'
SECTOR_COL       = 'GICS Sector Name'
CODE_COL         = 'Code'
COMPANY_NAME_COL = 'Company Common Name'
YEAR_COL         = 'year'

# Defaults (overwritten by bootstrap selection)
HALFLIFE          = 5.0
K_NEIGHBORS       = 5
DTW_RADIUS_PCT    = 0.10
MIN_YEARS         = 8
DO_SIZE_ADJUST    = True
RANDOM_SEED       = 42
QAP_PERMUTATIONS  = 1000

# Candidate grids
WARPING_CANDIDATES = [0.0, 0.05, 0.10, 0.15, 0.20]
HL_CANDIDATES      = [3.0, 5.0, 7.0, 10.0]
K_CANDIDATES       = [3, 5, 7, 10, 15]
N_BOOTSTRAP        = 100

# ============================================================================
# 1. DATA LOADING & PREPROCESSING
# ============================================================================
print("=" * 80)
print("LOADING AND PREPROCESSING DATA")
print("=" * 80)

df = pd.read_csv(CSV_PATH)
cols_needed = [CODE_COL, COMPANY_NAME_COL, SECTOR_COL, YEAR_COL, ESG_COL, CONTROV_COL]
if DO_SIZE_ADJUST and EQUITY_COL is not None:
    cols_needed.append(EQUITY_COL)
df = df[cols_needed].copy()
df = df.dropna(subset=[ESG_COL, CONTROV_COL])
df['Firm_ID'] = df[CODE_COL].astype(str) + "_" + df[COMPANY_NAME_COL]

# --- Size adjustment: residuals of controversy on log equity, by year ---
if DO_SIZE_ADJUST and EQUITY_COL in df.columns:
    print("Adjusting controversies for firm size (log equity residuals)...")
    df[EQUITY_COL] = pd.to_numeric(df[EQUITY_COL], errors='coerce')
    min_pos = df[EQUITY_COL][df[EQUITY_COL] > 0].min()
    if pd.isna(min_pos):
        min_pos = 1.0
    df[EQUITY_COL] = df[EQUITY_COL].apply(
        lambda x: x if (pd.notna(x) and x > 0) else min_pos * 0.01)
    df['log_equity'] = np.log(df[EQUITY_COL])
    df['controv_resid'] = np.nan
    for yr in df[YEAR_COL].unique():
        mask = (df[YEAR_COL] == yr)
        year_data = df.loc[mask, ['log_equity', CONTROV_COL]].dropna()
        if len(year_data) < 5:
            continue
        X = year_data['log_equity'].values.reshape(-1, 1)
        y = year_data[CONTROV_COL].values
        reg = LinearRegression().fit(X, y)
        df.loc[year_data.index, 'controv_resid'] = y - reg.predict(X)
    use_controv = 'controv_resid'
else:
    use_controv = CONTROV_COL

# Percentile ranks within year
df['esg_pct']     = df.groupby(YEAR_COL)[ESG_COL].rank(pct=True)
df['controv_pct'] = df.groupby(YEAR_COL)[use_controv].rank(pct=True)

# Pivot to wide
esg_wide     = df.pivot(index='Firm_ID', columns=YEAR_COL, values='esg_pct')
controv_wide = df.pivot(index='Firm_ID', columns=YEAR_COL, values='controv_pct')

esg_wide     = esg_wide.dropna(thresh=MIN_YEARS)
controv_wide = controv_wide.dropna(thresh=MIN_YEARS)
common_ids   = esg_wide.index.intersection(controv_wide.index)
esg_wide     = esg_wide.loc[common_ids]
controv_wide = controv_wide.loc[common_ids]
n_interp_esg = int(esg_wide.isna().sum().sum())
n_interp_cont = int(controv_wide.isna().sum().sum())
print(f"Interpolated cells in main sample -> ESG: {n_interp_esg}, Controversy: {n_interp_cont}")
esg_wide     = esg_wide.interpolate(axis=1, limit_direction='both')
controv_wide = controv_wide.interpolate(axis=1, limit_direction='both')
years_all    = sorted(esg_wide.columns)
esg_wide     = esg_wide.reindex(columns=years_all)
controv_wide = controv_wide.reindex(columns=years_all)

firm_ids   = esg_wide.index.tolist()
n_firms    = len(firm_ids)
sector_map = df.groupby('Firm_ID')[SECTOR_COL].first()
print(f"Cleaned data: {n_firms} firms, {len(years_all)} years "
      f"({years_all[0]}–{years_all[-1]})")

# ============================================================================
# 2. HELPER FUNCTIONS
# ============================================================================
def build_decayed_controv(controv_wide, years_all, halflife):
    years_int = np.array([int(y) for y in years_all])
    ages = years_int.max() - years_int
    decay_weights = np.exp(-np.log(2) * ages / halflife)
    return controv_wide.mul(decay_weights, axis=1)

def dtw_distance_matrix(trajectories, radius_pct=0.0):
    n = len(trajectories)
    T = trajectories[0].shape[0]
    radius = int(np.ceil(radius_pct * T)) if radius_pct > 0 else None
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            if radius is not None:
                d = dtw(trajectories[i], trajectories[j],
                        global_constraint="sakoe_chiba",
                        sakoe_chiba_radius=radius)
            else:
                d = dtw(trajectories[i], trajectories[j])
            dist[i, j] = d
            dist[j, i] = d
    return 1.0 / (1.0 + dist)

def build_knn_graph(sim, firm_ids, k):
    n = len(firm_ids)
    neighbors = {}
    for i in range(n):
        order = np.argsort(sim[i])[::-1]
        top = []
        for idx in order:
            if idx != i:
                top.append(idx)
            if len(top) == k:
                break
        neighbors[i] = set(top)
    G = nx.Graph()
    G.add_nodes_from(firm_ids)
    for i in range(n):
        for j in neighbors[i]:
            if i in neighbors[j]:
                G.add_edge(firm_ids[i], firm_ids[j], weight=float(sim[i, j]))
    return G

def lou_partition(G, seed=RANDOM_SEED):
    return community_louvain.best_partition(
        G, weight='weight', resolution=1.0, random_state=seed)

# ============================================================================
# 2b. HYPERPARAMETER SELECTION VIA BOOTSTRAP STABILITY
# ============================================================================
print("\n" + "=" * 80)
print("HYPERPARAMETER SELECTION (bootstrap stability, independent of modularity)")
print("=" * 80)

def bootstrap_stability(esg_wide, controv_wide, years_all, firm_ids,
                        window, halflife, k, n_bootstrap=N_BOOTSTRAP,
                        seed=RANDOM_SEED):
    years_int = np.array([int(y) for y in years_all])
    ages = years_int.max() - years_int
    decay_w = np.exp(-np.log(2) * ages / halflife)
    controv_d = controv_wide.mul(decay_w, axis=1)

    trajs_e = [esg_wide.loc[f].values.reshape(-1, 1) for f in firm_ids]
    trajs_c = [controv_d.loc[f].values.reshape(-1, 1) for f in firm_ids]

    sim_e = dtw_distance_matrix(trajs_e, radius_pct=window)
    sim_c = dtw_distance_matrix(trajs_c, radius_pct=window)
    G_e = build_knn_graph(sim_e, firm_ids, k)
    G_c = build_knn_graph(sim_c, firm_ids, k)

    part_e = lou_partition(G_e, seed)
    part_c = lou_partition(G_c, seed)

    rng = np.random.default_rng(seed)
    ari_list = []
    for _ in range(n_bootstrap):
        idx = rng.choice(len(firm_ids), size=len(firm_ids), replace=True)
        boot = [firm_ids[i] for i in idx]
        G_e_b = G_e.subgraph(boot).copy()
        G_c_b = G_c.subgraph(boot).copy()
        p_e_b = lou_partition(G_e_b, int(rng.integers(0, 2**31)))
        p_c_b = lou_partition(G_c_b, int(rng.integers(0, 2**31)))
        a_e = adjusted_rand_score([part_e[f] for f in boot],
                                  [p_e_b[f] for f in boot])
        a_c = adjusted_rand_score([part_c[f] for f in boot],
                                  [p_c_b[f] for f in boot])
        ari_list.append((a_e + a_c) / 2)
    return float(np.mean(ari_list)), float(np.std(ari_list))

# --- Round 1: DTW warping window ---
print("\n[Round 1] DTW warping window (halflife=5, k=5 fixed)")
window_results = []
for w in WARPING_CANDIDATES:
    m, s = bootstrap_stability(esg_wide, controv_wide, years_all, firm_ids,
                               window=w, halflife=5.0, k=5,
                               n_bootstrap=N_BOOTSTRAP, seed=RANDOM_SEED)
    window_results.append({'window': w, 'mean_ARI': m, 'std_ARI': s})
    print(f"  w={w:.2f}: mean ARI = {m:.4f} (±{s:.4f})")
window_df = pd.DataFrame(window_results)
window_df.to_csv(os.path.join(OUTPUT_DIR, 'selection_dtw_window.csv'), index=False)
DTW_RADIUS_PCT = float(window_df.loc[window_df['mean_ARI'].idxmax(), 'window'])
print(f"  --> Selected window = {DTW_RADIUS_PCT}")

# --- Round 2: Half-life ---
print("\n[Round 2] Controversy half-life (window fixed, k=5 fixed)")
hl_results = []
for hl in HL_CANDIDATES:
    m, s = bootstrap_stability(esg_wide, controv_wide, years_all, firm_ids,
                               window=DTW_RADIUS_PCT, halflife=hl, k=5,
                               n_bootstrap=N_BOOTSTRAP, seed=RANDOM_SEED)
    hl_results.append({'halflife': hl, 'mean_ARI': m, 'std_ARI': s})
    print(f"  hl={hl:.1f}: mean ARI = {m:.4f} (±{s:.4f})")
hl_df = pd.DataFrame(hl_results)
hl_df.to_csv(os.path.join(OUTPUT_DIR, 'selection_halflife.csv'), index=False)
HALFLIFE = float(hl_df.loc[hl_df['mean_ARI'].idxmax(), 'halflife'])
print(f"  --> Selected half-life = {HALFLIFE}")

# --- Round 3: k neighbours ---
print("\n[Round 3] k neighbours (window and halflife fixed)")
k_results = []
for k in K_CANDIDATES:
    m, s = bootstrap_stability(esg_wide, controv_wide, years_all, firm_ids,
                               window=DTW_RADIUS_PCT, halflife=HALFLIFE, k=k,
                               n_bootstrap=N_BOOTSTRAP, seed=RANDOM_SEED)
    k_results.append({'k': k, 'mean_ARI': m, 'std_ARI': s})
    print(f"  k={k}: mean ARI = {m:.4f} (±{s:.4f})")
k_df = pd.DataFrame(k_results)
k_df.to_csv(os.path.join(OUTPUT_DIR, 'selection_k.csv'), index=False)

# --- Tie-break rule: prefer conventional k=5 if within 0.005 of best ---
best_k     = int(k_df.loc[k_df['mean_ARI'].idxmax(), 'k'])
best_score = float(k_df['mean_ARI'].max())
k5_row     = k_df[k_df['k'] == 5]
if len(k5_row) > 0 and abs(best_score - float(k5_row['mean_ARI'].iloc[0])) < 0.005:
    K_NEIGHBORS = 5
    tie_break_note = (f"best k={best_k}, "
                      f"Δ={best_score - float(k5_row['mean_ARI'].iloc[0]):.4f} < 0.005 "
                      f"→ conventional k=5 retained")
else:
    K_NEIGHBORS = best_k
    tie_break_note = f"k={best_k} selected by bootstrap stability"
print(f"  --> Selected k = {K_NEIGHBORS} ({tie_break_note})")

print(f"\n>>> FINAL SELECTION: window={DTW_RADIUS_PCT}, "
      f"halflife={HALFLIFE}, k={K_NEIGHBORS}")

pd.DataFrame({
    'Parameter': ['DTW_warping_window', 'Halflife', 'K_neighbors'],
    'Selected_value': [DTW_RADIUS_PCT, HALFLIFE, K_NEIGHBORS],
    'Selection_criterion': ['bootstrap_stability_ARI'] * 3,
    'Independent_of_modularity': ['Yes'] * 3,
    'N_bootstrap': [N_BOOTSTRAP] * 3,
    'Seed': [RANDOM_SEED] * 3
}).to_csv(os.path.join(OUTPUT_DIR, 'selection_summary.csv'), index=False)

# Rebuild controv_decayed with selected half-life
controv_decayed = build_decayed_controv(controv_wide, years_all, HALFLIFE)

# ============================================================================
# 3. BUILD THE TWO LAYERS
# ============================================================================
print("\n" + "=" * 80)
print("BUILDING LAYERS")
print("=" * 80)

esg_trajs     = [esg_wide.loc[fid].values.reshape(-1, 1) for fid in firm_ids]
controv_trajs = [controv_decayed.loc[fid].values.reshape(-1, 1) for fid in firm_ids]

print("Computing DTW for ESG layer...")
sim_esg = dtw_distance_matrix(esg_trajs, radius_pct=DTW_RADIUS_PCT)
print("Computing DTW for Controversy layer...")
sim_controv = dtw_distance_matrix(controv_trajs, radius_pct=DTW_RADIUS_PCT)

print("Constructing k-NN graphs...")
G_esg     = build_knn_graph(sim_esg, firm_ids, K_NEIGHBORS)
G_controv = build_knn_graph(sim_controv, firm_ids, K_NEIGHBORS)
print(f"ESG layer:     {G_esg.number_of_nodes()} nodes, {G_esg.number_of_edges()} edges")
print(f"Controv layer: {G_controv.number_of_nodes()} nodes, {G_controv.number_of_edges()} edges")

# ============================================================================
# 4. OVERLAP ANALYSIS (QAP, Spearman)
# ============================================================================
print("\n" + "=" * 80)
print("LAYER OVERLAP ANALYSIS")
print("=" * 80)

deg_esg       = dict(G_esg.degree())
deg_controv   = dict(G_controv.degree())
deg_esg_vals  = np.array([deg_esg[f] for f in firm_ids])
deg_controv_vals = np.array([deg_controv[f] for f in firm_ids])

edges_esg_set     = set(frozenset((u, v)) for u, v in G_esg.edges())
edges_controv_set = set(frozenset((u, v)) for u, v in G_controv.edges())
union_edges       = edges_esg_set | edges_controv_set
intersection_edges = edges_esg_set & edges_controv_set
jaccard_edges     = len(intersection_edges) / len(union_edges) if union_edges else 0
print(f"Edge overlap Jaccard: {jaccard_edges:.4f}")

print("  Running QAP permutation test...")
A_esg  = nx.to_numpy_array(G_esg)
A_cont = nx.to_numpy_array(G_controv)
observed_overlap = jaccard_edges
rng = np.random.default_rng(RANDOM_SEED)
n_perm = QAP_PERMUTATIONS
perm_overlaps = []
for _ in range(n_perm):
    idx = rng.permutation(A_esg.shape[0])
    A_perm = A_esg[idx][:, idx]
    inter = np.sum((A_perm > 0) & (A_cont > 0))
    uni = np.sum((A_perm > 0) | (A_cont > 0))
    perm_overlaps.append(inter / uni if uni > 0 else 0)
perm_overlaps = np.array(perm_overlaps)
p_qap = (np.sum(perm_overlaps >= observed_overlap) + 1) / (n_perm + 1)
print(f"  QAP p-value = {p_qap:.4f}")

rho_degree, p_rho = spearmanr(deg_esg_vals, deg_controv_vals)
print(f"  Spearman degree correlation: rho = {rho_degree:.4f}, p = {p_rho:.4f}")

pd.DataFrame({
    'Metric': ['Jaccard_overlap', 'Spearman_rho', 'Spearman_p', 'QAP_p',
               'edges_intersection', 'edges_union',
               'edges_ESG_layer', 'edges_Controv_layer'],
    'Value': [jaccard_edges, rho_degree, p_rho, p_qap,
              len(intersection_edges), len(union_edges),
              G_esg.number_of_edges(), G_controv.number_of_edges()]
}).to_csv(os.path.join(OUTPUT_DIR, 'layered_statistics.csv'), index=False)

plt.figure(figsize=(7, 6))
plt.scatter(deg_esg_vals, deg_controv_vals, alpha=0.6, edgecolors='k', linewidth=0.3)
plt.xlabel('Degree in ESG layer'); plt.ylabel('Degree in Controversy layer')
plt.title(f'Layer degree correlation (rho = {rho_degree:.3f}, p = {p_rho:.3f})')
plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'multiplex_degree_scatter.png'), dpi=150); plt.close()

# ============================================================================
# 5. LAYER SPECIALIST FIRMS
# ============================================================================
print("\nIdentifying layer specialists...")
deg_esg_z     = zscore(deg_esg_vals)
deg_controv_z = zscore(deg_controv_vals)
diff_z = deg_esg_z - deg_controv_z
specialist_df = pd.DataFrame({'Firm': firm_ids,
                              'deg_ESG_z': deg_esg_z,
                              'deg_Controv_z': deg_controv_z,
                              'diff_z': diff_z})
specialist_df.nlargest(10, 'diff_z').to_csv(
    os.path.join(OUTPUT_DIR, 'esg_specialists.csv'), index=False)
specialist_df.nsmallest(10, 'diff_z').to_csv(
    os.path.join(OUTPUT_DIR, 'controv_specialists.csv'), index=False)

# ============================================================================
# 6. MULTIPLEX PARTICIPATION COEFFICIENT
# ============================================================================
print("\nMultiplex participation coefficient...")
K_i = deg_esg_vals + deg_controv_vals
with np.errstate(divide='ignore', invalid='ignore'):
    p_i = 1 - ((deg_esg_vals / K_i)**2 + (deg_controv_vals / K_i)**2)
p_i[K_i == 0] = 0
pd.DataFrame({'Firm': firm_ids, 'P_i': p_i}).to_csv(
    os.path.join(OUTPUT_DIR, 'multiplex_participation.csv'), index=False)
print(f"Mean participation: {np.mean(p_i):.3f}")
print(f"Participation P_i stats -> min: {np.min(p_i):.4f}, min_nonzero: {np.min(p_i[p_i > 0]):.4f}, "
      f"median: {np.median(p_i):.4f}, mean: {np.mean(p_i):.4f}, max: {np.max(p_i):.4f}, "
      f"n_zero: {int(np.sum(p_i == 0))}")

plt.figure(figsize=(6, 4))
plt.hist(p_i, bins=30, color='teal', edgecolor='black')
plt.xlabel('Participation coefficient'); plt.ylabel('Firms')
plt.title('Multiplex participation distribution')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'multiplex_participation_hist.png'), dpi=150); plt.close()

# ============================================================================
# 7. COMMUNITY DETECTION
# ============================================================================
print("\nLouvain on layers...")
part_esg     = lou_partition(G_esg)
part_controv = lou_partition(G_controv)
ari_layers = adjusted_rand_score(list(part_esg.values()), list(part_controv.values()))
print(f"ARI layers: {ari_layers:.4f}")

print("Multiplex consensus...")
co_class = np.zeros((n_firms, n_firms))
for i in range(n_firms):
    for j in range(i+1, n_firms):
        same = 0
        if part_esg[firm_ids[i]] == part_esg[firm_ids[j]]:
            same += 1
        if part_controv[firm_ids[i]] == part_controv[firm_ids[j]]:
            same += 1
        co_class[i, j] = same
        co_class[j, i] = same
co_class_norm = co_class / 2.0
dist_cons = 1 - co_class_norm
np.fill_diagonal(dist_cons, 0)
link_mat = linkage(dist_cons[np.triu_indices(n_firms, k=1)], method='average')
consensus_labels = fcluster(link_mat, t=0.5, criterion='distance')
multiplex_communities = {firm_ids[i]: int(consensus_labels[i]) for i in range(n_firms)}
pd.DataFrame(multiplex_communities.items(),
             columns=['Firm','MultiplexCommunity']).to_csv(
    os.path.join(OUTPUT_DIR, 'multiplex_communities.csv'), index=False)

# ============================================================================
# 8. COMMUNITY CHARACTERIZATION
# ============================================================================
print("Community characterization...")
comm_char = []
for comm in sorted(set(multiplex_communities.values())):
    members = [f for f in firm_ids if multiplex_communities[f] == comm]
    n_mem = len(members)
    sects = sector_map.loc[members].value_counts(normalize=True).to_dict()
    dom_sect = max(sects, key=sects.get, default='Unknown')
    mean_esg = esg_wide.loc[members].mean(axis=1).mean()
    mean_controv = controv_wide.loc[members].mean(axis=1).mean()
    top_esg = sorted(members, key=lambda f: deg_esg.get(f, 0), reverse=True)[:3]
    top_controv = sorted(members, key=lambda f: deg_controv.get(f, 0), reverse=True)[:3]
    comm_char.append({'Community': comm, 'Size': n_mem,
                      'Dominant_Sector': dom_sect,
                      'Sector_Distribution': sects,
                      'Mean_ESG': mean_esg, 'Mean_Controv': mean_controv,
                      'Top_ESG_central': top_esg,
                      'Top_Controv_central': top_controv})
pd.DataFrame(comm_char).to_csv(
    os.path.join(OUTPUT_DIR, 'multiplex_community_characterization.csv'), index=False)

# ============================================================================
# 9. EDGE-TYPE ANALYSIS
# ============================================================================
print("Edge-type analysis...")
edge_types = []
for u, v in G_esg.edges():
    both = G_controv.has_edge(u, v)
    edge_types.append(('Both' if both else 'ESG-only', u, v))
for u, v in G_controv.edges():
    if not G_esg.has_edge(u, v):
        edge_types.append(('Controv-only', u, v))

intra = defaultdict(int)
inter = defaultdict(int)
for etype, u, v in edge_types:
    cu = multiplex_communities[u]
    cv = multiplex_communities[v]
    if cu == cv:
        intra[etype] += 1
    else:
        inter[etype] += 1

edge_type_df = pd.DataFrame({
    'Edge_Type': ['ESG-only', 'Controv-only', 'Both'],
    'Intra_Community': [intra.get('ESG-only', 0), intra.get('Controv-only', 0), intra.get('Both', 0)],
    'Inter_Community': [inter.get('ESG-only', 0), inter.get('Controv-only', 0), inter.get('Both', 0)]
})
edge_type_df['Total'] = edge_type_df['Intra_Community'] + edge_type_df['Inter_Community']
edge_type_df.to_csv(os.path.join(OUTPUT_DIR, 'edge_type_analysis.csv'), index=False)
print(edge_type_df.to_string(index=False))

# ============================================================================
# 10. MULTIPLEX SUPRA-CENTRALITY
# ============================================================================
print("Computing supra-eigenvector centralities...")
n = n_firms
supra = np.zeros((2*n, 2*n))
for u, v in G_esg.edges():
    i = firm_ids.index(u); j = firm_ids.index(v)
    supra[i, j] = supra[j, i] = 1
for u, v in G_controv.edges():
    i = firm_ids.index(u); j = firm_ids.index(v)
    supra[n+i, n+j] = supra[n+j, n+i] = 1
for i in range(n):
    supra[i, n+i] = supra[n+i, i] = 1

eigvals, eigvecs = np.linalg.eigh(supra)
idx = np.argmax(eigvals)
supra_centrality = np.abs(eigvecs[:, idx])
centrality_esg_layer = supra_centrality[:n]
centrality_controv_layer = supra_centrality[n:]
multiplex_total = centrality_esg_layer + centrality_controv_layer

supra_df = pd.DataFrame({'Firm': firm_ids,
                         'supra_ESG': centrality_esg_layer,
                         'supra_Controv': centrality_controv_layer,
                         'supra_total': multiplex_total})
supra_df.to_csv(os.path.join(OUTPUT_DIR, 'multiplex_supra_centrality.csv'), index=False)
print("Top 5 by total supra-centrality:")
print(supra_df.nlargest(5, 'supra_total')[['Firm','supra_total']].to_string(index=False))

# ============================================================================
# 11. SENSITIVITY GRID (all three dimensions)
# ============================================================================
print("\n" + "=" * 80)
print("SENSITIVITY GRID")
print("=" * 80)

robust_rows = []

for k_test in K_CANDIDATES:
    trajs_e = [esg_wide.loc[f].values.reshape(-1, 1) for f in firm_ids]
    trajs_c = [controv_decayed.loc[f].values.reshape(-1, 1) for f in firm_ids]
    sim_e = dtw_distance_matrix(trajs_e, radius_pct=DTW_RADIUS_PCT)
    sim_c = dtw_distance_matrix(trajs_c, radius_pct=DTW_RADIUS_PCT)
    G_e = build_knn_graph(sim_e, firm_ids, k_test)
    G_c = build_knn_graph(sim_c, firm_ids, k_test)
    e_e = set(frozenset(x) for x in G_e.edges())
    e_c = set(frozenset(x) for x in G_c.edges())
    jac = len(e_e & e_c) / len(e_e | e_c) if e_e | e_c else 0
    p1 = lou_partition(G_e)
    p2 = lou_partition(G_c)
    ari_val = adjusted_rand_score(list(p1.values()), list(p2.values()))
    robust_rows.append({'dimension': 'k', 'value': k_test, 'Jaccard': jac,
                        'ARI': ari_val, 'is_baseline': k_test == K_NEIGHBORS})
    print(f"  k={k_test}: Jaccard={jac:.4f}, ARI={ari_val:.4f}")

for hl_test in HL_CANDIDATES:
    controv_d = build_decayed_controv(controv_wide, years_all, hl_test)
    trajs_e = [esg_wide.loc[f].values.reshape(-1, 1) for f in firm_ids]
    trajs_c = [controv_d.loc[f].values.reshape(-1, 1) for f in firm_ids]
    sim_e = dtw_distance_matrix(trajs_e, radius_pct=DTW_RADIUS_PCT)
    sim_c = dtw_distance_matrix(trajs_c, radius_pct=DTW_RADIUS_PCT)
    G_e = build_knn_graph(sim_e, firm_ids, K_NEIGHBORS)
    G_c = build_knn_graph(sim_c, firm_ids, K_NEIGHBORS)
    e_e = set(frozenset(x) for x in G_e.edges())
    e_c = set(frozenset(x) for x in G_c.edges())
    jac = len(e_e & e_c) / len(e_e | e_c) if e_e | e_c else 0
    p1 = lou_partition(G_e)
    p2 = lou_partition(G_c)
    ari_val = adjusted_rand_score(list(p1.values()), list(p2.values()))
    robust_rows.append({'dimension': 'halflife', 'value': hl_test, 'Jaccard': jac,
                        'ARI': ari_val, 'is_baseline': hl_test == HALFLIFE})
    print(f"  hl={hl_test}: Jaccard={jac:.4f}, ARI={ari_val:.4f}")

for w_test in WARPING_CANDIDATES:
    trajs_e = [esg_wide.loc[f].values.reshape(-1, 1) for f in firm_ids]
    trajs_c = [controv_decayed.loc[f].values.reshape(-1, 1) for f in firm_ids]
    sim_e = dtw_distance_matrix(trajs_e, radius_pct=w_test)
    sim_c = dtw_distance_matrix(trajs_c, radius_pct=w_test)
    G_e = build_knn_graph(sim_e, firm_ids, K_NEIGHBORS)
    G_c = build_knn_graph(sim_c, firm_ids, K_NEIGHBORS)
    e_e = set(frozenset(x) for x in G_e.edges())
    e_c = set(frozenset(x) for x in G_c.edges())
    jac = len(e_e & e_c) / len(e_e | e_c) if e_e | e_c else 0
    p1 = lou_partition(G_e)
    p2 = lou_partition(G_c)
    ari_val = adjusted_rand_score(list(p1.values()), list(p2.values()))
    robust_rows.append({'dimension': 'warping', 'value': w_test, 'Jaccard': jac,
                        'ARI': ari_val, 'is_baseline': w_test == DTW_RADIUS_PCT})
    print(f"  warping={w_test}: Jaccard={jac:.4f}, ARI={ari_val:.4f}")

robust_df = pd.DataFrame(robust_rows)
robust_df.to_csv(os.path.join(OUTPUT_DIR, 'layered_sensitivity_full.csv'), index=False)

# ============================================================================
# 12. VISUALIZATION (multiplex consensus)
# ============================================================================
print("\nVisualizing multiplex consensus network...")
G_multiplex = nx.Graph()
G_multiplex.add_nodes_from(firm_ids)
for u, v, w in G_esg.edges(data='weight'):
    G_multiplex.add_edge(u, v, weight=w)
for u, v, w in G_controv.edges(data='weight'):
    if G_multiplex.has_edge(u, v):
        G_multiplex[u][v]['weight'] += w
    else:
        G_multiplex.add_edge(u, v, weight=w)

forceatlas2 = ForceAtlas2(
    outboundAttractionDistribution=True, edgeWeightInfluence=1.0,
    jitterTolerance=1.0, barnesHutOptimize=True, barnesHutTheta=1.2,
    scalingRatio=2.0, strongGravityMode=False, gravity=1.0, verbose=False)
pos_multiplex = forceatlas2.forceatlas2_networkx_layout(
    G_multiplex, pos=None, iterations=2000)

plt.figure(figsize=(16, 14))
node_colors = [multiplex_communities[n] for n in G_multiplex.nodes()]
nx.draw_networkx_nodes(G_multiplex, pos_multiplex, node_size=80,
                       node_color=node_colors, cmap='tab10', alpha=0.9)
nx.draw_networkx_edges(G_multiplex, pos_multiplex, edge_color='lightgray',
                       alpha=0.5, width=0.5)
unique_comms = sorted(set(multiplex_communities.values()))
patches = [mpatches.Patch(color=plt.cm.tab10(i/10), label=f'Multiplex C{c}')
           for i, c in enumerate(unique_comms)]
plt.legend(handles=patches, loc='upper right', fontsize=8)
plt.title('Multiplex Consensus Communities (ForceAtlas2)')
plt.axis('off'); plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'multiplex_communities_forceatlas2.png'),
            dpi=300); plt.close()

# ============================================================================
# 13. DYNAMIC YEARLY LAYER OVERLAP
# ============================================================================
print("\nDynamic layer overlap (per year)...")
yearly_jaccard = []
for yr in years_all:
    esg_vals = esg_wide[yr].values.reshape(-1, 1)
    controv_vals = controv_wide[yr].values.reshape(-1, 1)
    dist_esg = pdist(esg_vals, metric='euclidean')
    sim_esg_yr = 1 / (1 + squareform(dist_esg))
    G_esg_yr = build_knn_graph(sim_esg_yr, firm_ids, K_NEIGHBORS)
    dist_controv = pdist(controv_vals, metric='euclidean')
    sim_controv_yr = 1 / (1 + squareform(dist_controv))
    G_controv_yr = build_knn_graph(sim_controv_yr, firm_ids, K_NEIGHBORS)
    edges_esg = set(frozenset(e) for e in G_esg_yr.edges())
    edges_controv = set(frozenset(e) for e in G_controv_yr.edges())
    u_edges = edges_esg | edges_controv
    i_edges = edges_esg & edges_controv
    jacc = len(i_edges) / len(u_edges) if u_edges else 0
    yearly_jaccard.append(jacc)
    print(f"  {int(yr)}: Jaccard={jacc:.4f}")

pd.DataFrame({'Year': [int(y) for y in years_all],
              'Jaccard_overlap': yearly_jaccard}).to_csv(
    os.path.join(OUTPUT_DIR, 'yearly_layer_overlap.csv'), index=False)

plt.figure(figsize=(8, 4))
plt.plot(years_all, yearly_jaccard, 'o-', color='crimson', markersize=6)
plt.ylim(0, max(0.2, max(yearly_jaccard) * 1.1))
plt.xlabel('Year'); plt.ylabel('Jaccard Edge Overlap (ESG vs. Controv)')
plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'yearly_layer_overlap.png'), dpi=150); plt.close()
# ============================================================================
# 13b. FIRM-YEAR PARTICIPATION COEFFICIENT
#      Isolated: does not modify p_i, build_knn_graph, or any existing object.
#      Uses symmetrized union k-NN (matches the revised manuscript).
# ============================================================================

def _knn_union_graph(sim, ids, k):
    """Local helper. Union symmetrization, no reciprocity check."""
    n = len(ids)
    G = nx.Graph()
    G.add_nodes_from(ids)
    for i in range(n):
        order = np.argsort(sim[i])[::-1]
        top = [idx for idx in order if idx != i][:k]
        for j in top:
            G.add_edge(ids[i], ids[j], weight=float(sim[i, j]))
    return G

_pi_rows = []
for yr in years_all:
    ev = esg_wide[yr].values.reshape(-1, 1)
    cv = controv_wide[yr].values.reshape(-1, 1)
    se = 1.0 / (1.0 + squareform(pdist(ev, metric="euclidean")))
    sc = 1.0 / (1.0 + squareform(pdist(cv, metric="euclidean")))
    Ge = _knn_union_graph(se, firm_ids, K_NEIGHBORS)
    Gc = _knn_union_graph(sc, firm_ids, K_NEIGHBORS)
    for f in firm_ids:
        de = Ge.degree(f, weight="weight")
        dc = Gc.degree(f, weight="weight")
        K = de + dc
        _pi_rows.append({
            "Firm": f,
            "year": int(yr),
            "P_i_yr": 0.0 if K == 0 else 1.0 - (de / K) ** 2 - (dc / K) ** 2,
            "strength_esg_yr": de,
            "strength_controv_yr": dc,
            "layer_share_yr": de / K if K > 0 else np.nan,
        })

pi_panel = pd.DataFrame(_pi_rows)
pi_panel.to_csv(os.path.join(OUTPUT_DIR, "participation_panel.csv"), index=False)

print("\nFirm-year participation coefficient (Section 13b)")
print(pi_panel["P_i_yr"].describe())
print("distinct rounded values:", sorted(pi_panel["P_i_yr"].round(4).unique()))
print(pi_panel.groupby("Firm")["P_i_yr"].std().describe())
# ============================================================================
# 14. EXPORT LAYERS AND MULTIPLEX AS GEXF
# ============================================================================
for name, G_layer in [('esg', G_esg), ('controv', G_controv)]:
    G_out = G_layer.copy()
    for n_ in G_out.nodes():
        G_out.nodes[n_]['community_esg'] = int(part_esg[n_])
        G_out.nodes[n_]['community_controv'] = int(part_controv[n_])
        G_out.nodes[n_]['sector'] = sector_map.get(n_, 'Unknown')
    nx.write_gexf(G_out, os.path.join(OUTPUT_DIR, f'layer_{name}_network.gexf'))

G_multiplex_out = G_multiplex.copy()
for n_ in G_multiplex_out.nodes():
    G_multiplex_out.nodes[n_]['multiplex_community'] = int(multiplex_communities[n_])
    G_multiplex_out.nodes[n_]['community_esg'] = int(part_esg[n_])
    G_multiplex_out.nodes[n_]['community_controv'] = int(part_controv[n_])
    G_multiplex_out.nodes[n_]['sector'] = sector_map.get(n_, 'Unknown')
nx.write_gexf(G_multiplex_out,
              os.path.join(OUTPUT_DIR, 'multiplex_consensus_network.gexf'))

# ============================================================================
# 15. CONTAGION SIMULATION (SI model)
# ============================================================================
print("\nRunning strengthened contagion simulation...")
def si_spread(seed_list, graph):
    infected = set(seed_list)
    steps = 0
    while True:
        new_infected = infected.copy()
        for node in infected:
            new_infected.update(graph.neighbors(node))
        if new_infected == infected:
            break
        infected = new_infected
        steps += 1
    return len(infected) / graph.number_of_nodes(), steps

seed_true = list(pd.Series(deg_controv).nlargest(5).index)
frac_true, steps_true = si_spread(seed_true, G_multiplex)

n_random = 1000
frac_random = []
steps_random = []
all_firms = list(G_multiplex.nodes())
for _ in range(n_random):
    seeds = np.random.choice(all_firms, size=5, replace=False)
    fr, st = si_spread(seeds, G_multiplex)
    frac_random.append(fr)
    steps_random.append(st)

frac_esg, steps_esg = si_spread(seed_true, G_esg)
frac_controv, steps_controv = si_spread(seed_true, G_controv)
p_full = np.mean(np.array(frac_random) == 1.0)

contagion_df = pd.DataFrame({
    "Metric": [
        "Infected fraction (combined)",
        "Steps to full infection (combined)",
        "Infected fraction (ESG only)",
        "Steps to full infection (ESG only)",
        "Infected fraction (Controv only)",
        "Steps to full infection (Controv only)",
    ],
    "True_Seeds": [
        f"{frac_true:.3f}", f"{steps_true}",
        f"{frac_esg:.3f}", f"{steps_esg}",
        f"{frac_controv:.3f}", f"{steps_controv}",
    ],
    "Random_Mean": [
        f"{np.mean(frac_random):.3f}",
        f"{np.mean(steps_random):.2f}", "-", "-", "-", "-",
    ],
    "Random_SD": [
        f"{np.std(frac_random):.3f}",
        f"{np.std(steps_random):.2f}", "-", "-", "-", "-",
    ],
    "p_value": ["-", f"{p_full:.4f}", "-", "-", "-", "-"],
})
excel_path = os.path.join(OUTPUT_DIR, 'contagion_results.xlsx')
with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    contagion_df.to_excel(writer, sheet_name='Contagion', index=False)
    ws = writer.sheets['Contagion']
    for col_idx, (column_name, column_data) in enumerate(contagion_df.items(), start=1):
        col_letter = get_column_letter(col_idx)
        max_len = max(len(column_name),
                      column_data.astype(str).map(len).max())
        ws.column_dimensions[col_letter].width = max_len + 2

# ============================================================================
# 16. COMPARE WITH BIVARIATE STATIC NETWORK
# ============================================================================
print("\nComparing bivariate static network with multiplex consensus...")
biv_path = r"D:\New Volume SH\Innovation and Network Analysis\NetworkAnalysis\DOCDOC4\static_bivariate_communities.csv"
if os.path.exists(biv_path):
    biv_df = pd.read_csv(biv_path)
    multi_df = pd.DataFrame(list(multiplex_communities.items()),
                            columns=['Firm', 'MultiplexCommunity'])
    merged = pd.merge(biv_df, multi_df, on='Firm')
    ari = adjusted_rand_score(merged['Community'], merged['MultiplexCommunity'])
    print(f"ARI (bivariate static vs multiplex consensus) = {ari:.4f}")
    pd.DataFrame({'Metric': ['ARI_biv_vs_multiplex'], 'Value': [ari]}).to_csv(
        os.path.join(OUTPUT_DIR, 'biv_multiplex_ari.csv'), index=False)
else:
    print("Bivariate communities file not found; skipping.")

if 'union_edges' in locals():
    biv_trajs = [np.column_stack([esg_wide.loc[f].values, controv_decayed.loc[f].values]) for f in firm_ids]
    sim_biv = dtw_distance_matrix(biv_trajs, radius_pct=DTW_RADIUS_PCT)
    G_biv_union = _knn_union_graph(sim_biv, firm_ids, K_NEIGHBORS)
    edges_biv_set = {frozenset(e) for e in G_biv_union.edges()}
    overlap_with_union = edges_biv_set & union_edges
    retention = len(overlap_with_union) / len(union_edges) if union_edges else 0
    pd.DataFrame({
        'Metric': ['bivariate_union_edges', 'mutual_layers_union_edges',
                   'shared_between_biv_and_union', 'retention_frac', 'discard_frac'],
        'Value': [len(edges_biv_set), len(union_edges),
                  len(overlap_with_union), retention, 1 - retention]
    }).to_csv(os.path.join(OUTPUT_DIR, 'edge_retention_stats.csv'), index=False)
    print(f"Bivariate union edges: {len(edges_biv_set)} | Mutual layer union: {len(union_edges)} | Overlap: {len(overlap_with_union)} ({retention:.1%})")

# ============================================================================
# 17. SAMPLE CONSTRUCTION AUDIT
# ============================================================================
print("\n" + "=" * 80)
print("SAMPLE CONSTRUCTION AUDIT")
print("=" * 80)

raw = pd.read_csv(CSV_PATH)
raw['Firm_ID'] = raw[CODE_COL].astype(str) + "_" + raw[COMPANY_NAME_COL]

n_start = raw['Firm_ID'].nunique()
raw_esg_nonnull = raw.dropna(subset=[ESG_COL])
n_after_esg = raw_esg_nonnull['Firm_ID'].nunique()
raw_both_nonnull = raw.dropna(subset=[ESG_COL, CONTROV_COL])
n_after_both = raw_both_nonnull['Firm_ID'].nunique()

esg_pre = raw_both_nonnull.pivot(index='Firm_ID', columns=YEAR_COL, values=ESG_COL)
cont_pre = raw_both_nonnull.pivot(index='Firm_ID', columns=YEAR_COL, values=CONTROV_COL)
esg_pre = esg_pre.dropna(thresh=MIN_YEARS)
cont_pre = cont_pre.dropna(thresh=MIN_YEARS)
common_pre = esg_pre.index.intersection(cont_pre.index)
n_after_min = len(common_pre)

audit = pd.DataFrame({
    'Stage': [
        'Starting unique firms',
        'After dropping null ESG Score',
        'After dropping null Controversies Score',
        f'After min_years >= {MIN_YEARS} filter on both layers',
        'Final network firms',
    ],
    'N_firms': [n_start, n_after_esg, n_after_both, n_after_min, n_firms]
})
audit['Excluded'] = audit['N_firms'].shift(1) - audit['N_firms']
audit.to_csv(os.path.join(OUTPUT_DIR, 'sample_construction_audit.csv'), index=False)
print(audit.to_string(index=False))

# ============================================================================
# 17b. UNBALANCED-SAMPLE ROBUSTNESS (MIN_YEARS = 5)
#      NOTE: applies same size adjustment as main pipeline
# ============================================================================
MIN_YEARS_ALT = 5

# --- Size adjustment on raw ---
raw_alt = raw_both_nonnull.copy()
raw_alt[EQUITY_COL] = pd.to_numeric(raw_alt[EQUITY_COL], errors='coerce')
min_pos_alt = raw_alt[EQUITY_COL][raw_alt[EQUITY_COL] > 0].min()
if pd.isna(min_pos_alt):
    min_pos_alt = 1.0
raw_alt[EQUITY_COL] = raw_alt[EQUITY_COL].apply(
    lambda x: x if (pd.notna(x) and x > 0) else min_pos_alt * 0.01)
raw_alt['log_equity'] = np.log(raw_alt[EQUITY_COL])
raw_alt['controv_resid'] = np.nan
for yr in raw_alt[YEAR_COL].unique():
    mask = (raw_alt[YEAR_COL] == yr)
    yd = raw_alt.loc[mask, ['log_equity', CONTROV_COL]].dropna()
    if len(yd) < 5:
        continue
    X = yd['log_equity'].values.reshape(-1, 1)
    y = yd[CONTROV_COL].values
    reg = LinearRegression().fit(X, y)
    raw_alt.loc[yd.index, 'controv_resid'] = y - reg.predict(X)

# --- Pivot ---
esg_alt = raw_alt.pivot(index='Firm_ID', columns=YEAR_COL, values=ESG_COL)
cont_alt = raw_alt.pivot(index='Firm_ID', columns=YEAR_COL, values='controv_resid')

esg_alt  = esg_alt.dropna(thresh=MIN_YEARS_ALT)
cont_alt = cont_alt.dropna(thresh=MIN_YEARS_ALT)
common_alt = esg_alt.index.intersection(cont_alt.index)
esg_alt  = esg_alt.loc[common_alt].interpolate(axis=1, limit_direction='both')
cont_alt = cont_alt.loc[common_alt].interpolate(axis=1, limit_direction='both')
years_alt = sorted(esg_alt.columns)
esg_alt  = esg_alt.reindex(columns=years_alt)
cont_alt = cont_alt.reindex(columns=years_alt)

esg_alt_pct  = esg_alt.rank(axis=0, pct=True)
cont_alt_pct = cont_alt.rank(axis=0, pct=True)
cont_alt_decayed = build_decayed_controv(cont_alt_pct, years_alt, HALFLIFE)

firm_ids_alt = esg_alt_pct.index.tolist()
trajs_e_alt = [esg_alt_pct.loc[f].values.reshape(-1, 1) for f in firm_ids_alt]
trajs_c_alt = [cont_alt_decayed.loc[f].values.reshape(-1, 1) for f in firm_ids_alt]
sim_e_alt = dtw_distance_matrix(trajs_e_alt, radius_pct=DTW_RADIUS_PCT)
sim_c_alt = dtw_distance_matrix(trajs_c_alt, radius_pct=DTW_RADIUS_PCT)
G_e_alt = build_knn_graph(sim_e_alt, firm_ids_alt, K_NEIGHBORS)
G_c_alt = build_knn_graph(sim_c_alt, firm_ids_alt, K_NEIGHBORS)

e_e_alt = set(frozenset(x) for x in G_e_alt.edges())
e_c_alt = set(frozenset(x) for x in G_c_alt.edges())
jac_alt = len(e_e_alt & e_c_alt) / len(e_e_alt | e_c_alt) if e_e_alt | e_c_alt else 0
p1_alt = lou_partition(G_e_alt)
p2_alt = lou_partition(G_c_alt)
ari_alt = adjusted_rand_score(list(p1_alt.values()), list(p2_alt.values()))
rho_alt, p_alt = spearmanr(
    [G_e_alt.degree(f) for f in firm_ids_alt],
    [G_c_alt.degree(f) for f in firm_ids_alt])

unbalanced = pd.DataFrame({
    'Metric': ['N_firms_unbalanced', 'Jaccard', 'ARI', 'Spearman_rho', 'Spearman_p'],
    'Value': [len(firm_ids_alt), jac_alt, ari_alt, rho_alt, p_alt]
})
unbalanced.to_csv(os.path.join(OUTPUT_DIR, 'unbalanced_sample_robustness.csv'), index=False)
print("\nUnbalanced-sample robustness (MIN_YEARS = 5, size-adjusted):")
print(unbalanced.round(4).to_string(index=False))

# ============================================================================
# 18. CANONICAL STATISTICS EXPORT
# ============================================================================
print("\n" + "=" * 80)
print("CANONICAL STATISTICS")
print("=" * 80)

louvain_mod_esg    = community_louvain.modularity(part_esg, G_esg, weight='weight')
louvain_mod_controv = community_louvain.modularity(part_controv, G_controv, weight='weight')

canonical = pd.DataFrame({
    'Metric': [
        'N_firms', 'N_years', 'Year_min', 'Year_max',
        'N_edges_ESG_layer', 'N_edges_Controv_layer',
        'Avg_degree_ESG', 'Avg_degree_Controv',
        'Jaccard_layers', 'Spearman_rho_degree', 'Spearman_p_degree',
        'QAP_p_value', 'ARI_layers', 'Mean_yearly_Jaccard',
        'Louvain_modularity_ESG', 'Louvain_modularity_Controv',
        'Mean_participation',
        'K_neighbors', 'Half_life', 'DTW_warping_pct', 'DTW_radius_band',
        'QAP_permutations', 'MIN_YEARS', 'RANDOM_SEED',
        'Selection_criterion',
        'Jaccard_at_k3', 'Jaccard_at_k15', 'ARI_at_k3', 'ARI_at_k15',
        'Jaccard_at_hl3', 'Jaccard_at_hl10',
        'Jaccard_at_w0', 'Jaccard_at_w20',
    ],
    'Value': [
        n_firms, len(years_all), int(years_all[0]), int(years_all[-1]),
        G_esg.number_of_edges(), G_controv.number_of_edges(),
        2 * G_esg.number_of_edges() / G_esg.number_of_nodes(),
        2 * G_controv.number_of_edges() / G_controv.number_of_nodes(),
        jaccard_edges, rho_degree, p_rho, p_qap, ari_layers,
        float(np.mean(yearly_jaccard)),
        louvain_mod_esg, louvain_mod_controv,
        float(np.mean(p_i)),
        K_NEIGHBORS, HALFLIFE, DTW_RADIUS_PCT,
        int(np.ceil(DTW_RADIUS_PCT * len(years_all))) if DTW_RADIUS_PCT > 0 else 'unconstrained',
        QAP_PERMUTATIONS, MIN_YEARS, RANDOM_SEED,
        'bootstrap_stability_ARI',
        float(robust_df[(robust_df.dimension == 'k') & (robust_df.value == 3)]['Jaccard'].iloc[0]),
        float(robust_df[(robust_df.dimension == 'k') & (robust_df.value == 15)]['Jaccard'].iloc[0]),
        float(robust_df[(robust_df.dimension == 'k') & (robust_df.value == 3)]['ARI'].iloc[0]),
        float(robust_df[(robust_df.dimension == 'k') & (robust_df.value == 15)]['ARI'].iloc[0]),
        float(robust_df[(robust_df.dimension == 'halflife') & (robust_df.value == 3.0)]['Jaccard'].iloc[0]),
        float(robust_df[(robust_df.dimension == 'halflife') & (robust_df.value == 10.0)]['Jaccard'].iloc[0]),
        float(robust_df[(robust_df.dimension == 'warping') & (robust_df.value == 0.0)]['Jaccard'].iloc[0]),
        float(robust_df[(robust_df.dimension == 'warping') & (robust_df.value == 0.20)]['Jaccard'].iloc[0]),
    ]
})
canonical.to_csv(os.path.join(OUTPUT_DIR, 'canonical_statistics.csv'), index=False)
print(canonical.round(6).to_string(index=False))

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print(f"Outputs: {OUTPUT_DIR}")
print(f"Selected params: window={DTW_RADIUS_PCT}, "
      f"halflife={HALFLIFE}, k={K_NEIGHBORS}")
print(f"Jaccard = {jaccard_edges:.4f}, ARI = {ari_layers:.4f}, "
      f"Spearman rho = {rho_degree:.4f} (p = {p_rho:.4f})")
# ============================================================================
# 19. TABLE 1 CONFIGURATION-MODEL NULL AUDIT (FOR REVIEWER 1 COMMENT 1)
# ============================================================================
import glob

ROOT_DIR = r"D:\New Volume SH\Innovation and Network Analysis\NetworkAnalysis"
G_243 = None
for gpath in glob.glob(os.path.join(ROOT_DIR, "**", "*.gexf"), recursive=True):
    G_tmp = nx.read_gexf(gpath)
    if G_tmp.number_of_nodes() == 70 and G_tmp.number_of_edges() == 243:
        G_243 = G_tmp
        print(f"\nFound 243-edge static graph: {gpath}")
        break

if G_243 is not None:
    rng_t1 = np.random.default_rng(42)
    obs_c = nx.average_clustering(G_243)
    obs_t = nx.transitivity(G_243)
    p_obs = community_louvain.best_partition(G_243, weight=None, resolution=1.0, random_state=42)
    obs_q = community_louvain.modularity(p_obs, G_243, weight=None)
    lcc = max(nx.connected_components(G_243), key=len)
    obs_l = nx.average_shortest_path_length(G_243.subgraph(lcc))
    obs_a = nx.degree_assortativity_coefficient(G_243)

    null_c, null_t, null_q, null_l, null_a = [], [], [], [], []
    for _ in range(100):
        G_n = G_243.copy()
        nx.double_edge_swap(G_n, nswap=10 * 243, max_tries=100 * 243, seed=int(rng_t1.integers(0, 2**31)))
        null_c.append(nx.average_clustering(G_n))
        null_t.append(nx.transitivity(G_n))
        pn = community_louvain.best_partition(G_n, weight=None, resolution=1.0, random_state=int(rng_t1.integers(0, 2**31)))
        null_q.append(community_louvain.modularity(pn, G_n, weight=None))
        lcc_n = max(nx.connected_components(G_n), key=len)
        null_l.append(nx.average_shortest_path_length(G_n.subgraph(lcc_n)))
        null_a.append(nx.degree_assortativity_coefficient(G_n))

    audit_t1 = []
    for name, ov, arr in [
        ("Clustering", obs_c, np.array(null_c)),
        ("Transitivity", obs_t, np.array(null_t)),
        ("Modularity", obs_q, np.array(null_q)),
        ("Path_Length", obs_l, np.array(null_l)),
        ("Assortativity", obs_a, np.array(null_a)),
    ]:
        mu, sd = float(arr.mean()), float(arr.std())
        k2 = int(np.sum(np.abs(arr - mu) >= abs(ov - mu)))
        k1 = int(np.sum(arr >= ov))
        audit_t1.append({
            "Metric": name,
            "Observed": round(ov, 4),
            "Null_Mean": round(mu, 4),
            "Null_SD": round(sd, 4),
            "k_two_sided": k2,
            "p_two_sided_(1+k)/101": round((1 + k2) / 101, 4),
            "k_upper_ge": k1,
            "p_2x_upper": round(min(1.0, 2 * (1 + k1) / 101), 4),
        })
    t1_df = pd.DataFrame(audit_t1)
    t1_df.to_csv(os.path.join(OUTPUT_DIR, "table1_null_audit.csv"), index=False)
    print(t1_df.to_string(index=False))
print("=" * 80)
