"""
Time-Series RAG V4 — Real NAB Data (fixed)
Fixes over V4-draft:
  FIX-1: Latency benchmark now routes each test window to its own series model.
  FIX-2: Summary reports actual recency % used per series (not a hardcoded string).
  FIX-3: Bootstrap CI resamples at series level (10 series), not window level.
  FIX-4: Guard against all-NaN val scores before fitting IsotonicRegression.
"""
import sys
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd
import io, json, time, urllib.request, urllib.error, warnings
from scipy import stats
from scipy.signal import find_peaks
from scipy.fft import fft
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    precision_recall_curve, roc_auc_score,
    f1_score, precision_score, recall_score,
)

warnings.filterwarnings('ignore')

# ── 1. Download NAB ──────────────────────────────────────────────────────────
print("=== 1. Loading NAB data ===")
NAB_BASE   = 'https://raw.githubusercontent.com/numenta/NAB/master/data'
LABELS_URL = 'https://raw.githubusercontent.com/numenta/NAB/master/labels/combined_windows.json'

def fetch_with_retry(url, retries=3, backoff=2.0):
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(url, timeout=20).read()
        except (urllib.error.URLError, OSError):
            if attempt == retries - 1:
                raise
            time.sleep(backoff * (attempt + 1))

labels_raw = json.loads(fetch_with_retry(LABELS_URL))

TARGET_FILES = [
    'realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv',
    'realAWSCloudwatch/ec2_cpu_utilization_53ea38.csv',
    'realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv',
    'realAWSCloudwatch/ec2_cpu_utilization_77c1ca.csv',
    'realAWSCloudwatch/ec2_cpu_utilization_825cc2.csv',
    'realAWSCloudwatch/ec2_cpu_utilization_ac20cd.csv',
    'realAWSCloudwatch/ec2_disk_write_bytes_1ef3de.csv',
    'realAWSCloudwatch/ec2_disk_write_bytes_c0d644.csv',
    'realAWSCloudwatch/ec2_network_in_257a54.csv',
    'realAWSCloudwatch/ec2_network_in_5abac7.csv',
]

datasets = {}
for fkey in TARGET_FILES:
    url = f'{NAB_BASE}/{fkey}'
    df  = pd.read_csv(io.StringIO(fetch_with_retry(url).decode()))
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp').sort_index()
    lo, hi = df['value'].min(), df['value'].max()
    df['value_norm'] = (df['value'] - lo) / (hi - lo + 1e-9)
    anom_windows = [(pd.Timestamp(w[0]), pd.Timestamp(w[1]))
                    for w in labels_raw.get(fkey, [])]
    datasets[fkey] = {'df': df, 'anomaly_windows': anom_windows}
    name = fkey.split('/')[-1]
    print(f"  {name:45s} {len(df):5d} pts  {len(anom_windows)} anomaly window(s)")

# ── 2. Sliding windows (60/20/20 per-series) ────────────────────────────────
print("\n=== 2. Sliding windows (60/20/20 per-series) ===")
WINDOW_SIZE = 60
STRIDE      = 12
OVERLAP_THR = 0.30

def is_anomalous(timestamps, anomaly_windows):
    if not anomaly_windows:
        return False
    total = len(timestamps)
    for start, end in anomaly_windows:
        if sum(1 for t in timestamps if start <= t <= end) / total >= OVERLAP_THR:
            return True
    return False

train_windows, val_windows, test_windows = [], [], []

for fkey, ds in datasets.items():
    df        = ds['df']
    vals      = df['value_norm'].values
    times     = df.index
    n         = len(vals)
    train_end = int(n * 0.60)
    val_end   = int(n * 0.80)
    name      = fkey.split('/')[-1].replace('.csv', '')

    for i in range(0, train_end - WINDOW_SIZE, STRIDE):
        train_windows.append({
            'source': name, 'ts': vals[i:i+WINDOW_SIZE],
            'timestamps': times[i:i+WINDOW_SIZE], 'label': 0,
        })
    for i in range(train_end, val_end - WINDOW_SIZE, STRIDE):
        tmstp = times[i:i+WINDOW_SIZE]
        val_windows.append({
            'source': name, 'ts': vals[i:i+WINDOW_SIZE],
            'timestamps': tmstp,
            'label': int(is_anomalous(tmstp, ds['anomaly_windows'])),
        })
    for i in range(val_end, n - WINDOW_SIZE, STRIDE):
        tmstp = times[i:i+WINDOW_SIZE]
        test_windows.append({
            'source': name, 'ts': vals[i:i+WINDOW_SIZE],
            'timestamps': tmstp,
            'label': int(is_anomalous(tmstp, ds['anomaly_windows'])),
        })

n_val_anom  = sum(w['label'] for w in val_windows)
n_test_anom = sum(w['label'] for w in test_windows)
print(f"Train: {len(train_windows)} windows")
print(f"Val:   {len(val_windows)} windows  ({n_val_anom} anomalous = {n_val_anom/len(val_windows)*100:.1f}%)")
print(f"Test:  {len(test_windows)} windows  ({n_test_anom} anomalous = {n_test_anom/len(test_windows)*100:.1f}%)")

# ── 3. Feature extraction ────────────────────────────────────────────────────
print("\n=== 3. Feature extraction ===")

FEATURE_KEYS = [
    'mean', 'std', 'min', 'max', 'range',
    'slope', 'r_squared', 'rolling_volatility',
    'peak_count', 'prominent_peak_count', 'trough_count',
    'dom_freq',
    'skewness', 'kurtosis', 'single_max_jump', 'peak_spacing_cv',
    'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
    'rolling_baseline_dev',
]

def extract_features(ts, timestamps):
    n = len(ts)
    slope, _, r, _, _ = stats.linregress(np.arange(n), ts)
    rolling_std_series = pd.Series(ts).rolling(10).std().dropna()
    rolling_vol = float(rolling_std_series.mean()) if len(rolling_std_series) else 0.0
    peaks,   _ = find_peaks(ts,  prominence=0.02)
    troughs, _ = find_peaks(-ts, prominence=0.02)
    prom,    _ = find_peaks(ts,  prominence=0.08)
    freqs    = np.abs(fft(ts - ts.mean()))
    dom_freq = (np.argmax(freqs[1:n//2]) + 1) / n
    single_jump = float(np.max(np.abs(np.diff(ts))))
    cv = 0.0
    if len(peaks) >= 2:
        iv = np.diff(peaks).astype(float)
        cv = float(np.std(iv) / (np.mean(iv) + 1e-6))

    mid      = timestamps[len(timestamps) // 2]
    hour     = mid.hour + mid.minute / 60.0
    dow      = mid.dayofweek
    hour_sin = float(np.sin(2 * np.pi * hour / 24))
    hour_cos = float(np.cos(2 * np.pi * hour / 24))
    dow_sin  = float(np.sin(2 * np.pi * dow  / 7))
    dow_cos  = float(np.cos(2 * np.pi * dow  / 7))

    roll_mean = pd.Series(ts).rolling(10, min_periods=1).mean().values
    roll_std  = pd.Series(ts).rolling(10, min_periods=1).std().fillna(0).values
    local_z   = np.abs(ts - roll_mean) / (roll_std + 1e-6)
    baseline_dev = float(np.max(local_z))

    return {
        'mean': float(np.mean(ts)),   'std': float(np.std(ts)),
        'min':  float(np.min(ts)),    'max': float(np.max(ts)),
        'range': float(np.max(ts) - np.min(ts)),
        'slope': float(slope),        'r_squared': float(r ** 2),
        'rolling_volatility': rolling_vol,
        'peak_count': len(peaks),     'prominent_peak_count': len(prom),
        'trough_count': len(troughs), 'dom_freq': float(dom_freq),
        'skewness': float(stats.skew(ts)),
        'kurtosis': float(stats.kurtosis(ts)),
        'single_max_jump': single_jump,
        'peak_spacing_cv': cv,
        'hour_sin': hour_sin, 'hour_cos': hour_cos,
        'dow_sin':  dow_sin,  'dow_cos':  dow_cos,
        'rolling_baseline_dev': baseline_dev,
    }

def feats_to_vec(feats):
    return [feats[fk] for fk in FEATURE_KEYS]

def to_clean_array(feats_list):
    arr = np.array([feats_to_vec(f) for f in feats_list], dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

t0 = time.perf_counter()
train_feats = [extract_features(w['ts'], w['timestamps']) for w in train_windows]
val_feats   = [extract_features(w['ts'], w['timestamps']) for w in val_windows]
test_feats  = [extract_features(w['ts'], w['timestamps']) for w in test_windows]
train_raw = to_clean_array(train_feats)
val_raw   = to_clean_array(val_feats)
test_raw  = to_clean_array(test_feats)
t1 = time.perf_counter()
print(f"Features: train={train_raw.shape}  val={val_raw.shape}  test={test_raw.shape}  ({t1-t0:.1f}s)")

# ── 4. Per-series LOF scoring ─────────────────────────────────────────────────
print("\n=== 4. Per-series LOF/kNN scoring ===")

K_LOF        = 5
MIN_LOF_TRAIN = 20
RECENCY_FRAC  = 0.60

all_sources = list(dict.fromkeys(w['source'] for w in train_windows))

def idx_by_source(windows, source):
    return [i for i, w in enumerate(windows) if w['source'] == source]

def score_with_weighted_knn(train_s, query_s, k=5):
    k_eff = min(k, len(train_s))
    nn = NearestNeighbors(n_neighbors=k_eff, metric='cosine', algorithm='brute')
    nn.fit(train_s)
    dists, _ = nn.kneighbors(query_s)
    inv_w  = 1.0 / (dists + 1e-9)
    norm_w = inv_w / (inv_w.sum(axis=1, keepdims=True) + 1e-9)
    return (dists * norm_w).sum(axis=1)

val_scores_arr  = np.full(len(val_windows),  np.nan)
test_scores_arr = np.full(len(test_windows), np.nan)
series_models   = {}   # src -> (scaler, score_fn)
scorer_types    = {}   # src -> description string
# FIX-2: track actual recency fraction used per series for honest summary
series_recency_pct = {}

t0 = time.perf_counter()
for src in all_sources:
    tr_idx_all = idx_by_source(train_windows, src)
    vl_idx     = idx_by_source(val_windows,   src)
    te_idx     = idx_by_source(test_windows,  src)
    if not tr_idx_all or not te_idx:
        continue

    n_recent = max(int(len(tr_idx_all) * RECENCY_FRAC), MIN_LOF_TRAIN)
    # Clamp to available data
    n_recent = min(n_recent, len(tr_idx_all))
    tr_idx   = tr_idx_all[-n_recent:]
    # FIX-2: record actual fraction used
    series_recency_pct[src] = n_recent / len(tr_idx_all) * 100

    sc   = StandardScaler().fit(train_raw[tr_idx])
    tr_s = sc.transform(train_raw[tr_idx])

    if len(tr_idx) >= MIN_LOF_TRAIN:
        k_eff = min(K_LOF, len(tr_idx) - 1)
        lof   = LocalOutlierFactor(n_neighbors=k_eff, novelty=True)
        lof.fit(tr_s)
        score_fn = lambda X, _lof=lof: -_lof.score_samples(X)
        scorer_types[src] = f'LOF(k={k_eff}, n={len(tr_idx)})'
    else:
        score_fn = lambda X, _tr=tr_s: score_with_weighted_knn(_tr, X, k=K_LOF)
        scorer_types[src] = f'kNN-weighted(k={K_LOF}, n={len(tr_idx)}) [cold-start fallback]'

    series_models[src] = (sc, score_fn)

    if vl_idx:
        val_scores_arr[vl_idx]  = score_fn(sc.transform(val_raw[vl_idx]))
    test_scores_arr[te_idx] = score_fn(sc.transform(test_raw[te_idx]))

t1 = time.perf_counter()
print(f"Scored {len(all_sources)} series ({t1-t0:.2f}s)")
for src, stype in scorer_types.items():
    print(f"  {src:45s}  {stype}  (recency={series_recency_pct.get(src,100):.0f}%)")

# ── 5. Latency benchmark ─────────────────────────────────────────────────────
# FIX-1: Route each test window to its own series model, not always src0's model.
print("\n=== 5. Latency benchmark ===")

N_BENCH = min(200, len(test_windows))
feat_times, query_times = [], []

for i in range(N_BENCH):
    w   = test_windows[i]
    src = w['source']
    if src not in series_models:
        continue
    sc_i, fn_i = series_models[src]

    t0 = time.perf_counter()
    f  = extract_features(w['ts'], w['timestamps'])
    v  = sc_i.transform(np.array(feats_to_vec(f), dtype=np.float32).reshape(1, -1))
    t1 = time.perf_counter()
    fn_i(v)
    t2 = time.perf_counter()
    feat_times.append((t1 - t0) * 1000)
    query_times.append((t2 - t1) * 1000)

feat_times  = np.array(feat_times)
query_times = np.array(query_times)
total_times = feat_times + query_times

print(f"{'Component':25s}  p50      p95      p99      mean")
print('-' * 65)
for label, arr in [('Feature extraction', feat_times), ('Scorer query', query_times), ('Total', total_times)]:
    print(f'{label:25s}  {np.percentile(arr,50):.2f}ms  '
          f'{np.percentile(arr,95):.2f}ms  {np.percentile(arr,99):.2f}ms  {arr.mean():.2f}ms')
print(f"Throughput: ~{1000/total_times.mean():.0f} queries/sec")

# ── 6. Evaluation ─────────────────────────────────────────────────────────────
print("\n=== 6. Evaluation ===")

val_labels  = np.array([w['label'] for w in val_windows])
test_labels = np.array([w['label'] for w in test_windows])

def fit_isotonic(scores, labels):
    """
    FIX-4: Guard against all-NaN val scores before fitting.
    Returns None if not enough valid data; callers must handle None.
    """
    valid = ~np.isnan(scores)
    if valid.sum() == 0 or labels[valid].sum() == 0:
        return None
    ir = IsotonicRegression(out_of_bounds='clip')
    ir.fit(scores[valid], labels[valid])
    return ir

def calibrate(ir, scores):
    if ir is None:
        # FIX-4: No calibrator → return raw scores normalised to [0,1] as fallback
        s_min, s_max = np.nanmin(scores), np.nanmax(scores)
        return (scores - s_min) / (s_max - s_min + 1e-9)
    valid_mask = ~np.isnan(scores)
    probs = np.full_like(scores, np.nan)
    probs[valid_mask] = ir.predict(scores[valid_mask])
    return probs

def eval_probs(probs, labels, thr=0.5):
    valid = ~np.isnan(probs)
    if labels[valid].sum() == 0:
        return float('nan'), float('nan'), float('nan')
    preds = (probs[valid] >= thr).astype(int)
    return (
        float(f1_score(labels[valid], preds, zero_division=0)),
        float(precision_score(labels[valid], preds, zero_division=0)),
        float(recall_score(labels[valid], preds, zero_division=0)),
    )

def safe_auc(scores, labels):
    valid = ~np.isnan(scores)
    return float(roc_auc_score(labels[valid], scores[valid])) if labels[valid].sum() > 0 else float('nan')

def bootstrap_auc_ci_series(test_scores, test_labels, test_wins, sources, n_boot=100, seed=0):
    """
    FIX-3: Resample at series level (not window level).
    With only 10 series, window-level resampling underestimates variance.
    Each bootstrap draw picks N series with replacement, uses all their windows.
    """
    rng = np.random.default_rng(seed)
    src_list = list(sources)
    n_series = len(src_list)

    # Pre-index windows per series
    src_to_idx = {src: [] for src in src_list}
    for i, w in enumerate(test_wins):
        if w['source'] in src_to_idx:
            src_to_idx[w['source']].append(i)

    aucs = []
    for _ in range(n_boot):
        chosen = rng.choice(src_list, size=n_series, replace=True)
        idx = [i for src in chosen for i in src_to_idx[src]]
        yb = test_labels[idx]
        sb = test_scores[idx]
        valid = ~np.isnan(sb)
        yb, sb = yb[valid], sb[valid]
        if 0 < yb.sum() < len(yb):
            aucs.append(roc_auc_score(yb, sb))

    aucs = np.array(aucs)
    if len(aucs) == 0:
        return float('nan'), float('nan'), float('nan')
    return float(np.mean(aucs)), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))

lof_ir         = fit_isotonic(val_scores_arr, val_labels)
lof_probs_test = calibrate(lof_ir, test_scores_arr)

train_mean_col = train_raw[:, FEATURE_KEYS.index('mean')]
z_mean, z_std  = train_mean_col.mean(), train_mean_col.std()
val_zscore     = np.abs((val_raw[:,  FEATURE_KEYS.index('mean')] - z_mean) / (z_std + 1e-9))
test_zscore    = np.abs((test_raw[:, FEATURE_KEYS.index('mean')] - z_mean) / (z_std + 1e-9))
zscore_ir      = fit_isotonic(val_zscore, val_labels)
zscore_probs_test = calibrate(zscore_ir, test_zscore)

lof_f1,    lof_p,    lof_r    = eval_probs(lof_probs_test,    test_labels)
zscore_f1, zscore_p, zscore_r = eval_probs(zscore_probs_test, test_labels)

lof_auc    = safe_auc(test_scores_arr, test_labels)
zscore_auc = safe_auc(test_zscore,     test_labels)

lof_auc_mean, lof_auc_lo, lof_auc_hi       = bootstrap_auc_ci_series(
    test_scores_arr, test_labels, test_windows, all_sources)
zscore_auc_mean, zscore_auc_lo, zscore_auc_hi = bootstrap_auc_ci_series(
    test_zscore, test_labels, test_windows, all_sources)

cal_note = "IsotonicRegression on val" if lof_ir is not None else "IR fit failed → min-max fallback"
print(f"Calibration: {cal_note}; F1@0.5 on test — no leakage.")
print(f"Class balance: {int(test_labels.sum())} anomalous / {len(test_labels)} total ({test_labels.mean()*100:.1f}%)")
print(f"\n{'Method':25s}  F1@0.5  Prec   Recall  AUC    95% CI (series bootstrap)")
print('-' * 78)
print(f'{"LOF per-series":25s}  {lof_f1:.3f}   {lof_p:.3f}  {lof_r:.3f}   {lof_auc:.3f}  [{lof_auc_lo:.3f}, {lof_auc_hi:.3f}]')
print(f'{"Z-score baseline":25s}  {zscore_f1:.3f}   {zscore_p:.3f}  {zscore_r:.3f}   {zscore_auc:.3f}  [{zscore_auc_lo:.3f}, {zscore_auc_hi:.3f}]')

# ── 7. Per-series breakdown ──────────────────────────────────────────────────
print("\n=== 7. Per-series breakdown ===")
print(f"{'Series':45s}  LOF-F1  Zscore-F1  #Anom  #Total  AUC    Note")
print('-' * 115)

for src in all_sources:
    te_idx     = idx_by_source(test_windows, src)
    y_true     = test_labels[te_idx]
    n_anom_src = int(y_true.sum())

    if n_anom_src == 0:
        print(f'{src:45s}  {"—":>6s}  {"—":>9s}  {0:5d}  {len(te_idx):6d}  {"—":>5s}  no anomalies in test split')
        continue

    r_f1_v, _, _ = eval_probs(lof_probs_test[te_idx],    y_true)
    z_f1_v, _, _ = eval_probs(zscore_probs_test[te_idx], y_true)
    auc_s        = safe_auc(test_scores_arr[te_idx], y_true)
    print(f'{src:45s}  {r_f1_v:6.3f}  {z_f1_v:9.3f}  {n_anom_src:5d}  {len(te_idx):6d}  {auc_s:.3f}')

# ── 8. LLM structured output ─────────────────────────────────────────────────
print("\n=== 8. Structured LLM output ===")

# Selection logic lives OUTSIDE try — np/sklearn errors won't be silently swallowed.
TOP_N    = 5
anom_idx = np.where(test_labels == 1)[0]
selected = []

if len(anom_idx) == 0:
    print("No anomalies in test set — skipping LLM section.")
else:
    top_sorted = anom_idx[np.argsort(-lof_probs_test[anom_idx])]
    for idx in top_sorted:
        if len(selected) >= TOP_N:
            break
        v_new = test_raw[idx] / (np.linalg.norm(test_raw[idx]) + 1e-9)
        if any(
            np.dot(v_new, test_raw[s] / (np.linalg.norm(test_raw[s]) + 1e-9)) > 0.97
            for s in selected
        ):
            continue
        selected.append(int(idx))

def describe_window(i):
    f     = test_feats[i]
    src   = test_windows[i]['source']
    prob  = lof_probs_test[i]
    parts = [f"Source: {src} | calibrated_anomaly_prob={prob:.3f}"]
    parts += [
        f"{k}={f[k]:.4f}" if isinstance(f[k], float) else f"{k}={f[k]}"
        for k in FEATURE_KEYS
    ]
    return " | ".join(parts)

if selected:
    windows_desc = '\n---\n'.join(describe_window(i) for i in selected)

    SYSTEM_PROMPT = (
        "You are an SRE oncall assistant. Analyze a batch of anomalous time-series metric windows.\n"
        "Return ONLY valid JSON — a list where each element corresponds to one window:\n"
        '[\n'
        '  {\n'
        '    "severity": <1-5 integer, 5=critical>,\n'
        '    "is_anomaly": <true|false>,\n'
        '    "root_cause_hypothesis": <one specific sentence>,\n'
        '    "time_to_action": <"immediate"|"5min"|"15min"|"1hr"|"monitor">,\n'
        '    "evidence": [<2-3 specific metric observations>],\n'
        '    "confidence": <"high"|"medium"|"low">\n'
        '  }\n'
        ']'
    )

    try:
        from langchain_ollama import ChatOllama
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = ChatOllama(model='llama3.2', temperature=0.1, format='json')

        print(f"\nAnalyzing top-{len(selected)} deduplicated anomalous windows...")
        t_llm = time.perf_counter()
        resp  = llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Windows:\n{windows_desc}\n\nJSON list:"),
        ])
        t_llm_end = time.perf_counter()

        parsed  = json.loads(resp.content.strip())
        results = [parsed] if isinstance(parsed, dict) else parsed
        for j, res in enumerate(results):
            print(f"\nWindow {j+1} (source={test_windows[selected[j]]['source']}, "
                  f"prob={lof_probs_test[selected[j]]:.3f}):")
            print(json.dumps(res, indent=2))
        print(f"\nLLM latency: {(t_llm_end - t_llm)*1000:.0f}ms  ({len(selected)} windows)")

    except Exception as e:
        print(f"LLM unavailable: {e}")

# ── 9. Summary ───────────────────────────────────────────────────────────────
print("\n=== HONEST SUMMARY ===")
# FIX-2: Report actual recency % per series instead of hardcoded RECENCY_FRAC
recency_vals = list(series_recency_pct.values())
recency_note = (
    f"recent {min(recency_vals):.0f}–{max(recency_vals):.0f}% of train per series "
    f"(target={int(RECENCY_FRAC*100)}%, floor={MIN_LOF_TRAIN} windows)"
)
print(f"Data:        NAB — {len(TARGET_FILES)} real EC2 series (CPU, disk, network)")
print(f"Split:       60/20/20 per-series; {recency_note}")
print(f"Features:    {len(FEATURE_KEYS)} — {len(FEATURE_KEYS)-5} statistical + 5 contextual (sin/cos encoded)")
print(f"Scoring:     per-series LOF (novelty=True, k={K_LOF}); cold-start → weighted kNN (n<{MIN_LOF_TRAIN})")
print(f"Calibration: {cal_note}; F1@0.5 on test — no threshold leakage")
print(f"CI:          bootstrap 95% AUC — resampled at SERIES level (100 draws, n={len(all_sources)} series)")
print()
print(f"LOF  F1={lof_f1:.3f}  prec={lof_p:.3f}  recall={lof_r:.3f}  AUC={lof_auc:.3f}  [{lof_auc_lo:.3f}, {lof_auc_hi:.3f}]")
print(f"Z    F1={zscore_f1:.3f}  prec={zscore_p:.3f}  recall={zscore_r:.3f}  AUC={zscore_auc:.3f}  [{zscore_auc_lo:.3f}, {zscore_auc_hi:.3f}]")
print()
p50 = np.percentile(total_times, 50)
p95 = np.percentile(total_times, 95)
p99 = np.percentile(total_times, 99)
print(f"Latency p50/p95/p99: {p50:.1f}ms / {p95:.1f}ms / {p99:.1f}ms")
print(f"Throughput: ~{1000/total_times.mean():.0f} queries/sec")
print("\n=== DONE ===")