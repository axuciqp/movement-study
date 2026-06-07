#!/usr/bin/env python3
"""
Biological-Motion Perception Experiment — Analysis Pipeline.

Reads CSV result files from the experiment, produces:
  1. Descriptive statistics (mean, SD per stimulus and rating)
  2. Reliability analysis (Cronbach's alpha)
  3. Repeated-measures ANOVA (within-subject design)
  4. Post-hoc pairwise comparisons
  5. Effect sizes (partial eta-squared)
  6. Visualizations (mean plots, CI, violin, bar)

Usage:
  python3 analysis.py results/*.csv                    # analyze specific files
  python3 analysis.py --demo                           # generate demo data + analyze
  python3 analysis.py results.csv -o output_dir        # single file + output dir

Output:
  analysis_output/
    descriptive_stats.csv
    anova_results.csv
    posthoc_results.csv
    reliability.csv
    mean_plot.png
    ci_plot.png
    violin_plot.png
    bar_plot.png
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import argparse, os, sys, json, glob
from typing import Dict, List, Tuple, Optional

# ═══════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════

RATING_COLS = [
    'confident', 'restrained', 'open', 'vulnerable', 'dominant',
    'character_readability'
]

# Try to load stimulus key for labeling
def load_stimulus_key(path='stimuli/stimulus_key.json'):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

STIMULUS_KEY = load_stimulus_key()

# ═══════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════

def load_data(file_paths: List[str]) -> pd.DataFrame:
    """Load and concatenate CSV result files."""
    dfs = []
    for fp in file_paths:
        if os.path.exists(fp):
            df = pd.read_csv(fp)
            dfs.append(df)

    if not dfs:
        raise FileNotFoundError(f"No valid CSV files found in: {file_paths}")

    df = pd.concat(dfs, ignore_index=True)

    # Remove attention-check trials (stimulus_id == '_ATTENTION_')
    df = df[df['stimulus_id'] != '_ATTENTION_'].copy()

    # Convert rating columns to numeric
    for col in RATING_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Convert reaction_time to numeric
    df['reaction_time'] = pd.to_numeric(df['reaction_time'], errors='coerce')

    return df


def generate_demo_data(n_participants: int = 30, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic demo data for testing the pipeline."""
    rng = np.random.default_rng(seed)
    stimuli = [f'S{i:02d}' for i in range(1, 10)]

    # Base values for each stimulus (simulating real parameter effects)
    if STIMULUS_KEY:
        base = {}
        for sid, info in STIMULUS_KEY.items():
            arm = info['arm_openness']
            spine = info['spine_uprightness']
            # Simulate: arm openness affects 'open', 'confident', 'dominant'
            #           spine uprightness affects 'restrained', 'vulnerable'
            base[sid] = {
                'confident': 2.5 + arm * 2.5 + spine * 1.0,
                'restrained': 5.5 - arm * 2.0 - spine * 1.5,
                'open': 2.0 + arm * 3.5 + spine * 0.5,
                'vulnerable': 4.5 - arm * 1.5 + spine * 1.0,
                'dominant': 2.0 + arm * 3.0 + spine * 1.5,
                'character_readability': 3.0 + abs(arm - 0.5) * 2 + abs(spine - 0.5) * 2,
            }
    else:
        # Fallback: random-ish base values
        base = {}
        for i, sid in enumerate(stimuli):
            base[sid] = {
                'confident': 3.0 + rng.random() * 3,
                'restrained': 3.0 + rng.random() * 3,
                'open': 3.0 + rng.random() * 3,
                'vulnerable': 3.0 + rng.random() * 3,
                'dominant': 3.0 + rng.random() * 3,
                'character_readability': 3.0 + rng.random() * 3,
            }

    rows = []
    for pid in range(1, n_participants + 1):
        pid_str = f'P{pid:03d}'
        trial_order = list(range(len(stimuli)))
        rng.shuffle(trial_order)
        for t, sid in enumerate(stimuli):
            row = {
                'participant_id': pid_str,
                'stimulus_id': sid,
                'trial_order': trial_order[t] + 1,
                'reaction_time': rng.integers(1500, 8000),
            }
            for col in RATING_COLS:
                val = base[sid][col] + rng.normal(0, 1.2)
                row[col] = max(1, min(7, round(val)))
            rows.append(row)

    return pd.DataFrame(rows)

# ═══════════════════════════════════════════════════════════════════════
# 1. Descriptive Statistics
# ═══════════════════════════════════════════════════════════════════════

def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean and SD per stimulus and rating dimension."""
    rows = []
    for sid in sorted(df['stimulus_id'].unique()):
        sdf = df[df['stimulus_id'] == sid]
        for col in RATING_COLS:
            vals = sdf[col].dropna()
            rows.append({
                'stimulus_id': sid,
                'rating': col,
                'mean': vals.mean(),
                'sd': vals.std(),
                'n': len(vals),
                'se': vals.std() / np.sqrt(len(vals)),
            })
    return pd.DataFrame(rows)


def print_descriptive(stats_df: pd.DataFrame):
    """Pretty-print descriptive statistics."""
    print('\n' + '=' * 64)
    print('DESCRIPTIVE STATISTICS')
    print('=' * 64)
    for sid in sorted(stats_df['stimulus_id'].unique()):
        sdf = stats_df[stats_df['stimulus_id'] == sid]
        print(f'\n  {sid}:')
        for _, row in sdf.iterrows():
            print(f'    {row["rating"]:<22s}  M={row["mean"]:.2f}  SD={row["sd"]:.2f}  '
                  f'SE={row["se"]:.2f}  n={int(row["n"])}')

# ═══════════════════════════════════════════════════════════════════════
# 2. Reliability Analysis (Cronbach's alpha)
# ═══════════════════════════════════════════════════════════════════════

def cronbach_alpha(df: pd.DataFrame, cols: List[str]) -> float:
    """Compute Cronbach's alpha for a set of items."""
    X = df[cols].dropna()
    k = len(cols)
    if k < 2 or len(X) < 3:
        return np.nan
    var_sum = X.sum(axis=1).var(ddof=1)
    item_vars = X.var(ddof=1).sum()
    if var_sum == 0:
        return np.nan
    return (k / (k - 1)) * (1 - item_vars / var_sum)


def reliability_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Run reliability analyses."""
    rows = []

    # Overall alpha across all 5 trait ratings (excluding character_readability)
    trait_cols = ['confident', 'restrained', 'open', 'vulnerable', 'dominant']
    alpha_all = cronbach_alpha(df, trait_cols)
    rows.append({'analysis': 'cronbach_alpha_all_traits', 'value': alpha_all, 'items': ','.join(trait_cols)})

    # Per-stimulus alpha
    for sid in sorted(df['stimulus_id'].unique()):
        sdf = df[df['stimulus_id'] == sid]
        alpha_s = cronbach_alpha(sdf, trait_cols)
        rows.append({'analysis': f'cronbach_alpha_{sid}', 'value': alpha_s, 'items': ','.join(trait_cols)})

    return pd.DataFrame(rows)


def print_reliability(rel_df: pd.DataFrame):
    """Pretty-print reliability results."""
    print('\n' + '=' * 64)
    print('RELIABILITY ANALYSIS (Cronbach\'s Alpha)')
    print('=' * 64)
    for _, row in rel_df.iterrows():
        label = row['analysis'].replace('cronbach_alpha_', '')
        print(f'  {label:<30s}  α = {row["value"]:.3f}' + (
            '' if pd.isna(row['value']) else
            '  (acceptable)' if row['value'] > 0.7 else '  (low)'
        ))

# ═══════════════════════════════════════════════════════════════════════
# 3. Repeated-Measures ANOVA
# ═══════════════════════════════════════════════════════════════════════

def rm_anova(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-way repeated-measures ANOVA per rating dimension.
    Within-subject factor: stimulus_id.
    """
    rows = []
    participants = df['participant_id'].unique()
    stimuli = sorted(df['stimulus_id'].unique())

    for col in RATING_COLS:
        # Build wide-format data: rows=participants, cols=stimuli
        wide = df.pivot_table(index='participant_id', columns='stimulus_id',
                               values=col, aggfunc='mean')

        # Drop participants with missing data
        wide = wide.dropna()
        n = len(wide)
        k = len(stimuli)

        if n < 3 or k < 2:
            rows.append({
                'rating': col, 'F': np.nan, 'df1': k - 1,
                'df2': (n - 1) * (k - 1), 'p_value': np.nan,
                'partial_eta2': np.nan, 'n': n,
            })
            continue

        # Compute RM ANOVA using scipy
        # Grand mean
        grand_mean = wide.values.mean()

        # SS total
        ss_total = ((wide.values - grand_mean) ** 2).sum()

        # SS subject
        subject_means = wide.values.mean(axis=1)
        ss_subject = k * ((subject_means - grand_mean) ** 2).sum()

        # SS condition (stimulus)
        condition_means = wide.values.mean(axis=0)
        ss_condition = n * ((condition_means - grand_mean) ** 2).sum()

        # SS error
        ss_error = ss_total - ss_subject - ss_condition

        # Degrees of freedom
        df_cond = k - 1
        df_err = (n - 1) * (k - 1)

        # Mean squares
        ms_cond = ss_condition / df_cond
        ms_err = ss_error / df_err if df_err > 0 else 1e-10

        # F statistic
        F = ms_cond / ms_err if ms_err > 0 else np.nan

        # p-value
        if not np.isnan(F) and df_err > 0:
            p = 1 - stats.f.cdf(F, df_cond, df_err)
        else:
            p = np.nan

        # Partial eta-squared
        pes = ss_condition / (ss_condition + ss_error) if (ss_condition + ss_error) > 0 else np.nan

        rows.append({
            'rating': col, 'F': F, 'df1': df_cond, 'df2': df_err,
            'p_value': p, 'partial_eta2': pes, 'n': n,
            'ss_condition': ss_condition, 'ss_error': ss_error,
        })

    return pd.DataFrame(rows)


def print_anova(anova_df: pd.DataFrame):
    """Pretty-print ANOVA results."""
    print('\n' + '=' * 64)
    print('REPEATED-MEASURES ANOVA (within-subject: stimulus_id)')
    print('=' * 64)
    for _, row in anova_df.iterrows():
        sig = ''
        if not pd.isna(row['p_value']):
            sig = '***' if row['p_value'] < .001 else '**' if row['p_value'] < .01 else '*' if row['p_value'] < .05 else 'n.s.'
        print(f'  {row["rating"]:<22s}  F({int(row["df1"])},{int(row["df2"])}) = {row["F"]:.2f}  '
              f'p = {row["p_value"]:.4f} {sig}  η²p = {row["partial_eta2"]:.3f}  n = {int(row["n"])}')

# ═══════════════════════════════════════════════════════════════════════
# 4. Post-hoc Comparisons
# ═══════════════════════════════════════════════════════════════════════

def posthoc_comparisons(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pairwise t-tests between stimuli for each rating dimension.
    Uses paired t-test with Bonferroni correction.
    """
    rows = []
    stimuli = sorted(df['stimulus_id'].unique())

    for col in RATING_COLS:
        wide = df.pivot_table(index='participant_id', columns='stimulus_id',
                               values=col, aggfunc='mean')
        n_comparisons = len(stimuli) * (len(stimuli) - 1) // 2

        for i in range(len(stimuli)):
            for j in range(i + 1, len(stimuli)):
                s1, s2 = stimuli[i], stimuli[j]
                pair = wide[[s1, s2]].dropna()
                if len(pair) < 3:
                    rows.append({
                        'rating': col, 'stimulus_1': s1, 'stimulus_2': s2,
                        't': np.nan, 'p_raw': np.nan, 'p_corrected': np.nan,
                        'mean_diff': np.nan, 'cohens_d': np.nan,
                    })
                    continue

                t_stat, p_raw = stats.ttest_rel(pair[s1], pair[s2])
                p_corr = min(p_raw * n_comparisons, 1.0)
                mean_diff = pair[s1].mean() - pair[s2].mean()
                pooled_sd = np.sqrt((pair[s1].var() + pair[s2].var()) / 2)
                d = mean_diff / pooled_sd if pooled_sd > 0 else 0

                rows.append({
                    'rating': col, 'stimulus_1': s1, 'stimulus_2': s2,
                    't': t_stat, 'p_raw': p_raw, 'p_corrected': p_corr,
                    'mean_diff': mean_diff, 'cohens_d': d,
                })

    return pd.DataFrame(rows)


def print_posthoc(ph_df: pd.DataFrame, alpha: float = 0.05):
    """Print significant post-hoc comparisons."""
    print('\n' + '=' * 64)
    print(f'POST-HOC COMPARISONS (paired t-test, Bonferroni corrected, α={alpha})')
    print('=' * 64)
    sig = ph_df[ph_df['p_corrected'] < alpha].sort_values('p_corrected')
    if len(sig) == 0:
        print('  No significant pairwise differences after correction.')
        return
    for _, row in sig.iterrows():
        print(f'  {row["rating"]:<22s}  {row["stimulus_1"]} vs {row["stimulus_2"]}  '
              f't({int(row["t"]*100)})={row["t"]:.2f}  p_corr={row["p_corrected"]:.4f}  '
              f'd={row["cohens_d"]:.2f}  ΔM={row["mean_diff"]:.2f}')

# ═══════════════════════════════════════════════════════════════════════
# 5. Visualization
# ═══════════════════════════════════════════════════════════════════════

def set_style():
    plt.rcParams.update({
        'figure.facecolor': '#0d0d0d',
        'axes.facecolor': '#111111',
        'axes.edgecolor': '#444444',
        'axes.labelcolor': '#cccccc',
        'text.color': '#cccccc',
        'xtick.color': '#888888',
        'ytick.color': '#888888',
        'grid.color': '#222222',
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 10,
    })


def make_mean_plot(stats_df: pd.DataFrame, output_dir: str):
    """Mean ± SE bar plot per stimulus for each rating."""
    set_style()
    stimuli = sorted(stats_df['stimulus_id'].unique())
    ratings = RATING_COLS

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for ax, col in zip(axes, ratings):
        means, ses, labels = [], [], []
        for sid in stimuli:
            row = stats_df[(stats_df['stimulus_id'] == sid) & (stats_df['rating'] == col)]
            if len(row) > 0:
                means.append(row['mean'].values[0])
                ses.append(row['se'].values[0])
                labels.append(sid)

        x = np.arange(len(labels))
        bars = ax.bar(x, means, yerr=ses, color='#333333', edgecolor='#666666',
                      error_kw={'ecolor': '#999999', 'capsize': 3})
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(col.replace('_', ' ').title())
        ax.set_ylim(1, 7)
        ax.set_ylabel('Mean Rating')
        ax.grid(axis='y', alpha=0.3)

    fig.suptitle('Mean Ratings by Stimulus (± 1 SE)', color='#ffffff', fontsize=14)
    fig.tight_layout()
    path = os.path.join(output_dir, 'mean_plot.png')
    fig.savefig(path, dpi=150, facecolor='#0d0d0d', bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')


def make_ci_plot(df: pd.DataFrame, output_dir: str):
    """95% CI plot per stimulus for each rating."""
    set_style()
    stimuli = sorted(df['stimulus_id'].unique())
    ratings = RATING_COLS

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for ax, col in zip(axes, ratings):
        means, cis_low, cis_high, labels = [], [], [], []
        for sid in stimuli:
            vals = df[df['stimulus_id'] == sid][col].dropna()
            if len(vals) > 1:
                m = vals.mean()
                se = vals.std() / np.sqrt(len(vals))
                ci = 1.96 * se
                means.append(m)
                cis_low.append(m - ci)
                cis_high.append(m + ci)
                labels.append(sid)

        x = np.arange(len(labels))
        ax.errorbar(x, means, yerr=[np.array(means) - np.array(cis_low),
                                     np.array(cis_high) - np.array(means)],
                    fmt='o', color='#ffffff', markersize=6, capsize=4,
                    elinewidth=1.5, ecolor='#aaaaaa')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(col.replace('_', ' ').title())
        ax.set_ylim(1, 7)
        ax.set_ylabel('Mean Rating')
        ax.grid(axis='y', alpha=0.3)

    fig.suptitle('Mean Ratings with 95% Confidence Intervals', color='#ffffff', fontsize=14)
    fig.tight_layout()
    path = os.path.join(output_dir, 'ci_plot.png')
    fig.savefig(path, dpi=150, facecolor='#0d0d0d', bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')


def make_violin_plot(df: pd.DataFrame, output_dir: str):
    """Violin plots for each rating across stimuli."""
    set_style()
    stimuli = sorted(df['stimulus_id'].unique())
    ratings = RATING_COLS

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for ax, col in zip(axes, ratings):
        data = []
        for sid in stimuli:
            vals = df[df['stimulus_id'] == sid][col].dropna().values
            data.append(vals)

        parts = ax.violinplot(data, positions=np.arange(len(stimuli)),
                               showmeans=True, showmedians=False)
        for pc in parts['bodies']:
            pc.set_facecolor('#444444')
            pc.set_alpha(0.7)
        parts['cmeans'].set_color('#ffffff')

        ax.set_xticks(np.arange(len(stimuli)))
        ax.set_xticklabels(stimuli, fontsize=8)
        ax.set_title(col.replace('_', ' ').title())
        ax.set_ylim(0.5, 7.5)
        ax.set_ylabel('Rating')
        ax.grid(axis='y', alpha=0.3)

    fig.suptitle('Rating Distributions by Stimulus', color='#ffffff', fontsize=14)
    fig.tight_layout()
    path = os.path.join(output_dir, 'violin_plot.png')
    fig.savefig(path, dpi=150, facecolor='#0d0d0d', bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')


def make_bar_grid_plot(df: pd.DataFrame, output_dir: str):
    """Compact bar chart grid — one panel per rating, bars = stimuli."""
    set_style()
    stimuli = sorted(df['stimulus_id'].unique())
    ratings = RATING_COLS

    n_rows = 2
    n_cols = 3
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 9))
    axes = axes.flatten()
    colors = plt.cm.Greys(np.linspace(0.3, 0.9, len(stimuli)))

    for ax, col in zip(axes, ratings):
        means, labels = [], []
        for sid in stimuli:
            vals = df[df['stimulus_id'] == sid][col].dropna()
            if len(vals) > 0:
                means.append(vals.mean())
                labels.append(sid)

        x = np.arange(len(labels))
        ax.bar(x, means, color=colors, edgecolor='#555555', linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(col.replace('_', ' ').title())
        ax.set_ylim(1, 7)
        ax.grid(axis='y', alpha=0.2)

    fig.suptitle('Mean Ratings by Stimulus and Dimension', color='#ffffff', fontsize=14)
    fig.tight_layout()
    path = os.path.join(output_dir, 'bar_plot.png')
    fig.savefig(path, dpi=150, facecolor='#0d0d0d', bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')

# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def run_analysis(df: pd.DataFrame, output_dir: str = 'analysis_output'):
    """Run full analysis pipeline."""
    os.makedirs(output_dir, exist_ok=True)

    print(f'\n{"="*64}')
    print(f'BIOLOGICAL-MOTION PERCEPTION — ANALYSIS REPORT')
    print(f'Participants: {df["participant_id"].nunique()}')
    print(f'Observations: {len(df)}')
    print(f'Stimuli: {df["stimulus_id"].nunique()}')
    print(f'{"="*64}')

    # 1. Descriptive
    desc = descriptive_stats(df)
    desc.to_csv(os.path.join(output_dir, 'descriptive_stats.csv'), index=False)
    print_descriptive(desc)

    # 2. Reliability
    rel = reliability_analysis(df)
    rel.to_csv(os.path.join(output_dir, 'reliability.csv'), index=False)
    print_reliability(rel)

    # 3. RM ANOVA
    anova = rm_anova(df)
    anova.to_csv(os.path.join(output_dir, 'anova_results.csv'), index=False)
    print_anova(anova)

    # 4. Post-hoc
    posthoc = posthoc_comparisons(df)
    posthoc.to_csv(os.path.join(output_dir, 'posthoc_results.csv'), index=False)
    print_posthoc(posthoc)

    # 5. Visualization
    print(f'\n{"="*64}')
    print('GENERATING FIGURES')
    print(f'{"="*64}')
    make_mean_plot(desc, output_dir)
    make_ci_plot(df, output_dir)
    make_violin_plot(df, output_dir)
    make_bar_grid_plot(df, output_dir)

    print(f'\nAll outputs saved to: {output_dir}/')
    return desc, rel, anova, posthoc


def main():
    ap = argparse.ArgumentParser(
        description='Biological-Motion Perception Experiment — Analysis Pipeline')
    ap.add_argument('files', nargs='*', default=[],
                    help='CSV result files to analyze')
    ap.add_argument('-o', '--output', default='analysis_output',
                    help='Output directory (default: analysis_output/)')
    ap.add_argument('--demo', action='store_true',
                    help='Generate and analyze synthetic demo data')
    ap.add_argument('--n-demo', type=int, default=30,
                    help='Number of participants for demo data (default: 30)')

    args = ap.parse_args()

    if args.demo:
        print('Generating synthetic demo data...')
        df = generate_demo_data(n_participants=args.n_demo)
        demo_path = 'demo_data.csv'
        df.to_csv(demo_path, index=False)
        print(f'Demo data saved to {demo_path} ({len(df)} rows)')
    elif args.files:
        df = load_data(args.files)
    else:
        # Try default patterns
        patterns = ['results/*.csv', '*.csv', '../results/*.csv']
        found = []
        for pat in patterns:
            found.extend(glob.glob(pat))
        if found:
            df = load_data(found)
        else:
            print('No data files found. Use --demo to generate demo data, '
                  'or provide CSV file paths.')
            print('Example: python3 analysis.py results/P001_results.csv')
            sys.exit(1)

    run_analysis(df, args.output)


if __name__ == '__main__':
    main()
