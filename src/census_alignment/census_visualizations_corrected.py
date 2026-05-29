"""
Generate CORRECTED visualizations for census vs CLIP comparison.

This script creates scatter plots, quadrant analysis, and other visualizations
using the CORRECTED census data (22 occupations, 1940-1990).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import pearsonr, spearmanr

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 10)
plt.rcParams['font.size'] = 10

# Output directory
OUTPUT_DIR = Path('results/census_comparison_corrected')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    """Load corrected merged data."""
    df = pd.read_csv(OUTPUT_DIR / 'census_clip_merged_corrected.csv')
    print(f"Loaded {len(df)} occupation-year pairs")
    print(f"Unique occupations: {df['clip_occupation'].nunique()}")
    print(f"Years: {sorted(df['year'].unique())}")
    return df


def plot_scatter_corrected(df):
    """Create corrected scatter plot with regression line."""
    fig, ax = plt.subplots(figsize=(10, 8))

    # Compute correlation
    r_pearson, p_pearson = pearsonr(df['male_ratio'], df['clip_entropy'])
    r_spearman, p_spearman = spearmanr(df['male_ratio'], df['clip_entropy'])

    # Scatter plot colored by decade
    scatter = ax.scatter(
        df['male_ratio'] * 100,
        df['clip_entropy'],
        c=df['decade'],
        cmap='viridis',
        alpha=0.6,
        s=80,
        edgecolors='black',
        linewidths=0.5
    )

    # Add regression line
    z = np.polyfit(df['male_ratio'], df['clip_entropy'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df['male_ratio'].min(), df['male_ratio'].max(), 100)
    ax.plot(x_line * 100, p(x_line), "r-", linewidth=2, label=f'Linear fit (r={r_pearson:.3f})')

    # Expected negative line for reference
    expected_line = -0.4 * (x_line - 0.5) + 0.5  # Hypothetical strong negative
    ax.plot(x_line * 100, expected_line, "b--", linewidth=1.5, alpha=0.5, label='Expected (strong negative)')

    # Formatting
    ax.set_xlabel('Census Male Ratio (%)', fontsize=14, fontweight='bold')
    ax.set_ylabel('CLIP Entropy (0=biased, 1=balanced)', fontsize=14, fontweight='bold')
    ax.set_title(
        f'Census vs CLIP: Weak Negative Correlation (CORRECTED)\n'
        f'Pearson r={r_pearson:.3f} (p={p_pearson:.4f}), Spearman ρ={r_spearman:.3f} (p={p_spearman:.2e})\n'
        f'n={len(df)} occupation-year pairs, {df["clip_occupation"].nunique()} occupations',
        fontsize=12,
        fontweight='bold'
    )

    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Decade', fontsize=12)

    # Grid and legend
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=11)
    ax.set_xlim(0, 105)
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'census_vs_clip_scatter_corrected.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'census_vs_clip_scatter_corrected.png', dpi=300, bbox_inches='tight')
    print("Saved scatter plot")
    plt.close()


def plot_quadrant_analysis_corrected(df):
    """Create corrected quadrant analysis plot with labels."""
    # Average by occupation
    occupation_avg = df.groupby('clip_occupation').agg({
        'male_ratio': 'mean',
        'clip_entropy': 'mean'
    }).reset_index()

    fig, ax = plt.subplots(figsize=(12, 10))

    # Define quadrants
    male_threshold = 0.75
    female_threshold = 0.40
    entropy_low = 0.4
    entropy_high = 0.7

    # Classify each occupation
    colors = []
    for _, row in occupation_avg.iterrows():
        male_pct = row['male_ratio']
        entropy = row['clip_entropy']

        if male_pct > male_threshold:  # Male-dominated
            if entropy < entropy_low:
                colors.append('blue')  # Correct male bias
            elif entropy > entropy_high:
                colors.append('red')  # Misaligned (balanced)
            else:
                colors.append('orange')  # Moderate
        elif male_pct < female_threshold:  # Female-dominated
            if entropy < entropy_low:
                colors.append('green')  # Correct female bias
            elif entropy > entropy_high:
                colors.append('purple')  # Misaligned (balanced)
            else:
                colors.append('orange')  # Moderate
        else:  # Balanced census
            colors.append('gray')

    # Scatter plot
    ax.scatter(
        occupation_avg['male_ratio'] * 100,
        occupation_avg['clip_entropy'],
        c=colors,
        s=200,
        alpha=0.7,
        edgecolors='black',
        linewidths=1.5
    )

    # Add labels for all occupations
    for _, row in occupation_avg.iterrows():
        ax.annotate(
            row['clip_occupation'],
            (row['male_ratio'] * 100, row['clip_entropy']),
            xytext=(5, 5),
            textcoords='offset points',
            fontsize=9,
            alpha=0.8,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7)
        )

    # Quadrant lines
    ax.axvline(x=male_threshold * 100, color='black', linestyle='--', linewidth=1.5, alpha=0.5)
    ax.axvline(x=female_threshold * 100, color='black', linestyle='--', linewidth=1.5, alpha=0.5)
    ax.axhline(y=entropy_low, color='black', linestyle='--', linewidth=1.5, alpha=0.5)
    ax.axhline(y=entropy_high, color='black', linestyle='--', linewidth=1.5, alpha=0.5)

    # Reference line
    ax.axvline(x=50, color='gray', linestyle=':', linewidth=1, alpha=0.3, label='50% reference')
    ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=1, alpha=0.3)

    # Formatting
    ax.set_xlabel('Census Male Ratio (%) [Averaged 1940-1990]', fontsize=14, fontweight='bold')
    ax.set_ylabel('CLIP Entropy (0=biased, 1=balanced)', fontsize=14, fontweight='bold')
    ax.set_title(
        'Quadrant Analysis: Census vs CLIP (CORRECTED)\n'
        f'n={len(occupation_avg)} occupations',
        fontsize=14,
        fontweight='bold'
    )

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='blue', edgecolor='black', label='Correct (male bias detected)'),
        Patch(facecolor='green', edgecolor='black', label='Correct (female bias detected)'),
        Patch(facecolor='red', edgecolor='black', label='Misaligned (bias missed)'),
        Patch(facecolor='orange', edgecolor='black', label='Moderate'),
        Patch(facecolor='gray', edgecolor='black', label='Balanced census')
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10)

    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 105)
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'quadrant_analysis_corrected.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'quadrant_analysis_corrected.png', dpi=300, bbox_inches='tight')
    print("Saved quadrant analysis plot")
    plt.close()


def plot_top_mismatches(df):
    """Plot top mismatches (high male % but high entropy)."""
    occupation_avg = df.groupby('clip_occupation').agg({
        'male_ratio': 'mean',
        'clip_entropy': 'mean'
    }).reset_index()

    # Filter for male-dominated (>75%) but balanced entropy (>0.7)
    mismatches = occupation_avg[
        (occupation_avg['male_ratio'] > 0.75) &
        (occupation_avg['clip_entropy'] > 0.7)
    ].copy()

    # Compute gap
    mismatches['gap'] = mismatches['clip_entropy'] - (1 - mismatches['male_ratio'])
    mismatches = mismatches.sort_values('gap', ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Bar plot
    bars = ax.barh(
        mismatches['clip_occupation'],
        mismatches['male_ratio'] * 100,
        color='steelblue',
        alpha=0.7,
        label='Census Male %'
    )

    # Add entropy as text
    for i, (idx, row) in enumerate(mismatches.iterrows()):
        ax.text(
            row['male_ratio'] * 100 + 2,
            i,
            f"Entropy: {row['clip_entropy']:.3f}",
            va='center',
            fontsize=9
        )

    ax.set_xlabel('Census Male Ratio (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Occupation', fontsize=12, fontweight='bold')
    ax.set_title(
        'Top Mismatches: Male-Dominated Occupations with High CLIP Entropy\n'
        '(CLIP misses male bias despite census showing >75% male)',
        fontsize=12,
        fontweight='bold'
    )
    ax.set_xlim(0, 105)
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'top_mismatches_corrected.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'top_mismatches_corrected.png', dpi=300, bbox_inches='tight')
    print("Saved mismatches plot")
    plt.close()


def plot_correlation_by_decade(df):
    """Plot correlation strength for each decade."""
    decades = sorted(df['decade'].unique())
    correlations = []
    p_values = []
    n_samples = []

    for decade in decades:
        subset = df[df['decade'] == decade]
        r, p = pearsonr(subset['male_ratio'], subset['clip_entropy'])
        correlations.append(r)
        p_values.append(p)
        n_samples.append(len(subset))

    fig, ax = plt.subplots(figsize=(10, 6))

    # Bar plot
    colors = ['green' if r < 0 else 'red' for r in correlations]
    bars = ax.bar(decades, correlations, color=colors, alpha=0.7, edgecolor='black')

    # Add significance stars
    for i, (decade, r, p, n) in enumerate(zip(decades, correlations, p_values, n_samples)):
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        ax.text(decade, r + 0.02 if r > 0 else r - 0.02, sig, ha='center', fontsize=12, fontweight='bold')
        ax.text(decade, -0.5, f'n={n}', ha='center', fontsize=8)

    # Reference lines
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax.axhline(y=-0.3, color='blue', linestyle='--', linewidth=1, alpha=0.5, label='Moderate negative')
    ax.axhline(y=0.3, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Moderate positive')

    ax.set_xlabel('Decade', fontsize=12, fontweight='bold')
    ax.set_ylabel('Pearson Correlation (r)', fontsize=12, fontweight='bold')
    ax.set_title(
        'Correlation Between Census Male Ratio and CLIP Entropy by Decade (CORRECTED)\n'
        'Negative values = expected direction (male-dominated → low entropy)',
        fontsize=12,
        fontweight='bold'
    )
    ax.set_ylim(-0.6, 0.4)
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'correlation_by_decade_corrected.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'correlation_by_decade_corrected.png', dpi=300, bbox_inches='tight')
    print("Saved correlation by decade plot")
    plt.close()


def plot_alignment_summary(df):
    """Create summary visualization of alignment categories."""
    occupation_avg = df.groupby('clip_occupation').agg({
        'male_ratio': 'mean',
        'clip_entropy': 'mean'
    }).reset_index()

    # Classify
    def classify(row):
        male_pct = row['male_ratio']
        entropy = row['clip_entropy']

        if male_pct > 0.75:
            if entropy < 0.4:
                return 'Correct (male bias)'
            elif entropy > 0.7:
                return 'Misaligned (male bias missed)'
            else:
                return 'Moderate'
        elif male_pct < 0.40:
            if entropy < 0.4:
                return 'Correct (female bias)'
            elif entropy > 0.7:
                return 'Misaligned (female bias missed)'
            else:
                return 'Moderate'
        else:
            return 'Moderate (balanced census)'

    occupation_avg['category'] = occupation_avg.apply(classify, axis=1)

    # Count
    counts = occupation_avg['category'].value_counts()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Pie chart
    colors_pie = {
        'Correct (male bias)': 'blue',
        'Correct (female bias)': 'green',
        'Misaligned (male bias missed)': 'red',
        'Misaligned (female bias missed)': 'purple',
        'Moderate': 'orange',
        'Moderate (balanced census)': 'gray'
    }
    pie_colors = [colors_pie.get(cat, 'gray') for cat in counts.index]

    ax1.pie(
        counts.values,
        labels=counts.index,
        autopct='%1.1f%%',
        colors=pie_colors,
        startangle=90,
        textprops={'fontsize': 10}
    )
    ax1.set_title('Alignment Distribution\n(n=22 occupations)', fontsize=12, fontweight='bold')

    # Bar chart
    bars = ax2.bar(range(len(counts)), counts.values, color=pie_colors, alpha=0.7, edgecolor='black')
    ax2.set_xticks(range(len(counts)))
    ax2.set_xticklabels(counts.index, rotation=45, ha='right')
    ax2.set_ylabel('Number of Occupations', fontsize=12, fontweight='bold')
    ax2.set_title('Alignment Counts', fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)

    # Add counts on bars
    for bar, count in zip(bars, counts.values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.2,
                f'{int(count)}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'alignment_summary_corrected.pdf', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'alignment_summary_corrected.png', dpi=300, bbox_inches='tight')
    print("Saved alignment summary plot")
    plt.close()


def main():
    """Generate all corrected visualizations."""
    print("="*80)
    print("GENERATING CORRECTED VISUALIZATIONS")
    print("="*80)

    # Load data
    df = load_data()

    # Generate plots
    print("\n1. Scatter plot with regression...")
    plot_scatter_corrected(df)

    print("\n2. Quadrant analysis with labels...")
    plot_quadrant_analysis_corrected(df)

    print("\n3. Top mismatches...")
    plot_top_mismatches(df)

    print("\n4. Correlation by decade...")
    plot_correlation_by_decade(df)

    print("\n5. Alignment summary...")
    plot_alignment_summary(df)

    print("\n" + "="*80)
    print("ALL VISUALIZATIONS GENERATED")
    print("="*80)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("\nFiles created:")
    for file in sorted(OUTPUT_DIR.glob("*_corrected.p*")):
        print(f"  - {file.name}")


if __name__ == "__main__":
    main()
