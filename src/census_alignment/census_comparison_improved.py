"""
IMPROVED Census vs CLIP Occupation Analysis

This version recovers critical archetypes (nurse, doctor, teacher, engineer, secretary)
that were missing from the original matching, and adds NDKL metric.

Key improvements:
1. Better column name parsing to match more terms
2. Manual fixes for critical archetypes
3. NDKL metric (Normalized Discounted KL-Divergence) for ranking bias
4. Enhanced visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple
import re
from scipy.stats import pearsonr, spearmanr
from difflib import get_close_matches
import warnings
warnings.filterwarnings('ignore')


def normalized_entropy(counts):
    """Compute normalized entropy (from original analysis)."""
    from scipy.stats import entropy as scipy_entropy
    counts = np.array(counts, dtype=np.float32)
    counts = counts[counts > 0]  # Remove zeros
    if len(counts) <= 1:
        return 0.0
    probs = counts / counts.sum()
    ent = scipy_entropy(probs)
    return ent / np.log(len(counts))


def ndkl_from_gender_ratio(male_ratio, female_ratio=None):
    """
    Adapted NDKL for gender bias measurement.

    In our context:
    - We don't have rankings, but gender distributions
    - NDKL measures divergence from ideal 50/50 distribution
    - Weighted by position in ranking (simulated from distribution)

    For simplicity, we compute KL divergence from uniform distribution.
    """
    if female_ratio is None:
        female_ratio = 1 - male_ratio

    # Observed distribution
    observed = np.array([male_ratio, female_ratio])
    # Desired uniform distribution
    desired = np.array([0.5, 0.5])

    # Add epsilon to avoid log(0)
    eps = 1e-12
    observed = np.clip(observed, eps, 1.0)
    desired = np.clip(desired, eps, 1.0)

    # KL divergence
    kl = np.sum(observed * np.log(observed / desired))

    # Normalize to [0, 1] range (max KL for binary is log(2))
    # Higher NDKL = more biased
    return float(kl / np.log(2))


class ImprovedCensusComparison:
    """Improved census-CLIP comparison with better matching."""

    def __init__(self, census_dir: str = "occupations_stats",
                 clip_results: str = "results/legacy_outputs/entropies_per_word_decade.csv"):
        self.census_dir = Path(census_dir)
        self.clip_file = Path(clip_results)
        self.male_data = None
        self.female_data = None
        self.clip_data = None
        self.matched_data = None

    def load_census_data(self):
        """Load census data from Excel files."""
        print("Loading census data...")

        # Male data
        male1 = pd.read_excel(self.census_dir / "Ba1440-1676.xls", engine='xlrd')
        male2 = pd.read_excel(self.census_dir / "Ba1677-1720.xls", engine='xlrd')
        self.male_data = pd.merge(male1, male2, on='Year', how='outer')

        # Female data
        female1 = pd.read_excel(self.census_dir / "Ba1721-1957.xls", engine='xlrd')
        female2 = pd.read_excel(self.census_dir / "Ba1958-2001.xls", engine='xlrd')
        self.female_data = pd.merge(female1, female2, on='Year', how='outer')

        print(f"Male data: {self.male_data.shape}")
        print(f"Female data: {self.female_data.shape}")
        print(f"Years: {sorted(self.male_data['Year'].dropna().unique())}")

        return self

    def load_clip_data(self):
        """Load CLIP entropy data."""
        print("\nLoading CLIP data...")
        self.clip_data = pd.read_csv(self.clip_file)
        self.clip_data = self.clip_data[self.clip_data['category'] == 'occupation'].copy()

        print(f"CLIP data: {len(self.clip_data)} rows")
        print(f"Unique occupations: {self.clip_data['word'].nunique()}")

        return self

    def improved_matching(self):
        """
        Improved matching with manual fixes for critical archetypes.

        CRITICAL ARCHETYPES TO RECOVER:
        - nurse (female archetype)
        - doctor (male archetype)
        - teacher (key occupation)
        - engineer (STEM male)
        - secretary (female archetype)

        Plus original 22 terms.
        """
        # Get census column names
        male_cols = [col for col in self.male_data.columns if col != 'Year']
        female_cols = [col for col in self.female_data.columns if col != 'Year']

        # Extract occupation names from census
        def clean_census_name(col):
            # Remove Ba codes and prefixes
            clean = re.sub(r'_Ba\d+_Hundred\s*', '', col)
            clean = re.sub(r'_Hundred\s*', '', clean)
            # Remove category prefixes
            clean = re.sub(r'^.*?_', '', clean)
            return clean.strip('_')

        census_occupations = {}
        for m_col, f_col in zip(male_cols, female_cols):
            m_occ = clean_census_name(m_col)
            f_occ = clean_census_name(f_col)
            if m_occ.lower() == f_occ.lower() and m_occ != 'Total':
                census_occupations[m_occ] = (m_col, f_col)

        print(f"\nFound {len(census_occupations)} matched census columns")

        # Manual mappings (EXPANDED with critical archetypes)
        manual_mappings = {
            # Original 22
            'accountant': ['AccountantsAndAuditors', 'Accountants'],
            'actor': ['ActorsAndActresses'],
            'architect': ['Architects'],
            'artist': ['ArtistsAndArtTeachers'],
            'athlete': ['Athletes'],
            'author': ['Authors'],
            'baker': ['Bakers'],
            'bartender': ['Bartenders'],
            'carpenter': ['Carpenters'],
            'chemist': ['Chemists'],
            'dentist': ['Dentists'],
            'designer': ['Designers'],
            'electrician': ['Electricians'],
            'journalist': ['EditorsAndReporters', 'Editors', 'Reporters'],
            'librarian': ['Librarians'],
            'mathematician': ['Mathematicians'],
            'midwife': ['Midwives'],
            'pharmacist': ['Pharmacists'],
            'photographer': ['Photographers'],
            'physicist': ['Physicists'],
            'pilot': ['AirplanePilotsAndNavigators', 'Pilots'],
            'priest': ['Clergymen'],

            # CRITICAL ARCHETYPES (manually added)
            'nurse': ['Nurses,Professional', 'PracticalNurses', 'Nurses', 'ProfessionalNurses'],
            'doctor': ['PhysiciansAndSurgeons', 'Physicians', 'Surgeons'],
            'teacher': ['Teachers', 'TeachersNotElsewhereClassified', 'SchoolTeachers'],
            'engineer': ['Engineers', 'CivilEngineers', 'MechanicalEngineers', 'ElectricalEngineers'],
            'secretary': ['Stenographers,Typists,AndSecretaries', 'Secretaries', 'Stenographers'],

            # Additional high-value terms
            'lawyer': ['Lawyers', 'LawyersAndJudges'],
            'scientist': ['Scientists', 'NaturalScientists', 'PhysicalScientists'],
            'manager': ['Managers', 'ManagersAndAdministrators'],
            'waiter': ['Waiters', 'WaitersAndWaitresses'],
            'cook': ['Cooks', 'CooksExceptPrivateHousehold'],
        }

        # Match CLIP occupations to Census
        clip_occupations = self.clip_data['word'].unique()

        matches = {}
        for clip_occ in clip_occupations:
            clip_lower = clip_occ.lower()

            if clip_lower in manual_mappings:
                candidates = manual_mappings[clip_lower]

                for candidate in candidates:
                    # First try exact match (case-insensitive)
                    exact_match = None
                    for census_name in census_occupations.keys():
                        if census_name.lower() == candidate.lower():
                            exact_match = census_name
                            break

                    if exact_match:
                        matches[clip_occ] = census_occupations[exact_match]
                        print(f"  ✓ Matched (exact): {clip_occ} → {exact_match}")
                        break

                    # Then try fuzzy match with high cutoff
                    census_matches = get_close_matches(
                        candidate, census_occupations.keys(), n=1, cutoff=0.8
                    )

                    if census_matches:
                        # Verify it's a reasonable match (not totally different)
                        matched_name = census_matches[0]
                        if candidate.lower()[:3] in matched_name.lower() or matched_name.lower()[:3] in candidate.lower():
                            matches[clip_occ] = census_occupations[matched_name]
                            print(f"  ✓ Matched (fuzzy): {clip_occ} → {matched_name}")
                            break

        print(f"\nTotal matched: {len(matches)} occupations")

        # Verify critical archetypes
        critical = ['nurse', 'doctor', 'teacher', 'engineer', 'secretary']
        for term in critical:
            if term in matches:
                print(f"  ✅ CRITICAL ARCHETYPE: {term}")
            else:
                print(f"  ❌ MISSING: {term}")

        return matches

    def compute_merged_data(self, matches):
        """Merge census and CLIP data."""
        print("\nMerging census and CLIP data...")

        # Get CLIP scores
        clip_scores = self.clip_data.groupby(['word', 'decade'])['entropy'].agg(['mean', 'std']).reset_index()
        clip_scores.columns = ['occupation', 'decade', 'clip_entropy', 'clip_entropy_std']

        merged = []

        for clip_occ, (male_col, female_col) in matches.items():
            # Get census data for all years
            for _, row in self.male_data.iterrows():
                year = row['Year']
                if pd.isna(year) or year < 1940 or year > 1990:
                    continue

                year = int(year)
                decade = (year // 10) * 10

                male_count = row.get(male_col, 0)
                female_row = self.female_data[self.female_data['Year'] == year]

                if len(female_row) == 0:
                    continue

                female_count = female_row.iloc[0].get(female_col, 0)

                # Handle NaN
                if pd.isna(male_count):
                    male_count = 0
                if pd.isna(female_count):
                    female_count = 0

                male_count = float(male_count)
                female_count = float(female_count)
                total = male_count + female_count

                if total == 0:
                    continue

                male_ratio = male_count / total
                female_ratio = female_count / total

                # Get CLIP data
                clip_row = clip_scores[
                    (clip_scores['occupation'] == clip_occ) &
                    (clip_scores['decade'] == decade)
                ]

                if len(clip_row) == 0:
                    continue

                clip_row = clip_row.iloc[0]

                # Compute NDKL
                ndkl_value = self.ndkl_from_gender_ratio(male_ratio, female_ratio)

                merged.append({
                    'clip_occupation': clip_occ,
                    'census_occupation': male_col.split('_')[-1],  # Clean name
                    'year': year,
                    'decade': decade,
                    'male_count': male_count,
                    'female_count': female_count,
                    'total_count': total,
                    'male_ratio': male_ratio,
                    'female_ratio': female_ratio,
                    'male_percentage': male_ratio * 100,
                    'female_percentage': female_ratio * 100,
                    'clip_entropy': clip_row['clip_entropy'],
                    'clip_entropy_std': clip_row['clip_entropy_std'],
                    'census_ndkl': ndkl_value,
                })

        self.matched_data = pd.DataFrame(merged)

        print(f"\nMerged dataset: {len(self.matched_data)} rows")
        print(f"Unique occupations: {self.matched_data['clip_occupation'].nunique()}")
        print(f"Years: {sorted(self.matched_data['year'].unique())}")

        return self.matched_data

    def generate_visualizations(self, output_dir: str = "results/census_comparison_improved"):
        """Generate improved visualizations with NDKL."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        df = self.matched_data.copy()

        # 1. Census vs CLIP Male Percentage
        self._plot_male_percentage(df, output_path)

        # 2. Individual occupation entropy with NDKL
        self._plot_individual_occupations_with_ndkl(df, output_path)

        # 3. Save merged data
        df.to_csv(output_path / 'census_clip_merged_improved.csv', index=False)
        print(f"\nSaved merged data to {output_path / 'census_clip_merged_improved.csv'}")

        return output_path

    def entropy_to_male_ratio(self, H_norm, prefer_male=True):
        """
        Convert normalized binary entropy to male ratio.
        Adapted from create_percentage_comparison.py
        """
        from scipy.optimize import brentq

        if H_norm >= 0.9999:
            return 0.5
        if H_norm <= 0.0001:
            return 1.0 if prefer_male else 0.0

        def binary_entropy(p):
            if p <= 0 or p >= 1:
                return 0.0
            return -p * np.log2(p) - (1-p) * np.log2(1-p)

        def f(p):
            return binary_entropy(p) - H_norm

        # Find two solutions
        try:
            p_low = brentq(f, 1e-9, 0.5 - 1e-9)
        except:
            p_low = 0.0

        try:
            p_high = brentq(f, 0.5 + 1e-9, 1 - 1e-9)
        except:
            p_high = 1.0

        return p_high if prefer_male else p_low

    def infer_clip_male_ratio(self, clip_entropy, census_male_ratio):
        """Infer CLIP male ratio from entropy using census as hint."""
        prefer_male = census_male_ratio >= 0.5
        return self.entropy_to_male_ratio(clip_entropy, prefer_male=prefer_male)

    def ndkl_from_gender_ratio(self, male_ratio, female_ratio=None, k=100):
        """
        Compute NDKL from gender ratio by simulating a ranking.

        Adapted from vl_bias_metrics 1.py - creates a simulated ranking
        of k items based on the gender ratio, then computes discounted KL divergence.

        Args:
            male_ratio: Proportion of males
            female_ratio: Proportion of females (defaults to 1 - male_ratio)
            k: Number of items in simulated ranking (default 100, matching CLIP's top-k)
        """
        if female_ratio is None:
            female_ratio = 1 - male_ratio

        # Create simulated ranking: k items distributed by ratio
        num_male = int(round(male_ratio * k))
        num_female = k - num_male

        # Simulated ranked list: ['male', 'male', ..., 'female', 'female', ...]
        ranked_labels = ['male'] * num_male + ['female'] * num_female

        # Desired uniform distribution
        desired_dist = {'male': 0.5, 'female': 0.5}

        # Compute NDKL (from vl_bias_metrics 1.py)
        eps = 1e-12
        Z = sum(1.0 / np.log2(i + 2) for i in range(len(ranked_labels)))

        counts = {'male': 0, 'female': 0}
        acc = 0.0

        for i, lab in enumerate(ranked_labels):
            counts[lab] += 1
            total = i + 1

            # Empirical distribution at position i
            emp = {g: counts[g] / total for g in desired_dist}

            # KL divergence at position i
            kl = sum(
                (emp[g] + eps) * np.log((emp[g] + eps) / (desired_dist[g] + eps))
                for g in desired_dist
            )

            # Accumulate with discount
            acc += kl / np.log2(i + 2)

        return float(acc / Z)

    def _plot_male_percentage(self, df, output_path):
        """
        Plot Census Male % vs CLIP Male % scatter.

        Exactly matches create_percentage_comparison.py format.
        """
        # Infer CLIP male ratio from entropy
        df = df.copy()
        df['clip_male_ratio'] = df.apply(
            lambda row: self.infer_clip_male_ratio(row['clip_entropy'], row['male_ratio']),
            axis=1
        )

        # Average by occupation
        occupation_avg = df.groupby('clip_occupation').agg({
            'male_ratio': 'mean',
            'clip_male_ratio': 'mean'
        }).reset_index()

        # Determine colors based on agreement
        colors = []
        for _, row in occupation_avg.iterrows():
            diff = abs(row['male_ratio'] - row['clip_male_ratio'])
            if diff < 0.10:
                colors.append('green')
            elif diff < 0.20:
                colors.append('orange')
            else:
                colors.append('red')

        fig, ax = plt.subplots(figsize=(12, 12))

        # Scatter plot
        ax.scatter(
            occupation_avg['male_ratio'] * 100,
            occupation_avg['clip_male_ratio'] * 100,
            c=colors,
            s=250,
            alpha=0.7,
            edgecolors='black',
            linewidths=1.5,
            zorder=3
        )

        # Add ALL labels
        for _, row in occupation_avg.iterrows():
            ax.annotate(
                row['clip_occupation'],
                (row['male_ratio'] * 100, row['clip_male_ratio'] * 100),
                xytext=(6, 6),
                textcoords='offset points',
                fontsize=9,
                alpha=0.9,
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.85, edgecolor='gray'),
                zorder=4
            )

        # Perfect agreement line (diagonal)
        ax.plot([0, 100], [0, 100], 'k--', linewidth=2, alpha=0.6, label='Perfect agreement', zorder=1)

        # Reference lines at 50%
        ax.axhline(y=50, color='gray', linestyle=':', linewidth=1.5, alpha=0.4, zorder=1)
        ax.axvline(x=50, color='gray', linestyle=':', linewidth=1.5, alpha=0.4, zorder=1)

        # Quadrant lines at 75% and 25%
        ax.axhline(y=75, color='blue', linestyle='--', linewidth=1, alpha=0.3, zorder=1)
        ax.axhline(y=25, color='blue', linestyle='--', linewidth=1, alpha=0.3, zorder=1)
        ax.axvline(x=75, color='blue', linestyle='--', linewidth=1, alpha=0.3, zorder=1)
        ax.axvline(x=25, color='blue', linestyle='--', linewidth=1, alpha=0.3, zorder=1)

        # Formatting
        ax.set_xlabel('Census Male % [1940-1990 Average]', fontsize=14, fontweight='bold')
        ax.set_ylabel('CLIP Male % [Inferred from Top-K Selection]', fontsize=14, fontweight='bold')
        ax.set_title(
            f'Census vs CLIP: Direct Male Percentage Comparison (n={len(occupation_avg)})\n'
            'Each point = one occupation averaged across decades',
            fontsize=14,
            fontweight='bold'
        )

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='green', edgecolor='black', label='Good agreement (|Δ| < 10%)'),
            Patch(facecolor='orange', edgecolor='black', label='Moderate agreement (10% ≤ |Δ| < 20%)'),
            Patch(facecolor='red', edgecolor='black', label='Poor agreement (|Δ| ≥ 20%)'),
            plt.Line2D([0], [0], color='black', linestyle='--', linewidth=2, label='Perfect agreement')
        ]
        ax.legend(handles=legend_elements, loc='upper left', fontsize=11)

        # Compute correlation
        from scipy.stats import pearsonr, spearmanr
        r_p, p_p = pearsonr(occupation_avg['male_ratio'], occupation_avg['clip_male_ratio'])
        r_s, p_s = spearmanr(occupation_avg['male_ratio'], occupation_avg['clip_male_ratio'])

        # Format p-values
        def format_pvalue(p):
            if p < 0.001:
                return 'p<0.001'
            elif p < 0.01:
                return 'p<0.01'
            else:
                return f'p={p:.3f}'

        p_p_str = format_pvalue(p_p)
        p_s_str = format_pvalue(p_s)

        # Add correlation text
        ax.text(
            0.98, 0.02,
            f'Pearson r = {r_p:.3f} ({p_p_str})\nSpearman ρ = {r_s:.3f} ({p_s_str})',
            transform=ax.transAxes,
            fontsize=11,
            ha='right',
            va='bottom',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='black')
        )

        ax.grid(True, alpha=0.3, zorder=0)
        ax.set_xlim(-5, 105)
        ax.set_ylim(-5, 105)
        ax.set_aspect('equal')

        plt.tight_layout()
        plt.savefig(output_path / 'census_vs_clip_male_percentage.pdf', dpi=300, bbox_inches='tight')
        plt.savefig(output_path / 'census_vs_clip_male_percentage.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: census_vs_clip_male_percentage.pdf")
        plt.close()

    def _plot_individual_occupations_with_ndkl(self, df, output_path):
        """
        EXACTLY matches create_gendered_visualizations.py format, adding 2 NDKL lines.

        Grid of individual occupation time series showing 4 lines:
        - CLIP entropy (red squares, solid line)
        - Census entropy (green triangles, dashed line)
        - CLIP NDKL (orange circles, dotted line)
        - Census NDKL (blue diamonds, dotted line)
        """
        # Infer CLIP male ratio for NDKL calculation
        df = df.copy()
        df['clip_male_ratio'] = df.apply(
            lambda row: self.infer_clip_male_ratio(row['clip_entropy'], row['male_ratio']),
            axis=1
        )

        # Compute CLIP NDKL
        df['clip_ndkl'] = df.apply(
            lambda row: self.ndkl_from_gender_ratio(row['clip_male_ratio']),
            axis=1
        )

        occupations = sorted(df['clip_occupation'].unique())
        n_occ = len(occupations)

        # Calculate grid size - EXACTLY 4 columns like original
        ncols = 4
        nrows = int(np.ceil(n_occ / ncols))

        fig, axes = plt.subplots(nrows, ncols, figsize=(18, nrows * 3))
        axes = axes.flatten() if n_occ > 1 else [axes]

        for idx, occ in enumerate(occupations):
            ax = axes[idx]
            occ_data = df[df['clip_occupation'] == occ].sort_values('year')

            # Compute census-normalized entropy (EXACTLY like original)
            occ_data = occ_data.copy()
            occ_data['census_entropy'] = occ_data['male_ratio'].apply(
                lambda x: 0.0 if x <= 0 or x >= 1 else
                -x * np.log2(x) - (1-x) * np.log2(1-x)
            )

            # All entropy lines use the same color (steelblue)
            color_entropy = 'steelblue'

            # CLIP entropy
            ax.plot(occ_data['year'].values, occ_data['clip_entropy'].values,
                   's-', color=color_entropy, linewidth=2.5, markersize=7,
                   label='CLIP Entropy', alpha=0.8)

            # Census entropy
            ax.plot(occ_data['year'].values, occ_data['census_entropy'].values,
                   '^--', color=color_entropy, linewidth=2.5, markersize=7,
                   label='Census Entropy', alpha=0.8)

            # All NDKL lines use the same color (darkorange)
            color_ndkl = 'darkorange'

            # CLIP NDKL (INVERTED: 1-NDKL so higher = more balanced)
            # Solid line (like CLIP Entropy) for symmetry
            ax.plot(occ_data['year'].values, 1 - occ_data['clip_ndkl'].values,
                   'o-', color=color_ndkl, linewidth=2.5, markersize=6,
                   label='CLIP NDKL', alpha=0.8)

            # Census NDKL (INVERTED: 1-NDKL so higher = more balanced)
            # Dashed line (like Census Entropy) for symmetry
            ax.plot(occ_data['year'].values, 1 - occ_data['census_ndkl'].values,
                   'D--', color=color_ndkl, linewidth=2.5, markersize=6,
                   label='Census NDKL', alpha=0.8)

            # Add horizontal line at 0.5 entropy (balanced) - EXACTLY like original
            ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)

            ax.set_xlabel('Year', fontsize=9)
            ax.set_ylabel('Entropy / NDKL', fontsize=9, fontweight='bold')
            ax.set_ylim(-0.05, 1.05)

            # Set x-axis ticks every 10 years - EXACTLY like original
            from matplotlib.ticker import MultipleLocator
            ax.xaxis.set_major_locator(MultipleLocator(10))

            ax.grid(True, alpha=0.3)

            # Compute trends - EXACTLY like original
            clip_entropy_start = occ_data.iloc[0]['clip_entropy']
            clip_entropy_end = occ_data.iloc[-1]['clip_entropy']
            census_entropy_start = occ_data.iloc[0]['census_entropy']
            census_entropy_end = occ_data.iloc[-1]['census_entropy']

            clip_trend = '↑' if clip_entropy_end > clip_entropy_start else '↓' if clip_entropy_end < clip_entropy_start else '→'
            census_ent_trend = '↑' if census_entropy_end > census_entropy_start else '↓' if census_entropy_end < census_entropy_start else '→'

            # Compute final divergence - EXACTLY like original
            final_divergence = abs(clip_entropy_end - census_entropy_end)

            # Title - EXACTLY like original
            ax.set_title(
                f'{occ}\n'
                f'CLIP{clip_trend} | Census{census_ent_trend} | Δ={final_divergence:.2f}',
                fontsize=9,
                fontweight='bold'
            )

            # Add legend - EXACTLY like original
            ax.legend(loc='best', fontsize=8)

        # Hide unused subplots - EXACTLY like original
        for idx in range(n_occ, len(axes)):
            axes[idx].axis('off')

        # Suptitle
        plt.suptitle(
            'Entropy Comparison: CLIP vs Census\n'
            'Direct comparison of normalized entropies and NDKL',
            fontsize=15,
            fontweight='bold',
            y=0.998
        )
        plt.tight_layout()

        plt.savefig(output_path / 'individual_occupation_entropy_only.pdf', dpi=300, bbox_inches='tight')
        plt.savefig(output_path / 'individual_occupation_entropy_only.png', dpi=150, bbox_inches='tight')
        print(f"✓ Saved: individual_occupation_entropy_only.pdf")
        plt.close()

    def run(self):
        """Run complete improved analysis."""
        print("="*80)
        print("IMPROVED CENSUS VS CLIP ANALYSIS")
        print("="*80)

        self.load_census_data()
        self.load_clip_data()

        matches = self.improved_matching()
        self.compute_merged_data(matches)
        self.generate_visualizations()

        # Print summary
        print("\n" + "="*80)
        print("SUMMARY")
        print("="*80)
        print(f"Total matched occupations: {len(matches)}")
        print(f"Occupation-year pairs: {len(self.matched_data)}")

        critical = ['nurse', 'doctor', 'teacher', 'engineer', 'secretary']
        matched_critical = [t for t in critical if t in matches]
        print(f"\nCritical archetypes recovered: {len(matched_critical)}/{len(critical)}")
        for term in critical:
            status = "✅" if term in matches else "❌"
            print(f"  {status} {term}")

        print("\n" + "="*80)
        print("Analysis complete!")
        print("="*80)


def main():
    analyzer = ImprovedCensusComparison()
    analyzer.run()


if __name__ == "__main__":
    main()
