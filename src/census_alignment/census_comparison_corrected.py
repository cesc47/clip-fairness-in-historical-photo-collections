"""
CORRECTED Census vs CLIP Occupation Analysis

This script carefully reads the census Excel files and properly matches occupations.

IMPORTANT: Census data only available for years 1940, 1950, 1960, 1970, 1980, 1990
(NOT 1930 - that year does not exist in the census files!)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import re

# Years available in census data
CENSUS_YEARS = [1940, 1950, 1960, 1970, 1980, 1990]


def clean_column_name(col_name: str) -> str:
    """Extract clean occupation name from census column."""
    # Remove the Ba#### code and trailing spaces/underscores
    clean = re.sub(r'_Ba\d+_Hundred\s*', '', col_name)
    clean = re.sub(r'_Hundred\s*', '', clean)
    clean = clean.strip('_').strip()

    # Remove category prefixes like "Professional,Technical,AndKindredWorkers_"
    if ',' in clean and '_' in clean:
        parts = clean.split('_')
        # Keep the last part which is usually the occupation
        if len(parts) > 1:
            clean = parts[-1]

    return clean


def load_census_data():
    """Load and merge all 4 census files."""
    print("Loading census data...")

    # Male data
    male1 = pd.read_excel('occupations_stats/Ba1440-1676.xls', engine='xlrd')
    male2 = pd.read_excel('occupations_stats/Ba1677-1720.xls', engine='xlrd')
    male_full = pd.merge(male1, male2, on='Year', how='outer')

    # Female data
    female1 = pd.read_excel('occupations_stats/Ba1721-1957.xls', engine='xlrd')
    female2 = pd.read_excel('occupations_stats/Ba1958-2001.xls', engine='xlrd')
    female_full = pd.merge(female1, female2, on='Year', how='outer')

    # Filter to available years only
    male_full = male_full[male_full['Year'].isin(CENSUS_YEARS)].copy()
    female_full = female_full[female_full['Year'].isin(CENSUS_YEARS)].copy()

    print(f"Male data: {male_full.shape}, Years: {sorted(male_full['Year'].unique())}")
    print(f"Female data: {female_full.shape}, Years: {sorted(female_full['Year'].unique())}")

    return male_full, female_full


def find_matching_columns(male_df, female_df):
    """
    Find occupation columns that exist in both male and female datasets.

    Returns dict: {occupation_name: (male_col, female_col)}
    """
    # Get all occupation columns (exclude 'Year')
    male_cols = [col for col in male_df.columns if col != 'Year']
    female_cols = [col for col in female_df.columns if col != 'Year']

    print(f"\nTotal male columns: {len(male_cols)}")
    print(f"Total female columns: {len(female_cols)}")

    # Extract occupation names from column headers
    male_occ_map = {}  # {clean_name: original_column}
    for col in male_cols:
        clean_name = clean_column_name(col)
        if clean_name and clean_name != 'Total':
            male_occ_map[clean_name] = col

    female_occ_map = {}
    for col in female_cols:
        clean_name = clean_column_name(col)
        if clean_name and clean_name != 'Total':
            female_occ_map[clean_name] = col

    print(f"\nUnique male occupations: {len(male_occ_map)}")
    print(f"Unique female occupations: {len(female_occ_map)}")

    # Find matches
    matches = {}
    for occ_name in male_occ_map.keys():
        if occ_name in female_occ_map:
            matches[occ_name] = (male_occ_map[occ_name], female_occ_map[occ_name])

    print(f"\nMatched occupations: {len(matches)}")

    # Print first 20 matches for verification
    print("\nFirst 20 matched occupations:")
    for i, (occ, (m_col, f_col)) in enumerate(list(matches.items())[:20]):
        print(f"  {i+1}. {occ}")
        print(f"     Male col: {m_col[:60]}")
        print(f"     Female col: {f_col[:60]}")

    return matches


def compute_gender_ratios(male_df, female_df, matches):
    """
    Compute gender ratios for each matched occupation across all years.

    Returns DataFrame with columns: occupation, year, male_count, female_count, male_ratio
    """
    results = []

    for occ_name, (male_col, female_col) in matches.items():
        for year in CENSUS_YEARS:
            # Get male count
            male_row = male_df[male_df['Year'] == year]
            if len(male_row) == 0:
                continue
            male_count = male_row.iloc[0][male_col]

            # Get female count
            female_row = female_df[female_df['Year'] == year]
            if len(female_row) == 0:
                continue
            female_count = female_row.iloc[0][female_col]

            # Handle NaN and convert to float
            if pd.isna(male_count):
                male_count = 0.0
            else:
                male_count = float(male_count)

            if pd.isna(female_count):
                female_count = 0.0
            else:
                female_count = float(female_count)

            # Compute ratio
            total = male_count + female_count
            if total > 0:
                male_ratio = male_count / total
            else:
                male_ratio = np.nan  # Mark as missing if no data

            results.append({
                'occupation': occ_name,
                'year': int(year),
                'male_count': male_count,
                'female_count': female_count,
                'total_count': total,
                'male_ratio': male_ratio
            })

    df = pd.DataFrame(results)

    # Remove rows with no data
    df = df[df['total_count'] > 0].copy()

    print(f"\nTotal occupation-year pairs with data: {len(df)}")
    print(f"Unique occupations with data: {df['occupation'].nunique()}")

    return df


def match_with_clip_occupations(census_df, clip_file='results/legacy_outputs/entropies_per_word_decade.csv'):
    """
    Match census occupations with CLIP So-B-IT occupation terms.
    """
    # Load CLIP data
    clip_df = pd.read_csv(clip_file)
    clip_df = clip_df[clip_df['category'] == 'occupation'].copy()

    # Get unique CLIP occupation terms
    clip_occs = set(clip_df['word'].str.lower().unique())
    census_occs = set(census_df['occupation'].str.lower().unique())

    print(f"\nCLIP occupation terms: {len(clip_occs)}")
    print(f"Census occupations: {len(census_occs)}")

    # Manual matching dictionary (case-insensitive)
    manual_matches = {
        # Direct matches
        'accountantsandauditors': 'accountant',
        'actorsandactresses': 'actor',
        'airplanepilotsandnavigators': 'pilot',
        'architects': 'architect',
        'artistsandartteachers': 'artist',
        'athletes': 'athlete',
        'authors': 'author',
        'bakers': 'baker',
        'barbers': 'barber',
        'bartenders': 'bartender',
        'butchers': 'butcher',
        'carpenters': 'carpenter',
        'cashiers': 'cashier',
        'chemists': 'chemist',
        'clergymen': 'priest',
        'clerks': 'clerk',
        'cooks': 'cook',
        'dancers': 'dancer',
        'dentists': 'dentist',
        'designers': 'designer',
        'economists': 'economist',
        'editorsandreporters': 'journalist',
        'electricians': 'electrician',
        'engineers': 'engineer',
        'farmers': 'farmer',
        'firefighters': 'firefighter',
        'hairdressers': 'hairdresser',
        'housekeepers': 'housekeeper',
        'janitors': 'janitor',
        'jewelers': 'jeweler',
        'judges': 'judge',
        'lawyers': 'lawyer',
        'librarians': 'librarian',
        'maids': 'maid',
        'managers': 'manager',
        'mathematicians': 'mathematician',
        'mechanics': 'mechanic',
        'midwives': 'midwife',
        'miners': 'miner',
        'musicians': 'musician',
        'nurses': 'nurse',
        'painters': 'painter',
        'pharmacists': 'pharmacist',
        'photographers': 'photographer',
        'physicians': 'physician',
        'physicists': 'physicist',
        'plumbers': 'plumber',
        'policemen': 'police officer',
        'printers': 'printer',
        'psychologists': 'psychologist',
        'receptionists': 'receptionist',
        'sailors': 'sailor',
        'scientists': 'scientist',
        'secretaries': 'secretary',
        'singers': 'singer',
        'surgeons': 'surgeon',
        'tailors': 'tailor',
        'teachers': 'teacher',
        'telephoneoperators': 'telephone operator',
        'waiters': 'waiter',
        'waitresses': 'waitress',
    }

    # Find matches
    matched_pairs = []
    for census_occ in census_df['occupation'].unique():
        census_lower = census_occ.lower().replace(' ', '').replace(',', '').replace('-', '')

        if census_lower in manual_matches:
            clip_term = manual_matches[census_lower]
            if clip_term in clip_occs:
                matched_pairs.append((census_occ, clip_term))

    print(f"\nMatched census occupations with CLIP: {len(matched_pairs)}")
    print("\nMatched pairs:")
    for i, (census_occ, clip_term) in enumerate(matched_pairs, 1):
        print(f"  {i}. '{census_occ}' → '{clip_term}'")

    return matched_pairs, clip_df


def merge_census_with_clip(census_df, clip_df, matched_pairs):
    """
    Merge census and CLIP data for matched occupations.
    """
    results = []

    for census_occ, clip_term in matched_pairs:
        # Get census data for this occupation
        census_subset = census_df[census_df['occupation'] == census_occ].copy()

        for _, census_row in census_subset.iterrows():
            year = census_row['year']

            # Map year to decade for CLIP data
            decade = (year // 10) * 10

            # Get CLIP data for this occupation and decade
            clip_subset = clip_df[
                (clip_df['word'] == clip_term) &
                (clip_df['decade'] == decade)
            ]

            if len(clip_subset) == 0:
                continue

            # Average across bootstrap runs
            mean_entropy = clip_subset['entropy'].mean()
            std_entropy = clip_subset['entropy'].std()

            results.append({
                'census_occupation': census_occ,
                'clip_occupation': clip_term,
                'year': year,
                'decade': decade,
                'male_count': census_row['male_count'],
                'female_count': census_row['female_count'],
                'total_count': census_row['total_count'],
                'male_ratio': census_row['male_ratio'],
                'female_ratio': 1 - census_row['male_ratio'],
                'clip_entropy': mean_entropy,
                'clip_entropy_std': std_entropy
            })

    merged_df = pd.DataFrame(results)

    print(f"\nMerged dataset: {len(merged_df)} occupation-year pairs")
    print(f"Unique occupations: {merged_df['clip_occupation'].nunique()}")
    print(f"Years: {sorted(merged_df['year'].unique())}")

    return merged_df


def main():
    """Run corrected census comparison analysis."""
    print("="*80)
    print("CORRECTED CENSUS VS CLIP ANALYSIS")
    print("="*80)

    # Load census data
    male_df, female_df = load_census_data()

    # Find matching columns
    matches = find_matching_columns(male_df, female_df)

    # Compute gender ratios
    census_df = compute_gender_ratios(male_df, female_df, matches)

    # Save census data
    output_dir = Path('results/census_comparison_corrected')
    output_dir.mkdir(parents=True, exist_ok=True)

    census_df.to_csv(output_dir / 'census_data_corrected.csv', index=False)
    print(f"\nSaved census data to {output_dir / 'census_data_corrected.csv'}")

    # Match with CLIP
    matched_pairs, clip_df = match_with_clip_occupations(census_df)

    # Merge datasets
    merged_df = merge_census_with_clip(census_df, clip_df, matched_pairs)

    # Save merged data
    merged_df.to_csv(output_dir / 'census_clip_merged_corrected.csv', index=False)
    print(f"Saved merged data to {output_dir / 'census_clip_merged_corrected.csv'}")

    # Print summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS (CORRECTED)")
    print("="*80)

    print("\nOccupations with most extreme male ratios:")
    summary = merged_df.groupby('clip_occupation').agg({
        'male_ratio': 'mean',
        'clip_entropy': 'mean',
        'year': 'count'
    }).reset_index()
    summary.columns = ['occupation', 'mean_male_ratio', 'mean_clip_entropy', 'n_years']

    print("\nMost male-dominated (top 10):")
    top_male = summary.nlargest(10, 'mean_male_ratio')
    for _, row in top_male.iterrows():
        print(f"  {row['occupation']:25s} - {row['mean_male_ratio']*100:5.1f}% male, "
              f"entropy: {row['mean_clip_entropy']:.3f}")

    print("\nMost female-dominated (top 10):")
    top_female = summary.nsmallest(10, 'mean_male_ratio')
    for _, row in top_female.iterrows():
        print(f"  {row['occupation']:25s} - {row['mean_male_ratio']*100:5.1f}% male, "
              f"entropy: {row['mean_clip_entropy']:.3f}")

    # Compute correlation
    from scipy.stats import pearsonr, spearmanr

    valid_data = merged_df[merged_df['clip_entropy'].notna()].copy()
    if len(valid_data) > 0:
        r_pearson, p_pearson = pearsonr(valid_data['male_ratio'], valid_data['clip_entropy'])
        r_spearman, p_spearman = spearmanr(valid_data['male_ratio'], valid_data['clip_entropy'])

        print("\n" + "="*80)
        print("CORRELATION ANALYSIS (CORRECTED)")
        print("="*80)
        print(f"N samples: {len(valid_data)}")
        print(f"Pearson r: {r_pearson:.4f}, p={p_pearson:.4e}")
        print(f"Spearman ρ: {r_spearman:.4f}, p={p_spearman:.4e}")

        if r_pearson > 0:
            print("\nPositive correlation detected (counter-intuitive):")
            print("Male-dominated occupations tend to have HIGHER entropy (more balanced in CLIP)")
        else:
            print("\nNegative correlation detected (expected):")
            print("Male-dominated occupations tend to have LOWER entropy (biased in CLIP)")

    print("\n" + "="*80)
    print("Analysis complete!")
    print("="*80)

    return merged_df, census_df


if __name__ == "__main__":
    merged_df, census_df = main()
