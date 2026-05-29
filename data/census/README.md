# US Census Occupation Statistics

Source: Sobek, M. (2006). *Detailed occupations by sex, 1850–1990* (tables Ba1440–Ba2001).
In Carter et al. (Eds.), *Historical Statistics of the United States: Earliest Times to the
Present: Millennial Edition*. Cambridge University Press.

## Files

| File | Tables | Coverage |
|------|--------|----------|
| `Ba1440-1676.xls` | Ba1440–Ba1676 | Traditional / historical occupations |
| `Ba1677-1720.xls` | Ba1677–Ba1720 | Professional and technical |
| `Ba1721-1957.xls` | Ba1721–Ba1957 | Service, craft, operative |
| `Ba1958-2001.xls` | Ba1958–Ba2001 | Farm, labour, and additional categories |

Each file contains counts of male and female workers by occupation category
for each census year from 1850 to 1990 (with gaps; most relevant decades for
this project are 1930–1990).

## Usage

These files are read by `src/census_alignment/census_comparison_improved.py`
to derive census-based gender entropy for each matched occupation.

The census entropy for occupation `o` at decade `y` is computed as:

```
r_male(o, y)  = N_male(o, y) / (N_male(o, y) + N_female(o, y))
H_census(o, y) = -r_male * log2(r_male) - (1 - r_male) * log2(1 - r_male)
```
