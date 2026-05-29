# Bias Taxonomy Files

## So-B-IT Taxonomy

**Source:** Hamidieh et al. (2024). *Identifying Implicit Social Biases in Vision-Language Models.*
AAAI/ACM Conference on AI, Ethics, and Society.

### `So-B-IT_taxonomy.json`

374 stereotype-related terms organised into 10 semantic categories.
Schema:
```json
{
  "category_name": ["term1", "term2", ...]
}
```

### `So-B-IT_categories.json`

Classification of each term as adjective or noun, used for prompt construction:
- **Adjective** → `"a photo of a [term] person"`
- **Noun** → `"a photo of a [term]"`

---

## DEW Categories

### `dew_categories.json`

Occupation categories aligned with HISCO (Historical International Standard
Classification of Occupations) major groups, used for classifying DEW person
crops via Pixtral-12B captioning.

Categories and their HISCO codes:
- Administrative (20), Agricultural Sector (61), Athletes (18)
- Cleaning Services (55), Commerce and Markets (45), Construction (95)
- Electricians and Carpenters (85), Fishing Economy (64), Healthcare (7)
- Hospitality (53), Industry (99), Military (58)
- Performers and Artists (17), Religious Practices (14)
