# Part F sources

## Data

- **Our World in Data, “Annual CO₂ emissions”**
  - URL: https://ourworldindata.org/grapher/annual-co2-emissions-per-country
  - CSV: https://ourworldindata.org/grapher/annual-co2-emissions-per-country.csv
  - Downloaded: 2026-12-17
  - Count: annual CO₂ emissions in tonnes
- **Our World in Data, “Population”**
  - URL: https://ourworldindata.org/grapher/population
  - CSV: https://ourworldindata.org/grapher/population.csv
  - Downloaded: 2026-12-17
  - Denominator: total population

Normalization: `annual CO₂ tonnes / population * 100,000`, for 2023,
yielding tonnes of CO₂ emissions per 100,000 people.

## Boundaries

- **Natural Earth**
  - Dataset: 1:110m admin-0 countries
  - File: `ne_110m_admin_0_countries.geojson`
  - Downloaded: 2026-12-17
  - Source repository:
    https://github.com/nvkelso/natural-earth-vector
  - Join key: Natural Earth `ADM0_A3` / OWID `Code`

Natural Earth is a general-purpose public-domain boundary source. Country
boundaries and territorial representations can be politically sensitive;
this map follows the version named above and does not add a political claim
beyond that boundary file.
