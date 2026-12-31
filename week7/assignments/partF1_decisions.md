# Task F1 — World Bank WDI decisions

**Dataset:** GDP per capita (current US$), indicator `NY.GDP.PCAP.CD`,
2010–2024. **Source:** World Bank Indicators API:
<https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.CD?date=2010:2024&format=json&per_page=20000>
and country metadata at
<https://api.worldbank.org/v2/country?format=json&per_page=500>.
**Downloaded:** 2026-12-30. The observation snapshot reports
`lastupdated=2026-12-16`.

| What | How detected | Rule applied | Rows affected |
|---|---|---|---:|
| Blank ISO3 identifiers on aggregate series | 75 observation rows across five aggregate categories have an empty `countryiso3code`; grouping by that field and year creates 60 repeated key rows. | Join the observation country ID to the official country metadata; exclude all records whose metadata region is `Aggregates` from country comparisons. | 75 blank-code rows identified; 735 aggregate rows excluded. |
| Missing GDP-per-capita values | `value` is null in 117 raw rows, including 102 country-year observations after aggregate exclusion. | Keep country-year rows and preserve nulls; omit null values only from numeric summaries and plots. Never replace them with zero. | 102 country-year values remain missing; 0 imputed. |
| Year field normalization | The API returns `date` as a year string from 2010 through 2024. | Preserve `year` and create `date` as January 1 of that year for a typed, sortable annual time key. | 3,255 country-year rows. |

After aggregate exclusion, the country-year key (`iso3`, `year`) is unique
across 217 countries. No negative GDP-per-capita values were found. The blank
ISO3 finding is a real key-integrity problem in the unfiltered API response,
not a claim that World Bank country records are duplicated.
