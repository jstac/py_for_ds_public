# Data for the heavy tails and inequality lecture

The lecture reads every file from a URL. The copies here are backups, in case a source
changes or disappears.

## Files published with this book

The lecture reads these from this repository on GitHub.

`amazon_monthly_close.csv` holds the monthly closing price of Amazon shares (AMZN), in
US dollars, from January 2000 to December 2023, one row per month.

- **Source:** Yahoo Finance, retrieved 10 November 2026 with `yfinance` 1.8.0 via
  `yf.download('AMZN', '2000-1-1', '2024-1-1', interval='1mo')`, column `Close`.
- **Changes:** prices are adjusted for stock splits (yfinance's default `auto_adjust=True`)
  and rounded to six decimal places. Stored here because the lecture should not depend on
  a live download from Yahoo Finance.

The other two files come from the World Bank's World Development Indicators (database
last updated 11 November 2026) and are licensed under CC BY 4.0. Regional and
income-group aggregates were removed, using the region field of
https://api.worldbank.org/v2/country. Country names and codes are the World Bank's own.

`gdp_per_capita_2024.csv` holds GDP per capita in current US dollars for 2024, one row per
economy.

- **Source:** series NY.GDP.PCAP.CD, retrieved 6 December 2026 from
  https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.CD?date=2024&format=json
- **Changes:** values rounded to two decimal places, leaving 200 economies with a 2024
  value.
- **Gaps:** 17 economies had no 2024 value at retrieval, mostly small territories but also
  Cuba, Eritrea, North Korea, South Sudan, Syria and Yemen.

`gini_by_country.csv` holds the World Bank's Gini index, in long format: one row per
economy and year with an estimate, 1963 to 2025.

- **Source:** series SI.POV.GINI, retrieved 6 December 2026 with `wbgapi` 1.0.14 via
  `wb.data.DataFrame('SI.POV.GINI', skipAggs=True)`.
- **Changes:** reshaped from wide to long, with missing country-years dropped, leaving
  2,434 estimates for 171 economies.
- **Note:** the estimates come from household surveys. Some measure income and others
  consumption, which is usually more equal, so levels are not fully comparable across
  countries.

## Files read from other sources

The lecture reads the following from https://github.com/QuantEcon/data-lectures, where
each has a manifest recording its provenance: `forbes-global2000.csv`, `cities_us.csv`,
`cities_brazil.csv`, `forbes-billionaires.csv` and `SCF_plus_mini.csv`. Their licences do
not allow redistribution, or are unknown, so the backups are kept in the course's private
repository rather than here.

The daily Nikkei 225 returns are read from FRED, as in the time series lecture.
