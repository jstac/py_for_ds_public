# Data for the wealth tax lecture

The lecture reads every file from a URL. The copy here is the one the lecture reads, and
also serves as a backup.

## Files published with this book

`italy_household_wealth_2022.csv` holds the net wealth of each household in the Bank of
Italy's Survey on Household Income and Wealth (SHIW, "Indagine sui bilanci delle famiglie
italiane") for 2022, one row per household (9,641 rows).

- **Source:** Banca d'Italia, Indagine sui bilanci delle famiglie italiane, annual archive
  for 2022 ("Indagine sul 2022 - ASCII", files dated 10 October 2025), retrieved 7 December
  2026 from
  https://statistiche.bancaditalia.it/accedi-ai-dati/dati-granulari-research-data-center/ibf-indagine-sui-bilanci-delle-famiglie-italiane
- **Columns:**
  - `household`: the household identifier `NQUEST`.
  - `net_wealth`: household net wealth in euros, variable `W` in `ricfam22.csv`, rounded
    to the nearest euro.
  - `adults`: the number of household members aged 18 or over, counted from `ETA` in
    `carcom22.csv`.
  - `weight`: the cross-sectional weight `PESOFIT2` in `carcom22.csv`, which grosses the
    sample up to the number of Italian households (about 25.1 million), rounded to three
    decimal places.
- **Terms:** the Bank of Italy distributes the anonymised microdata for research purposes.
  Use must be cited as "Banca d'Italia, Indagine sui bilanci delle famiglie italiane",
  with the archive version, and references of work using the data are to be sent to
  indagini.famiglie@bancaditalia.it. Use of the data is the sole responsibility of the
  user and does not involve the Bank of Italy.

## Data read from elsewhere

The Forbes billionaires list (April 2023) is read from QuantEcon's data repository,
https://github.com/QuantEcon/data-lectures, as in the heavy tails lecture.
