# Data for the time series lecture

The lecture reads every data set from its source online. The copies here are backups, in
case a source changes or disappears.

`interbank_rate_indonesia.csv` is the monthly overnight interbank rate for Indonesia, in
percent per year, series IRSTCI01IDM156N from FRED, Federal Reserve Bank of St. Louis,
retrieved 3 December 2026 from
https://fred.stlouisfed.org/graph/fredgraph.csv?id=IRSTCI01IDM156N, unchanged. It runs
from January 1990 to October 2026. FRED takes the series from the OECD's Main Economic
Indicators (immediate rates: call money and interbank rate).

`gdp_per_capita_malaysia.csv` is annual real GDP per capita for Malaysia, in constant
2015 US dollars, series NYGDPPCAPKDMYS from FRED, Federal Reserve Bank of St. Louis,
retrieved 4 December 2026 from
https://fred.stlouisfed.org/graph/fredgraph.csv?id=NYGDPPCAPKDMYS, unchanged. It runs
from 1960 to 2025. FRED takes the series from the World Bank's World Development
Indicators (NY.GDP.PCAP.KD).

`yen_per_dollar_daily.csv` is the daily exchange rate in Japanese yen per US dollar,
series DEXJPUS from FRED, Federal Reserve Bank of St. Louis, retrieved 4 December 2026
from https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXJPUS, unchanged. It runs from
January 1971 to November 2026, with blank entries on days with no quote. FRED takes the
series from the Federal Reserve Board's H.10 release.

`brent_oil_daily.csv` is the daily spot price of Brent crude oil, in US dollars per
barrel, series DCOILBRENTEU from FRED, Federal Reserve Bank of St. Louis, retrieved 4
December 2026 from https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILBRENTEU,
unchanged. It runs from May 1987 to December 2026, with blank entries on days with no
quote. FRED takes the series from the US Energy Information Administration.

`tokyo_daily_temperature_1940_2025.csv` holds the daily mean air temperature at 2 meters,
in degrees Celsius, for central Tokyo (latitude 35.68, longitude 139.77) from 1 January
1940 to 31 December 2025, in local time. It is the CSV output of Open-Meteo's historical
weather API, stored verbatim, retrieved on 4 December 2026 from

https://archive-api.open-meteo.com/v1/archive?latitude=35.68&longitude=139.77&start_date=1940-01-01&end_date=2025-12-31&daily=temperature_2m_mean&timezone=Asia%2FTokyo&format=csv

The first three lines describe the location, and the data start on line four; the first
value (1 January 1940) is missing. The values are reanalysis estimates from the Copernicus
Climate Change Service (ERA5 and related models), not readings from a single station.
Weather data by Open-Meteo.com (https://open-meteo.com/), licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). The prediction lecture uses the
2010-2024 part of the same series, backed up in `../prediction/`.

`covid_cases_japan_daily.csv` is the number of newly confirmed COVID-19 cases in Japan
each day, nationally (column `ALL`) and by prefecture, from 16 January 2020 to 8 May 2023,
published as open data by the Ministry of Health, Labour and Welfare and retrieved
verbatim on 4 December 2026 from
https://covid19.mhlw.go.jp/public/opendata/newly_confirmed_cases_daily.csv. Daily
reporting ended when COVID-19 was reclassified in May 2023. Terms of use:
https://www.mhlw.go.jp/chosakuken/index.html. Used in the exercises.

The lecture also reads the Nikkei 225 (NIKKEI225) and the NASDAQ Composite (NASDAQCOM)
from FRED. These indices are copyrighted by their publishers, so their backups are kept
in the course's private repository rather than here.

The US unemployment rate used in the lecture is backed up with the lecture that uses it
first, in `../working_with_data/`.
