# Data for the prediction lecture

The lecture reads every file from a URL. The copies here are backups, in case a source
changes or disappears.

## Files from other sources

The lecture reads this file from the Open-Meteo API.

`tokyo_daily_temperature.csv` holds the daily mean air temperature at 2 meters, in degrees
Celsius, for central Tokyo (latitude 35.68, longitude 139.77) from 1 January 2010 to
31 December 2024, in local time. It is the API's CSV output, stored verbatim, retrieved on
2 December 2026 from

https://archive-api.open-meteo.com/v1/archive?latitude=35.68&longitude=139.77&start_date=2010-01-01&end_date=2024-12-31&daily=temperature_2m_mean&timezone=Asia%2FTokyo&format=csv

The first three lines describe the location, and the data start on line four.

The values are from Open-Meteo's historical weather API, which is built on reanalysis data
from the Copernicus Climate Change Service (ERA5 and related models), rather than on
readings from a single weather station. Weather data by Open-Meteo.com
(https://open-meteo.com/), licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).

The Ames house price data used in this lecture are stored with the observed distributions
lecture, in `../observed_distributions/`.
