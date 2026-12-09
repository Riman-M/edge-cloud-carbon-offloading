# External data

The data/ folder is not committed. To reproduce the results, download each dataset below into the folder shown, then run the script listed.

| Dataset | Download | Place in | Used by |
|---|---|---|---|
| CarbonCast hourly lifecycle emissions, 2020 and 2021, for BPAT, CISO, ERCO, FPL, ISNE, NYISO and PJM | https://github.com/carbonfirst/CarbonCast, data/ folder (files named `<REGION>_lifecycle_emissions.csv`; Apache-2.0 licence) | data/carboncast/ | scripts/check_coverage.py |
| EIA Form 861, 2021 detailed data | https://www.eia.gov/electricity/data/eia861 (file f8612021.zip) | data/eia861/ (unzipped) | scripts/check_sites.py |
| US Census Bureau 2021 Gazetteer, counties | https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2021_Gazetteer/2021_Gaz_counties_national.zip | data/census/ (unzipped) | scripts/build_site_rtt.py |
| Azure Functions trace 2019 | https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz | data/functions/ (extracted) | scripts/prep_functions.py |

Days 8 to 14 of the Functions trace are held out. scripts/prep_functions.py reads them only with the --held-out flag, which is used once, for the final run.

Hand-entered values that are committed with the code are described in inputs/SOURCES.md.
