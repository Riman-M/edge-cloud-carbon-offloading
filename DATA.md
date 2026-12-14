# External data

The data/ folder is not committed. To reproduce the results, download each dataset below into the folder shown, then run the script listed.

| Dataset | Download | Place in | Used by |
|---|---|---|---|
| CarbonCast hourly lifecycle emissions, 2020 and 2021, for BPAT, CISO, ERCO, FPL, ISNE, NYISO and PJM | https://github.com/carbonfirst/CarbonCast, data/ folder (files named `<REGION>_lifecycle_emissions.csv`; Apache-2.0 licence) | data/carboncast/ | scripts/check_coverage.py |
| EIA Form 861, 2021 detailed data | https://www.eia.gov/electricity/data/eia861 (file f8612021.zip) | data/eia861/ (unzipped) | scripts/check_sites.py |
| US Census Bureau 2021 Gazetteer, counties | https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2021_Gazetteer/2021_Gaz_counties_national.zip | data/census/ (unzipped) | scripts/build_site_rtt.py |
| Azure Functions trace 2019 | https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz | data/functions/ (extracted) | scripts/prep_functions.py |

## CarbonCast version

The CarbonCast repository has no releases. The study uses the files at commit 12d6989 (18 June 2024); the seven lifecycle files have not changed since 10 January 2023. To check a downloaded copy, run from the repository root:

```
git hash-object data/carboncast/<REGION>_lifecycle_emissions.csv
```

Each file must give the Git blob hash below, which is the hash of the file at that commit.

| File | Git blob hash |
|---|---|
| BPAT_lifecycle_emissions.csv | 0ad9369898921f6a8a4b01e3127be136635c1245 |
| CISO_lifecycle_emissions.csv | 1e4f0a7f36bf66f12dcabb369794778ff07b9443 |
| ERCO_lifecycle_emissions.csv | 6ef12cc38642199eeef4fec38e67712852fb553c |
| FPL_lifecycle_emissions.csv | 81677531e3f926dbc6584bc09bbc1dcacc2a02d8 |
| ISNE_lifecycle_emissions.csv | fc6d37c71068cd6a45b6550975ce5380a0f9c96d |
| NYISO_lifecycle_emissions.csv | ab47debe41b6c7e0f16e2441aeb9afb2e0d8dc2a |
| PJM_lifecycle_emissions.csv | 909efb200e196c86c525b460eed89b442e8e908b |

Days 8 to 14 of the Functions trace are held out. scripts/prep_functions.py reads them only with the --held-out flag, which is used once, for the final run.

Hand-entered values that are committed with the code are described in inputs/SOURCES.md.
