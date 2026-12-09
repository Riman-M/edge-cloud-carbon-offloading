# Sources of the files in inputs/

Every file in this folder was entered by hand or set as configuration. None is produced by a script in this repository. This page records where each value comes from and how it can be checked.

## azure-rtt-p50-2026-07.csv

- Content: P50 round-trip latency in milliseconds between the nine US Azure regions, one row per direction (72 rows).
- Source: Microsoft Learn, "Azure network round-trip latency statistics", Americas tables. The tables state a 30-day measurement window ending 30 July 2026.
  https://learn.microsoft.com/en-us/azure/networking/azure-network-latency
- How it was entered: values read on 9 December 2026 from a stored copy of the page dated 6 December 2026, and typed in by hand.
- Check: scripts/verify_latency_table.py downloads the page (or reads a copy saved from a browser) and compares every value. Result: results/latency-table-check.csv.
- Note: Microsoft updates these tables every few months. If the page shows a newer window, the check will report differences. In that case keep this file, which records the window used, and note the date of the newer table.

## azure-region-coordinates.csv

- Content: latitude and longitude of the nine US Azure regions.
- Source: Azure region metadata, as returned by the Azure Resource Manager list-locations operation (Azure CLI: az account list-locations). Microsoft documents the operation at https://learn.microsoft.com/rest/api/resources/subscriptions/list-locations, and its example response shows the East US and East US 2 values used here.
- How it was entered: the operation requires an Azure sign-in, so the values were read on 9 December 2026 from a public copy of its output (https://gist.github.com/lpellegr/8ed204b10c2589a1fb925a160191b974). Central US, East US and West US agree with a second independent copy (https://gist.github.com/aliostad/982417cdafec0adfe1585d964ea8231e).
- Check: with an Azure account, run
  az account list-locations --query "[?metadata.geographyGroup=='US'].{name:name,lat:metadata.latitude,lon:metadata.longitude}" -o table
  and compare.
- Note: these are one representative point per region, not facility addresses.

## sites.csv

- Content: the ten sites of the study and where each takes its coordinates.
- Edge sites: one county per grid region, identified by its Census GEOID. The counties follow the placement rule in the design note and are checked against EIA Form 861 (2021) by scripts/check_sites.py (results/site-check.csv). Coordinates are the county internal points from the US Census Bureau 2021 Gazetteer county file.
- Cloud sites: the three Azure regions located inside a grid region of the study (West US in CISO, South Central US in ERCO, East US in PJM). Coordinates come from azure-region-coordinates.csv.
- This file is configuration, not measured data.
