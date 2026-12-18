# CDC tax burden on tobacco: licence and attribution

`cig_sales_state_year.csv` is a derived table from the CDC dataset "The Tax Burden on Tobacco, 1970-2019" (Socrata `7nwe-3aj9`, CDC Office on Smoking and Health). The file is 50,842 bytes, 2,550 rows (51 jurisdictions, 50 states plus the District of Columbia, for 1970 to 2019), SHA-256 `50051923fe0edbaa4ac0cc48c9f36b1a83f75d43343d15aaa4598d736e4de5bf`.

**Source download:** the dataset's SODA resource export, `https://data.cdc.gov/resource/7nwe-3aj9.csv`, saved as 15,300 rows and 17 columns (4,032,323 bytes, SHA-256 `bed8896b326e15c7e4567da14f3ca891f57ff443fbb2a5844eec5a48bc1f54de`). The dataset's documented `rows.csv` download was deprecated by the publisher (sunset 2026-12-22), so the SODA export was used.

**Licence:** Open Data Commons Attribution License, version 1.0 (ODC-By 1.0), as stated on the dataset's record (`http://opendatacommons.org/licenses/by/1.0/`). Full text: http://opendatacommons.org/licenses/by/1.0/

**Attribution:** Centers for Disease Control and Prevention, National Center for Chronic Disease Prevention and Health Promotion, Office on Smoking and Health, "The Tax Burden on Tobacco, 1970-2019" (dataset `7nwe-3aj9`, http://www.cdc.gov/tobacco/STATESystem). The record credits the underlying compendium to Orzechowski and Walker, *The Tax Burden on Tobacco*. This table is derived from that dataset.

**Changes:** kept only the submeasure "Cigarette Consumption (Pack Sales Per Capita)" (2,550 rows); kept three columns, `state` (the record's location name), `year` and `packs_per_capita` (the record's `data_value`, text as published); dropped the other five submeasures, the abbreviations, the geolocation and the topic and source codes. Rows sorted by state, then year. No values were altered.
