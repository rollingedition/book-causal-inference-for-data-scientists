# Quarter of birth (Angrist and Krueger 1991): licence and attribution

`qob_1930_1939.parquet` is a derived table from the 1980 census extract that Angrist and Krueger (1991) used, as posted in the Harvard Dataverse record for DOI `10.7910/DVN/ENLGZX`. It holds the 1930 to 1939 birth cohorts of that extract: 329,509 rows, 4 columns. The file is 895,790 bytes, SHA-256 `666de60ccf96db591c05fce74c1e0d11a66dc474a6322e26b6799366cce9a0cf`. Parquet, compressed with zstd, written by pyarrow 26.0.1.

**Source download:** the record's zip `asciiqob.zip` (file id 1232038), 2,036,474 bytes, SHA-256 `0b6c505e52fd6c9f6194c356c91688acf2f8937b5023a84e754e942c9a2f2dcc`. The text inside, `asciiqob.txt` (17,793,486 bytes, SHA-256 `20f89ff7b9c368a91c7b1924e4ac3fdea337d85a7040394d33362e3f2467610a`), is whitespace-separated with no header row.

**Licence:** CC0 1.0 Universal, as stated on the dataset's record (`http://creativecommons.org/publicdomain/zero/1.0`). No terms of use.

**Attribution (requested by the source's author page, not required by the licence):** Angrist, Joshua D., and Alan B. Krueger (1991), "Does Compulsory School Attendance Affect Schooling and Earnings?", *Quarterly Journal of Economics* 106(4): 979-1014. Data: Harvard Dataverse, DOI 10.7910/DVN/ENLGZX.

**What it holds:** census microdata with no names and no addresses. The file has no sex variable, so the book does not describe the 329,509 rows as men.

**Changes:** kept four columns, `log_weekly_wage`, `education` (years), `year_of_birth` (two digits, 30 to 39, as in the source) and `quarter_of_birth` (1 to 4); dropped `place_of_birth`, whose code list the record does not state. Values are the source's, converted from text to float64 and int64 types. Row order is the source's. No rows were dropped or added.
