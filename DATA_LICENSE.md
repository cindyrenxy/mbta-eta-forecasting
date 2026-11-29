# Data Attribution and Terms

This project analyses public transit data. It does not own, license or redistribute row-level MBTA/MassDOT data.

## Attribution

Data provided by the **Massachusetts Department of Transportation (MassDOT) / Massachusetts Bay Transportation Authority
(MBTA)** through the MBTA LAMP bus performance exports.

This is an independent research project. It is **not affiliated with, sponsored by, or endorsed by** MassDOT or the MBTA,
and does not act for them. No MBTA or MassDOT logos are used. The data is provided as is; no accuracy is warranted.

## Sources

- LAMP data portal: <https://performancedata.mbta.com/>
- LAMP software: <https://github.com/mbta/lamp>
- LAMP data dictionary: <https://github.com/mbta/lamp/blob/main/Data_Dictionary.md>
- MassDOT developer data page: <https://www.mass.gov/massdot-developers-data-sources> (not read during
  preparation: mass.gov refused an automated request for another page; verify manually)
- MassDOT Developers License Agreement (PDF, linked from the MBTA developer pages, "Updated: November 13, 2009"):
  <https://cdn.mbta.com/sites/default/files/2023-08/mbta-massdot-develop-license-agreement.pdf>
- MBTA page stating that use of MBTA data is governed by that agreement:
  <https://www.mbta.com/developers/mbta-performance-data>

## Verified terms (MassDOT Developers License Agreement, read 2026-11-29)

- Grants "non-exclusive, limited, and revocable rights to use, reproduce, and redistribute the Data" (3.1).
- Licensees must "Clearly acknowledge MassDOT as the provider of the Data", must not represent themselves as MassDOT
  or its agent or partner, must not use its logos or trademarks in connection with the Data, must not misrepresent the
  Data, and must not claim ownership of it (4.1).
- MassDOT may change the terms or the data at any time and provides the data "as is" (5, 6).

This is a summary, not legal advice; the agreement controls.

## Unresolved questions (to verify manually)

1. The LAMP portal page (read 2026-11-29) has no license text and does not mention the bus-event files used here. The
   MBTA page's statement about the agreement appears under another API's heading and does not name LAMP bus data. That
   the agreement covers these exports is an inference.
2. The MBTA website Terms of Use restrict use of website content to personal, non-commercial use and say that specific
   agreements control when terms conflict. How this applies to the exports is not established.
3. Whether redistributing **derived aggregate tables** (for example, per-route error statistics) has additional
   requirements is not established. This repository publishes aggregates only.
4. Descriptive use of "MBTA" in the project name has not been reviewed for trademark purposes.
5. The `mbta/lamp` **software** is MIT-licensed. That license is not assumed to apply to the exported **data**. Column
   descriptions in `docs/DATA_DICTIONARY.md` paraphrase the LAMP data dictionary.

## Project code

This project's original source code is released under the [MIT License](LICENSE). That license does not apply to the
transit data.
