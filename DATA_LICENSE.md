# Why no row-level data is distributed from this repository

Our evaluation sets are built from sources whose terms do not permit
redistribution of a derived, row-level set. Each licence below was read on
the date given, from the file given.

| Source | Rows in `annotation_balanced_v2` | Share | Terms | Redistribution |
|---|---:|---:|---|---|
| **VDJdb** | 2,814 | 36.0% | **CC BY-NC-ND 4.0** -- root `LICENSE` of `antigenomics/vdjdb-db`, read 2026-12-05. The release bundle's own `LICENSE.txt` says CC BY-**ND** 4.0; the source is internally inconsistent, so we take the stricter reading. | No -- the ND clause forbids distributing a derivative, and a filtered/merged set is a derivative |
| **MIRA** (Adaptive ImmuneCODE) | 3,236 | 41.3% | **No open licence declared; governed by Terms of Use.** General immuneACCESS Terms of Use (20 March 2023, read 2026-12-12): data are licensed "solely for personal, research-only use", while COVID-19 ImmuneCODE MIRA data are owned by Adaptive and governed by separate **IR Terms** (§4(a)) that take precedence in any conflict (§2(a)(ii)). Project page states "made freely available" subject to Terms of Use; re3data records access "restricted", restriction "registration", licence field "Copyrights". **The IR Terms text could not be read** (URL redirects to the main site). | No -- redistribution permission is not established (controlling IR Terms unread, and personal research-only clause applies) |
| **McPAS-TCR** | 1,776 | 22.7% | **No licence declared**; citation requested. Neither permission nor prohibition is stated. | Unclear |

`held_out_v1` is a wider mix: MIRA 8,838  /  Weber 2,000  /  PanPep 1,729  / 
McPAS 1,594  /  VDJdb 1,477  /  NeoTCR 57  /  CEDAR 20.

So the problem is not one source: it covers the whole set. VDJdb's ND
clause is the binding one, and there is no way around it other than asking
for permission.

Two caveats we record rather than hide:

- Adaptive's general immuneACCESS Terms of Use (20 March 2023) were read in
  full on 2026-12-12, but the governing COVID-19 IR Terms URL
  (`immunerace.adaptivebiotech.com/data-terms-of-use`) redirects with HTTP 302 to
  the main site and could not be read. Redistribution rights for ImmuneCODE MIRA
  therefore remain unverified and we treat redistribution as prohibited.
- Under either reading of the VDJdb licence (ND or NC-ND), our own use is
  permitted. It is only redistribution that is blocked.

## What is published instead

- Hashed **recipes** (`immuni-tcr-v2/backend/data/release/`) that carry no
  third-party content: `row_id`, source name, our label, how a negative was
  constructed, and group multiplicity. No CDR3b, epitope, HLA or gene field.
- The scripts that build a recipe and rebuild a set from it.
- This repository's **own** measurement outputs.

Code is MIT; the recipes and our own outputs are CC BY 4.0.
