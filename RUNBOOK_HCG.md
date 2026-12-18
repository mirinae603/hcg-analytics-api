# HCG Supply Chain Analytics — Backend Runbook

Parquet-backed FastAPI serving all 28 buildable KPIs from the raw HCG SAP extracts.
No Azure SQL, no chat-AI. See `../KPI_Formula_Workbook.xlsx` for KPI definitions and
`../.../plans/ok-so-you-have-...md` for the full plan.

## 1. Install
```bash
pip install -r requirements.txt        # fastapi, uvicorn, pandas, pyarrow, openpyxl, numpy
```

## 2. Build the data (ETL → curated parquet → KPI aggregates → forecasts)
```bash
# Raw data location defaults to master/ in this checkout (the folder FORMULARY_RAW_DIR uses);
# override with RAW_DATA_DIR.
python -m app.etl.run_etl                # full rebuild (~2 min: about 21 workbooks; the GRN through
                                         # the purchase build's cache in ~/.cache/hcg-analytics/purchase)
python -m app.etl.run_etl --stage curated  # only facts + dimensions
```
Outputs:
- `app/data/curated/*.parquet` — fact_consumption, fact_inventory, fact_grn, fact_po, dim_* (+ `_dq_report.json`,
  which counts per source and month what was read and what was left out)
- `app/data/kpi/*.parquet` — one aggregate per KPI + forecast tables + `forecast_accuracy`

What the import keeps (`app/etl/ingest.py`): GRN receipts only (movement 101; returns are counted,
not kept), PO lines without the deletion flag, with a material and no negative quantity (deleted,
service/no-material and return lines are counted in `_dq_report.json`), Net Price per unit (divided
by Price Unit), and one consumption source per month (the consolidated Dec-25..May-26 extract,
then the monthly files; issues stored as positive quantities). Dates are read day-first. No GR or
PO number is kept: `fact_grn` has no order or receipt number and `fact_po.po_no` is an opaque
per-order key. Stock measures (days on hand, turnover, non-moving, risk) set the 31-May-26 stock
count against the consumption up to that day (`transforms.consumption_until`), live API included.
After a new stock count, restart the API or call `POST /admin/refresh-data`: the stock figures and
`GET /meta/windows` (the months and the count date every page label reads) stay cached until then.
The capex-tab check reads raw Excel and is opt-in:
`HCG_RAW_TESTS=1 pytest tests/test_source_completeness.py -k capex`.

Formulary, spend and purchases (P1), from HCG's files in `master/` (line-level, never committed), in this order:
```bash
python -m app.etl.formulary   # sales lines -> ~/.cache/hcg-analytics/formulary + app/data/formulary/ (~3 min/month)
python -m app.etl.spend       # that cache + the Main Sheet's SCHEME and CASH&TPA lists -> app/data/spend/
python -m app.etl.purchase    # GRN receipts + Item Masters + HCG's OOF master and workbooks + CASH&TPA prices -> app/data/purchase/
```
All three take `--list` and `--dry-run`. Every figure is computed from these files; nothing typed
from HCG's emails is published. Each build prints KR's figures per month so they can be set
beside HCG's email, and `pytest tests/test_spend_golden.py tests/test_formulary_golden.py`
checks KR Aug-26 against HCG's own numbers (the one place they are written down). Which cash brands HCG bifurcates is `app/data/reference/cash_tpa_bifurcation.csv`
(seeded from HCG's KR Aug-26 report; replace it when HCG sends the full rules), and the cash
brands HCG's report leaves out are `app/data/reference/cash_tpa_excluded.csv` (same source).
HCG's brand rules (Task 4: which Item Master letters are wrong for which payers) are
`app/data/reference/brand_rules.csv`; after editing it, rebuild with
`python -m app.etl.formulary --from-cache` (no Excel re-read), then `python -m app.etl.spend`.
After any change to the formulary build's code, run `python -m app.etl.formulary --from-cache`
too (seconds): it rebuilds every cached month and also publishes `sales_items.parquet` (the
Revenue & margin page and the sales export). A build that keeps months from the published tables
(`--months`, or `--from-cache` when the line cache has lost a month) stops before it reads any
workbook, a dry run too, when a table lacks one of those months (a table never published, or
`sales_items` restored from an older copy). It names the command that rebuilds every month:
`--from-cache` when the line cache holds them all, else the plain build, which reads every
month's workbook again (after putting back any workbook that has left the sales folder).

### Out of formulary, price variation and generic vs branded (the purchase build)
The out-of-formulary (OOF) margin follows HCG's purchase (GRN) method, the way HCG's own OOF
workbooks and the KR spend email are built. The earlier sales-based estimate (the spend build's
`oof_switch` table, which matched each OOF brand on the bills to a formulary brand) is retired:
`python -m app.etl.spend` no longer builds it, and `app/etl/spend/oof.py` keeps only the
description parsers (molecule, strength, form, kind) that the purchase build shares.

`python -m app.etl.purchase` (`app/etl/purchase/`):
- Reads every `.xlsx` and `.xlsb` workbook in the GRN folder ('GRN Dec 25 to May 2026'), each
  assigned to its month by its GR dates (two files covering one month stop the build); any other
  file there is named as "not read" in the log and the report. Dates are read day-first; an
  unreadable date is counted in the report, never guessed. No GR, PO or vendor invoice number is
  kept; a per-file cache sits in `~/.cache/hcg-analytics/purchase` (never committed).
- Scope, as in HCG's OOF workings: movement type 101 (receipts) only, material series 1 and 2
  (drugs), without storage location S125 and plants BH* (Milann), HM03 and HM04. The exclusions
  are `app/data/reference/purchase_scope_exclusions.csv` (kind, value, reason): edit it and
  rebuild, no code change.
- Out of formulary: a GRN line counts when that month's Item Master flags its material OUT OF
  FORMULARY (not the GRN's own 'Formulary' column), so OOF months are those with both a GRN and
  an Item Master (Jun, Jul and Aug-26 today). A GRN month from Jun-26 on without its Item Master
  waits, with a warning (next section); the GRN months before Jun-26 are history for prices and
  generic only.
  Actual margin = GR qty x (MRP excl GST - Base Price); suggested margin = GR qty x (suggested
  MRP excl GST - suggested HCG Pharma price); margin loss = suggested - actual summed over every
  line (a line whose bought brand earns more lowers it, so a hospital's loss can be negative);
  % = loss / suggested margin.
- The suggested brand, in this order, each line labelled with its source: HCG's OOF worksheet
  of the same month (`hcg_sheet`; reproduces HCG's Summary to the paisa), HCG's pair for that
  brand from its nearest worksheet month (`hcg_sheet_pair`, for months without a worksheet),
  HCG's OOF master (`hcg_list`), the app's own rule (`formulary_rule`: same molecule, strength,
  form and kind among the CASH&TPA sheet's formulary brands; shown as "Estimated"), else `none`
  ("No alternative mapped": its spend counts, it adds nothing to the margins).
- Price variation (unit price after discount = 'Total Amount without tax' / GR qty, compared
  within a molecule, strength and form) and generic vs branded (originator makers in
  `app/data/reference/originator_manufacturers.csv`, per-material corrections in
  `generic_overrides.csv`; an estimated definition until HCG confirms it) cover every GRN month
  in scope.
- Each OOF line has a status: `counted` (in the margins and the loss), `parked` (HCG's 'Need To
  check flaging later' lines: shown, not counted), `no_alternative` (no suggested brand) or
  `unpriced` (a suggested brand no price list prices: shown, not counted).
- Publishes to `app/data/purchase/` (`PURCHASE_DATA_DIR`): `oof_purchase`, HCG's own tables
  `oof_hcg_summary` (per-centre Summary figures, so the app shows HCG's figure beside ours),
  `oof_hcg_pairs` (its worksheet suggestions) and `oof_hcg_parked`, then `purchase_prices`,
  `purchase_generic` and `purchase_validation.json` (rows at each filter step, unreadable dates,
  blank materials, our loss vs HCG's per centre, KR vs the email, the "month without HCG's
  worksheet" simulation).
- Golden guard: for every month with HCG's worksheet, every centre must be within Rs 1 of HCG's
  Summary and KR within Rs 1 of HCG's emailed figures (`app/data/reference/oof_email_figures.csv`:
  add a row when a new email arrives), or nothing is published. A month the email has figures for
  whose HCG workbook was not read stops the build too (the workbook went missing); to publish it
  from sources 2-5 anyway, run `python -m app.etl.purchase --without-hcg-sheet 2026-09`.
  `tests/test_purchase_*.py` hold the golden checks.
- `--months 2026-08` rebuilds those months and keeps the others' rows (HCG's own tables keep a
  month whose workbook was not read); the validation file's build-wide sections always describe
  every month published.
- The API's `/spend/oof/*` views, the Brand filter's out-of-formulary side and the cash overview's
  combined "cash & TPA + out of formulary" line read `oof_purchase`.

### When HCG sends a new month (e.g. September)
Nothing in the code names a month: each build takes the months from the files. Put the new files
in place, run the builds in this order, and check what each one prints.

**Files** (under `master/<hash>/`; the dashboard folder is 'Formulary Compliance and Spend
Analysis Dashboard data'):

| File | Folder | Needed for |
|---|---|---|
| IP & OP sales, e.g. `IP & OP Consolidated File September 26.xlsx` | dashboard folder `/IP and OP sales/` | formulary, spend, Revenue & margin, sales export |
| Item Master, e.g. `Item master for formulary complience Sep 26.xlsx` | dashboard folder `/Item Master Sheet/` | formulary (it stops without it) and out of formulary (it waits for it) |
| GRN, e.g. `06.Consolidated GRN Sep 2026.xlsx` | `GRN Dec 25 to May 2026/`: the only folder under `master/` whose name starts with `GRN ` in any case (a second one, or none, stops the build; the rest of the name does not matter) | prices, generic, out of formulary; `run_etl` |
| HCG's out-of-formulary working, sheets `Summary` and `Out of formulary Sep 26 WS` (or `WS Final Sheet`) | `Out of Formulary Spend Analysis @6-27/` | optional: without it the month is Estimated (below) |
| HCG's KR email figures | a row in `app/data/reference/oof_email_figures.csv` | only with the working (the guard checks KR against it) |
| HCG's MIS, `Onco and Non Onco Formulary Compliance Sep 26 - MIS.xlsx` | dashboard folder `/HCG MIS/` | optional: `python -m app.etl.formulary.hcg_mis` |
| Consumption and PO extracts | their own folders | `run_etl` |

The OOF master, the Spend Analysis Main Sheet and the Payer Master stay as they are (the FY
2026-27 lists cover up to Mar-27; April 2027 needs HCG's FY 2027-28 lists, and the build says so).
If HCG sends an updated one, replace the file. A new hospital code needs a row in
`app/data/reference/hospital_map.csv` (the formulary build stops and names it).

Payers (from 09-12-2026). The payer master is HCG's 'Customer VS Agreement ... Payer Master' workbook
(one `*Payer Master*` file in the dashboard folder). Its sheets are found by their headers: the id
sheet (Unit Code, CUSTOMERID, AGREEMENTID, CUSTOMERNAME, Payer Group Mapping, Payer Category Type) and
HCG's old name sheet ('Final after Discussion'). A sales month whose workbook carries PAYER1ID (on the
WS sheet, or on its Raw line sheet, taken by row position after a check of every row) is matched by
payer id at its unit — customer, then agreement; never by name. A month without PAYER1ID (Jun/Jul-26)
is matched by name as before (`payer_overrides.csv`), and its payers carry no group. Credit bills
whose id is not in the master are a visible bucket, Not in payer master, listed per unit in the
validation report (`payers.not_in_master`) for HCG to follow up. A customer the master lists under
both CASH(TPA) and GOV needs a row in `app/data/reference/payer_category_choices.csv` (else it is
Not in payer master, with a warning). The line cache records its reader version: after this change
rebuild with `python -m app.etl.formulary` (not `--from-cache`), then `python -m app.etl.spend`.

Naming rules (tested on the real readers):
- The month is read from the file name for sales, Item Master and MIS files: 'Sep 26', 'Sep26',
  'Sept-26', 'September 2026' and 'September 2026_Updated' all read as 2026-09. "SEP'26",
  '30.09.2026', a month without its year ('September') and two months ('Aug-26 to Sep-26') read
  as no month: the build stops and names the file. A GRN file's month comes from its GR dates and
  an OOF working's from its worksheet, never from the name.
- One file of each kind per month and folder: replace, don't add copies. 'Item Master Sep 26
  (2).xlsx' also reads as Sep, and two files for one month stop the build. Only one
  `*Spend Analysis*` workbook may sit in the dashboard folder (don't drop HCG's own "KR Spend
  Analysis" report there).
- `.xlsx` or `.xlsb` only. An `.xls`, `.csv` or any other file in a source folder is not read:
  the formulary, spend, purchase and MIS builds name it with the reason ("... is not read: an
  Excel 97-2003 workbook (.xls) ...: open it and save it as .xlsx") in their log and in their
  validation report's `warnings`, then carry on without it. (A report published before the
  `warnings` key was added gets it at its build's next run.) Lock, temp and system files
  (`~$...`, `.~lock...#`, `~WRL0001.tmp`, `*.tmp`, `Thumbs.db`, `.DS_Store`) are ignored.
- Files sit directly in their folder. A sub-folder of the sales, Item Master, GRN, OOF master or
  HCG MIS folder, or any sub-folder of the OOF folder except the OOF master's, is named the same
  way ("... is not read: a sub-folder (the build reads only the files directly in ...): move its
  files up ...") and nothing inside it is read.
- HCG's out-of-formulary working needs a sheet named `Summary` and one named `Out of formulary
  <Month> 26 WS` or `WS Final Sheet`; names like "OOF Sep 26 WS", "Summary Sep" or "... Working"
  stop the build.

**Commands, in order** (from this folder; the formulary, spend and purchase builds take `--list`
and `--dry-run`):
1. `python -m app.etl.formulary --list`. Check: September shows its sales file and its Item
   Master, and no "is not read" note. Then `python -m app.etl.formulary --months 2026-09`: the only
   step that opens the big IP/OP sales workbook (about 3 minutes, heavy on memory). Check: the
   KR line against HCG's MIS, and `published to ... sales_items`. If it stops because a table
   lacks a month it keeps (e.g. a table never published), run the command it names (usually
   `python -m app.etl.formulary --from-cache`, seconds), then this step again. When only the
   formulary code changed, `--from-cache` is all that is needed.
2. `python -m app.etl.spend --dry-run`, then `python -m app.etl.spend` (seconds; it reads the
   formulary cache, not the workbook). Check: the KR scheme and cash & TPA lines for September.
3. `python -m app.etl.purchase --list`. Check: the September GRN file and Item Master are listed
   and there is no "not read:" line (a "waiting:" line appears once the new GRN has been read,
   e.g. after the dry run). Then `python -m app.etl.purchase --dry-run` (about a minute to read the
   new GRN once; report in `~/.cache/hcg-analytics/purchase/`) and `python -m app.etl.purchase`.
   Check: `[purchase] 2026-09: OOF ... lines, loss ...`; with HCG's working, `HCG's Summary ...
   (ours - HCG 0.00, worst centre 0.00)`; and every `[purchase] warning:` line. It reads no sales
   file and does not need the formulary build (it shares the formulary build's file discovery,
   so a sales file whose name has no month stops it too).
4. `python -m app.etl.formulary.hcg_mis`, only when a newer MIS file came.
5. `python -m app.etl.run_etl` (consumption, inventory, GRN and PO; about 2 minutes), then restart
   the API or call `POST /admin/refresh-data`. The formulary, spend and purchase tables are picked
   up without a restart.
6. `pytest tests/test_purchase_golden.py tests/test_spend_golden.py tests/test_formulary_golden.py`:
   HCG's Aug-26 figures still hold (no test pins September).

**When HCG's out-of-formulary working for the month is missing**, the purchase build publishes the
month from sources 2-5 (HCG's pairs from its other months, its out-of-formulary list, then the
app's own match) and marks it as estimated: the log says `[purchase] warning: Estimated: HCG's
working for Sep-26 was not received; ...`, the month's report in `purchase_validation.json` has
`hcg_working: false`, `estimated: true` and that warning, `/spend/oof/overview` gives
`estimated: true`, `hcg_working: false` and the note, and every out-of-formulary tile shows the
Estimated badge and "Estimated month". Tried on Aug-26 without HCG's working, this came out 0.72%
below HCG's own figure. If `oof_email_figures.csv` already has a September row, the build stops
instead (the working went missing): restore it, or run `python -m app.etl.purchase
--without-hcg-sheet 2026-09`. When the working arrives later, drop it in the folder, add the email
row and run `python -m app.etl.purchase` again: September becomes HCG's own, checked centre by
centre by the golden guard.

**When the month's Item Master is missing**, the formulary build stops ("no Item Master for
2026-09", naming the file if it came as an `.xls` or `.csv`), so formulary and spend wait for it.
The purchase build does not stop: it warns `Out of formulary for Sep-26 waits for its Item Master;
prices and generic are built`, publishes September's price variation and generic vs branded, and
leaves out of formulary at August. `/spend/meta` lists the month in `oof_waiting`, the
out-of-formulary overview's notes say the same, asking it for September gives a 400 with that
sentence, and its trend tile says "Sep-26 waits for its Item Master". When the Item Master
arrives, put it in the Item Master folder and run steps 1 to 3 again (the full purchase build, not
`--months`).

That is for a month whose out-of-formulary rows have never been published. When a month already
published loses its Item Master from the folder (deleted, renamed, moved into a sub-folder), the
purchase build stops before it builds anything, a dry run too: `2026-07: out of formulary for
Jul-26 is published, built on the Item Master '...', which is no longer in the Item Master
folder; put it back ...`, and `--list` shows the month under `missing:`, not `waiting:`.
Otherwise the month would keep its published rows while its report said it waits, and its prices
and generic would be rebuilt on another month's master. Put the file back, or rebuild only the
other months with `--months`.

### HCG's MNC and immunotherapy list
`python -m app.etl.formulary.mnc` reads HCG's `LIST OF MNC AND IMMUNOTHERAPHY PRODUCTS.xlsx`
(received 31-10-2026) from anywhere under `master/<hash>/` (found by its name: keep one copy) and
publishes `app/data/formulary/mnc_items.parquet` (material code -> MNC group, codes only) and
`mnc_validation.json`. Its `Remarks` words map to the groups through
`app/data/reference/mnc_groups.csv`; a remark the file does not list stops the build and is
named (add a row there, with its source, rather than guessing). The step takes seconds; `--list`
shows the file it would read. Re-run it only when HCG sends a new list: the one list is applied
to every month. Until it has run, `/formulary/mnc` and any `Mnc=` filter answer 503 and the MNC
filter is hidden. The Item Master's code column may be `Material` or `Material code` (HCG's
header from the June-26 re-issue); its empty `MNC` column is ignored.

### Regions
`app/data/reference/plant_region.csv` maps each SAP plant to HCG's region (HCG's table of
02-12-2026, by plant code, with HCG's spellings). Edit that file when HCG changes a region or
adds a unit: keep its `source` and `note` columns filled. A unit missing from the file (HO02
Ratlam today, HN04 on the purchase sections) shows under "Not assigned", never dropped, so the
region totals add up to the all-units total. The API picks an edited file up without a restart.

### Sales aggregates and the split material codes
The sales tables in `app/data/kpi/sales_*.parquet` come from `app/etl/ingest_sales.py`, which
is not part of `run_etl` and streams ~1.2 GB of patient-level IP/OP billing files. Before
it used `norm_code`, the four `.xlsb` OP months (Dec-25 to Mar-26) wrote every material code
as a float (`101313.0`), so the four material-keyed tables hold most products twice and the
`.0` half has no category (KEYTRUDA shows as Rs 45.77 Cr + Rs 1.71 Cr; its December as
Rs 9.29 Cr instead of Rs 9.68 Cr). Repair the existing parquets instead of re-running the ETL:
```bash
python -m app.etl.repair_sales_codes          # dry run: prints the plan, writes nothing
python -m app.etl.repair_sales_codes --write  # backs up, then rewrites the 4 tables
```
- Expected dry run: `sales_by_material` 21,960 -> 15,171 rows, `sales_by_material_month`
  70,569 -> 56,502, `sales_by_material_hospital` 57,455 -> 41,335, `sales_by_material_mfr`
  21,678 -> 14,968. Revenue, cost, qty and lines do not change (Rs 521.67 Cr total).
- It stops with nothing written if any table would lose a rupee, keep a `.0` code or end up
  with a duplicate key. `--write` copies the originals to
  `~/Documents/HCG/hcg-work/snapshots/sales-parquet-<timestamp>/` first (override with
  `SALES_REPAIR_BACKUP`); to undo, copy them back.
- Afterwards: restart the API (or `POST /admin/refresh-data`), then commit the four parquets.
  The repair is a one-off and safe to run again (a clean table stays the same).
- Numbers that move on the dashboards (all now correct): `/revenue/items` lists 15,171 items
  and KEYTRUDA once at Rs 47.48 Cr; category revenue and billed COGS go up (Onco Rs 297.51 ->
  311.11 Cr; Unclassified Rs 52.62 -> 23.68 Cr); billed days on hand (DOH) goes down; fewer items
  show as non-moving. Grand totals do not change.

To rebuild the sales tables from the raw files instead (needs a few GB of free RAM), point
`SALES_RAW` at the folder that holds `IP Sales` and `OP Sales`:
```bash
SALES_RAW=/path/to/master/<folder> python -m app.etl.ingest_sales
```
It refuses to write if a file reads zero rows, if a file's SALESDATE cannot be read on more than
half its rows, or if any material code is still float-shaped.
It keeps the billing months `LEGACY_SALES_WINDOW` (`2025-12..2026-05`, `app/etl/ingest_sales.py`)
on purpose: later months come from the HIS sales build (`sales_items`). `SALES_MONTHS=YYYY-MM..YYYY-MM`
moves that window with no code change; turnover and days on hand then scale the billed part over
the months the tables hold. The run log counts the rows it leaves out, each for what it is: dated
before the window, dated after it (served by `sales_items`), and with no readable SALESDATE (not
counted anywhere).
`kpi_billable_consumption.parquet` has no generator in this repo; it is already clean.

## 3. Run the API
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Voice input in the AI chat

The AI chat has a mic button. The browser records the question (up to a minute), the API sends
the clip to an Azure OpenAI speech-to-text deployment (POST /ai/transcribe, login required,
nothing stored), and the text appears in the chat box for the user to check and send. Turn it on:

1. In the Azure OpenAI resource the chat uses, deploy **gpt-4o-mini-transcribe** (Deployments →
   Deploy model). If that resource's region does not offer it, deploy it on a resource in a
   region that does and set `AZURE_OPENAI_TRANSCRIBE_ENDPOINT` and `AZURE_OPENAI_TRANSCRIBE_API_KEY`
   too (the key as a secret).
2. On the Container App, add `AZURE_OPENAI_TRANSCRIBE_DEPLOYMENT` = the deployment's name.
3. Check: `python -m app.ai.check_connection` prints a `voice ... OK` line. GET /ai/status then
   says `"voice": true` and the mic appears in the chat.

### Voice conversation in the AI chat

Next to the mic there is a **Talk** button: a hands-free conversation. There are two ways it
runs; GET /ai/status says which this server offers (`"live"`), and the browser picks:

- **Live conversation** (Azure Voice Live; `"live": true`). The user and the assistant talk like
  on a call: the user can speak over the assistant (it stops at once), small talk and "say
  that again" are answered at once, and while an analysis runs nothing is said until its answer
  (the chat shows "Thinking…"). A data question is asked in the chat that is open, as a normal chat turn, so the
  question, answer, charts, table, badge and follow-ups appear and are saved exactly as for a
  typed one. What is said is a short spoken summary of the WHOLE answer (below), never the
  screen read out. The browser talks only to this server (WebSocket `/ai/voice-live/socket`);
  this server talks to Voice Live (`app/ai/voice_live_bridge.py`), so no key reaches the browser.
- **HTTPS conversation** (the fallback). The browser listens, sends each question to POST
  /ai/transcribe (above), asks it as a chat turn and plays the spoken summary through POST
  /ai/speak (Azure AI Speech). The assistant does not listen while it speaks (use Stop). Used
  when live voice is off or not set up, when the socket cannot connect before it is ready (a
  hospital proxy that blocks WebSockets), or when it drops twice in one visit.

Talk shows only when voice input is set up. Without the Speech settings below the HTTPS
conversation still works, but the reply is shown on screen instead of spoken.

**The spoken summary.** On a voice turn the analysis model also writes, in the same final step as
the answer, one or two sentences (about 25 words, at most 35, at most 3 figures, aiming at about 10-12 s
spoken; at the live voice's pace of about two words a second, with a figure said in four to six
words, one with three figures takes about 15-20 s) that sum up the
whole answer (`orchestrator.VOICE_SUMMARY_SYSTEM`). Typed chat is untouched: no extra
instruction, no extra field, no extra call, and the same events and saved reply. Code then checks
the summary against the final answer (`app/ai/voice_summary.py`): exact numbers only (decided
01-12-2026). Every figure in it must be a figure the answer shows, exactly: the same value, unit
and scale, and kind (each is matched to the answer's number slot, `app/ai/voice_slots.py`, and
said from the answer's own text; a rounded, computed or invented figure, or a "doubled" the answer
does not write, fails); plus the limits above and plain sentences, no greeting or talk of the
screen. What a figure is said with (hospital, item, measure) is not matched against the answer's
wording: that check rejected correct summaries, and the summary is written by the same model, from
the same results, as the answer. The answer's own figures are the ones its audit checked against
the query results. The model is told to choose the figures that matter most, count them and the
words, and say one or two figures for a simple answer. A summary that is empty or breaks a limit
(too long, more than 3 figures) is written once more, alone, before anything is said: the analysis
model gets the final answer, the summary and what was wrong, and writes it again (one call, at most
4 s, `orchestrator.VOICE_SUMMARY_RETRY_S`; nothing of the analysis runs again; never on a typed
turn). It runs while the answer, charts and table go to the chat, which never wait for it; the
voice waits for it at the end of the visuals, and lets it go at once when the turn is stopped. The
corrected one is used when it passes the checks better than the first. A summary that
still fails is not said: its first sentence alone is, when that passes every check, else the
answer's first sentence, in natural words (`app/ai/speech.py`). An answer the audit could not confirm (the
⚠️ banner on screen) is said after "I couldn't fully double-check these figures, so treat them
with care." Product pack sizes and a hospital's code beside its name are left out when that is
safe. A minus sign written with a space before its figure ("was - ₹1.20 L") is said "minus"; a
list's dash ("KR - ₹3.12 Cr") is a pause; one that could be either is not said (the code reading,
or "Sorry, I can't read that answer out loud.").

**In a live conversation, every word is checked.** Results and fixed lines are said through
Voice Live as pre-generated messages, so the wording is exact, and Voice Live's own transcript of
what it said is compared with the text (a figure that differs is logged and said again,
corrected, once). Lines the model writes itself (small talk and clarifications) are held until
their transcript has been read clause by clause: a reply with a figure the user did not say is
never played, none of it. **After a data question nothing is said until the answer:** the model
calls the analysis straight away with no words of its own, and the first words the user hears are
the answer's summary (the chat shows "Thinking…" meanwhile). There is no waiting line, canned or
the model's own (decided 01-12-2026: the short line, "One moment, let me look.", felt static). The
model is told, as a hard rule, to call the analysis in the same reply for every data question,
and to say nothing before or after the call (wording L, `voice_live_session.INSTRUCTIONS`). Asked
for a line first, as in round 4, it said "Sure, checking HCG KR Bangalore's compliance now." and
ended its reply without the call in 7 of 9 live data steps; with the call a hard rule it called 10
of 10 (round 5) and, with a short line before every call, 30 of 30 (round 6); with this wording it
called 30 of 30 in the round-7 probe (36 of 36 with a smoke run), with no word before or after any
call, first questions and follow-ups included (`hcg-work/v7-voice-live/round7`). Should the model
still say something in a reply that calls the analysis, all of it is muted (the call still runs).
Should a line's audio come before its call is announced (never recorded), every line of the
model's holds its audio up to 0.2 s after its transcript, or until its reply ends
(`voice_live_speech.CALL_WAIT_S`), so it is muted whole, never cut off mid-word; small talk pays
nothing for this almost always (29 recorded flash-1 replies: 23 played at their first audio, 6 at
most 0.08 s later). A reply that calls the analysis holds all of its audio from the call on, so
words that come after the call, or after audio, are muted whole too. Should the model end a reply
without the call when it said it was looking the question up or asked the user to wait
(`voice_live_speech.promises_lookup`: "let me check", "one moment", "working on it" are muted too,
never heard), announced the call, or said a figure of its own (muted), the server looks the
question up itself, with the user's own words of that turn (never an earlier turn's; once a turn;
not when the user spoke over the reply, nor when they speak again before that turn's words
arrive), and nothing is said before the answer (the model cannot be asked to make the call: after
its own line it makes no reply). A promise the server does not follow up is not muted, so the user
is never left with silence: a "getting that for you" while an earlier question is still being
analysed (it means that one), or "... and I'll check it" in the model's request to say a question
again. Goodbyes ("I'll see you later"), "let me get this straight", offers tied to the user ("just
ask and I'll look it up", "whenever you're ready", "let me see what I can do") and any reply that
asks the user something are never taken for a promise. If that turn's
words never came, the user hears "Sorry, what would you like me to look up?".
A new question drops an earlier answer not yet said (it stays on screen), so an old answer's
figures never follow the new question. There are no fixed waiting or progress lines: the voice is
quiet until the answer, while the screen shows its progress. Each question the model passes on is tied to the
user turn it answers (Voice Live's item ids and `previous_item_id`). One with a figure that turn's
words do not hold waits for that turn's transcript, at most 2 s
(`voice_live_speech.USER_TRANSCRIPT_WAIT_S`; it came 0.07-0.54 s after the turn in the recordings).
Then one with a figure the user did not say is replaced by their own words of that turn, never an
earlier turn's; when that turn's words never come, the model asks the user, in a line of its own,
to say it again (once a turn, however many calls of one reply did not come through; then "Sorry,
what would you like me to look up?"). Once the user speaks again, or another question starts, a
request to say it again that has not been said yet (or a lookup the server would make itself) is
dropped: its call is told "cancelled" and nothing is said, so the model never asks the user to
repeat a question they have moved on from.

Set up:

1. **Azure AI Speech** resource in **Central India** (F0 to try it, S0 for production). It serves
   both the HTTPS replies and Voice Live; no other resource is needed.
2. On the Container App, add the secret `azure-speech-key` (the resource's Key 1), the
   environment variable `AZURE_SPEECH_KEY` referencing that secret, and `AZURE_SPEECH_REGION` =
   `centralindia`. Optional for the HTTPS replies: `AZURE_SPEECH_VOICE` (default
   `en-IN-Priya:MAI-Voice-2.1`, Microsoft's MAI Indian English voice) and
   `AZURE_SPEECH_OUTPUT_FORMAT` (`audio-24khz-48kbitrate-mono-mp3`, the default, or
   `audio-16khz-32kbitrate-mono-mp3`).
3. Live conversation (`app/ai/voice_live_config.py`, read at every use; a value that is not valid
   turns live voice off and is logged once by its name, never its value; the one exception is
   `AZURE_VOICELIVE_RATE`, which only falls back to its default):
   - `VOICE_LIVE` on (default) / off.
   - `AZURE_VOICELIVE_MODEL` default `microsoft-realtime-flash-1` (Lite tier, processed in India,
     the fastest in the 2026-11-30 tests: 0.5 s to answer small talk). `gpt-4.1-mini` (Standard,
     also in India, GA) is the alternative while flash-1 is in preview. Not nano models: they
     paraphrased figures or did not call the tool.
   - `AZURE_VOICELIVE_VOICE` default `en-IN-Priya:MAI-Voice-2.1-Flash` (the same Priya voice,
     0.5 s to first audio); `en-IN-Priya:MAI-Voice-2.1` is accepted too (about 1 s).
   - `AZURE_VOICELIVE_RATE` default `1.15`: how fast the live voice speaks (1 = Azure's normal
     pace), sent as the `rate` string in `session.update`'s voice object. Voice Live accepts
     `0.5`-`1.5`; at most two decimals. 1.15 (decided 01-12-2026) keeps the spoken summary at
     about 25 words and 3 figures but says it about 15% faster. A value that is not valid is
     logged once (`live voice rate: AZURE_VOICELIVE_RATE is not valid, using 1.15`) and the
     default is used; live voice stays on.
   - `AZURE_VOICELIVE_API_VERSION` default `2026-04-10`.
   - `AZURE_VOICELIVE_ENDPOINT` + `AZURE_VOICELIVE_KEY`: only to use another resource (an AI
     Foundry one, say); both or neither.
   - `VOICE_LIVE_IDLE_S` (default 120, 30-600): a conversation with no words, questions or
     playback for this long ends. It does not run while an analysis runs or audio plays, and
     noise alone does not keep a conversation open.
   - `VOICE_LIVE_MAX_S` (default 900, 60-2700): the longest a conversation lasts (Azure ends a
     Voice Live connection after 60 minutes).
   - `VOICE_LIVE_MAX_CONVERSATIONS` (default 4, 1-20): live conversations at once on one
     replica (each can carry an analysis, and this replica's memory is sized for a few).
4. Check: `python -m app.ai.check_connection` prints `speech ... OK` and `live voice ... OK` (it
   opens one Voice Live session and has Azure accept the model and the voice; nothing is said).
   GET /ai/status then says `"speech": true` and `"live": true`.
5. **Azure Container Apps**: the ingress allows WebSockets by default. Check the ingress's idle
   timeout: the server pings Voice Live every 20 s and the browser socket carries audio while a
   conversation is open, so the default is fine; a proxy in front with a shorter idle timeout
   cuts conversations. The ticket that opens a socket (POST /ai/voice-live/ticket, login
   required, single use, 30 s) is remembered per replica: pin one replica, or accept that a
   ticket could be used once on each replica within its 30 s. Each replica allows
   `VOICE_LIVE_MAX_CONVERSATIONS`; one user has one live conversation (a newer one ends the
   older). The socket accepts only the dashboard's own origins (`CORS_ORIGINS`,
   `CORS_ORIGIN_REGEX`) and messages of at most 64 KB (app.py).
6. Cost:
   - Live (Lite, Central India): about $0.009 per minute of the user's speech and $0.030 per
     minute of the assistant's; a 5-minute conversation is about $0.06. Audio is sent only while
     a conversation is open; if Azure bills an open microphone's silence, the worst case is about
     $0.135 per 15 minutes. The spoken summary adds about 40-80 completion tokens of the chat
     model per voice question, and one short call (the answer in, about 60 tokens out) when it
     is written again.
   - HTTPS replies: Azure bills per character spoken; a reply is under about 450 characters.
7. Data: nothing is stored beyond the chat itself. The user's audio goes to Voice Live in Central
   India; the spoken summaries (figures, hospital and brand names, no patient data) go to Azure
   AI Speech or Voice Live to be said.
8. Logs (never a transcript, a summary, a figure, a name or a key):
   - `voice_live.conversation conv= user= session_ids= model= voice= end= secs= user_audio_min=
     assistant_audio_min= turns= cancelled= busy= interruptions= corrections= unverified= looked_up=
     question_rewritten= question_unheard= text_in= audio_in= cached_in= text_out=
     audio_out=`, once per
     conversation when it closes (Log Analytics); `end` is user, idle, max_length, replaced,
     upstream, slow_link, revoked or dropped; the token counts are Voice Live's own.
   - `voice_live.turn turn= status= secs= source=summary|first_statement|fixed|clarify` when a
     result is said; `voice.summary outcome=spoken|soft|first_sentence|fallback reason= figures=
     words=` for each summary checked (`reason=not_in_answer`: a figure the answer does not write;
     the other reasons name the check that failed); `ai.voice_summary_retry reason= outcome=used|kept|
     timed_out|failed|cancelled secs=` when a summary was written once more (`kept`: the corrected one
     was no better; `cancelled`: the turn was stopped while it ran or before it started).
   - `voice_live.session_refused code=` (Voice Live refused the model or the voice: the browser
     falls back to HTTPS), `voice_live.upstream_failed error=`, `voice_live.upstream_error code=`,
     `voice_live.unverified_figure n= reason=` (a reply muted: reason `figure`, `hold` (held past
     3 s), `call` (words in a reply that calls the analysis) or `promise` (a lookup promised with no
     call)), `voice_live.looked_up reason=` (the server looked a question up
     itself: `promised`, the model said it would or announced the call and made none, or `figure`,
     its reply said a figure and was muted), `voice_live.lookup_dropped` (such a lookup waited for
     its turn's words and the user spoke again first: nothing analysed), `voice_live.spoken_mismatch said_figures= given_figures= extra=`,
     `voice_live.spoken_wording_differs`, `voice_live.question_rewritten figures=`,
     `voice_live.question_unheard figures=` (the user was asked to say it again), `voice_live.ticket_refused reason=`, `voice_live.bad_client_message kind=`.
   - Before each spoken question runs, the user is re-read (as every request re-reads it) and the
     chat looked up: `voice_live.not_approved` (the account was revoked or rejected during the
     conversation: no analysis runs and the conversation ends, `end=revoked`, close 4403),
     `voice_live.turn_check_failed ref=` (the database failed: the user hears the error line;
     the traceback is under the ref) and `voice_live.turn_check_timed_out` (the check took over
     10 s).
9. The fixed phrases of the HTTPS conversation (GET /ai/speak/phrases/retry and /error) are sent
   with `Cache-Control: private, no-cache`, so a change of voice is heard at once.
10. Known limits (English only):
   - on laptop speakers without a headset the browser's echo cancellation is the main guard
     against the assistant hearing itself; if it interrupts itself, use a headset;
   - a cough can cut a summary short (filler words and noise are filtered);
   - a dropped connection shows the turn as cut off, but its reply is still saved and appears on
     reload;
   - in the HTTPS conversation: on an iPhone the reply plays quietly while the mic is open,
     Bluetooth headsets switch to call-quality audio, and a misheard word is sent straight away.

### Keep AI chats and users across deploys

Users and AI Analyst chat sessions live in the database named by `DATABASE_URL`. Its default
is a SQLite file, `app/data/app.db`, which is right on a laptop but NOT in production: the
Azure Container App's disk is thrown away on every deploy (each push to `main`), restart and
scale event, so every chat and every signed-up user except the seeded admin disappears, and a
second replica would keep its own separate file. The API logs a warning at start when it runs
on SQLite inside a container.

Point production at a server database once (no code change; the driver `psycopg` is installed):

1. Create an Azure Database for PostgreSQL – Flexible Server in the backend's resource group
   and region (Burstable B1ms is enough), a database (e.g. `hcg`), and allow the Container
   App to reach it (public access with "Allow Azure services", or the same virtual network).
2. In the Container App `hcg-backend` → Secrets, add `database-url` with the value
   `postgresql+psycopg://<user>:<password>@<server>.postgres.database.azure.com:5432/hcg?sslmode=require`.
3. In Containers → Environment variables, add `DATABASE_URL` referencing that secret, and save
   (a new revision starts).
4. On first start the API creates its tables and re-seeds the admin account. Users sign up
   again once; from then on chats and users survive every deploy and restart.

Chats written before the switch were on the old container disk and cannot be recovered.

## 4. Key endpoints
- `GET /health`
- `GET /meta/plants` · `GET /meta/material-groups` · `GET /meta/vendors?Plant=` · `GET /meta/kpis`
- `GET /kpi/{key}?Plant=&Material=&MaterialGroup=` — chart data (23 keys; see `/meta/kpis`)
- `GET /kpi/{key}/table?Plant=&page=&page_size=&sort_field=&sort_order=&filter_field_0=&filter_value_0=&global_filter=` — `{data,total}`
- `GET /forecast/sales-forecast?Plant=&Material=` · `GET /forecast/cashflow-forecast` · `GET /forecast/accuracy`
- `GET /inventory/replenishment-data?plant=&material_id=`
- `GET /api/dashboard/all?region={plant}` — Executive Summary cards
- `GET /formulary/meta|overview|doctors|items|scheme/items` · `GET /formulary/validation` (admin)
  · `GET /formulary/consumption` (IP and OP sales by formulary status, consumables apart; no
  compliance %) · `GET /formulary/mnc|mnc/items` (HCG's MNC and immunotherapy measures per unit and
  region; 503 until `python -m app.etl.formulary.mnc` has run)
- The three dashboards' filters: `Plant` (a comma list of units), `Region`, `FY` (`2026-27`, April
  to March) with `Month`, `Type`, `Segment` and `Payer` (comma lists), `Status` (formulary /
  non-formulary / out-of-formulary / not-in-master) and `Mnc`. Picking every value equals none,
  except `Status`: any status pick, even all of them, means drug lines only (consumables have no
  status); the dashboards send no `Status` when every status is ticked. A
  filter an endpoint does not apply is still validated and named in `scope.not_applied` (and the
  notes); compliance is always Formulary ÷ (Formulary + Out of formulary) whatever `Status` is.
- `GET /formulary/rules/overview|items|doctors|book` (brand rules per payer, P1/P2 rule book)
- `GET /spend/meta` · `GET /spend/attis/overview|items|doctors|consumption` · `GET /spend/scheme/overview|items|doctors`
  · `GET /spend/cash/overview|items|doctors` · `GET /spend/oof/overview|items|vendors` (purchase data;
  `/spend/oof/doctors` is removed, purchases carry no doctor; `/spend/oof/items` takes `Vendor=`;
  `Type` and `Payer` are accepted and reported as not applied)
  · `GET /spend/prices/overview|molecules|low` · `GET /spend/generic/overview` (purchase data: the cheapest
  price comes from Plant/Month/Segment, `Vendor=` and `Material=` narrow whose purchases are set against
  it; every price view carries the rule's thresholds as `rule`) · `GET /spend/validation` (admin)
  · `GET /spend/prices/low` is the whole "to check" list behind the overview's `low_prices`: one row per
  hospital × brand × supplier holding a purchase under the low ratio of the usual cheapest, furthest
  under first, with sums (qty, value, below_cheapest, lines) and facets (hospital, product, supplier)
- `GET /revenue/meta|overview|materials` (meta lists only the units with sales; HIS pharmacy sales at MRP, cost and margin; each `by_hospital` row
  carries `buckets`, the unit split by formulary bucket with IP and OP beside, adding up to the row)
  · `GET /executive/overview` (one screen; every figure comes from its own section's handler)
- `GET /export/meta|sales|grn` (the sales lines and the GRN lines for download; no patient, bill, GR or
  PO number). The sales export is a monthly summary per item (sales_items), never bill by bill (decided
  09-12: no line-level dump, no raw data on Azure): it carries region, payer group, MNC group, material
  type, formulary status, margin and margin %, but no payer id or name (+44% rows at item grain; the
  payers per unit are in `/formulary/payers`). Each dataset's `csv_note` is the line the UI writes above
  a file's header row.
- Paging on every `{data,total}` list: `page` from 0 and `page_size` from 1 (default 25); anything else
  is a 400, never a silently shorter or longer page. The lists the Export CSV pages through take at most
  **5,000** rows a page (`table_query.EXPORT_MAX_PAGE`, the UI's `EXPORT_PAGE` and the AI's `ALL_ROWS`:
  change them together): `/export/sales|grn`, `/revenue/materials`, `/spend/prices/molecules|low`, and
  the formulary, brand-rule and spend item, doctor, vendor, consumption and rule-book lists. Every other
  table (`/kpi/{key}/table`, the legacy and consumables tables) takes up to **100,000**
  (`MAX_PAGE_SIZE`). Page through a longer list.
- `GET /portfolio/consumption/consumables/overview|departments|items` (3-series consumables per SAP cost centre)
- `POST /admin/refresh-data` (bearer token + header `x-admin-token`) — clears the parquet cache

## 5. KPI key → table map
See `app/api/kpi_generic.py:REGISTRY` (28 KPIs across inventory / procurement / consumption / forecasting / additional).

## Notes
- `Plant` param is the **plant code** (e.g. `HC05`); `ALL` = all plants. Names via `/meta/plants`.
- Forecast accuracy: aggregate ~75%, volume-weighted ~48% (6-month history; see workbook gap log).
- Every route except `/health`, `/signin` and `/signup` needs `Authorization: Bearer <token>`
  (the token comes from `POST /signin`; enforced in `app/api/api_router.py`). Production must set
  `JWT_SECRET_KEY`, `SEED_ADMIN_PASSWORD` and `ADMIN_REFRESH_TOKEN`; browser origins are limited by
  `CORS_ORIGINS` / `CORS_ORIGIN_REGEX` (`app/core/config.py`).
- Old CSV card endpoints (`home.py`, `kpi_cards.py`) are present but not mounted.
- Known month-bound pieces (documented, not yet read from the data):
  - `app/forecast/engine.py`: `HIST_ORDER` fixes the history to Dec-25..May-26, the forecast months
    start at Jun-26 and `build_backtest` holds out Apr and May. A new stock count leaves the
    forecasts on those months until the engine takes its history from the data. The forecast pages
    count the months of the forecast's own timeline, so their words stay true either way.
  - `kpi_stock_out.parquet` and `kpi_billable_consumption.parquet` are static Dec-25..May-26 tables
    that no build here refreshes. A new stock count or billing window does not move them, while the
    Stock-out page's month count follows `GET /meta/windows`: rebuild them before trusting those
    two pages after a new count.
