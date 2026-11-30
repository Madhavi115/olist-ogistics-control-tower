# Supply Chain Performance — historical Olist operations

This additive Phase 9 module focuses on **seller handoff performance, transportation lanes, freight charges and historic delivery exceptions**. It does **not** replace the ML model, FastAPI routes, Business Assistant or human-review workflow.

## Install in the existing repository

1. On your **main** branch, pull the merged changes and create a feature branch:

   ```bash
   git switch main
   git pull --ff-only origin main
   git switch -c feature/supply-chain-intelligence
   ```

2. Extract the package at the **project root**, preserving the `src/`, `dashboard/`, `scripts/`, `tests/`, `docs/` paths. None of the included files replace your existing files. Your Python virtual environment must have the project installed; if necessary:

   ```bash
   source .venv/bin/activate
   python -m pip install -e '.[dev]'
   ```

3. **Build aggregate marts from your own local Olist archive.** Replace the ZIP path with the actual location on your Mac (drag the ZIP from Finder into Terminal to paste its full path):

   ```bash
   python scripts/build_supply_chain_marts.py --zip "/path/to/archive.zip"
   ```

   If the original CSVs are already extracted under `data/raw/`, you can instead run:

   ```bash
   python scripts/build_supply_chain_marts.py --data-dir data/raw
   ```

   The pipeline writes to `artifacts/supply_chain_marts/`. This folder contains small derived tables and historical exception rows; **do not commit it or the original Olist CSVs**. If `artifacts/` is not already ignored, add `/artifacts/` to `.gitignore`.

4. **Verify tests and code style:**

   ```bash
   python -m ruff check .
   python -m pytest -q
   ```

5. **Run with Docker** without editing the existing `compose.yaml`. Use the included overlay, which gives the dashboard read-only access to the locally prepared mart files:

   ```bash
   docker compose -f compose.yaml -f compose.supply-chain.yaml up -d --build
   docker compose -f compose.yaml -f compose.supply-chain.yaml ps
   ```

   Open http://127.0.0.1:8501 and select **Supply Chain Performance** from the Streamlit sidebar.

   **Or run locally** after preparing the marts:

   ```bash
   python -m streamlit run dashboard/app.py
   ```

   In VS Code, use the same local setup as usual. The new page reads aggregates directly, so the new supply-chain tab doesn't depend on a new API route or Ollama.

## Dashboard features

- **Seller handoff:** late handoff rate and final late-delivery association; monthly late-rate trends with minimum-volume filtering.
- **Transportation lanes:** seller state → customer state; late-delivery counts, sample-size-filtered late rates, median transit days and median freight charges.
- **Seller scorecards:** seller shipment counts, late handoff rates and counts, final late-delivery rates, and median lead times, filtered to avoid tiny denominators.
- **Historical exceptions:** completed historical order IDs with handoff and/or delivery exceptions; read-only investigation candidates, not live service cases.

## Critical metric definitions

**Cohort:** delivered orders that have **exactly one order-item row**, valid order-to-carrier-to-customer event chronology, both state labels, a shipping deadline, a delivery estimate and recorded customer freight charges. Excluding multi-item orders avoids falsely attributing an order to one seller or shipping lane. The cohorts used by other dashboard pages or ML evaluations are not identical.

**Seller handoff after deadline:** `order_delivered_carrier_date > shipping_limit_date`. This compares full timestamps: a seller's stated shipping cutoff is a precise deadline.

**Final delivery late:** `date(order_delivered_customer_date) > date(order_estimated_delivery_date)`. Comparing full timestamps would incorrectly flag arrivals on the promised date because Olist estimated dates commonly use midnight.

**Handling duration:** carrier handoff − purchase timestamp. It includes the complete interval before carrier handoff, not only physical warehouse picking/packing time.

**Carrier transit duration:** customer delivery − carrier handoff timestamp. Because carrier details and scan events are not available, this is an observed elapsed interval, not verified carrier transit-only work.

**Freight:** Olist `freight_value`, charged to the customer in Brazilian reais (R$), **not** carrier cost or profit.

**Data quality exclusions:** the `summary.json` records counts of missing dates, missing states/freight and invalid chronology; these indicators may overlap and shouldn't be summed to infer a removed-row count.

## Verification using the supplied archive

On 30 November 2026, the pipeline produced:

| Metric | Value |
| --- | ---: |
| Source orders | 99,441 |
| Delivered orders joined to one item | 86,843 |
| Valid eligible cohort | **86,677** |
| Late final deliveries | **6,021 (6.95%)** |
| Late seller handoffs | **7,703 (8.89%)** |
| Median carrier transit | **7.14 days** |
| Median freight charged | **R$16.46** |

For this cohort, final late delivery occurred for **5.57%** of on-time handoffs (4,402 / 78,974) and **21.02%** of late handoffs (1,619 / 7,703). This is an association; it does not demonstrate that handoff lateness caused any specific final delay.

Different cohorts, event-date rules, and incomplete edge months can produce differences from previous project KPIs. Always display the denominator and date rule when comparing results.

## Next evolution

Potential later improvements are (1) grouped or multi-seller order attribution, (2) product-weight freight-band analysis, and (3) a read-only LangGraph retrieval tool over the new lane/seller aggregate marts. These are **not implemented** in this package.

## Git commit

After local and Docker verification:

```bash
git status --short
git add src/olist_logistics/supply_chain_intelligence.py \
  dashboard/pages/Supply_Chain_Performance.py \
  scripts/build_supply_chain_marts.py \
  tests/test_supply_chain_intelligence.py \
  docs/SUPPLY_CHAIN_INTELLIGENCE.md \
  compose.supply-chain.yaml
git diff --cached --check
git commit -m "feat: add historical supply chain performance intelligence"
git push -u origin feature/supply-chain-intelligence
```

Open a GitHub pull request from `feature/supply-chain-intelligence` to `main`. Merge only after local tests, CI and manual Docker verification pass.
