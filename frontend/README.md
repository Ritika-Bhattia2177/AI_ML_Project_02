# FinGuard AI Frontend

React + Vite customer churn interface. The app calls the Phase 8 FastAPI service for predictions, history, analytics, health and model metadata. It does not calculate churn results in the browser.

## Setup

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

Set `VITE_API_BASE_URL` to the FastAPI origin when it differs from `http://127.0.0.1:8000`. The FastAPI CORS allowlist must include the frontend origin (default `http://localhost:5173`).

## Routes

- `/dashboard` — stored prediction metrics and risk/outcome charts
- `/predict` — validated individual-customer prediction
- `/batch-prediction` — CSV upload, per-row results, risk filters, and results export
- `/customers` — paginated prediction history with current-page search and risk filter
- `/customers/:id` — saved prediction details and explanation
- `/analytics` — stored prediction aggregates
- `/model-info` — active classifier and saved evaluation metrics
- `/settings` — local theme and history page-size preferences, API health

## CSV batch prediction

Open **Batch upload** or navigate to `/batch-prediction`. Drop a `.csv` file into the upload area or choose it from disk. Use **Download CSV template** for the expected header row; add one customer per following row. The template includes original Telco source fields, optionally `customerID`, and leaves `TotalCharges` nullable. Do not add `Churn`.

The backend accepts UTF-8 CSV (including a UTF-8 BOM), limits uploads to 5 MiB and 250 rows by default, and checks columns against the same Pydantic source profile used by individual predictions. It rejects unsupported file types, empty/header-only files, malformed quoting, missing required headers, unknown columns, and the target column. Invalid row values and blank/malformed-width rows remain in results with row-level errors. Duplicate nonblank customer IDs within one file are all rejected. Valid rows are scored and saved; invalid rows are not persisted. The uploaded CSV itself and customer features are not stored.

After processing, the page shows uploaded, valid, invalid, predicted-churn, and predicted-retained counts plus risk distribution. Search and risk/outcome filters apply to the result table. **Export valid rows** downloads a CSV containing customer ID, predicted churn, churn probability, stay probability, risk level, and main positive risk drivers; it omits invalid rows and never includes a target value. Per-row errors remain available in the on-page results.

Example API request:

```bash
curl -X POST http://127.0.0.1:8000/upload-csv \
  -F "file=@customers.csv"
```

Run `npm run lint` and `npm run build` to check the frontend.
