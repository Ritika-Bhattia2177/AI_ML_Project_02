import { useMemo, useRef, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { AlertCircle, ArrowDownToLine, CheckCircle2, FileSpreadsheet, FileUp, LoaderCircle, Search, ShieldAlert, Upload, X } from 'lucide-react'
import EmptyState from '../components/EmptyState.jsx'
import ErrorMessage from '../components/ErrorMessage.jsx'
import MetricCard from '../components/MetricCard.jsx'
import PageHeader from '../components/PageHeader.jsx'
import RiskBadge from '../components/RiskBadge.jsx'
import { api, apiErrorMessage } from '../services/api.js'
import { downloadBatchCsv } from '../services/exportBatchCsv.js'

const MAX_UPLOAD_BYTES = 5 * 1024 * 1024
const RISK_LEVELS = ['Low Risk', 'Medium Risk', 'High Risk', 'Critical Risk']
const RISK_COLORS = ['#39a87a', '#e7ae42', '#ed8a43', '#d95e67']
const TEMPLATE_HEADERS = [
  'customerID', 'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure', 'PhoneService', 'MultipleLines',
  'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
  'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'MonthlyCharges', 'TotalCharges',
]

function downloadTemplate() {
  const blob = new Blob([`${TEMPLATE_HEADERS.join(',')}\r\n`], { type: 'text/csv;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = 'finguard_customer_churn_template.csv'
  document.body.append(anchor)
  anchor.click()
  anchor.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function mainDrivers(prediction) {
  return (prediction?.top_factors_increasing_risk || []).slice(0, 3).map((factor) => {
    const category = factor.category_level ? `: ${factor.category_level}` : ''
    return `${factor.feature}${category}`
  })
}

function BatchResults({ response }) {
  const [query, setQuery] = useState('')
  const [riskFilter, setRiskFilter] = useState('All risk levels')
  const [predictionFilter, setPredictionFilter] = useState('All predictions')
  const rows = response.results
  const predictions = rows.filter((row) => row.prediction).map((row) => row.prediction)
  const churnCount = predictions.filter((prediction) => prediction.predicted_churn).length
  const retentionCount = predictions.length - churnCount
  const riskCounts = RISK_LEVELS.map((level) => ({
    name: level.replace(' Risk', ''),
    customers: predictions.filter((prediction) => prediction.risk_level === level).length,
  }))
  const visibleRows = useMemo(() => rows.filter((row) => {
    const prediction = row.prediction
    const details = prediction ? [prediction.customer_id, ...mainDrivers(prediction)].join(' ') : row.errors.map((error) => `${error.field} ${error.message}`).join(' ')
    const matchesQuery = `${row.row_number} ${details}`.toLowerCase().includes(query.toLowerCase())
    const matchesRisk = riskFilter === 'All risk levels' || prediction?.risk_level === riskFilter
    const matchesPrediction = predictionFilter === 'All predictions' || (predictionFilter === 'Predicted churn' ? prediction?.predicted_churn : prediction && !prediction.predicted_churn)
    return matchesQuery && matchesRisk && matchesPrediction
  }), [rows, query, riskFilter, predictionFilter])

  return <>
    <div className="mb-5 grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-5">
      <MetricCard label="Uploaded records" value={response.total_rows.toLocaleString()} detail="Rows read from this CSV" icon={FileSpreadsheet} />
      <MetricCard label="Valid predictions" value={response.successful_rows.toLocaleString()} detail="Saved to prediction history" icon={CheckCircle2} tone="lime" />
      <MetricCard label="Invalid records" value={response.failed_rows.toLocaleString()} detail="Returned with row errors" icon={AlertCircle} tone={response.failed_rows ? 'red' : 'slate'} />
      <MetricCard label="Predicted churn" value={churnCount.toLocaleString()} detail="Model class: churn" icon={ShieldAlert} tone="red" />
      <MetricCard label="Predicted retained" value={retentionCount.toLocaleString()} detail="Model class: retained" icon={CheckCircle2} tone="blue" />
    </div>
    <section className="surface mb-5 rounded-2xl border border-slate-200 bg-white p-5 shadow-[0_2px_8px_rgba(15,23,42,.025)] sm:p-6">
      <div className="mb-4"><h2 className="font-display text-sm font-bold text-slate-800 dark:text-white">Risk distribution</h2><p className="mt-1 text-xs text-slate-400">Valid records grouped by the configured model risk bands</p></div>
      {predictions.length ? <div className="h-[245px] min-w-0"><ResponsiveContainer width="100%" height="100%"><BarChart data={riskCounts} margin={{ top: 8, right: 14, left: -18, bottom: 4 }}><CartesianGrid stroke="#e9edf2" vertical={false} /><XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: '#8792a3', fontSize: 11 }} /><YAxis allowDecimals={false} axisLine={false} tickLine={false} tick={{ fill: '#8792a3', fontSize: 10 }} /><Tooltip formatter={(value) => [Number(value).toLocaleString(), 'Customers']} /><Bar dataKey="customers" radius={[7, 7, 0, 0]}>{RISK_COLORS.map((color) => <Cell key={color} fill={color} />)}</Bar></BarChart></ResponsiveContainer></div> : <EmptyState title="No valid predictions to chart" description="Resolve validation errors and upload a valid customer row to see risk bands." />}
    </section>
    <section className="surface overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-[0_2px_8px_rgba(15,23,42,.025)]">
      <div className="flex flex-col gap-3 border-b border-slate-100 p-4 sm:flex-row sm:items-center sm:justify-between sm:px-5">
        <div><h2 className="font-display text-sm font-bold text-slate-800 dark:text-white">Batch results</h2><p className="mt-1 text-[11px] text-slate-400">{response.successful_rows} scored · {response.failed_rows} row-level errors</p></div>
        <div className="flex flex-col gap-2 sm:flex-row sm:flex-wrap">
          <label className="relative"><Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" /><span className="sr-only">Search batch results</span><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search ID, driver, error" className="field w-full rounded-lg border border-slate-200 bg-white py-2 pl-9 pr-3 text-xs outline-none sm:w-48" /></label>
          <select aria-label="Filter by risk level" value={riskFilter} onChange={(event) => setRiskFilter(event.target.value)} className="field rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-600"><option>All risk levels</option>{RISK_LEVELS.map((level) => <option key={level}>{level}</option>)}</select>
          <select aria-label="Filter by predicted outcome" value={predictionFilter} onChange={(event) => setPredictionFilter(event.target.value)} className="field rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-600"><option>All predictions</option><option>Predicted churn</option><option>Predicted retention</option></select>
          <button disabled={!response.successful_rows} onClick={() => downloadBatchCsv(rows)} className="inline-flex items-center justify-center gap-2 rounded-lg bg-[#162943] px-3 py-2 text-xs font-bold text-white hover:bg-[#213b5d] disabled:cursor-not-allowed disabled:opacity-40"><ArrowDownToLine size={14} /> Export valid rows</button>
        </div>
      </div>
      {!visibleRows.length ? <EmptyState title="No matching batch rows" description="Change the search or filters to see the uploaded records." /> : <div className="overflow-x-auto"><table className="w-full min-w-[980px] text-left"><thead><tr className="bg-slate-50 text-[10px] font-bold uppercase tracking-[.1em] text-slate-400 dark:bg-[#192b43]"><th className="px-4 py-3">CSV row</th><th className="px-4 py-3">Customer ID</th><th className="px-4 py-3">Predicted outcome</th><th className="px-4 py-3">Churn probability</th><th className="px-4 py-3">Risk level</th><th className="px-4 py-3">Main risk drivers / validation errors</th></tr></thead><tbody>{visibleRows.map((row) => {
        const prediction = row.prediction
        return <tr key={row.row_number} className="table-row border-t border-slate-100 align-top text-xs hover:bg-slate-50/70 dark:hover:bg-[#192b43]"><td className="px-4 py-4 font-bold text-slate-500">{row.row_number}</td><td className="px-4 py-4 text-slate-600 dark:text-slate-300">{prediction?.customer_id || '—'}</td><td className="px-4 py-4">{prediction ? <span className={`font-semibold ${prediction.predicted_churn ? 'text-rose-700' : 'text-emerald-700'}`}>{prediction.predicted_churn ? 'Predicted churn' : 'Predicted retained'}</span> : <span className="font-semibold text-rose-700">Invalid row</span>}</td><td className="px-4 py-4 font-bold text-slate-700 dark:text-slate-200">{prediction ? `${(prediction.churn_probability * 100).toFixed(1)}%` : '—'}</td><td className="px-4 py-4">{prediction ? <RiskBadge level={prediction.risk_level} /> : '—'}</td><td className="max-w-[460px] px-4 py-4">{prediction ? <div className="flex flex-wrap gap-1.5">{mainDrivers(prediction).length ? mainDrivers(prediction).map((driver) => <span key={driver} className="rounded-md bg-rose-50 px-2 py-1 text-[10px] font-medium text-rose-700">{driver}</span>) : <span className="text-slate-400">No increasing factors returned</span>}</div> : <ul className="space-y-1 text-[11px] text-rose-700">{row.errors.map((issue, index) => <li key={`${issue.field}-${index}`}><span className="font-bold">{issue.field}:</span> {issue.message}</li>)}</ul>}</td></tr>
      })}</tbody></table></div>}
      <div className="border-t border-slate-100 px-4 py-3 text-[10px] text-slate-400 sm:px-5">Invalid rows remain visible with their validation errors. Export includes successful predictions only and never includes a Churn target value.</div>
    </section>
  </>
}

export default function BatchPrediction() {
  const inputRef = useRef(null)
  const [file, setFile] = useState(null)
  const [dragging, setDragging] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [progress, setProgress] = useState(0)
  const [fileError, setFileError] = useState('')
  const [apiError, setApiError] = useState('')
  const [response, setResponse] = useState(null)

  function acceptFile(candidate) {
    setFileError(''); setApiError(''); setResponse(null); setProgress(0)
    if (!candidate) return
    if (!candidate.name.toLowerCase().endsWith('.csv')) {
      setFile(null); setFileError('Choose a .csv file. Other file types are not accepted.')
      return
    }
    if (candidate.size > MAX_UPLOAD_BYTES) {
      setFile(null); setFileError('This file exceeds the 5 MB upload limit. Split it into smaller CSV files and retry.')
      return
    }
    setFile(candidate)
  }

  async function submitUpload() {
    if (!file) { setFileError('Choose a CSV file before uploading.'); return }
    setUploading(true); setApiError(''); setResponse(null); setProgress(0)
    try {
      const result = await api.uploadCsv(file, setProgress)
      setResponse(result)
    } catch (error) {
      setApiError(apiErrorMessage(error))
    } finally {
      setUploading(false)
    }
  }

  return <>
    <PageHeader eyebrow="Batch assessment" title="CSV customer predictions" description="Upload customer feature rows to score them with the active churn model. Each accepted prediction is saved to customer history." />
    <div className="mb-5 rounded-xl border border-sky-100 bg-sky-50 px-4 py-3 text-xs leading-5 text-sky-800"><strong>Data notice.</strong> The prediction export excludes the target column. Customer feature rows and uploaded CSV contents are not stored by the backend; prediction results and optional customer IDs are saved.</div>
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1fr)_310px]">
      <section className="surface rounded-2xl border border-slate-200 bg-white p-5 shadow-[0_2px_8px_rgba(15,23,42,.025)] sm:p-6">
        <div className={`rounded-2xl border-2 border-dashed px-5 py-9 text-center transition-colors ${dragging ? 'border-lime-500 bg-lime-50' : 'border-slate-200 bg-slate-50/60 hover:border-slate-300'}`} onDragOver={(event) => { event.preventDefault(); setDragging(true) }} onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false) }} onDrop={(event) => { event.preventDefault(); setDragging(false); if (!uploading) acceptFile(event.dataTransfer.files?.[0]) }} role="region" aria-label="CSV file drop area">
          <input ref={inputRef} className="sr-only" type="file" accept=".csv,text/csv" disabled={uploading} onChange={(event) => { acceptFile(event.target.files?.[0]); event.target.value = '' }} aria-label="Choose customer CSV file" />
          <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-white text-[#5e7b2d] shadow-sm"><FileUp size={21} /></div>
          <h2 className="font-display text-sm font-bold text-slate-800">{dragging ? 'Drop the CSV to select it' : 'Drag and drop your CSV'}</h2>
          <p className="mt-1.5 text-xs text-slate-400">CSV format · maximum 5 MB · up to 250 data rows</p>
          <button type="button" disabled={uploading} onClick={() => inputRef.current?.click()} className="mt-4 inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-xs font-bold text-slate-700 hover:bg-slate-50 disabled:opacity-50"><Upload size={14} /> Choose file</button>
          {file && <div className="mx-auto mt-5 flex max-w-lg items-center gap-3 rounded-xl border border-emerald-100 bg-emerald-50 px-3.5 py-3 text-left"><FileSpreadsheet size={18} className="shrink-0 text-emerald-700" /><div className="min-w-0 flex-1"><p className="truncate text-xs font-bold text-emerald-900">{file.name}</p><p className="text-[10px] text-emerald-700">{(file.size / 1024).toFixed(1)} KB selected</p></div><button type="button" disabled={uploading} aria-label="Remove selected file" onClick={() => { setFile(null); setResponse(null); setFileError('') }} className="rounded-lg p-1 text-emerald-700 hover:bg-emerald-100 disabled:opacity-50"><X size={15} /></button></div>}
        </div>
        {fileError && <p role="alert" className="mt-3 flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-3 text-xs leading-5 text-rose-700"><AlertCircle size={15} className="mt-0.5 shrink-0" />{fileError}</p>}
        {apiError && <div className="mt-3"><ErrorMessage message={apiError} /></div>}
        {uploading && <div className="mt-4"><div className="mb-1.5 flex justify-between text-[11px] text-slate-500"><span>Uploading and scoring records…</span><span>{progress}%</span></div><div className="h-2 overflow-hidden rounded-full bg-slate-100"><div className="h-full rounded-full bg-lime-500 transition-[width]" style={{ width: `${progress}%` }} /></div><div className="mt-2 flex items-center gap-2 text-[10px] text-slate-400"><LoaderCircle size={13} className="animate-spin" /> Valid predictions are saved as the API processes each row.</div></div>}
        <div className="mt-5 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between"><p className="text-[10px] leading-5 text-slate-400">Invalid rows are returned with errors; valid rows can still receive predictions.</p><button disabled={!file || uploading} onClick={submitUpload} className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#162943] px-5 py-3 text-xs font-bold text-white hover:bg-[#213b5d] disabled:cursor-not-allowed disabled:opacity-45">{uploading ? <><LoaderCircle size={15} className="animate-spin" /> Processing…</> : <><Upload size={15} /> Upload and predict</>}</button></div>
      </section>
      <aside className="surface rounded-2xl border border-slate-200 bg-white p-5 shadow-[0_2px_8px_rgba(15,23,42,.025)]"><h2 className="font-display text-sm font-bold text-slate-800 dark:text-white">Before you upload</h2><ul className="mt-4 space-y-3 text-[11px] leading-5 text-slate-500"><li className="flex gap-2"><CheckCircle2 size={14} className="mt-0.5 shrink-0 text-emerald-600" />Use the original Telco customer fields shown in the template.</li><li className="flex gap-2"><CheckCircle2 size={14} className="mt-0.5 shrink-0 text-emerald-600" />Leave TotalCharges blank only when it is unavailable.</li><li className="flex gap-2"><AlertCircle size={14} className="mt-0.5 shrink-0 text-amber-600" />Do not include the target column Churn.</li><li className="flex gap-2"><AlertCircle size={14} className="mt-0.5 shrink-0 text-amber-600" />Customer IDs must be unique within this file.</li></ul><button onClick={downloadTemplate} className="mt-5 inline-flex w-full items-center justify-center gap-2 rounded-xl border border-slate-200 px-3 py-2.5 text-xs font-bold text-slate-700 hover:bg-slate-50"><ArrowDownToLine size={14} /> Download CSV template</button><p className="mt-3 text-[10px] leading-5 text-slate-400">Template contains the expected column headers only. Add one customer per row; customerID is optional.</p></aside>
    </div>
    {response && <div className="mt-8"><div className="mb-4 flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between"><div><p className="text-[10px] font-bold uppercase tracking-[.17em] text-[#78933a]">Upload complete</p><h2 className="mt-1 font-display text-xl font-extrabold text-slate-800 dark:text-white">Batch prediction summary</h2></div><p className="text-xs text-slate-400">{response.total_rows} rows received · {response.successful_rows} valid · {response.failed_rows} invalid</p></div><BatchResults key={`${file?.name}-${response.total_rows}-${response.results[0]?.row_number}`} response={response} /></div>}
  </>
}
