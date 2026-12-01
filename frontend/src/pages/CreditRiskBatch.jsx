import { useMemo, useRef, useState } from 'react'
import { AlertCircle, ArrowDownToLine, CheckCircle2, FileSpreadsheet, FileUp, LoaderCircle, Search, ShieldCheck, Upload, X } from 'lucide-react'
import ErrorMessage from '../components/ErrorMessage.jsx'
import EmptyState from '../components/EmptyState.jsx'
import MetricCard from '../components/MetricCard.jsx'
import PageHeader from '../components/PageHeader.jsx'
import { api, apiErrorMessage } from '../services/api.js'
import { creditRiskCsvHeaders, downloadCreditRiskCsv } from '../services/creditRiskCsv.js'

const MAX_UPLOAD_BYTES = 5 * 1024 * 1024
const riskLevels = ['Low Risk', 'Moderate Risk', 'High Risk', 'Very High Risk']

function downloadTemplate() {
  const blob = new Blob([`${creditRiskCsvHeaders.join(',')}\r\n`], { type: 'text/csv;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = 'finguard_credit_risk_template.csv'
  document.body.append(anchor)
  anchor.click()
  anchor.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function ResultTable({ response }) {
  const [query, setQuery] = useState('')
  const [risk, setRisk] = useState('All risk categories')
  const [status, setStatus] = useState('All statuses')
  const rows = response.results
  const visibleRows = useMemo(() => rows.filter((row) => {
    const prediction = row.prediction
    const drivers = prediction?.key_risk_drivers?.map((item) => item.feature).join(' ') || ''
    const matchQuery = `${row.row_number} ${row.applicant_id || ''} ${drivers} ${row.errors.map((item) => `${item.field} ${item.message}`).join(' ')}`
      .toLowerCase().includes(query.toLowerCase())
    const matchRisk = risk === 'All risk categories' || prediction?.risk_category === risk
    const rowStatus = prediction ? 'Successful' : 'Invalid'
    const matchStatus = status === 'All statuses' || rowStatus === status
    return matchQuery && matchRisk && matchStatus
  }), [rows, query, risk, status])

  return <section className="surface overflow-hidden rounded-2xl border border-slate-200 bg-white">
    <div className="flex flex-col gap-3 border-b border-slate-100 p-4 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between sm:px-5">
      <div><h2 className="font-display text-sm font-bold text-slate-800">Credit-risk batch results</h2><p className="mt-1 text-[11px] text-slate-400">{response.successful_rows} successful · {response.failed_rows} invalid</p></div>
      <div className="flex flex-col gap-2 sm:flex-row sm:flex-wrap">
        <label className="relative"><Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" /><span className="sr-only">Search credit-risk results</span><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search ID, driver, error" className="field w-full rounded-lg border border-slate-200 bg-white py-2 pl-9 pr-3 text-xs sm:w-48" /></label>
        <select aria-label="Filter by credit risk category" value={risk} onChange={(event) => setRisk(event.target.value)} className="field rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-600"><option>All risk categories</option>{riskLevels.map((level) => <option key={level}>{level}</option>)}</select>
        <select aria-label="Filter by prediction status" value={status} onChange={(event) => setStatus(event.target.value)} className="field rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-600"><option>All statuses</option><option>Successful</option><option>Invalid</option></select>
        <button disabled={!response.successful_rows} onClick={() => downloadCreditRiskCsv(rows)} className="inline-flex items-center justify-center gap-2 rounded-lg bg-[#162943] px-3 py-2 text-xs font-bold text-white disabled:opacity-40"><ArrowDownToLine size={14} /> Export successful</button>
      </div>
    </div>
    {!visibleRows.length ? <EmptyState title="No matching applicants" description="Change the search or filters to see uploaded rows." /> : <div className="overflow-x-auto"><table className="w-full min-w-[1000px] text-left"><thead><tr className="bg-slate-50 text-[10px] font-bold uppercase tracking-wide text-slate-400"><th className="px-4 py-3">CSV row</th><th className="px-4 py-3">Applicant ID</th><th className="px-4 py-3">Default probability</th><th className="px-4 py-3">Risk category</th><th className="px-4 py-3">Prediction status</th><th className="px-4 py-3">Important risk drivers / validation errors</th></tr></thead><tbody>{visibleRows.map((row) => {
      const prediction = row.prediction
      return <tr key={row.row_number} className="border-t border-slate-100 align-top text-xs"><td className="px-4 py-4 font-semibold text-slate-500">{row.row_number}</td><td className="px-4 py-4">{row.applicant_id || prediction?.applicant_id || '—'}</td><td className="px-4 py-4 font-bold">{prediction ? `${(prediction.default_probability * 100).toFixed(2)}%` : '—'}</td><td className="px-4 py-4">{prediction?.risk_category || '—'}</td><td className="px-4 py-4"><span className={prediction ? 'font-semibold text-emerald-700' : 'font-semibold text-rose-700'}>{prediction ? `Successful${prediction.predicted_default ? ' · predicted default' : ' · predicted non-default'}` : 'Invalid'}</span></td><td className="max-w-[500px] px-4 py-4">{prediction ? <div className="flex flex-wrap gap-1.5">{prediction.key_risk_drivers.slice(0, 5).map((driver) => <span key={driver.feature} className={`rounded-md px-2 py-1 text-[10px] ${driver.probability_sensitivity >= 0 ? 'bg-rose-50 text-rose-700' : 'bg-emerald-50 text-emerald-700'}`}>{driver.feature} {driver.probability_sensitivity >= 0 ? '+' : ''}{(driver.probability_sensitivity * 100).toFixed(1)} pp</span>)}</div> : <ul className="space-y-1 text-rose-700">{row.errors.map((issue, index) => <li key={`${issue.field}-${index}`}><strong>{issue.field}:</strong> {issue.message}</li>)}</ul>}</td></tr>
    })}</tbody></table></div>}
    <p className="border-t border-slate-100 px-4 py-3 text-[10px] leading-5 text-slate-400">Educational model estimates only, not lending decisions. Export contains successful predictions only; uploaded feature rows are not retained.</p>
  </section>
}

export default function CreditRiskBatch() {
  const inputRef = useRef(null)
  const [file, setFile] = useState(null)
  const [dragging, setDragging] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [progress, setProgress] = useState(0)
  const [fileError, setFileError] = useState('')
  const [apiError, setApiError] = useState('')
  const [response, setResponse] = useState(null)

  function selectFile(candidate) {
    setFileError(''); setApiError(''); setResponse(null); setProgress(0)
    if (!candidate) return
    if (!candidate.name.toLowerCase().endsWith('.csv')) { setFile(null); setFileError('Choose a .csv file.'); return }
    if (candidate.size > MAX_UPLOAD_BYTES) { setFile(null); setFileError('This CSV exceeds the 5 MB upload limit.'); return }
    setFile(candidate)
  }

  async function upload() {
    if (!file) { setFileError('Choose a CSV file before uploading.'); return }
    setUploading(true); setApiError(''); setResponse(null); setProgress(0)
    try { setResponse(await api.creditRiskUploadCsv(file, setProgress)) }
    catch (error) { setApiError(apiErrorMessage(error)) }
    finally { setUploading(false) }
  }

  return <div className="space-y-5">
    <PageHeader eyebrow="Credit risk · batch assessment" title="Credit risk CSV upload" description="Upload source-shaped applicant records and score them with the saved credit-risk model." />
    <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs leading-5 text-amber-950"><ShieldCheck size={16} className="mt-0.5 shrink-0" /><p><strong>Educational predictions only.</strong> These estimates are not validated lending policies, approvals, or denials.</p></div>
    <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_310px]">
      <section className="surface rounded-2xl border border-slate-200 bg-white p-5 sm:p-6">
        <div role="region" aria-label="Credit-risk CSV drop area" onDragOver={(event) => { event.preventDefault(); setDragging(true) }} onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false) }} onDrop={(event) => { event.preventDefault(); setDragging(false); if (!uploading) selectFile(event.dataTransfer.files?.[0]) }} className={`rounded-2xl border-2 border-dashed px-5 py-9 text-center ${dragging ? 'border-lime-500 bg-lime-50' : 'border-slate-200 bg-slate-50/60'}`}>
          <input ref={inputRef} className="sr-only" type="file" accept=".csv,text/csv" disabled={uploading} aria-label="Choose credit-risk CSV file" onChange={(event) => { selectFile(event.target.files?.[0]); event.target.value = '' }} />
          <FileUp size={22} className="mx-auto mb-3 text-[#5e7b2d]" /><h2 className="font-display text-sm font-bold">{dragging ? 'Drop the CSV to select it' : 'Drag and drop your applicant CSV'}</h2><p className="mt-1 text-xs text-slate-400">CSV · maximum 5 MB · up to 250 data rows</p>
          <button type="button" disabled={uploading} onClick={() => inputRef.current?.click()} className="mt-4 rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-xs font-bold text-slate-700"><Upload size={14} className="mr-2 inline" />Choose file</button>
          {file && <div className="mx-auto mt-4 flex max-w-lg items-center gap-3 rounded-xl bg-emerald-50 px-3 py-3 text-left"><FileSpreadsheet size={18} className="text-emerald-700" /><span className="min-w-0 flex-1 truncate text-xs font-bold text-emerald-900">{file.name} · {(file.size / 1024).toFixed(1)} KB</span><button type="button" aria-label="Remove selected file" disabled={uploading} onClick={() => { setFile(null); setResponse(null) }}><X size={15} /></button></div>}
        </div>
        {fileError && <p role="alert" className="mt-3 flex gap-2 text-xs text-rose-700"><AlertCircle size={15} />{fileError}</p>}{apiError && <div className="mt-3"><ErrorMessage message={apiError} /></div>}
        {uploading && <div className="mt-4"><div className="flex justify-between text-[11px] text-slate-500"><span>Uploading and scoring applicants…</span><span>{progress}%</span></div><div className="mt-2 h-2 overflow-hidden rounded-full bg-slate-100"><div className="h-full bg-lime-500 transition-[width]" style={{ width: `${progress}%` }} /></div><p className="mt-2 flex items-center gap-2 text-[10px] text-slate-400"><LoaderCircle size={13} className="animate-spin" /> Successful predictions are saved in separate credit-risk history.</p></div>}
        <div className="mt-5 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between"><p className="text-[10px] leading-5 text-slate-400">Invalid rows are reported individually; valid applicants continue through prediction.</p><button disabled={!file || uploading} onClick={upload} className="rounded-xl bg-[#162943] px-5 py-3 text-xs font-bold text-white disabled:opacity-45">{uploading ? 'Processing…' : 'Upload and predict'}</button></div>
      </section>
      <aside className="surface rounded-2xl border border-slate-200 bg-white p-5"><h2 className="font-display text-sm font-bold">Required CSV fields</h2><p className="mt-2 text-[11px] leading-5 text-slate-500">Use the source feature names from the UCI dataset. <code>ID</code> is optional and is never used by the model. The target column is prohibited.</p><button onClick={downloadTemplate} className="mt-4 inline-flex w-full items-center justify-center gap-2 rounded-xl border border-slate-200 px-3 py-2.5 text-xs font-bold text-slate-700"><ArrowDownToLine size={14} /> Download CSV template</button><p className="mt-3 text-[10px] leading-5 text-slate-400">Template has the exact required schema plus optional source ID. Do not include “default payment next month”.</p></aside>
    </div>
    {response && <><div className="grid gap-3 sm:grid-cols-3"><MetricCard label="Rows received" value={response.total_rows.toLocaleString()} detail="CSV applicant records" icon={FileSpreadsheet} /><MetricCard label="Successful predictions" value={response.successful_rows.toLocaleString()} detail="Persisted to credit-risk history" icon={CheckCircle2} tone="lime" /><MetricCard label="Invalid rows" value={response.failed_rows.toLocaleString()} detail="Validation errors shown below" icon={AlertCircle} tone={response.failed_rows ? 'red' : 'slate'} /></div><ResultTable response={response} /></>}
  </div>
}
