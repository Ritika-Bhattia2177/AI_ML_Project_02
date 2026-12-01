import { useCallback, useMemo, useState } from 'react'
import { ChevronLeft, ChevronRight, Search, Users } from 'lucide-react'
import { Link } from 'react-router-dom'
import EmptyState from '../components/EmptyState.jsx'
import ErrorMessage from '../components/ErrorMessage.jsx'
import LoadingState from '../components/LoadingState.jsx'
import PageHeader from '../components/PageHeader.jsx'
import RiskBadge from '../components/RiskBadge.jsx'
import { useApiData } from '../hooks/useApiData.js'
import { api } from '../services/api.js'

const fmtPercent = (value) => `${(value * 100).toFixed(1)}%`
const fmtDate = (value) => new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(value))

export default function CustomerHistory() {
  const [offset, setOffset] = useState(0)
  const [query, setQuery] = useState('')
  const [risk, setRisk] = useState('All risk levels')
  const limit = Number(localStorage.getItem('finguard-page-size') || 10)
  const request = useCallback(() => api.customers({ limit, offset }), [limit, offset])
  const { data, loading, error, refetch } = useApiData(request, [limit, offset])
  const rows = useMemo(() => (data?.items || []).filter((row) => {
    const matchesQuery = `${row.customer_id || ''} ${row.id}`.toLowerCase().includes(query.toLowerCase())
    return matchesQuery && (risk === 'All risk levels' || row.risk_level === risk)
  }), [data, query, risk])
  const page = Math.floor(offset / limit) + 1
  const pageCount = Math.max(1, Math.ceil((data?.total || 0) / limit))

  return <>
    <PageHeader eyebrow="Prediction history" title="Customer records" description="Review prediction records and open a saved assessment for its model explanation." action={<Link to="/predict" className="rounded-xl bg-[#162943] px-4 py-2.5 text-xs font-bold text-white hover:bg-[#213b5d]">New prediction</Link>} />
    <section className="surface overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-[0_2px_8px_rgba(15,23,42,.025)]">
      <div className="flex flex-col gap-3 border-b border-slate-100 p-4 sm:flex-row sm:items-center sm:justify-between sm:px-5"><div className="flex items-center gap-2 text-xs font-bold text-slate-700 dark:text-slate-200"><Users size={16} className="text-slate-400" /> Prediction records <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] text-slate-500">{data?.total ?? '—'}</span></div><div className="flex flex-col gap-2 sm:flex-row"><label className="relative"><Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" /><span className="sr-only">Search by customer reference or record ID</span><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search ID or reference" className="field w-full rounded-lg border border-slate-200 bg-white py-2 pl-9 pr-3 text-xs outline-none sm:w-52" /></label><select aria-label="Filter by risk" value={risk} onChange={(event) => setRisk(event.target.value)} className="field rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-600 outline-none"><option>All risk levels</option>{['Low Risk', 'Medium Risk', 'High Risk', 'Critical Risk'].map((item) => <option key={item}>{item}</option>)}</select></div></div>
      {loading ? <div className="p-4"><LoadingState message="Loading prediction history…" /></div> : error ? <div className="p-4"><ErrorMessage message={error} onRetry={refetch} /></div> : rows.length === 0 ? <EmptyState title={data?.total ? 'No matching customer records' : 'No prediction history yet'} description={data?.total ? 'Adjust your search or risk filter.' : 'When predictions are submitted, their saved summaries will appear here.'} action={!data?.total && <Link to="/predict" className="text-xs font-bold text-[#668329]">Create a prediction</Link>} /> : <div className="overflow-x-auto"><table className="w-full min-w-[760px] text-left"><thead><tr className="bg-slate-50 text-[10px] font-bold uppercase tracking-[.1em] text-slate-400 dark:bg-[#192b43]"><th className="px-5 py-3">Record</th><th className="px-5 py-3">Customer reference</th><th className="px-5 py-3">Prediction</th><th className="px-5 py-3">Churn probability</th><th className="px-5 py-3">Risk band</th><th className="px-5 py-3">Created</th><th className="px-5 py-3"><span className="sr-only">Details</span></th></tr></thead><tbody>{rows.map((row) => <tr key={row.id} className="table-row border-t border-slate-100 text-xs hover:bg-slate-50/70 dark:hover:bg-[#192b43]"><td className="px-5 py-4 font-bold text-slate-700 dark:text-slate-200">#{row.id}</td><td className="px-5 py-4 text-slate-500">{row.customer_id || <span className="italic text-slate-400">Not provided</span>}</td><td className="px-5 py-4"><span className={`font-semibold ${row.predicted_churn ? 'text-rose-700' : 'text-emerald-700'}`}>{row.predicted_churn ? 'Predicted churn' : 'Predicted retained'}</span></td><td className="px-5 py-4 font-bold text-slate-700 dark:text-slate-200">{fmtPercent(row.churn_probability)}</td><td className="px-5 py-4"><RiskBadge level={row.risk_level} /></td><td className="px-5 py-4 text-slate-500">{fmtDate(row.prediction_timestamp)}</td><td className="px-5 py-4"><Link to={`/customers/${row.id}`} className="font-bold text-[#6d8734] hover:underline">View</Link></td></tr>)}</tbody></table></div>}
      {!loading && !error && data?.total > 0 && <div className="flex flex-col gap-3 border-t border-slate-100 px-4 py-3 sm:flex-row sm:items-center sm:justify-between sm:px-5"><p className="text-[11px] text-slate-400">Showing {offset + 1}–{Math.min(offset + limit, data.total)} of {data.total} records · Search and filter this page</p><div className="flex items-center gap-2"><button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - limit))} className="flex items-center gap-1 rounded-lg border border-slate-200 px-3 py-2 text-[11px] font-semibold text-slate-600 disabled:opacity-40"><ChevronLeft size={14} /> Previous</button><span className="px-1 text-[11px] text-slate-500">{page} / {pageCount}</span><button disabled={offset + limit >= data.total} onClick={() => setOffset(offset + limit)} className="flex items-center gap-1 rounded-lg border border-slate-200 px-3 py-2 text-[11px] font-semibold text-slate-600 disabled:opacity-40">Next <ChevronRight size={14} /></button></div></div>}
    </section>
    <p className="mt-3 text-[10px] text-slate-400">The backend returns prediction history only; actual churn outcomes are not stored.</p>
  </>
}
