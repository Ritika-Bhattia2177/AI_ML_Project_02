import { useCallback } from 'react'
import { ArrowLeft, ArrowDownRight, ArrowUpRight, CalendarDays, Fingerprint } from 'lucide-react'
import { Link, useParams } from 'react-router-dom'
import ErrorMessage from '../components/ErrorMessage.jsx'
import LoadingState from '../components/LoadingState.jsx'
import MetricCard from '../components/MetricCard.jsx'
import PageHeader from '../components/PageHeader.jsx'
import RiskBadge from '../components/RiskBadge.jsx'
import { useApiData } from '../hooks/useApiData.js'
import { api } from '../services/api.js'

function Factors({ title, factors, direction }) {
  const Icon = direction === 'up' ? ArrowUpRight : ArrowDownRight
  const tint = direction === 'up' ? 'text-rose-700 bg-rose-50' : 'text-emerald-700 bg-emerald-50'
  return <section className="surface rounded-2xl border border-slate-200 bg-white p-5 sm:p-6"><h2 className="mb-4 flex items-center gap-2 font-display text-sm font-bold text-slate-800 dark:text-white"><span className={`flex h-7 w-7 items-center justify-center rounded-lg ${tint}`}><Icon size={15} /></span>{title}</h2>{factors?.length ? <div className="space-y-2">{factors.map((factor, index) => <div key={`${factor.transformed_feature}-${index}`} className="flex items-center justify-between gap-4 rounded-xl bg-slate-50 px-3.5 py-3 dark:bg-[#192b43]"><div><p className="text-xs font-semibold text-slate-700 dark:text-slate-200">{factor.feature}{factor.category_level ? ` · ${factor.category_level}` : ''}</p><p className="mt-1 text-[10px] text-slate-400">Value: {String(factor.value ?? '—')}</p></div><span className={`text-xs font-bold ${direction === 'up' ? 'text-rose-700' : 'text-emerald-700'}`}>{factor.log_odds_contribution > 0 ? '+' : ''}{factor.log_odds_contribution.toFixed(3)}</span></div>)}</div> : <p className="text-xs text-slate-400">No factors recorded.</p>}</section>
}

export default function CustomerDetails() {
  const { id } = useParams()
  const request = useCallback(() => api.customer(id), [id])
  const { data, loading, error, refetch } = useApiData(request, [id])
  return <>
    <PageHeader eyebrow="Prediction record" title={data?.customer_id || `Customer record #${id}`} description="Stored model output and customer-specific explanation." action={<Link to="/customers" className="inline-flex items-center gap-2 rounded-xl border border-slate-200 px-4 py-2.5 text-xs font-bold text-slate-600 hover:bg-white"><ArrowLeft size={14} /> All records</Link>} />
    {loading ? <LoadingState message="Loading saved prediction…" /> : error ? <ErrorMessage message={error} onRetry={refetch} /> : data && <>
      <div className="mb-5 flex flex-wrap items-center gap-3 rounded-2xl border border-slate-200 bg-white p-4 dark:bg-[#142238]"><RiskBadge level={data.risk_level} /><span className={`text-xs font-bold ${data.predicted_churn ? 'text-rose-700' : 'text-emerald-700'}`}>{data.predicted_churn ? 'Predicted churn' : 'Predicted retained'}</span><span className="ml-auto inline-flex items-center gap-1.5 text-[11px] text-slate-400"><Fingerprint size={14} /> Record #{data.id}</span><span className="inline-flex w-full items-center gap-1.5 text-[11px] text-slate-400 sm:w-auto"><CalendarDays size={14} /> {new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(data.prediction_timestamp))}</span></div>
      <div className="mb-5 grid grid-cols-1 gap-4 sm:grid-cols-3"><MetricCard label="Churn probability" value={`${(data.churn_probability * 100).toFixed(1)}%`} detail="Predicted probability" /><MetricCard label="Stay probability" value={`${(data.stay_probability * 100).toFixed(1)}%`} detail="Predicted probability" /><MetricCard label="Model run" value={data.model_run_id} detail="Saved model artifact version" /></div>
      <div className="grid gap-5 lg:grid-cols-2"><Factors title="Factors increasing churn risk" factors={data.explanation?.top_factors_increasing_risk} direction="up" /><Factors title="Factors decreasing churn risk" factors={data.explanation?.top_factors_decreasing_risk} direction="down" /></div>
      <p className="mt-4 text-[11px] leading-5 text-slate-400">The explanation describes how this model produced its estimate. It is not evidence of causation, and the record contains no observed churn outcome.</p>
    </>}
  </>
}
