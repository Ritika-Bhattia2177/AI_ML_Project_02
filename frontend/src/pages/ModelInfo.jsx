import { useCallback } from 'react'
import { Activity, BrainCircuit, ChartNoAxesCombined, Crosshair, Gauge, Target } from 'lucide-react'
import ErrorMessage from '../components/ErrorMessage.jsx'
import LoadingState from '../components/LoadingState.jsx'
import MetricCard from '../components/MetricCard.jsx'
import PageHeader from '../components/PageHeader.jsx'
import { useApiData } from '../hooks/useApiData.js'
import { api } from '../services/api.js'

const metricInfo = [
  ['precision', 'Precision', 'Positive predictions that were correct', Target, 'navy'],
  ['recall', 'Recall', 'Actual churn cases identified', Crosshair, 'amber'],
  ['f1', 'F1-score', 'Balance of precision and recall', Gauge, 'blue'],
  ['roc_auc', 'ROC-AUC', 'Ranking discrimination across thresholds', ChartNoAxesCombined, 'lime'],
  ['accuracy', 'Accuracy', 'Correct predictions across both classes', Activity, 'slate'],
]

export default function ModelInfo() {
  const request = useCallback(() => api.modelInfo(), [])
  const { data, loading, error, refetch } = useApiData(request)
  return <>
    <PageHeader eyebrow="Model operations" title="Model information" description="Details reported by the active model bundle and its saved test evaluation." />
    {loading ? <LoadingState message="Reading active model metadata…" /> : error ? <ErrorMessage message={error} onRetry={refetch} /> : data && <>
      <section className="surface mb-5 rounded-2xl border border-slate-200 bg-white p-5 sm:p-7"><div className="flex flex-col gap-4 sm:flex-row sm:items-center"><div className="flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl bg-[#edf2f9] text-[#31517a]"><BrainCircuit size={25} /></div><div className="min-w-0 flex-1"><p className="text-[10px] font-bold uppercase tracking-[.16em] text-slate-400">Selected churn classifier</p><h2 className="mt-1 font-display text-xl font-extrabold tracking-tight text-slate-800 dark:text-white">{data.selected_model}</h2><p className="mt-1 break-all text-[11px] text-slate-400">Model run ID: {data.model_run_id}</p></div><div className="rounded-xl bg-emerald-50 px-4 py-3 text-xs font-bold text-emerald-700">{data.feature_count} model input features</div></div><div className="mt-5 grid gap-3 border-t border-slate-100 pt-5 sm:grid-cols-3 dark:border-slate-700"><div><p className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">Positive class</p><p className="mt-1 text-sm font-bold text-slate-700 dark:text-slate-200">Churn · {data.positive_class}</p></div><div><p className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">Negative class</p><p className="mt-1 text-sm font-bold text-slate-700 dark:text-slate-200">Retained · {data.negative_class}</p></div><div><p className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">Evaluation source</p><p className="mt-1 text-sm font-bold text-slate-700 dark:text-slate-200">Saved held-out test results</p></div></div></section>
      <div className="mb-4"><h2 className="font-display text-base font-bold text-slate-800 dark:text-white">Evaluation metrics</h2><p className="mt-1 text-xs text-slate-400">Values are loaded from the selected model's saved evaluation metadata.</p></div>
      {Object.keys(data.evaluation_metrics || {}).length ? <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">{metricInfo.filter(([key]) => Number.isFinite(data.evaluation_metrics[key])).map(([key, label, detail, icon, tone]) => <MetricCard key={key} label={label} value={`${(data.evaluation_metrics[key] * 100).toFixed(1)}%`} detail={detail} icon={icon} tone={tone} />)}</div> : <div className="surface rounded-2xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-800">The backend has not provided saved evaluation metrics for this model.</div>}
      <p className="mt-5 text-[11px] leading-5 text-slate-400">The saved test metrics describe evaluation on the Phase 3 held-out dataset. They are not guarantees of future performance or individual customer outcomes.</p>
    </>}
  </>
}
