import { useCallback } from 'react'
import { Activity, ShieldAlert, Users } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import EmptyState from '../components/EmptyState.jsx'
import ErrorMessage from '../components/ErrorMessage.jsx'
import LoadingState from '../components/LoadingState.jsx'
import MetricCard from '../components/MetricCard.jsx'
import PageHeader from '../components/PageHeader.jsx'
import { useApiData } from '../hooks/useApiData.js'
import { api } from '../services/api.js'

const colors = ['#39a87a', '#e7ae42', '#ed8a43', '#d95e67']

export default function Analytics() {
  const request = useCallback(() => api.analytics(), [])
  const { data, loading, error, refetch } = useApiData(request)
  return <>
    <PageHeader eyebrow="Portfolio insights" title="Prediction analytics" description="Aggregated counts and probabilities from prediction records saved by the backend." />
    {loading ? <LoadingState message="Loading prediction analytics…" /> : error ? <ErrorMessage message={error} onRetry={refetch} /> : data && <>
      <div className="mb-5 rounded-xl border border-sky-100 bg-sky-50 px-4 py-3 text-xs leading-5 text-sky-800"><strong>Predictions, not outcomes.</strong> This API does not store actual churn labels for submitted customers. The charts below summarize model predictions only.</div>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4"><MetricCard label="Prediction records" value={data.total_predictions.toLocaleString()} icon={Users} /><MetricCard label="Predicted churn" value={data.predicted_churn_count.toLocaleString()} icon={ShieldAlert} tone="red" /><MetricCard label="Predicted retained" value={data.predicted_retention_count.toLocaleString()} icon={Users} tone="lime" /><MetricCard label="Average churn probability" value={data.average_predicted_churn_probability == null ? '—' : `${(data.average_predicted_churn_probability * 100).toFixed(1)}%`} icon={Activity} tone="blue" /></div>
      {data.total_predictions === 0 ? <section className="surface mt-5 rounded-2xl border border-slate-200 bg-white"><EmptyState title="Analytics will appear after predictions" description="Submit an individual customer profile to begin building the prediction summary." /></section> : <div className="mt-5 grid gap-5 xl:grid-cols-2">
        <section className="surface rounded-2xl border border-slate-200 bg-white p-5 sm:p-6"><h2 className="font-display text-sm font-bold text-slate-800 dark:text-white">Predictions by risk band</h2><p className="mt-1 text-xs text-slate-400">Risk labels configured in the saved scoring thresholds</p><div className="mt-5 h-[300px] min-w-0"><ResponsiveContainer width="100%" height="100%"><BarChart data={[{ name: 'Low', count: data.low_risk_customers }, { name: 'Medium', count: data.medium_risk_customers }, { name: 'High', count: data.high_risk_customers }, { name: 'Critical', count: data.critical_risk_customers }]} margin={{ top: 8, right: 12, left: -18, bottom: 4 }}><CartesianGrid stroke="#e9edf2" vertical={false} /><XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: '#8792a3', fontSize: 11 }} /><YAxis allowDecimals={false} axisLine={false} tickLine={false} tick={{ fill: '#8792a3', fontSize: 10 }} /><Tooltip cursor={{ fill: '#f5f7fa' }} formatter={(value) => [Number(value).toLocaleString(), 'Predictions']} /><Bar dataKey="count" radius={[7, 7, 0, 0]}>{[0, 1, 2, 3].map((i) => <Cell key={i} fill={colors[i]} />)}</Bar></BarChart></ResponsiveContainer></div></section>
        <section className="surface rounded-2xl border border-slate-200 bg-white p-5 sm:p-6"><h2 className="font-display text-sm font-bold text-slate-800 dark:text-white">Predicted class proportions</h2><p className="mt-1 text-xs text-slate-400">Class output from the selected churn model</p><div className="mt-3 grid items-center gap-2 sm:grid-cols-[1fr_170px]"><div className="h-[270px] min-w-0"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={[{ name: 'Predicted churn', value: data.predicted_churn_count }, { name: 'Predicted retained', value: data.predicted_retention_count }]} dataKey="value" innerRadius={72} outerRadius={104} paddingAngle={3} stroke="none"><Cell fill="#d95e67" /><Cell fill="#39a87a" /></Pie><Tooltip formatter={(value, name) => [Number(value).toLocaleString(), name]} /></PieChart></ResponsiveContainer></div><div className="space-y-4">{[['Predicted churn', data.predicted_churn_count, '#d95e67'], ['Predicted retained', data.predicted_retention_count, '#39a87a']].map(([label, count, color]) => <div className="flex items-center gap-3" key={label}><span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: color }} /><div><p className="text-[11px] text-slate-500">{label}</p><p className="font-display text-lg font-extrabold text-slate-800 dark:text-white">{Number(count).toLocaleString()}</p></div></div>)}</div></div></section>
      </div>}
      <p className="mt-4 text-[11px] text-slate-400">{data.note}</p>
    </>}
  </>
}
