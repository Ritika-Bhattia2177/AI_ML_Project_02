import { useCallback } from 'react'
import { Activity, ArrowRight, CircleDollarSign, CircleGauge, ShieldAlert, ShieldCheck, Users, UserX } from 'lucide-react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import EmptyState from '../components/EmptyState.jsx'
import ErrorMessage from '../components/ErrorMessage.jsx'
import MetricCard from '../components/MetricCard.jsx'
import PageHeader from '../components/PageHeader.jsx'
import RiskBadge from '../components/RiskBadge.jsx'
import LoadingState from '../components/LoadingState.jsx'
import { useApiData } from '../hooks/useApiData.js'
import { api } from '../services/api.js'

const riskColors = { 'Low Risk': '#39a87a', 'Medium Risk': '#e7ae42', 'High Risk': '#ed8a43', 'Critical Risk': '#d95e67' }
const percent = (value) => value == null ? '—' : `${(value * 100).toFixed(1)}%`

function ChartPanel({ title, subtitle, children }) {
  return <section className="surface rounded-2xl border border-slate-200 bg-white p-5 shadow-[0_2px_8px_rgba(15,23,42,.025)] sm:p-6"><div className="mb-5"><h2 className="font-display text-sm font-bold text-slate-800 dark:text-white">{title}</h2><p className="mt-1 text-xs text-slate-400">{subtitle}</p></div>{children}</section>
}

export default function Dashboard() {
  const request = useCallback(() => api.analytics(), [])
  const { data, loading, error, refetch } = useApiData(request)
  return <>
    <PageHeader eyebrow="Customer intelligence" title="Portfolio overview" description="A live view of churn predictions recorded by your model." action={<Link to="/predict" className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#162943] px-4 py-2.5 text-xs font-bold text-white shadow-sm transition hover:bg-[#213b5d]"><Activity size={15} /> New prediction</Link>} />
    {loading ? <LoadingState message="Fetching portfolio analytics…" /> : error ? <ErrorMessage message={error} onRetry={refetch} /> : data && <>
      <div className="mb-6 rounded-xl border border-sky-100 bg-sky-50 px-4 py-3 text-xs leading-5 text-sky-800"><span className="font-bold">Prediction data only.</span> These figures summarize model outputs saved by FinGuard AI. They do not represent observed customer churn outcomes.</div>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard label="Total predictions" value={data.total_predictions.toLocaleString()} detail="Saved prediction records" icon={Users} tone="navy" />
        <MetricCard label="Predicted churn" value={data.predicted_churn_count.toLocaleString()} detail="Model class: churn" icon={UserX} tone="red" />
        <MetricCard label="Predicted retained" value={data.predicted_retention_count.toLocaleString()} detail="Model class: retained" icon={ShieldCheck} tone="lime" />
        <MetricCard label="Average churn probability" value={percent(data.average_predicted_churn_probability)} detail="Across stored predictions" icon={CircleDollarSign} tone="blue" />
      </div>
      <div className="mt-4 grid grid-cols-2 gap-4 xl:grid-cols-4">
        <MetricCard label="Low risk" value={data.low_risk_customers.toLocaleString()} icon={CircleGauge} tone="lime" />
        <MetricCard label="Medium risk" value={data.medium_risk_customers.toLocaleString()} icon={Activity} tone="amber" />
        <MetricCard label="High risk" value={data.high_risk_customers.toLocaleString()} icon={ShieldAlert} tone="amber" />
        <MetricCard label="Critical risk" value={data.critical_risk_customers.toLocaleString()} icon={ShieldAlert} tone="red" />
      </div>
      <div className="mt-6 grid grid-cols-1 gap-5 xl:grid-cols-2">
        <ChartPanel title="Customer risk distribution" subtitle="Saved predictions by configured risk band">
          {data.total_predictions === 0 ? <EmptyState title="No risk data yet" /> : <div className="grid items-center gap-4 sm:grid-cols-[1fr_180px]"><div className="h-[230px] min-w-0"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={[{ name: 'Low Risk', value: data.low_risk_customers }, { name: 'Medium Risk', value: data.medium_risk_customers }, { name: 'High Risk', value: data.high_risk_customers }, { name: 'Critical Risk', value: data.critical_risk_customers }]} dataKey="value" nameKey="name" innerRadius={62} outerRadius={91} paddingAngle={3} stroke="none">{Object.keys(riskColors).map((name) => <Cell key={name} fill={riskColors[name]} />)}</Pie><Tooltip formatter={(value, name) => [Number(value).toLocaleString(), name]} /></PieChart></ResponsiveContainer></div><div className="space-y-3">{[['Low Risk', data.low_risk_customers], ['Medium Risk', data.medium_risk_customers], ['High Risk', data.high_risk_customers], ['Critical Risk', data.critical_risk_customers]].map(([name, value]) => <div key={name} className="flex items-center justify-between gap-2"><RiskBadge level={name} /><span className="text-sm font-bold text-slate-700 dark:text-slate-200">{Number(value).toLocaleString()}</span></div>)}</div></div>}
        </ChartPanel>
        <ChartPanel title="Prediction outcome split" subtitle="Predicted churn class, not actual outcomes">
          {data.total_predictions === 0 ? <EmptyState title="No prediction records yet" action={<Link className="text-xs font-bold text-[#668329]" to="/predict">Create the first prediction <ArrowRight className="inline" size={13} /></Link>} /> : <div className="grid items-center gap-4 sm:grid-cols-[1fr_180px]"><div className="h-[230px] min-w-0"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={[{ name: 'Predicted churn', value: data.predicted_churn_count }, { name: 'Predicted retained', value: data.predicted_retention_count }]} dataKey="value" nameKey="name" innerRadius={62} outerRadius={91} paddingAngle={3} stroke="none"><Cell fill="#d95e67" /><Cell fill="#39a87a" /></Pie><Tooltip formatter={(value, name) => [Number(value).toLocaleString(), name]} /></PieChart></ResponsiveContainer></div><div className="space-y-4">{[['Predicted churn', data.predicted_churn_count, '#d95e67'], ['Predicted retained', data.predicted_retention_count, '#39a87a']].map(([name, value, color]) => <div key={name} className="flex items-center gap-3"><span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: color }} /><div><p className="text-xs text-slate-500">{name}</p><p className="font-display text-lg font-extrabold text-slate-800 dark:text-white">{Number(value).toLocaleString()}</p></div></div>)}</div></div>}
        </ChartPanel>
      </div>
      <div className="mt-5">
        <ChartPanel title="Customer risk distribution" subtitle="Number of stored customer predictions within each risk band">
          {data.total_predictions === 0 ? <EmptyState title="No customer risk data yet" /> : <div className="h-[260px] min-w-0"><ResponsiveContainer width="100%" height="100%"><BarChart data={[{ name: 'Low risk', customers: data.low_risk_customers }, { name: 'Medium risk', customers: data.medium_risk_customers }, { name: 'High risk', customers: data.high_risk_customers }, { name: 'Critical risk', customers: data.critical_risk_customers }]} margin={{ top: 8, right: 16, left: -18, bottom: 4 }}><CartesianGrid stroke="#e9edf2" vertical={false} /><XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: '#8792a3', fontSize: 11 }} /><YAxis allowDecimals={false} axisLine={false} tickLine={false} tick={{ fill: '#8792a3', fontSize: 10 }} /><Tooltip cursor={{ fill: '#f5f7fa' }} formatter={(value) => [Number(value).toLocaleString(), 'Customers']} /><Bar dataKey="customers" radius={[7, 7, 0, 0]}>{Object.keys(riskColors).map((name) => <Cell key={name} fill={riskColors[name]} />)}</Bar></BarChart></ResponsiveContainer></div>}
        </ChartPanel>
      </div>
      <p className="mt-4 text-[11px] text-slate-400">{data.note}</p>
    </>}
  </>
}
