export default function RiskBadge({ level, className = '' }) {
  const styles = {
    'Low Risk': 'bg-emerald-50 text-emerald-700 ring-emerald-200',
    'Medium Risk': 'bg-amber-50 text-amber-700 ring-amber-200',
    'High Risk': 'bg-orange-50 text-orange-700 ring-orange-200',
    'Critical Risk': 'bg-rose-50 text-rose-700 ring-rose-200',
  }
  return <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-bold ring-1 ring-inset ${styles[level] || 'bg-slate-100 text-slate-600 ring-slate-200'} ${className}`}><span className="h-1.5 w-1.5 rounded-full bg-current" />{level || 'Unknown'}</span>
}
