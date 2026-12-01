import { AlertCircle, RefreshCw } from 'lucide-react'
export default function ErrorMessage({ message, onRetry }) {
  return <div role="alert" className="flex items-start gap-3 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-rose-800"><AlertCircle size={18} className="mt-0.5 shrink-0" /><div className="min-w-0 flex-1"><p className="text-sm font-bold">Could not load this data</p><p className="mt-1 break-words text-xs leading-5 text-rose-700">{message}</p></div>{onRetry && <button onClick={onRetry} className="flex shrink-0 items-center gap-1.5 rounded-lg px-2 py-1 text-xs font-bold hover:bg-rose-100"><RefreshCw size={13} /> Retry</button>}</div>
}
