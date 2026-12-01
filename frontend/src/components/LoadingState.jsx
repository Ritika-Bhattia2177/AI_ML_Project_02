export default function LoadingState({ message = 'Loading data…' }) {
  return <div role="status" className="surface flex min-h-44 flex-col items-center justify-center rounded-2xl border border-slate-200 bg-white p-8 text-center"><span className="mb-3 h-8 w-8 animate-spin rounded-full border-[3px] border-slate-200 border-t-[#8fac3b]" /><span className="text-sm font-medium text-slate-500">{message}</span></div>
}
