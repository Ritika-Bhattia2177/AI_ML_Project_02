import { Inbox } from 'lucide-react'
export default function EmptyState({ title = 'Nothing to show yet', description = 'Data will appear here after the first successful prediction.', action }) {
  return <div className="flex min-h-52 flex-col items-center justify-center px-5 py-10 text-center"><div className="mb-3 flex h-11 w-11 items-center justify-center rounded-2xl bg-slate-100 text-slate-400"><Inbox size={20} /></div><h3 className="text-sm font-bold text-slate-700 dark:text-slate-200">{title}</h3><p className="mt-1 max-w-sm text-xs leading-5 text-slate-400">{description}</p>{action && <div className="mt-4">{action}</div>}</div>
}
