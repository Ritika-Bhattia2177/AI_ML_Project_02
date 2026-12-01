import { useCallback, useEffect, useState } from 'react'
import { Check, ExternalLink, Moon, Sun } from 'lucide-react'
import ErrorMessage from '../components/ErrorMessage.jsx'
import PageHeader from '../components/PageHeader.jsx'
import { useTheme } from '../context/ThemeContext.jsx'
import { useApiData } from '../hooks/useApiData.js'
import { api } from '../services/api.js'

export default function Settings() {
  const { theme, setTheme } = useTheme()
  const [pageSize, setPageSize] = useState(() => localStorage.getItem('finguard-page-size') || '10')
  const [saved, setSaved] = useState(false)
  const request = useCallback(() => api.health(), [])
  const { data: health, loading, error, refetch } = useApiData(request)
  const apiBaseUrl = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
  useEffect(() => {
    if (!saved) return
    const timer = window.setTimeout(() => setSaved(false), 2200)
    return () => window.clearTimeout(timer)
  }, [saved])
  const persistPageSize = (event) => {
    const value = event.target.value
    setPageSize(value)
    localStorage.setItem('finguard-page-size', value)
    setSaved(true)
  }

  return <>
    <PageHeader eyebrow="Preferences" title="Settings" description="Application information and local interface preferences." />
    <div className="grid max-w-4xl gap-5">
      <section className="surface rounded-2xl border border-slate-200 bg-white p-5 sm:p-6"><h2 className="font-display text-sm font-bold text-slate-800 dark:text-white">Appearance</h2><p className="mt-1 text-xs text-slate-400">Choose the theme used by this browser.</p><div className="mt-4 grid gap-3 sm:grid-cols-2"><button onClick={() => setTheme('light')} aria-pressed={theme === 'light'} className={`flex items-center gap-3 rounded-xl border p-4 text-left ${theme === 'light' ? 'border-[#9ab94b] bg-lime-50/70' : 'border-slate-200 hover:bg-slate-50'}`}><Sun size={18} className="text-amber-500" /><span><span className="block text-xs font-bold text-slate-800">Light</span><span className="mt-1 block text-[10px] text-slate-400">Bright neutral workspace</span></span>{theme === 'light' && <Check size={16} className="ml-auto text-[#6f8b35]" />}</button><button onClick={() => setTheme('dark')} aria-pressed={theme === 'dark'} className={`flex items-center gap-3 rounded-xl border p-4 text-left ${theme === 'dark' ? 'border-[#9ab94b] bg-lime-50/70' : 'border-slate-200 hover:bg-slate-50'}`}><Moon size={18} className="text-indigo-500" /><span><span className="block text-xs font-bold text-slate-800">Dark</span><span className="mt-1 block text-[10px] text-slate-400">Low-light workspace</span></span>{theme === 'dark' && <Check size={16} className="ml-auto text-[#6f8b35]" />}</button></div></section>
      <section className="surface rounded-2xl border border-slate-200 bg-white p-5 sm:p-6"><h2 className="font-display text-sm font-bold text-slate-800 dark:text-white">Interface preferences</h2><p className="mt-1 text-xs text-slate-400">These settings are saved in this browser only.</p><div className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between"><label htmlFor="page-size" className="text-xs font-semibold text-slate-600 dark:text-slate-300">Customer records per page</label><select id="page-size" value={pageSize} onChange={persistPageSize} className="field rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-xs text-slate-700"><option value="10">10 records</option><option value="25">25 records</option><option value="50">50 records</option></select></div>{saved && <p role="status" className="mt-3 flex items-center gap-1.5 text-[11px] font-semibold text-emerald-700"><Check size={13} /> Preference saved</p>}</section>
      <section className="surface rounded-2xl border border-slate-200 bg-white p-5 sm:p-6"><h2 className="font-display text-sm font-bold text-slate-800 dark:text-white">Application and connection</h2><div className="mt-4 divide-y divide-slate-100 dark:divide-slate-700"><div className="flex flex-col gap-2 py-3 sm:flex-row sm:items-center sm:justify-between"><span className="text-xs font-semibold text-slate-600 dark:text-slate-300">Application</span><span className="text-xs text-slate-500">FinGuard AI · Customer churn prediction</span></div><div className="flex flex-col gap-2 py-3 sm:flex-row sm:items-center sm:justify-between"><span className="text-xs font-semibold text-slate-600 dark:text-slate-300">API base URL</span><code className="break-all text-[11px] text-slate-500">{apiBaseUrl}</code></div><div className="flex flex-col gap-2 py-3 sm:flex-row sm:items-center sm:justify-between"><span className="text-xs font-semibold text-slate-600 dark:text-slate-300">Backend status</span>{loading ? <span className="text-xs text-slate-400">Checking…</span> : error ? <span className="text-xs font-semibold text-rose-600">Unavailable</span> : <span className={`inline-flex items-center gap-2 text-xs font-semibold ${health?.status === 'ok' ? 'text-emerald-700' : 'text-amber-700'}`}><span className={`h-2 w-2 rounded-full ${health?.status === 'ok' ? 'bg-emerald-500' : 'bg-amber-500'}`} />{health?.status === 'ok' ? 'Connected' : 'Degraded'} · database {health?.database}, model {health?.model}</span>}</div></div>{error && <div className="mt-3"><ErrorMessage message={error} onRetry={refetch} /></div>}<a href={`${apiBaseUrl}/docs`} target="_blank" rel="noreferrer" className="mt-3 inline-flex items-center gap-1.5 text-xs font-bold text-[#6d8734] hover:underline">Open API documentation <ExternalLink size={13} /></a></section>
      <p className="text-[11px] leading-5 text-slate-400">Customer prediction inputs and saved history are managed by the configured backend. This page does not configure authentication, retention, or server-side settings.</p>
    </div>
  </>
}
