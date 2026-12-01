import { Activity, Bell, Menu, Moon, Sun } from 'lucide-react'
import { useCallback } from 'react'
import { useTheme } from '../context/ThemeContext.jsx'
import { useApiData } from '../hooks/useApiData.js'
import { api } from '../services/api.js'

export default function Navbar({ onMenuClick }) {
  const { theme, setTheme } = useTheme()
  const request = useCallback(() => api.health(), [])
  const { data, loading, error } = useApiData(request)
  const dark = theme === 'dark'
  const connected = data?.status === 'ok'
  return (
    <header className="surface sticky top-0 z-30 flex h-[76px] items-center justify-between border-b border-slate-200 bg-white/95 px-4 backdrop-blur sm:px-7 lg:px-9">
      <div className="flex items-center gap-3"><button aria-label="Open navigation" onClick={onMenuClick} className="rounded-lg p-2 text-slate-600 hover:bg-slate-100 lg:hidden"><Menu size={20} /></button><span className="font-display text-sm font-bold text-ink lg:hidden">FinGuard AI</span><div className="hidden items-center gap-2 text-xs text-slate-400 lg:flex"><span className="text-slate-500">Workspace</span><span>/</span><span className="font-semibold text-slate-700">Customer churn</span></div></div>
      <div className="flex items-center gap-2 sm:gap-3">
        <div title={error || 'FastAPI health endpoint'} className="hidden items-center gap-2 rounded-full bg-slate-50 px-3 py-2 text-[11px] font-semibold text-slate-600 sm:flex"><span className={`h-2 w-2 rounded-full ${loading ? 'bg-amber-400' : connected ? 'bg-emerald-500' : 'bg-rose-500'}`} /><Activity size={13} className="text-slate-400" />{loading ? 'Checking API' : connected ? 'API connected' : 'API unavailable'}</div>
        <button title={dark ? 'Switch to light theme' : 'Switch to dark theme'} aria-label={dark ? 'Switch to light theme' : 'Switch to dark theme'} onClick={() => setTheme(dark ? 'light' : 'dark')} className="rounded-xl border border-slate-200 p-2.5 text-slate-500 hover:bg-slate-50"><span className="hidden dark:inline"><Sun size={17} /></span><span className="dark:hidden"><Moon size={17} /></span></button>
        <button aria-label="Notifications are not configured" title="Notifications are not configured" className="relative rounded-xl border border-slate-200 p-2.5 text-slate-500 hover:bg-slate-50"><Bell size={17} /><span className="absolute right-2 top-2 h-1.5 w-1.5 rounded-full bg-lime-500" /></button>
        <div className="flex h-9 w-9 items-center justify-center rounded-full bg-[#e8eef8] text-xs font-bold text-[#233b5d]">FG</div>
      </div>
    </header>
  )
}
