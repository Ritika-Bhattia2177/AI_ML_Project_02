import { useState } from 'react'
import { Outlet } from 'react-router-dom'
import Navbar from './Navbar.jsx'
import Sidebar from './Sidebar.jsx'

export default function AppLayout() {
  const [menuOpen, setMenuOpen] = useState(false)
  const [collapsed, setCollapsed] = useState(false)
  return (
    <div className="min-h-screen bg-[#f5f7fa] dark:bg-[#0d1728] lg:flex">
      <Sidebar open={menuOpen} onClose={() => setMenuOpen(false)} collapsed={collapsed} onToggleCollapse={() => setCollapsed((value) => !value)} />
      <div className="min-w-0 flex-1">
        <Navbar onMenuClick={() => setMenuOpen(true)} />
        <main className="mx-auto w-full max-w-[1500px] px-4 py-6 sm:px-7 sm:py-8 lg:px-9 lg:py-9"><Outlet /></main>
        <footer className="px-4 pb-6 text-center text-[11px] text-slate-400 sm:px-7 lg:px-9">FinGuard AI · Churn predictions are model estimates, not observed outcomes.</footer>
      </div>
    </div>
  )
}
