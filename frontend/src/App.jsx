import { lazy, Suspense } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import AppLayout from './components/AppLayout.jsx'

const Dashboard = lazy(() => import('./pages/Dashboard.jsx'))
const PredictCustomer = lazy(() => import('./pages/PredictCustomer.jsx'))
const BatchPrediction = lazy(() => import('./pages/BatchPrediction.jsx'))
const CustomerHistory = lazy(() => import('./pages/CustomerHistory.jsx'))
const CustomerDetails = lazy(() => import('./pages/CustomerDetails.jsx'))
const Analytics = lazy(() => import('./pages/Analytics.jsx'))
const ModelInfo = lazy(() => import('./pages/ModelInfo.jsx'))
const Settings = lazy(() => import('./pages/Settings.jsx'))
const CreditRisk = lazy(() => import('./pages/CreditRisk.jsx'))
const CreditRiskBatch = lazy(() => import('./pages/CreditRiskBatch.jsx'))

export default function App() {
  return (
    <Suspense fallback={<div role="status" className="flex min-h-screen items-center justify-center text-sm text-slate-500">Loading FinGuard AI…</div>}>
      <Routes>
        <Route element={<AppLayout />}>
          <Route index element={<Navigate to="/dashboard" replace />} />
          <Route path="dashboard" element={<Dashboard />} />
          <Route path="predict" element={<PredictCustomer />} />
          <Route path="credit-risk" element={<CreditRisk />} />
          <Route path="credit-risk/batch-prediction" element={<CreditRiskBatch />} />
          <Route path="batch-prediction" element={<BatchPrediction />} />
          <Route path="customers" element={<CustomerHistory />} />
          <Route path="customers/:id" element={<CustomerDetails />} />
          <Route path="analytics" element={<Analytics />} />
          <Route path="model-info" element={<ModelInfo />} />
          <Route path="settings" element={<Settings />} />
          <Route path="*" element={<Navigate to="/dashboard" replace />} />
        </Route>
      </Routes>
    </Suspense>
  )
}
