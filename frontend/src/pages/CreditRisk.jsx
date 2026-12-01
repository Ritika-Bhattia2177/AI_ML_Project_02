import { useEffect, useState } from 'react'
import { AlertTriangle, Landmark, ShieldCheck } from 'lucide-react'
import { api, apiErrorMessage } from '../services/api.js'
import PageHeader from '../components/PageHeader.jsx'

const defaults = {
  LIMIT_BAL: 200000, SEX: 2, EDUCATION: 2, MARRIAGE: 1, AGE: 35,
  PAY_0: 0, PAY_2: 0, PAY_3: 0, PAY_4: 0, PAY_5: 0, PAY_6: 0,
  BILL_AMT1: 50000, BILL_AMT2: 48000, BILL_AMT3: 45000, BILL_AMT4: 40000, BILL_AMT5: 38000, BILL_AMT6: 35000,
  PAY_AMT1: 5000, PAY_AMT2: 5000, PAY_AMT3: 5000, PAY_AMT4: 5000, PAY_AMT5: 5000, PAY_AMT6: 5000,
}
const groups = [
  ['Applicant profile', ['LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE']],
  ['Recent repayment status', ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']],
  ['Statement balances', ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']],
  ['Payments made', ['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']],
]
const labels = { LIMIT_BAL: 'Credit limit', SEX: 'Sex code (1 male, 2 female)', EDUCATION: 'Education code (1 graduate, 2 university, 3 high school, 4 other)', MARRIAGE: 'Marital status (1 married, 2 single, 3 other)', AGE: 'Age' }

export default function CreditRisk() {
  const [form, setForm] = useState(defaults)
  const [result, setResult] = useState(null)
  const [info, setInfo] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  useEffect(() => { api.creditRiskInfo().then(setInfo).catch((e) => setError(apiErrorMessage(e))) }, [])
  const submit = async (event) => {
    event.preventDefault(); setBusy(true); setError(''); setResult(null)
    try { setResult(await api.creditRiskPredict(Object.fromEntries(Object.entries(form).map(([k, v]) => [k, Number(v)])))) }
    catch (e) { setError(apiErrorMessage(e)) } finally { setBusy(false) }
  }
  return <div className="space-y-6">
    <PageHeader title="Credit risk prediction" subtitle="Estimate next-month credit-card default probability using the separate UCI model." />
    <div className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm leading-6 text-amber-950"><AlertTriangle size={19} className="mt-1 shrink-0" /><p>Educational demonstration only. This historical benchmark is not validated for lending decisions, approvals, or denials.</p></div>
    <div className="grid gap-5 xl:grid-cols-[1fr_360px]">
      <form onSubmit={submit} className="surface space-y-6 rounded-2xl border border-slate-200 bg-white p-5 sm:p-6">
        {groups.map(([title, fields]) => <fieldset key={title}><legend className="mb-3 font-display text-sm font-bold text-slate-800">{title}</legend><div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">{fields.map((key) => <label key={key} className="text-xs font-semibold text-slate-600">{labels[key] || key.replaceAll('_', ' ')}<input required type="number" step="any" value={form[key]} onChange={(e) => setForm({ ...form, [key]: e.target.value })} className="field mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-3 py-2.5 text-sm" /></label>)}</div></fieldset>)}
        <button disabled={busy} className="rounded-lg bg-[#13233d] px-5 py-3 text-sm font-bold text-white disabled:opacity-60">{busy ? 'Estimating…' : 'Estimate default risk'}</button>
        {error && <p role="alert" className="text-sm text-red-600">{error}</p>}
      </form>
      <aside className="space-y-4">
        {result && <section className="surface rounded-2xl border border-slate-200 bg-white p-5"><div className="flex items-center gap-2 text-sm font-bold"><ShieldCheck size={18} /> Result</div><p className="mt-5 text-3xl font-extrabold">{(result.default_probability * 100).toFixed(1)}%</p><p className="mt-1 text-sm text-slate-500">Estimated default probability · {result.risk_category}</p><h3 className="mt-5 text-xs font-bold uppercase tracking-wide text-slate-500">Key model sensitivities</h3><ul className="mt-2 space-y-2">{result.key_risk_drivers.map((factor) => <li key={factor.feature} className="flex justify-between gap-3 text-xs"><span>{factor.feature}</span><span>{factor.probability_sensitivity >= 0 ? '+' : ''}{(factor.probability_sensitivity * 100).toFixed(1)} pp</span></li>)}</ul><p className="mt-4 text-[11px] leading-5 text-slate-500">{result.explanation_note}</p></section>}
        {info && <section className="surface rounded-2xl border border-slate-200 bg-white p-5"><div className="flex items-center gap-2 text-sm font-bold"><Landmark size={18} /> Model information</div><p className="mt-2 text-xs text-slate-500">Selected: {info.selected_model} · {info.dataset}</p><p className="mt-1 text-xs text-slate-500">Target: {info.target}</p><div className="mt-4 space-y-2">{Object.entries(info.metrics).filter(([k, v]) => ['precision', 'recall', 'f1', 'roc_auc'].includes(k) && typeof v === 'number').map(([k, v]) => <div key={k} className="flex justify-between text-xs"><span className="capitalize">{k.replace('_', ' ')}</span><strong>{(v * 100).toFixed(1)}%</strong></div>)}</div><h3 className="mt-5 text-xs font-bold uppercase tracking-wide text-slate-500">Held-out model comparison</h3><div className="mt-2 overflow-x-auto"><table className="w-full min-w-[380px] text-left text-[10px]"><thead><tr className="text-slate-400"><th className="py-2">Model</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th></tr></thead><tbody>{info.models_compared.map((model) => <tr key={model.model} className="border-t border-slate-100"><td className="py-2 pr-2">{model.model}{model.model === info.selected_model ? ' *' : ''}</td><td>{(model.precision * 100).toFixed(1)}%</td><td>{(model.recall * 100).toFixed(1)}%</td><td>{(model.f1 * 100).toFixed(1)}%</td><td>{(model.roc_auc * 100).toFixed(1)}%</td></tr>)}</tbody></table></div><p className="mt-2 text-[10px] text-slate-400">Confusion matrices (TN, FP / FN, TP): {info.models_compared.map((model) => `${model.model}: ${JSON.stringify(model.confusion_matrix)}`).join(' · ')}</p><p className="mt-4 text-[11px] leading-5 text-slate-500">{info.disclaimer}</p></section>}
      </aside>
    </div>
  </div>
}
