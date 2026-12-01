import { useState } from 'react'
import { ArrowDownRight, ArrowUpRight, CheckCircle2, LoaderCircle, Sparkles } from 'lucide-react'
import ErrorMessage from '../components/ErrorMessage.jsx'
import PageHeader from '../components/PageHeader.jsx'
import RiskBadge from '../components/RiskBadge.jsx'
import { api, apiErrorMessage } from '../services/api.js'

const selects = [
  ['gender', 'Gender', ['Female', 'Male']], ['SeniorCitizen', 'Senior citizen', ['0', '1']],
  ['Partner', 'Has a partner', ['Yes', 'No']], ['Dependents', 'Has dependents', ['Yes', 'No']],
  ['PhoneService', 'Phone service', ['Yes', 'No']], ['MultipleLines', 'Multiple lines', ['Yes', 'No', 'No phone service']],
  ['InternetService', 'Internet service', ['DSL', 'Fiber optic', 'No']],
  ['OnlineSecurity', 'Online security', ['Yes', 'No', 'No internet service']],
  ['OnlineBackup', 'Online backup', ['Yes', 'No', 'No internet service']],
  ['DeviceProtection', 'Device protection', ['Yes', 'No', 'No internet service']],
  ['TechSupport', 'Tech support', ['Yes', 'No', 'No internet service']],
  ['StreamingTV', 'Streaming TV', ['Yes', 'No', 'No internet service']],
  ['StreamingMovies', 'Streaming movies', ['Yes', 'No', 'No internet service']],
  ['Contract', 'Contract', ['Month-to-month', 'One year', 'Two year']],
  ['PaperlessBilling', 'Paperless billing', ['Yes', 'No']],
  ['PaymentMethod', 'Payment method', ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)']],
]

const defaults = {
  customerID: '', gender: 'Female', SeniorCitizen: '0', Partner: 'No', Dependents: 'No', tenure: '12',
  PhoneService: 'Yes', MultipleLines: 'No', InternetService: 'DSL', OnlineSecurity: 'No', OnlineBackup: 'No',
  DeviceProtection: 'No', TechSupport: 'No', StreamingTV: 'No', StreamingMovies: 'No', Contract: 'Month-to-month',
  PaperlessBilling: 'Yes', PaymentMethod: 'Electronic check', MonthlyCharges: '70', TotalCharges: '',
}

function Field({ label, name, value, onChange, options, type = 'text', ...props }) {
  const inputClass = 'field mt-1.5 w-full rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-sm text-slate-800 outline-none transition placeholder:text-slate-400 focus:border-lime-500'
  return <label className="block min-w-0 text-xs font-semibold text-slate-600 dark:text-slate-300">{label}{options ? <select className={inputClass} name={name} value={value} onChange={onChange} required>{options.map((item) => <option key={item} value={item}>{item === '0' ? 'No' : item === '1' ? 'Yes' : item}</option>)}</select> : <input className={inputClass} name={name} type={type} value={value} onChange={onChange} {...props} />}</label>
}

function FactorList({ title, items, positive }) {
  const Icon = positive ? ArrowUpRight : ArrowDownRight
  const color = positive ? 'text-rose-600 bg-rose-50' : 'text-emerald-700 bg-emerald-50'
  return <div><h3 className="mb-3 flex items-center gap-2 text-xs font-bold text-slate-700 dark:text-slate-200"><span className={`flex h-6 w-6 items-center justify-center rounded-lg ${color}`}><Icon size={14} /></span>{title}</h3>{items.length ? <ul className="space-y-2">{items.map((factor, index) => <li key={`${factor.transformed_feature}-${index}`} className="flex items-start justify-between gap-3 rounded-xl bg-slate-50 px-3 py-2.5 dark:bg-[#192b43]"><span className="min-w-0"><span className="block text-xs font-semibold text-slate-700 dark:text-slate-200">{factor.feature}{factor.category_level ? ` · ${factor.category_level}` : ''}</span><span className="mt-0.5 block text-[10px] text-slate-400">Observed value: {String(factor.value ?? '—')}</span></span><span className={`shrink-0 text-xs font-bold ${positive ? 'text-rose-600' : 'text-emerald-700'}`}>{factor.log_odds_contribution > 0 ? '+' : ''}{factor.log_odds_contribution.toFixed(3)}</span></li>)}</ul> : <p className="rounded-xl bg-slate-50 px-3 py-3 text-xs text-slate-400 dark:bg-[#192b43]">No factors returned for this direction.</p>}</div>
}

export default function PredictCustomer() {
  const [form, setForm] = useState(defaults)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const onChange = (event) => setForm((current) => ({ ...current, [event.target.name]: event.target.value }))

  async function onSubmit(event) {
    event.preventDefault()
    setLoading(true); setError(''); setResult(null)
    const payload = { ...form, SeniorCitizen: Number(form.SeniorCitizen), tenure: Number(form.tenure), MonthlyCharges: Number(form.MonthlyCharges), TotalCharges: form.TotalCharges.trim() === '' ? null : Number(form.TotalCharges) }
    if (!payload.customerID) delete payload.customerID
    try { setResult(await api.predict(payload)) } catch (reason) { setError(apiErrorMessage(reason)) } finally { setLoading(false) }
  }

  return <>
    <PageHeader eyebrow="Churn assessment" title="New customer prediction" description="Enter a customer profile to request a churn probability from the saved model. The API validates and scores each profile." />
    <div className="grid grid-cols-1 items-start gap-5 xl:grid-cols-[minmax(0,1.3fr)_minmax(330px,.7fr)]">
      <form onSubmit={onSubmit} className="surface rounded-2xl border border-slate-200 bg-white p-5 shadow-[0_2px_8px_rgba(15,23,42,.025)] sm:p-7">
        <div className="mb-6"><h2 className="font-display text-base font-bold text-slate-800 dark:text-white">Customer profile</h2><p className="mt-1 text-xs text-slate-400">Fields follow the backend request schema. Customer ID is optional and never used as a model feature.</p></div>
        <div className="mb-7 grid grid-cols-1 gap-4 sm:grid-cols-2">
          <Field label="Customer ID (optional)" name="customerID" value={form.customerID} onChange={onChange} placeholder="External customer reference" />
          <Field label="Tenure (months)" name="tenure" type="number" min="0" max="72" step="1" value={form.tenure} onChange={onChange} required />
          <Field label="Monthly charges" name="MonthlyCharges" type="number" min="0" step="0.01" value={form.MonthlyCharges} onChange={onChange} required />
          <Field label="Total charges" name="TotalCharges" type="number" min="0" step="0.01" value={form.TotalCharges} onChange={onChange} placeholder="Leave blank if unavailable" />
        </div>
        <div className="mb-7 border-t border-slate-100 pt-6 dark:border-slate-700"><p className="mb-4 text-[10px] font-bold uppercase tracking-[.17em] text-slate-400">Customer and service profile</p><div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">{selects.map(([name, label, options]) => <Field key={name} label={label} name={name} value={form[name]} onChange={onChange} options={options} />)}</div></div>
        {error && <div className="mb-5"><ErrorMessage message={error} /></div>}
        <div className="flex flex-col-reverse gap-3 border-t border-slate-100 pt-5 dark:border-slate-700 sm:flex-row sm:items-center sm:justify-between"><p className="text-[11px] text-slate-400">Predictions are estimates and do not establish customer outcomes.</p><button disabled={loading} className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#162943] px-5 py-3 text-xs font-bold text-white transition hover:bg-[#213b5d] disabled:cursor-not-allowed disabled:opacity-60">{loading ? <><LoaderCircle className="animate-spin" size={15} /> Scoring profile…</> : <><Sparkles size={15} /> Generate prediction</>}</button></div>
      </form>
      <section className="surface min-h-[440px] rounded-2xl border border-slate-200 bg-white p-5 shadow-[0_2px_8px_rgba(15,23,42,.025)] sm:p-6">
        {!result ? <div className="flex min-h-[400px] flex-col items-center justify-center text-center"><div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-lime-50 text-[#718c35]"><Sparkles size={23} /></div><h2 className="font-display text-base font-bold text-slate-800 dark:text-white">Prediction results</h2><p className="mt-2 max-w-xs text-xs leading-5 text-slate-400">Complete the customer profile and generate a prediction to see churn risk and contributing factors.</p></div> : <div aria-live="polite"><div className="flex flex-wrap items-start justify-between gap-3"><div><p className="text-[10px] font-bold uppercase tracking-[.15em] text-slate-400">Prediction result</p><h2 className="mt-1 font-display text-xl font-extrabold text-slate-800 dark:text-white">{result.predicted_churn ? 'Predicted to churn' : 'Predicted to stay'}</h2></div><RiskBadge level={result.risk_level} /></div><div className="my-5 grid grid-cols-2 gap-3"><div className="rounded-2xl bg-rose-50 p-4"><p className="text-[11px] font-semibold text-rose-700">Churn probability</p><p className="mt-1 font-display text-2xl font-extrabold text-rose-800">{(result.churn_probability * 100).toFixed(1)}%</p></div><div className="rounded-2xl bg-emerald-50 p-4"><p className="text-[11px] font-semibold text-emerald-700">Stay probability</p><p className="mt-1 font-display text-2xl font-extrabold text-emerald-800">{(result.stay_probability * 100).toFixed(1)}%</p></div></div><div className="mb-5 flex items-center gap-2 rounded-xl bg-slate-50 px-3 py-2.5 text-[10px] text-slate-500 dark:bg-[#192b43]"><CheckCircle2 size={14} className="shrink-0 text-emerald-600" /><span>Prediction ID {result.prediction_id} · Model run {result.model_run_id}</span></div><div className="space-y-5"><FactorList title="Factors increasing churn risk" items={result.top_factors_increasing_risk} positive /><FactorList title="Factors decreasing churn risk" items={result.top_factors_decreasing_risk} positive={false} /></div><p className="mt-5 border-t border-slate-100 pt-4 text-[10px] leading-5 text-slate-400 dark:border-slate-700">{result.explanation_scale} Model contributions describe the fitted model and do not prove cause and effect.</p></div>}
      </section>
    </div>
  </>
}
