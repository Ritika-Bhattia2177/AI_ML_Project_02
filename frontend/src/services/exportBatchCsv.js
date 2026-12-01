export const batchExportHeaders = [
  'Customer ID',
  'Predicted churn',
  'Churn probability',
  'Stay probability',
  'Risk level',
  'Main risk drivers',
]

function csvCell(value) {
  const text = String(value ?? '')
  return `"${text.replaceAll('"', '""')}"`
}

export function batchResultsToCsv(results) {
  const rows = results
    .filter((row) => row.prediction)
    .map(({ prediction }) => {
      const drivers = (prediction.top_factors_increasing_risk || []).slice(0, 3).map((factor) => {
        const level = factor.category_level ? `: ${factor.category_level}` : ''
        const value = Number(factor.log_odds_contribution)
        const sign = value > 0 ? '+' : ''
        return `${factor.feature}${level} (${sign}${value.toFixed(3)})`
      }).join('; ')
      return [
        prediction.customer_id,
        prediction.predicted_churn ? 'Yes' : 'No',
        prediction.churn_probability,
        prediction.stay_probability,
        prediction.risk_level,
        drivers,
      ]
    })
  return [batchExportHeaders, ...rows].map((row) => row.map(csvCell).join(',')).join('\r\n')
}

export function downloadBatchCsv(results, filename = 'finguard_batch_predictions.csv') {
  const csv = batchResultsToCsv(results)
  const blob = new Blob([`\uFEFF${csv}`], { type: 'text/csv;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  document.body.append(anchor)
  anchor.click()
  anchor.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}
