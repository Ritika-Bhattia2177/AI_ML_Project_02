export const creditRiskCsvHeaders = [
  'ID', 'LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE',
  'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
  'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
  'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6',
]

export const creditRiskExportHeaders = [
  'CSV row', 'Applicant ID', 'Default probability', 'Risk category', 'Predicted default',
  'Important risk drivers', 'Status',
]

function csvCell(value) {
  let text = String(value ?? '')
  if (/^[=+\-@\t\r]/.test(text)) text = `'${text}`
  return `"${text.replaceAll('"', '""')}"`
}

export function creditRiskResultsToCsv(results) {
  const successful = results.filter((row) => row.prediction).map((row) => {
    const prediction = row.prediction
    const drivers = (prediction.key_risk_drivers || []).slice(0, 5)
      .map((factor) => `${factor.feature} (${Number(factor.probability_sensitivity).toFixed(4)})`)
      .join('; ')
    return [row.row_number, row.applicant_id || prediction.applicant_id, prediction.default_probability,
      prediction.risk_category, prediction.predicted_default ? 'Yes' : 'No', drivers, 'Success']
  })
  return [creditRiskExportHeaders, ...successful]
    .map((row) => row.map(csvCell).join(',')).join('\r\n')
}

export function downloadCreditRiskCsv(results, filename = 'finguard_credit_risk_predictions.csv') {
  const csv = creditRiskResultsToCsv(results)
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
