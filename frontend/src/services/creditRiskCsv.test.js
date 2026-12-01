import test from 'node:test'
import assert from 'node:assert/strict'
import { creditRiskCsvHeaders, creditRiskExportHeaders, creditRiskResultsToCsv } from './creditRiskCsv.js'

test('credit-risk upload template has the source ID and every required model input', () => {
  assert.deepEqual(creditRiskCsvHeaders, [
    'ID', 'LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE',
    'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
    'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
    'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6',
  ])
  assert.equal(creditRiskCsvHeaders.includes('default payment next month'), false)
})

test('credit-risk export includes only successes and safely quotes identifiers', () => {
  const rows = [
    { row_number: 2, applicant_id: '=2+2', prediction: {
      applicant_id: '=2+2', default_probability: 0.42, risk_category: 'High Risk',
      predicted_default: false,
      key_risk_drivers: [{ feature: 'PAY_0', probability_sensitivity: 0.12 }],
    } },
    { row_number: 3, applicant_id: 'bad-row', prediction: null, errors: [{ message: 'invalid' }] },
  ]
  const lines = creditRiskResultsToCsv(rows).split('\r\n')
  assert.equal(lines.length, 2)
  assert.equal(lines[0], creditRiskExportHeaders.map((header) => `"${header}"`).join(','))
  assert.match(lines[1], /"'=2\+2"/)
  assert.match(lines[1], /"Success"$/)
  assert.doesNotMatch(lines[1], /bad-row|invalid/)
})
