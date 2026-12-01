import axios from 'axios'

const client = axios.create({
  baseURL: import.meta.env?.VITE_API_BASE_URL || 'http://127.0.0.1:8000',
  timeout: 20000,
  headers: { 'Content-Type': 'application/json' },
})

export const apiErrorMessage = (error) => {
  const detail = error?.response?.data?.detail
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail.map((item) => `${item.loc?.slice(-1)[0] || 'Input'}: ${item.msg}`).join(' · ')
  }
  if (detail?.message) {
    const missing = detail.missing_columns?.length ? ` Missing columns: ${detail.missing_columns.join(', ')}.` : ''
    const unexpected = detail.unexpected_columns?.length ? ` Unexpected columns: ${detail.unexpected_columns.join(', ')}.` : ''
    return `${detail.message}${missing}${unexpected}`
  }
  return error?.message || 'The API could not complete this request. Check the backend connection and try again.'
}

export const api = {
  health: () => client.get('/health').then(({ data }) => data),
  predict: (profile) => client.post('/predict', profile).then(({ data }) => data),
  predictBatch: (customers) => client.post('/predict/batch', { customers }).then(({ data }) => data),
  uploadCsv: (file, onUploadProgress) => {
    const formData = new FormData()
    formData.append('file', file)
    return client.post('/upload-csv', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      onUploadProgress: (event) => {
        if (event.total && onUploadProgress) onUploadProgress(Math.round((event.loaded * 100) / event.total))
      },
    }).then(({ data }) => data)
  },
  customers: ({ limit = 50, offset = 0 } = {}) =>
    client.get('/customers', { params: { limit, offset } }).then(({ data }) => data),
  customer: (id) => client.get(`/customers/${encodeURIComponent(id)}`).then(({ data }) => data),
  analytics: () => client.get('/analytics/summary').then(({ data }) => data),
  modelInfo: () => client.get('/model/info').then(({ data }) => data),
  creditRiskPredict: (profile) => client.post('/credit-risk/predict', profile).then(({ data }) => data),
  creditRiskBatch: (applicants) => client.post('/credit-risk/predict/batch', { applicants }).then(({ data }) => data),
  creditRiskUploadCsv: (file, onUploadProgress) => {
    const formData = new FormData()
    formData.append('file', file)
    return client.post('/credit-risk/upload-csv', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      onUploadProgress: (event) => {
        if (event.total && onUploadProgress) onUploadProgress(Math.round((event.loaded * 100) / event.total))
      },
    }).then(({ data }) => data)
  },
  creditRiskInfo: () => client.get('/credit-risk/model/info').then(({ data }) => data),
  creditRiskAnalytics: () => client.get('/credit-risk/analytics/summary').then(({ data }) => data),
}

export default client
