import { useCallback, useEffect, useState } from 'react'
import { apiErrorMessage } from '../services/api.js'

export function useApiData(request, dependencies = []) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [revision, setRevision] = useState(0)
  const refetch = useCallback(() => setRevision((value) => value + 1), [])

  useEffect(() => {
    let active = true
    setLoading(true)
    setError('')
    request()
      .then((result) => { if (active) setData(result) })
      .catch((reason) => { if (active) setError(apiErrorMessage(reason)) })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  // Callers pass stable requests and explicit keys so requests can be refreshed predictably.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...dependencies, revision])

  return { data, loading, error, refetch }
}
