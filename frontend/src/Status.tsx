import { useEffect, useState } from 'react'

// What the backend reports as not working (GET /api/status).
export interface Problem {
  id: string
  message: string
  fix: string
  severity: 'error' | 'warning'
}

export interface BackendStatus {
  // null until the first answer; false when the backend does not answer
  reachable: boolean | null
  problems: Problem[]
}

const UNREACHABLE: Problem = {
  id: 'backend',
  message: 'The backend does not answer.',
  fix:
    'Start it with `task dev-backend`. If it is running, its log says why the web API is off ' +
    '(usually it was installed without it: run `task install-backend`).',
  severity: 'error',
}

const POLL_MS = 3000

export function useBackendStatus(): BackendStatus {
  const [status, setStatus] = useState<BackendStatus>({ reachable: null, problems: [] })

  useEffect(() => {
    let cancelled = false
    const poll = async () => {
      let next: BackendStatus
      try {
        const res = await fetch('/api/status')
        if (!res.ok) throw new Error(String(res.status))
        const data = await res.json()
        next = { reachable: true, problems: data.problems ?? [] }
      } catch {
        next = { reachable: false, problems: [UNREACHABLE] }
      }
      if (!cancelled) setStatus(next)
    }
    poll()
    const timer = setInterval(poll, POLL_MS)
    return () => {
      cancelled = true
      clearInterval(timer)
    }
  }, [])

  return status
}

// True when there is no picture to show, so the page can say so instead of a broken image
export function noPicture(status: BackendStatus): boolean {
  return status.problems.some(p => p.id === 'backend' || p.id === 'camera')
}

export function StatusCard({ status }: { status: BackendStatus }) {
  if (status.problems.length === 0) return null
  return (
    <div className="card status-card" role="alert">
      <h2>Not working</h2>
      <ul>
        {status.problems.map(p => (
          <li key={p.id} className={`status-${p.severity}`}>
            <strong>{p.message}</strong>
            <span>{p.fix}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}
