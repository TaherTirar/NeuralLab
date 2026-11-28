import { useEffect, useState } from 'react'
import { api, type TrainingStatus } from '../services/api'

export function useTraining() {
  const [status, setStatus] = useState<TrainingStatus>()
  const [online, setOnline] = useState(false)

  useEffect(() => {
    let closed = false
    let socket: WebSocket | undefined
    let retry: ReturnType<typeof setTimeout>
    const cancel = new AbortController()
    api<TrainingStatus>('/api/training/status', undefined, cancel.signal).then(current => {
      if (!closed) setStatus(previous => previous ?? current)
    }).catch(() => {})

    function connect() {
      const scheme = location.protocol === 'https:' ? 'wss:' : 'ws:'
      socket = new WebSocket(`${scheme}//${location.host}/ws/training`)
      socket.onopen = () => { if (!closed) setOnline(true) }
      socket.onmessage = event => { if (!closed) setStatus(JSON.parse(event.data)) }
      socket.onclose = () => {
        if (closed) return
        setOnline(false)
        retry = setTimeout(connect, 1400)
      }
      socket.onerror = () => socket?.close()
    }
    connect()
    return () => {
      closed = true
      cancel.abort()
      clearTimeout(retry)
      socket?.close()
    }
  }, [])

  return { status, online }
}
