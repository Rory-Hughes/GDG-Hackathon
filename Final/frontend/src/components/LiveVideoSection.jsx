import React, { useEffect, useMemo, useRef, useState } from 'react'
import { CheckCircle2, Video, AlertTriangle } from 'lucide-react'
import ParkingMap from './ParkingMap'

export default function LiveVideoSection() {
  const videoRef = useRef(null)
  const [replay, setReplay] = useState(null)
  const [currentTime, setCurrentTime] = useState(0)
  const [error, setError] = useState(null)

  useEffect(() => {
    fetch('/api/live-clip/replay')
      .then((r) => {
        if (!r.ok) throw new Error('Replay data unavailable')
        return r.json()
      })
      .then((d) => setReplay(d))
      .catch((err) => setError(err.message))
  }, [])

  const activeSample = useMemo(() => {
    if (!replay?.samples?.length) return null
    let found = replay.samples[0]
    for (const s of replay.samples) {
      if (s.timeSec <= currentTime) found = s
      else break
    }
    return found
  }, [replay, currentTime])

  const occupiedSet = useMemo(
    () => new Set(activeSample?.occupiedIds || []),
    [activeSample]
  )

  const spotIds = replay?.spotIds || []
  const capacity = spotIds.length
  const occupiedCount = occupiedSet.size
  const availableCount = Math.max(0, capacity - occupiedCount)
  const [frameW, frameH] = replay?.frameSize || [384, 304]

  const spaces = spotIds.map((id) => ({
    id,
    name: `Stall ${id}`,
    zone_type: 'slot',
    state: occupiedSet.has(id) ? 'occupied' : 'available',
    confidence: 0.96,
  }))

  return (
    <div className="space-y-5">
      {error && (
        <div className="rounded-xl bg-amber-500/10 border border-amber-500/30 p-4 text-xs text-amber-200 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-amber-400" />
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Calibrated Live Video + SVG Stall Overlay */}
        <div className="lg:col-span-6 bg-[#131924] rounded-2xl border border-slate-800 p-4 sm:p-5 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Video className="w-4 h-4 text-blue-400" />
              <h3 className="text-sm font-bold text-white">
                Calibrated Live Parking Clip (Synced AI Feed)
              </h3>
            </div>
            <span className="px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 text-[10px] font-bold">
              2 FPS SYNC
            </span>
          </div>

          <div className="relative rounded-xl overflow-hidden border border-slate-800 bg-black">
            <video
              ref={videoRef}
              src="/api/live-clip/video"
              controls
              autoPlay
              loop
              muted
              playsInline
              onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
              onSeeked={(e) => setCurrentTime(e.currentTarget.currentTime)}
              onError={() => setError('The live parking clip could not be loaded.')}
              className="w-full h-auto block"
            />
            {replay?.stalls && (
              <svg
                viewBox={`0 0 ${frameW} ${frameH}`}
                className="absolute inset-0 w-full h-full pointer-events-none"
              >
                {Object.entries(replay.stalls).map(([id, pts]) => {
                  const isOcc = occupiedSet.has(id)
                  const stroke = isOcc ? '#ef4444' : '#22c55e'
                  const fill = isOcc ? 'rgba(239, 68, 68, 0.22)' : 'rgba(34, 197, 94, 0.20)'
                  const cx = pts.reduce((a, p) => a + p[0], 0) / pts.length
                  const cy = pts.reduce((a, p) => a + p[1], 0) / pts.length
                  return (
                    <g key={id}>
                      <polygon
                        points={pts.map((p) => p.join(',')).join(' ')}
                        fill={fill}
                        stroke={stroke}
                        strokeWidth="2"
                      />
                      <text
                        x={cx}
                        y={cy + 4}
                        textAnchor="middle"
                        fill="#ffffff"
                        fontSize="11"
                        fontWeight="700"
                      >
                        {id}
                      </text>
                    </g>
                  )
                })}
              </svg>
            )}
          </div>
          <p className="text-[11px] text-slate-400">
            Play, pause, or scrub the video timeline — stall states and counters update in real time with temporal smoothing.
          </p>
        </div>

        {/* Synchronized Dark-Mode Occupancy Card */}
        <div className="lg:col-span-6 bg-[#131924] rounded-2xl border border-slate-800 p-5 flex flex-col justify-between space-y-5">
          <div className="flex items-center justify-between">
            <div>
              <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                LIVE VIDEO STREAM • TEMPORAL SMOOTHED
              </div>
              <h2 className="text-xl font-bold text-white mt-0.5">
                Campus Live Video Lot ({currentTime.toFixed(1)}s)
              </h2>
            </div>
            <span
              className={`px-3 py-1 rounded-full text-xs font-semibold border ${
                availableCount === 0
                  ? 'bg-rose-500/20 text-rose-300 border-rose-500/40'
                  : 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
              }`}
            >
              {availableCount === 0 ? 'Full' : 'Available'}
            </span>
          </div>

          <div className="grid grid-cols-3 gap-4 border-b border-slate-800/80 pb-4">
            <div>
              <div className="text-xs text-slate-400">Capacity</div>
              <div className="text-3xl font-bold text-white mt-1">{capacity}</div>
            </div>
            <div>
              <div className="text-xs text-slate-400">Occupied</div>
              <div className="text-3xl font-bold text-white mt-1">{occupiedCount}</div>
            </div>
            <div>
              <div className="text-xs text-slate-400">Available</div>
              <div className="text-3xl font-bold text-emerald-400 mt-1">{availableCount}</div>
            </div>
          </div>

          <ParkingMap overrideSpaces={spaces} />

          <div className="flex items-start gap-2.5 pt-1">
            <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0 mt-0.5" />
            <div>
              <div className="text-sm font-bold text-white">
                {availableCount === 0 ? 'Lot currently full' : 'Good time to visit'}
              </div>
              <p className="text-xs text-slate-400 mt-0.5">
                {availableCount === 0
                  ? 'All 6 calibrated stalls are occupied at this timestamp.'
                  : `${availableCount} of ${capacity} parking spaces currently available.`}
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
