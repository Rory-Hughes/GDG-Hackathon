import React, { useCallback, useEffect, useState } from 'react'
import {
  AlertTriangle,
  Car,
  CheckCircle2,
  Compass,
  Database,
  ShieldCheck,
  Sparkles,
  Video,
  Wrench,
} from 'lucide-react'
import ParkingMap from './components/ParkingMap'
import DeveloperView from './components/DeveloperView'
import DatasetExplorerView from './components/DatasetExplorerView'
import LiveVideoSection from './components/LiveVideoSection'

const LEVEL_PILL = {
  'Plenty of Parking': 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40',
  'Moderate Availability': 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40',
  'Limited Availability': 'bg-amber-500/20 text-amber-300 border-amber-500/40',
  Full: 'bg-rose-500/20 text-rose-300 border-rose-500/40',
  Unavailable: 'bg-slate-700 text-slate-300 border-slate-600',
}

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard')
  const [lots, setLots] = useState([])
  const [selectedLotId, setSelectedLotId] = useState('lot-a')
  const [selectedLot, setSelectedLot] = useState(null)
  const [sliderPct, setSliderPct] = useState(null)
  const [geminiInsight, setGeminiInsight] = useState(null)
  const [loadingGemini, setLoadingGemini] = useState(false)
  const [wsConnected, setWsConnected] = useState(false)

  const fetchDashboard = useCallback(async (lotId = selectedLotId) => {
    try {
      const [lotsRes, detailRes] = await Promise.all([
        fetch('/api/lots'),
        fetch(`/api/lots/${lotId}`),
      ])
      if (lotsRes.ok) setLots(await lotsRes.json())
      if (detailRes.ok) {
        const d = await detailRes.json()
        setSelectedLot(d)
        setSliderPct(Math.round(d.occupancy_rate || 0))
      }
    } catch {
      // ignore transient errors
    }
  }, [selectedLotId])

  useEffect(() => {
    fetchDashboard(selectedLotId)
  }, [selectedLotId, fetchDashboard])

  useEffect(() => {
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/lots?lot_id=${selectedLotId}`)
    ws.onopen = () => setWsConnected(true)
    ws.onclose = () => setWsConnected(false)
    ws.onmessage = (evt) => {
      try {
        const data = JSON.parse(evt.data)
        if (data.lots) setLots(data.lots)
        if (data.selected) {
          setSelectedLot(data.selected)
          setSliderPct(Math.round(data.selected.occupancy_rate || 0))
        }
      } catch {
        // ignore
      }
    }
    return () => ws.close()
  }, [selectedLotId])

  const handleOccupancySlider = async (pct) => {
    setSliderPct(pct)
    const res = await fetch(`/api/lots/${selectedLotId}/set-occupancy`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ occupancy_pct: pct }),
    })
    if (res.ok) {
      const updated = await res.json()
      setSelectedLot(updated)
    }
  }

  const askGemini = async () => {
    setLoadingGemini(true)
    try {
      const res = await fetch('/api/recommendations?use_gemini=true')
      if (res.ok) {
        const data = await res.json()
        setGeminiInsight(
          data.gemini_summary ||
            `${data.deterministic_summary} (Set GEMINI_API_KEY in .env to enable Gemini natural-language comparison.)`
        )
      }
    } finally {
      setLoadingGemini(false)
    }
  }

  const bestLot = lots.find((l) => l.is_recommended)
  const isWarning =
    selectedLot &&
    (selectedLot.camera_status !== 'connected' ||
      selectedLot.is_stale ||
      selectedLot.availability_level === 'Unavailable')

  return (
    <div className="min-h-screen bg-[#0b0f17] text-slate-100 flex flex-col">
      {/* Top Bar matching reference screenshot */}
      <header className="border-b border-slate-800/80 bg-[#0e131d]/90 backdrop-blur sticky top-0 z-30">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 py-3.5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-blue-600 text-white flex items-center justify-center shadow-lg shadow-blue-600/25">
              <Car className="w-6 h-6" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-lg font-bold tracking-tight text-white">CampusPark AI</h1>
                <span
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold border ${
                    wsConnected
                      ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
                      : 'bg-amber-500/15 text-amber-300 border-amber-500/30'
                  }`}
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      wsConnected ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
                    }`}
                  />
                  {wsConnected ? 'LIVE' : 'SYNCING'}
                </span>
              </div>
              <p className="text-xs text-slate-400">Find a spot before you arrive.</p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <div className="inline-flex rounded-xl bg-[#161e2b] border border-slate-800 p-1">
              <button
                onClick={() => setActiveTab('dashboard')}
                className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                  activeTab === 'dashboard'
                    ? 'bg-blue-600 text-white shadow-sm'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                <Compass className="w-3.5 h-3.5" /> Live Dashboard
              </button>
              <button
                onClick={() => setActiveTab('live_video')}
                className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                  activeTab === 'live_video'
                    ? 'bg-blue-600 text-white shadow-sm'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                <Video className="w-3.5 h-3.5" /> Live Video
              </button>
              <button
                onClick={() => setActiveTab('dataset')}
                className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                  activeTab === 'dataset'
                    ? 'bg-blue-600 text-white shadow-sm'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                <Database className="w-3.5 h-3.5" /> Dataset Explorer
              </button>
              <button
                onClick={() => setActiveTab('developer')}
                className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                  activeTab === 'developer'
                    ? 'bg-blue-600 text-white shadow-sm'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                <Wrench className="w-3.5 h-3.5" /> Developer & CV
              </button>
            </div>
          </div>
        </div>
      </header>

      <main className="max-w-6xl w-full mx-auto px-4 sm:px-6 py-6 space-y-6 flex-1">
        {activeTab === 'live_video' && <LiveVideoSection />}
        {activeTab === 'dataset' && <DatasetExplorerView />}

        {activeTab !== 'dataset' && activeTab !== 'live_video' && (
          <>
            {/* Multi-Lot Selector Strip */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              {lots.map((l) => {
                const active = l.lot_id === selectedLotId
                return (
                  <button
                    key={l.lot_id}
                    onClick={() => setSelectedLotId(l.lot_id)}
                    className={`text-left rounded-xl p-3.5 border transition cursor-pointer ${
                      active
                        ? 'bg-[#151d2b] border-blue-500 ring-1 ring-blue-500/40'
                        : 'bg-[#111621] border-slate-800 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-sm text-white truncate">{l.name}</span>
                      {l.is_recommended && (
                        <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[10px] font-bold">
                          BEST
                        </span>
                      )}
                    </div>
                    <div className="mt-2 flex items-baseline justify-between">
                      <span className="text-lg font-bold text-emerald-400">
                        {l.available_spaces}
                        <span className="text-xs text-slate-400 font-normal ml-1">
                          / {l.total_capacity} open
                        </span>
                      </span>
                      <span className="text-xs text-slate-400">{l.occupancy_rate}% full</span>
                    </div>
                  </button>
                )
              })}
            </div>

            {activeTab === 'dashboard' && selectedLot && (
              <div className="bg-[#131924] rounded-2xl border border-slate-800 p-5 sm:p-6 space-y-5 shadow-xl">
                {/* Card Header */}
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                      {selectedLot.mode === 'simulation'
                        ? 'SIMULATED LIVE DASHBOARD'
                        : 'AI COMPUTER VISION LIVE DASHBOARD'}
                    </div>
                    <h2 className="text-xl font-bold text-white mt-0.5">{selectedLot.name}</h2>
                  </div>

                  <div className="flex items-center gap-2">
                    <span
                      className={`px-3 py-1 rounded-full text-xs font-semibold border ${
                        LEVEL_PILL[selectedLot.availability_level] || LEVEL_PILL.Unavailable
                      }`}
                    >
                      {selectedLot.availability_level === 'Plenty of Parking' ||
                      selectedLot.availability_level === 'Moderate Availability'
                        ? 'Available'
                        : selectedLot.availability_level}
                    </span>
                  </div>
                </div>

                {isWarning && (
                  <div className="rounded-xl bg-amber-500/10 border border-amber-500/30 p-3.5 flex items-start gap-2.5 text-amber-200 text-xs">
                    <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                    <div>
                      <strong>Warning:</strong> {selectedLot.status_message}. Unknown spaces are not shown as available.
                    </div>
                  </div>
                )}

                {/* Clean 3-column metrics matching reference screenshot */}
                <div className="grid grid-cols-3 gap-4 border-b border-slate-800/80 pb-4">
                  <div>
                    <div className="text-xs text-slate-400">Capacity</div>
                    <div className="text-3xl font-bold text-white mt-1">
                      {selectedLot.total_capacity}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-400">Occupied</div>
                    <div className="text-3xl font-bold text-white mt-1">
                      {selectedLot.occupied_spaces}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-400">Available</div>
                    <div className="text-3xl font-bold text-emerald-400 mt-1">
                      {selectedLot.available_spaces}
                    </div>
                  </div>
                </div>

                {/* Stall Grid */}
                <ParkingMap lot={selectedLot} />

                {/* Occupancy Simulation Slider */}
                <div className="pt-1 space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-300 font-medium">
                      Simulate parking occupancy
                    </span>
                    <span className="font-bold text-white">
                      {sliderPct ?? Math.round(selectedLot.occupancy_rate)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min="0"
                    max="100"
                    step="1"
                    value={sliderPct ?? Math.round(selectedLot.occupancy_rate)}
                    onChange={(e) => handleOccupancySlider(Number(e.target.value))}
                    className="w-full accent-white cursor-pointer"
                  />
                </div>

                {/* Bottom Recommendation Bar */}
                <div className="pt-2 border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-start gap-2.5">
                    <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0 mt-0.5" />
                    <div>
                      <div className="text-sm font-bold text-white">
                        {selectedLot.availability_level === 'Full'
                          ? 'Lot currently full'
                          : selectedLot.availability_level === 'Unavailable'
                            ? 'Live data unavailable'
                            : 'Good time to visit'}
                      </div>
                      <p className="text-xs text-slate-400 mt-0.5">
                        {selectedLot.recommendation}
                        {bestLot && bestLot.lot_id !== selectedLot.lot_id
                          ? ` Best alternative: ${bestLot.name} (${bestLot.available_spaces} open).`
                          : ''}
                      </p>
                    </div>
                  </div>

                  <button
                    onClick={askGemini}
                    disabled={loadingGemini}
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold cursor-pointer transition"
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    {loadingGemini ? 'Analyzing...' : 'AI Lot Advisor'}
                  </button>
                </div>

                {geminiInsight && (
                  <div className="rounded-xl bg-blue-500/10 border border-blue-500/30 p-3 text-xs text-blue-200 flex items-start gap-2">
                    <Sparkles className="w-4 h-4 text-blue-400 shrink-0 mt-0.5" />
                    <span>{geminiInsight}</span>
                  </div>
                )}
              </div>
            )}

            {activeTab === 'developer' && (
              <div className="bg-slate-100 text-slate-900 rounded-2xl p-5">
                <DeveloperView lot={selectedLot} onRefresh={() => fetchDashboard(selectedLotId)} />
              </div>
            )}
          </>
        )}

        <footer className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 pt-2 pb-4">
          <span className="inline-flex items-center gap-1.5">
            <ShieldCheck className="w-3.5 h-3.5 text-blue-400" />
            Privacy-First: No facial recognition, no license plate reading, no permanent raw video storage.
          </span>
          <span>Availability is an AI estimate, not a reservation.</span>
        </footer>
      </main>
    </div>
  )
}
