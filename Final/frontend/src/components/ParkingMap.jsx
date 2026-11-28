import React, { useState } from 'react'
import { CheckCircle2, XCircle, HelpCircle, Image as ImageIcon, Accessibility } from 'lucide-react'

function TopDownCarSvg() {
  return (
    <svg viewBox="0 0 36 60" className="w-4 h-7 mx-auto drop-shadow-sm">
      <rect x="4" y="4" width="28" height="52" rx="7" fill="#991b1b" stroke="#fca5a5" strokeWidth="1.5" />
      <rect x="8" y="13" width="20" height="11" rx="3" fill="#fecaca" opacity="0.85" />
      <rect x="9" y="38" width="18" height="9" rx="2.5" fill="#fecaca" opacity="0.65" />
    </svg>
  )
}

export default function ParkingMap({ lot, overrideSpaces = null }) {
  const [selectedSpace, setSelectedSpace] = useState(null)
  const [showReference, setShowReference] = useState(false)

  const spaces = overrideSpaces || lot?.spaces || []
  const parkable = spaces.filter((s) => s.zone_type !== 'no_parking' && s.zone_type !== 'fire_lane')

  return (
    <div className="bg-[#161e2b] rounded-2xl border border-slate-800 p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div className="flex items-center gap-2 text-xs text-slate-400">
          <span className="font-medium text-slate-200">
            {parkable.length} Parking Spaces
          </span>
          <span>•</span>
          <span>Click any stall for details</span>
        </div>

        {lot && (
          <button
            onClick={() => setShowReference((v) => !v)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-xs font-medium transition cursor-pointer"
          >
            <ImageIcon className="w-3.5 h-3.5 text-blue-400" />
            {showReference ? 'Show Stall Grid' : 'Slot Number Reference'}
          </button>
        )}
      </div>

      {showReference && lot ? (
        <div className="rounded-xl overflow-hidden border border-slate-700 bg-black">
          <img
            src={`/api/lots/${lot.lot_id}/reference`}
            alt={`${lot.name} numbered slot reference`}
            className="w-full h-auto object-contain max-h-[420px] mx-auto"
          />
        </div>
      ) : (
        <div className="grid grid-cols-5 sm:grid-cols-8 md:grid-cols-10 lg:grid-cols-12 gap-2.5">
          {parkable.map((sp) => {
            const state = sp.state || 'unknown'
            const isOcc = state === 'occupied'
            const isAvail = state === 'available'
            const isSelected = selectedSpace?.id === sp.id

            return (
              <button
                key={sp.id}
                onClick={() => setSelectedSpace(sp)}
                title={`${sp.id}: ${state}`}
                className={`group relative h-16 rounded-lg border-2 flex flex-col items-center justify-center transition-all cursor-pointer ${
                  isAvail
                    ? 'bg-emerald-500/90 border-emerald-400 hover:bg-emerald-400 text-emerald-950'
                    : isOcc
                      ? 'bg-rose-500/85 border-rose-400 hover:bg-rose-500 text-white'
                      : 'bg-slate-700/70 border-slate-600 hover:bg-slate-700 text-slate-300'
                } ${isSelected ? 'ring-2 ring-blue-400 ring-offset-2 ring-offset-[#161e2b]' : ''}`}
              >
                {isOcc ? (
                  <TopDownCarSvg />
                ) : isAvail ? (
                  <span className="text-[11px] font-bold tracking-tight">{sp.id}</span>
                ) : (
                  <HelpCircle className="w-4 h-4 text-slate-300" />
                )}
                {sp.zone_type === 'handicapped' && (
                  <span className="absolute top-0.5 right-0.5 bg-blue-600 text-white rounded px-1 text-[9px] font-bold">
                    ADA
                  </span>
                )}
              </button>
            )
          })}
        </div>
      )}

      {/* Legend */}
      <div className="mt-4 flex flex-wrap items-center justify-center gap-6 text-xs text-slate-300">
        <span className="inline-flex items-center gap-2">
          <span className="w-3.5 h-3.5 rounded border-2 border-emerald-400 bg-emerald-500/30 inline-block" />
          Available
        </span>
        <span className="inline-flex items-center gap-2">
          <span className="w-3.5 h-3.5 rounded border-2 border-rose-400 bg-rose-500/30 inline-block" />
          Occupied
        </span>
        <span className="inline-flex items-center gap-2">
          <span className="w-3.5 h-3.5 rounded border-2 border-slate-500 bg-slate-600/40 inline-block" />
          Unknown
        </span>
      </div>

      {selectedSpace && (
        <div className="mt-4 p-3 rounded-xl bg-[#0f1520] border border-slate-800 flex flex-wrap items-center justify-between gap-3 text-xs">
          <div className="flex items-center gap-2">
            {selectedSpace.state === 'available' ? (
              <CheckCircle2 className="w-4 h-4 text-emerald-400" />
            ) : selectedSpace.state === 'occupied' ? (
              <XCircle className="w-4 h-4 text-rose-400" />
            ) : (
              <HelpCircle className="w-4 h-4 text-slate-400" />
            )}
            <span className="font-semibold text-white">{selectedSpace.name || selectedSpace.id}</span>
            <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 font-mono">
              {selectedSpace.id}
            </span>
            {selectedSpace.zone_type === 'handicapped' && (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-blue-500/20 text-blue-300">
                <Accessibility className="w-3.5 h-3.5" /> ADA
              </span>
            )}
          </div>
          <div className="flex items-center gap-3 text-slate-300">
            <span className="capitalize font-semibold">{selectedSpace.state}</span>
            <span>Confidence: <strong>{Math.round((selectedSpace.confidence || 0) * 100)}%</strong></span>
          </div>
        </div>
      )}
    </div>
  )
}
