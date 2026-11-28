import React, { useEffect, useState } from 'react'
import {
  ChevronLeft,
  ChevronRight,
  Play,
  Pause,
  CheckCircle2,
  Database,
  Eye,
  Cpu,
  Upload,
  X,
} from 'lucide-react'
import ParkingMap from './ParkingMap'

export default function DatasetExplorerView() {
  const [summary, setSummary] = useState(null)
  const [split, setSplit] = useState('test')
  const [index, setIndex] = useState(0)
  const [item, setItem] = useState(null)
  const [annotated, setAnnotated] = useState(true)
  const [autoPlay, setAutoPlay] = useState(false)
  const [uploadedResult, setUploadedResult] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [uploadError, setUploadError] = useState('')

  useEffect(() => {
    fetch('/api/dataset/summary')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setSummary(d))
      .catch(() => {})
  }, [])

  useEffect(() => {
    if (uploadedResult) return
    fetch(`/api/dataset/item?split=${split}&index=${index}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setItem(d))
      .catch(() => {})
  }, [split, index, uploadedResult])

  useEffect(() => {
    if (!autoPlay || !item?.total_images || uploadedResult) return
    const timer = setInterval(() => {
      setIndex((prev) => (prev + 1) % item.total_images)
    }, 1800)
    return () => clearInterval(timer)
  }, [autoPlay, item?.total_images, uploadedResult])

  const handleImageUpload = async (e) => {
    const file = e.target.files?.[0]
    if (!file) return
    setUploading(true)
    setUploadError('')
    try {
      const form = new FormData()
      form.append('file', file)
      const res = await fetch('/api/dataset/upload-image', {
        method: 'POST',
        body: form,
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({}))
        throw new Error(err.detail || 'Upload failed')
      }
      const data = await res.json()
      setUploadedResult(data)
      setAutoPlay(false)
    } catch (err) {
      setUploadError(err.message)
    } finally {
      setUploading(false)
    }
  }

  const totalImgs = item?.total_images || summary?.splits?.[split] || 1
  const quickThumbs = Array.from({ length: Math.min(6, totalImgs) }, (_, k) => k)

  return (
    <div className="space-y-5">
      {/* Top Controls Bar */}
      <div className="bg-[#131924] rounded-2xl border border-slate-800 p-4 sm:p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Database className="w-4 h-4 text-blue-400" />
            <h2 className="text-base font-bold text-white">
              {summary?.dataset_name || 'Real Parking Dataset Explorer'}
            </h2>
          </div>
          <p className="text-xs text-slate-400 mt-0.5">
            Switch between actual dataset images or upload any parking lot photo for instant AI detection.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {['test', 'valid', 'train'].map((sp) => (
            <button
              key={sp}
              onClick={() => {
                setUploadedResult(null)
                setSplit(sp)
                setIndex(0)
              }}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold capitalize border transition cursor-pointer ${
                !uploadedResult && split === sp
                  ? 'bg-blue-600 text-white border-blue-500'
                  : 'bg-slate-800/80 text-slate-300 border-slate-700 hover:bg-slate-800'
              }`}
            >
              {sp} ({summary?.splits?.[sp] ?? '—'})
            </button>
          ))}

          <label className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold cursor-pointer transition">
            <Upload className="w-3.5 h-3.5" />
            {uploading ? 'Analyzing...' : 'Upload Image'}
            <input
              type="file"
              accept=".jpg,.jpeg,.png,.webp"
              onChange={handleImageUpload}
              className="hidden"
            />
          </label>
        </div>
      </div>

      {uploadError && (
        <div className="rounded-xl bg-rose-500/15 border border-rose-500/30 p-3 text-xs text-rose-200">
          {uploadError}
        </div>
      )}

      {/* Uploaded Image Result View */}
      {uploadedResult ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-6 bg-[#131924] rounded-2xl border border-slate-800 p-4 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-white">
                Uploaded: {uploadedResult.filename} ({uploadedResult.width}×{uploadedResult.height})
              </span>
              <button
                onClick={() => setUploadedResult(null)}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 cursor-pointer"
              >
                <X className="w-3.5 h-3.5" /> Back to Dataset
              </button>
            </div>
            <img
              src={uploadedResult.annotated_data_url}
              alt="Uploaded parking detection"
              className="w-full h-auto rounded-xl border border-slate-800 object-contain max-h-[420px] bg-black"
            />
          </div>

          <div className="lg:col-span-6 bg-[#131924] rounded-2xl border border-slate-800 p-5 flex flex-col justify-between space-y-5">
            <div className="flex items-center justify-between">
              <div>
                <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                  CUSTOM IMAGE • YOLO11N VEHICLE DETECTION
                </div>
                <h3 className="text-lg font-bold text-white mt-0.5">Uploaded Photo Analysis</h3>
              </div>
              <span className="px-3 py-1 rounded-full bg-blue-500/20 text-blue-300 border border-blue-500/40 text-xs font-bold">
                {uploadedResult.latency_ms} ms
              </span>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <div className="text-xs text-slate-400">Detected Vehicles</div>
                <div className="text-3xl font-bold text-white mt-1">
                  {uploadedResult.detected_vehicles}
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-400">Inference Model</div>
                <div className="text-sm font-semibold text-emerald-400 mt-2">YOLO11n (CPU)</div>
              </div>
            </div>

            <ParkingMap overrideSpaces={uploadedResult.spaces} />

            <div className="flex items-start gap-2.5 pt-1">
              <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0 mt-0.5" />
              <p className="text-xs text-slate-300">{uploadedResult.recommendation}</p>
            </div>
          </div>
        </div>
      ) : (
        <>
          {/* Navigation, Quick Thumbnail Switcher & Playback */}
          <div className="bg-[#131924] rounded-2xl border border-slate-800 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <button
                  onClick={() => setIndex((i) => (i - 1 + totalImgs) % totalImgs)}
                  className="inline-flex items-center gap-1 px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold border border-slate-700 cursor-pointer"
                >
                  <ChevronLeft className="w-4 h-4" /> Prev
                </button>
                <span className="px-3 py-1.5 rounded-lg bg-[#0b0f17] border border-slate-800 text-xs font-mono text-slate-200">
                  Image {index + 1} / {totalImgs}
                </span>
                <button
                  onClick={() => setIndex((i) => (i + 1) % totalImgs)}
                  className="inline-flex items-center gap-1 px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold border border-slate-700 cursor-pointer"
                >
                  Next <ChevronRight className="w-4 h-4" />
                </button>
                <button
                  onClick={() => setAutoPlay((v) => !v)}
                  className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold border cursor-pointer ${
                    autoPlay
                      ? 'bg-amber-500/20 text-amber-300 border-amber-500/40'
                      : 'bg-blue-600/20 text-blue-300 border-blue-500/40 hover:bg-blue-600/30'
                  }`}
                >
                  {autoPlay ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  {autoPlay ? 'Pause' : 'Auto-Step'}
                </button>
              </div>

              <div className="flex items-center gap-3">
                <button
                  onClick={() => setAnnotated((v) => !v)}
                  className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold border border-slate-700 cursor-pointer"
                >
                  <Eye className="w-3.5 h-3.5 text-emerald-400" />
                  {annotated ? 'Showing AI Boxes' : 'Showing Raw Photo'}
                </button>
                {item && (
                  <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 text-xs font-bold">
                    <Cpu className="w-3.5 h-3.5" />
                    Frame Accuracy: {item.frame_accuracy_pct}% ({item.latency_ms} ms)
                  </span>
                )}
              </div>
            </div>

            {/* Multiple Dataset Images Quick Switcher */}
            <div className="flex items-center gap-2 overflow-x-auto pt-1">
              <span className="text-[11px] text-slate-400 shrink-0">Quick Switch:</span>
              {quickThumbs.map((idx) => (
                <button
                  key={idx}
                  onClick={() => setIndex(idx)}
                  className={`shrink-0 rounded-lg overflow-hidden border-2 transition cursor-pointer ${
                    index === idx ? 'border-blue-500' : 'border-slate-800 opacity-70 hover:opacity-100'
                  }`}
                >
                  <img
                    src={`/api/dataset/image?split=${split}&index=${idx}&annotated=false`}
                    alt={`Sample ${idx + 1}`}
                    className="w-20 h-12 object-cover"
                  />
                </button>
              ))}
            </div>
          </div>

          {item && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
              {/* Actual Dataset Image */}
              <div className="lg:col-span-6 bg-[#131924] rounded-2xl border border-slate-800 p-4 flex flex-col justify-between">
                <div className="flex items-center justify-between mb-3">
                  <span className="text-xs font-semibold text-slate-300 truncate max-w-[70%]">
                    {item.filename}
                  </span>
                  <span className="text-[11px] text-slate-400">
                    {item.width}×{item.height}
                  </span>
                </div>
                <img
                  src={`/api/dataset/image?split=${split}&index=${index}&annotated=${annotated}`}
                  alt={item.filename}
                  className="w-full h-auto rounded-xl border border-slate-800 object-contain max-h-[420px] bg-black"
                />
              </div>

              {/* Matching Dark-Mode Occupancy Card */}
              <div className="lg:col-span-6 bg-[#131924] rounded-2xl border border-slate-800 p-5 flex flex-col justify-between space-y-5">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                      REAL DATASET INFERENCE ({split.toUpperCase()} SPLIT)
                    </div>
                    <h3 className="text-lg font-bold text-white mt-0.5">
                      Frame #{index + 1} Occupancy
                    </h3>
                  </div>
                  <span
                    className={`px-3 py-1 rounded-full text-xs font-bold border ${
                      item.availability_level === 'Full'
                        ? 'bg-rose-500/20 text-rose-300 border-rose-500/40'
                        : item.availability_level === 'Limited Availability'
                          ? 'bg-amber-500/20 text-amber-300 border-amber-500/40'
                          : 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
                    }`}
                  >
                    {item.availability_level}
                  </span>
                </div>

                <div className="grid grid-cols-3 gap-4">
                  <div>
                    <div className="text-xs text-slate-400">Capacity</div>
                    <div className="text-2xl font-bold text-white mt-0.5">{item.total_capacity}</div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-400">Occupied</div>
                    <div className="text-2xl font-bold text-white mt-0.5">
                      {item.occupied_spaces}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-400">Available</div>
                    <div className="text-2xl font-bold text-emerald-400 mt-0.5">
                      {item.available_spaces}
                    </div>
                  </div>
                </div>

                <ParkingMap overrideSpaces={item.spaces} />

                <div className="flex items-start gap-2.5 pt-1">
                  <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0 mt-0.5" />
                  <div>
                    <div className="text-sm font-semibold text-white">{item.availability_level}</div>
                    <p className="text-xs text-slate-400 mt-0.5">{item.recommendation}</p>
                  </div>
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}
