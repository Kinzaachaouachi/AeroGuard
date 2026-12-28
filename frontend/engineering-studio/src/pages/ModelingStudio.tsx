import { useEffect, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { Canvas } from '@react-three/fiber'
import { Grid, OrbitControls } from '@react-three/drei'
import {
  AlertTriangle,
  ArrowLeft,
  Boxes,
  CheckCircle2,
  Cpu,
  Download,
  Eye,
  EyeOff,
  FileBox,
  Layers3,
  Loader2,
  Maximize2,
  MousePointer2,
  RefreshCw,
  Rotate3D,
  Ruler,
  ShieldCheck,
  SlidersHorizontal,
} from 'lucide-react'
import { useApp } from '../app/store'
import { RibModel } from '../features/modeling/RibModel'
import { createModelSpecification, supportsIllustrativeRibPreview } from '../features/modeling/specification'
import { cn } from '../utils'
import type {
  CanonicalGeometryFeature,
  CanonicalGeometryResponse,
  ModelSpecification,
} from '../types'
import { InfoRow, PageHeader, Panel } from '../components/ui'
import { orchestrationApi, downloadBlob } from '../services/orchestrationApi'

const MODES: { id: ModelSpecification['displayMode']; label: string }[] = [
  { id: 'solid', label: 'Solid' },
  { id: 'wireframe', label: 'Wireframe' },
  { id: 'mesh', label: 'Mesh' },
]

function formatNumber(value: number | undefined | null): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 'not reported'
  return Number.isInteger(value) ? String(value) : value.toFixed(3).replace(/0+$/, '').replace(/\.$/, '')
}

function shortHash(value: string | null | undefined): string {
  if (!value) return 'not reported'
  return value.length > 16 ? `${value.slice(0, 12)}...${value.slice(-4)}` : value
}

function canonicalDimensionRows(dimensions: Record<string, number> | null | undefined): { label: string; value: string }[] {
  if (!dimensions) return []
  return Object.entries(dimensions).map(([key, value]) => ({
    label: key.replace(/_mm$/, '').replace(/_/g, ' '),
    value: key.endsWith('_percent') ? `${formatNumber(value)}%` : `${formatNumber(value)} mm`,
  }))
}

function resolveSizeLabel(
  geometry: CanonicalGeometryResponse | null,
  fallback: ModelSpecification['dimensions'],
): string {
  const size = geometry?.metadata?.size_mm ?? geometry?.geometry_result?.metadata?.size_mm
  if (Array.isArray(size) && size.length >= 3) {
    return `${formatNumber(size[0])} x ${formatNumber(size[1])} x ${formatNumber(size[2])} mm`
  }
  const dims = geometry?.metadata?.dimensions ?? geometry?.geometry_result?.metadata?.dimensions
  if (dims) {
    if (typeof dims.chord_mm === 'number' && typeof dims.height_mm === 'number' && typeof dims.sheet_thickness_mm === 'number') {
      return `${formatNumber(dims.chord_mm)} x ${formatNumber(dims.height_mm)} x ${formatNumber(dims.sheet_thickness_mm)} mm`
    }
    if (typeof dims.length_mm === 'number' && typeof dims.width_mm === 'number' && typeof dims.thickness_mm === 'number') {
      return `${formatNumber(dims.length_mm)} x ${formatNumber(dims.width_mm)} x ${formatNumber(dims.thickness_mm)} mm`
    }
  }
  return `${fallback.length} x ${fallback.width} x ${fallback.thickness} mm`
}

function resolveMaterial(
  geometry: CanonicalGeometryResponse | null,
  fallback: string,
): string {
  const spec = geometry?.specification as Record<string, unknown> | null
  const materialRef = (spec?.material_reference ?? null) as Record<string, unknown> | null
  if (materialRef && typeof materialRef.material_name === 'string') return materialRef.material_name
  const metaMaterial = geometry?.metadata?.material ?? geometry?.geometry_result?.metadata?.material
  return typeof metaMaterial === 'string' && metaMaterial ? metaMaterial : fallback
}

function hasStepArtifactInState(state: Awaited<ReturnType<typeof orchestrationApi.getExecution>>): boolean {
  return Boolean(state.tool_executions?.some((exec: Record<string, unknown>) =>
    Array.isArray(exec.artifacts) &&
    exec.artifacts.some((artifact: Record<string, unknown>) =>
      String(artifact.relative_path || '').toLowerCase().endsWith('.step'),
    ),
  ))
}

function hasGlbArtifactInState(state: Awaited<ReturnType<typeof orchestrationApi.getExecution>>): boolean {
  return Boolean(state.tool_executions?.some((exec: Record<string, unknown>) =>
    Array.isArray(exec.artifacts) &&
    exec.artifacts.some((artifact: Record<string, unknown>) =>
      String(artifact.relative_path || '').toLowerCase().endsWith('.glb'),
    ),
  ))
}

export default function ModelingStudio() {
  const { projectId } = useParams()
  const navigate = useNavigate()
  const { getProject, updateProject, showToast } = useApp()
  const project = getProject(projectId)
  const [resetKey, setResetKey] = useState(0)
  const [refreshKey, setRefreshKey] = useState(0)
  const [downloading, setDownloading] = useState<'step' | 'glb' | null>(null)
  const [stepAvailable, setStepAvailable] = useState(false)
  const [glbAvailable, setGlbAvailable] = useState(false)
  const [geometry, setGeometry] = useState<CanonicalGeometryResponse | null>(null)
  const [glbBuffer, setGlbBuffer] = useState<ArrayBuffer | null>(null)
  const [geometryLoading, setGeometryLoading] = useState(false)
  const [geometryError, setGeometryError] = useState<string | null>(null)
  const [glbError, setGlbError] = useState<string | null>(null)

  useEffect(() => {
    if (project && !project.model) {
      updateProject(project.id, { model: createModelSpecification(project.requirements, project.results, project.name) })
    }
  }, [project?.id])

  const execId = project?.activeExecutionId
  const hasExecId = typeof execId === 'string' && execId.length > 0

  useEffect(() => {
    if (!hasExecId) {
      setGeometry(null)
      setGlbBuffer(null)
      setStepAvailable(false)
      setGlbAvailable(false)
      setGeometryError(null)
      setGlbError(null)
      return
    }
    let cancelled = false
    setGeometryLoading(true)
    setGeometryError(null)
    setGlbError(null)
    setGlbBuffer(null)
    ;(async () => {
      try {
        const state = await orchestrationApi.getExecution(execId)
        if (cancelled) return
        let geometryResponse: CanonicalGeometryResponse | null = null
        try {
          geometryResponse = await orchestrationApi.getGeometry(execId)
        } catch {
          geometryResponse = null
        }
        if (cancelled) return
        setGeometry(geometryResponse)
        const geometryResult = geometryResponse?.geometry_result ?? state.geometry_result ?? null
        const canonicalSucceeded =
          geometryResponse?.geometry_status === 'succeeded' &&
          Boolean(geometryResult?.step_artifact)
        const canonicalGlb =
          canonicalSucceeded &&
          Boolean(geometryResponse?.geometry_result?.glb_artifact)
        setStepAvailable(canonicalSucceeded || hasStepArtifactInState(state))
        setGlbAvailable(canonicalGlb || hasGlbArtifactInState(state))

        if (canonicalGlb) {
          try {
            const blob = await orchestrationApi.downloadGlbArtifact(execId)
            if (cancelled) return
            const buffer = await blob.arrayBuffer()
            if (!cancelled) setGlbBuffer(buffer)
          } catch (error) {
            if (!cancelled) {
              setGlbError(error instanceof Error ? error.message : 'Unable to load the validated GLB artifact.')
            }
          }
        }
      } catch (error) {
        if (!cancelled) {
          setGeometry(null)
          setGeometryError(error instanceof Error ? error.message : 'Unable to load execution geometry metadata.')
          setStepAvailable(false)
          setGlbAvailable(false)
        }
      } finally {
        if (!cancelled) setGeometryLoading(false)
      }
    })()
    return () => { cancelled = true }
  }, [execId, hasExecId, refreshKey])

  const req = project?.requirements
  const res = project?.results
  const model = project?.model ?? createModelSpecification(
    req ?? {
      description: '',
      componentType: '',
      objectives: '',
      operatingConditions: '',
      performanceRequirements: '',
      constraints: '',
      images: [],
      dimensions: { length: 100, width: 50, thickness: 10, span: 0 },
      materialPreference: '',
      appliedLoad: 0,
      maxAllowableStress: 0,
      maxWeight: 0,
      manufacturingConstraints: '',
    },
    res,
    project?.name ?? '',
  )

  const updateModel = (update: Partial<ModelSpecification>) =>
    updateProject(project!.id, (current: any) => ({
      ...current,
      model: { ...(current.model ?? model), ...update },
    }))

  const toggleFeature = (id: string) =>
    updateModel({
      features: model.features.map((feature) => (feature.id === id ? { ...feature, visible: !feature.visible } : feature)),
    })

  const geometryResult = geometry?.geometry_result ?? null
  const geometryStatus = geometry?.geometry_status ?? geometryResult?.status ?? 'not_generated'
  const hasCanonicalGeometry = geometryStatus === 'succeeded' && Boolean(geometryResult?.step_artifact)
  const geometrySpec = geometry?.specification as Record<string, unknown> | null
  const geometryKind = (geometrySpec?.geometry_kind as string | undefined) ?? null
  const unsupportedGeometryKind =
    geometryKind && !supportsIllustrativeRibPreview(geometryKind) ? geometryKind : null
  const specDimensions = ((geometrySpec?.dimensions as Record<string, unknown> | undefined)?.values ?? null) as Record<string, number> | null
  const canonicalDimensions = geometry?.metadata?.dimensions ?? geometryResult?.metadata?.dimensions ?? specDimensions
  const dimensionRows = canonicalDimensionRows(canonicalDimensions)
  const sizeLabel = resolveSizeLabel(geometry, model.dimensions)
  const materialName = resolveMaterial(geometry, model.material)
  const features: CanonicalGeometryFeature[] =
    geometry?.features ?? geometryResult?.features ?? geometry?.metadata?.features ?? []
  const validationReport = geometry?.validation_report ?? geometryResult?.validation_report ?? null
  const validationChecks = validationReport?.checks ?? []
  const assumptions = geometry?.assumptions ?? geometryResult?.assumptions ?? []
  const provenance = geometry?.geometry_provenance ?? null
  const engineLabel = provenance?.geometry_engine
    ? `${provenance.geometry_engine}${provenance.geometry_engine_version ? ` ${provenance.geometry_engine_version}` : ''}`
    : 'not reported'
  const componentLabel =
    (typeof geometrySpec?.component_identity === 'string' && geometrySpec.component_identity) ||
    (geometry?.metadata?.component_identity ?? model.componentName)

  // Canonical geometry is required whenever we have an execution and geometry
  // was requested. Never fall back to illustrative procedural geometry when
  // canonical generation failed — show the actual error instead.
  const canonicalRequired = hasExecId && geometryLoading === false && (
    geometryStatus === 'succeeded' ||
    geometryStatus === 'failed' ||
    geometryStatus === 'degraded' ||
    geometryStatus === 'needs_clarification' ||
    geometryStatus === 'not_generated'
  )

  const handleDownloadStep = async () => {
    if (!hasExecId) return
    setDownloading('step')
    try {
      const blob = await orchestrationApi.downloadStepArtifact(execId)
      downloadBlob(blob, `${execId}-geometry.step`)
      showToast('STEP download complete', 'Canonical geometry STEP saved to your downloads folder.', 'success')
    } catch (error: any) {
      showToast('STEP download failed', error?.message || 'Unable to download geometry file.', 'warning')
    } finally {
      setDownloading(null)
    }
  }

  const handleDownloadGlb = async () => {
    if (!hasExecId) return
    setDownloading('glb')
    try {
      const blob = await orchestrationApi.downloadGlbArtifact(execId)
      downloadBlob(blob, `${execId}-geometry.glb`)
      showToast('GLB download complete', 'Canonical geometry GLB saved to your downloads folder.', 'success')
    } catch (error: any) {
      showToast('GLB download failed', error?.message || 'Unable to download geometry file.', 'warning')
    } finally {
      setDownloading(null)
    }
  }

  const handleRefreshGeometry = () => {
    if (!hasExecId) return
    setRefreshKey((key) => key + 1)
    setResetKey((key) => key + 1)
    showToast('Refreshing geometry', 'Reloading canonical geometry metadata and validated artifacts for this execution.', 'info')
  }

  if (!project) {
    return <div className="panel p-10 text-center text-sm text-slate-400">Project not found.</div>
  }

  const geometryMessage = (() => {
    if (!hasExecId) return 'No orchestration execution is associated with this project.'
    if (geometryLoading) return 'Loading canonical geometry metadata...'
    if (geometryError) return geometryError
    if (geometryStatus === 'needs_clarification') {
      const rawQuestions = geometryResult?.clarification_questions ?? geometryResult?.issues
      const questions = Array.isArray(rawQuestions) ? rawQuestions : []
      const detail = questions.length > 0
        ? ` Missing dimensions: ${questions.join('; ')}.`
          : (geometryResult?.error || (Array.isArray(geometryResult?.issues) ? geometryResult.issues.join('; ') : null)) || 'Canonical geometry requires clarification before generation.'
      return detail
    }
    if (geometryStatus === 'failed' || geometryStatus === 'degraded') {
      return geometryResult?.error || (Array.isArray(geometryResult?.issues) ? geometryResult.issues.join('; ') : null) || `Canonical geometry generation ${geometryStatus}.`
    }
    if (!hasCanonicalGeometry) return 'Canonical geometry has not been generated for this execution yet.'
    return null
  })()

  return (
    <div className="animate-fade-in">
      <PageHeader
        eyebrow="3D visualization"
        title="3D Modeling Studio"
        description="Interactive visualization of the canonical Geometry Agent artifact shared by CAD, CFD, FEA, optimization and visualization."
        actions={
          <>
            <button onClick={() => navigate(`/results/${project.id}`)} className="btn-ghost">
              <ArrowLeft className="h-4 w-4" />
              Back to results
            </button>
            <button
              onClick={handleRefreshGeometry}
              className="btn-ghost"
              disabled={!hasExecId || geometryLoading || downloading !== null}
            >
              <RefreshCw className={cn('h-4 w-4', geometryLoading && 'animate-spin')} />
              Refresh geometry
            </button>
            <button
              onClick={handleDownloadGlb}
              className="btn-ghost"
              disabled={!glbAvailable || downloading !== null}
            >
              <Download className="h-3.5 w-3.5" />
              {downloading === 'glb' ? 'Downloading...' : 'Download GLB'}
            </button>
            <button
              onClick={handleDownloadStep}
              className="btn-ghost"
              disabled={!stepAvailable || downloading !== null}
            >
              <Download className="h-3.5 w-3.5" />
              {downloading === 'step' ? 'Downloading...' : 'Download STEP'}
            </button>
          </>
        }
      />

      {geometryMessage && (
        <div className="mb-4 flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/[0.04] px-3 py-2 text-[11px] text-amber-300">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span>{geometryMessage}</span>
        </div>
      )}

      <div className="space-y-4">
        <div className="panel flex h-[clamp(300px,44vh,500px)] flex-col overflow-hidden bg-navy-950">
          <div className="relative min-h-0 flex-1">
            <Canvas key={resetKey} shadows dpr={[1, 2]} camera={{ position: [5.4, 2.8, 6.6], fov: 42 }} gl={{ antialias: true }}>
              <color attach="background" args={['#080f1c']} />
              <fog attach="fog" args={['#080f1c', 14, 32]} />
              <ambientLight intensity={0.55} />
              <directionalLight position={[6, 8, 5]} intensity={1.6} castShadow />
              <directionalLight position={[-5, 3, -4]} intensity={0.5} color="#4da3ff" />
              <pointLight position={[0, -3, 4]} intensity={0.35} color="#4fd8e8" />
              {model.showGrid && (
                <Grid
                  args={[30, 30]}
                  cellSize={0.5}
                  cellThickness={0.5}
                  cellColor="#1d3552"
                  sectionSize={2}
                  sectionThickness={1}
                  sectionColor="#2b8cff"
                  fadeDistance={24}
                  fadeStrength={1.2}
                  infiniteGrid
                />
              )}
              {model.showAxes && <axesHelper args={[2.5]} />}
              <RibModel
                spec={model}
                glbBuffer={glbBuffer}
                canonicalRequired={canonicalRequired}
                geometryKind={geometryKind ?? undefined}
                onGlbError={(message) => setGlbError(message)}
              />
              <OrbitControls makeDefault enableDamping dampingFactor={0.08} minDistance={3} maxDistance={22} target={[0, 0, 0]} />
            </Canvas>

            {(geometryLoading || (hasCanonicalGeometry && glbAvailable && !glbBuffer && !glbError)) && (
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                <div className="flex items-center gap-2 rounded-lg border border-white/[0.08] bg-navy-950/80 px-3 py-2 text-xs text-slate-300 backdrop-blur-sm">
                  <Loader2 className="h-4 w-4 animate-spin text-electric-400" />
                  Loading validated canonical GLB...
                </div>
              </div>
            )}

            {glbError && (
              <div className="absolute left-1/2 top-4 max-w-[80%] -translate-x-1/2 rounded-lg border border-red-500/30 bg-navy-950/90 px-3 py-2 text-[11px] text-red-300 backdrop-blur-sm">
                Validated GLB could not be displayed: {glbError}
              </div>
            )}

            {unsupportedGeometryKind && !glbBuffer && !canonicalRequired && !geometryLoading && (
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-4">
                <div className="flex max-w-md items-center gap-2 rounded-lg border border-amber-500/30 bg-navy-950/85 px-4 py-3 text-[11px] text-amber-300 backdrop-blur-sm">
                  <AlertTriangle className="h-4 w-4 shrink-0" />
                  <span>3D visualization not yet available for "{unsupportedGeometryKind}" geometry.</span>
                </div>
              </div>
            )}

            <div className="pointer-events-none absolute inset-x-3 top-3 flex flex-wrap items-start justify-between gap-2 sm:inset-x-4 sm:top-4">
              <div className="min-w-0 rounded-lg border border-white/[0.08] bg-navy-950/75 px-3 py-2 backdrop-blur-sm">
                <p className="flex items-center gap-2 text-xs font-semibold text-slate-100">
                  <Boxes className="h-3.5 w-3.5 shrink-0 text-electric-400" />
                  <span className="truncate">{componentLabel}</span>
                </p>
                <p className="mt-1 truncate font-mono text-[10px] text-slate-500">
                  {sizeLabel} | {materialName}
                </p>
                <p className="mt-0.5 flex items-center gap-1.5 text-[10px] text-slate-500">
                  <span className={cn('h-1.5 w-1.5 shrink-0 rounded-full', hasCanonicalGeometry ? 'bg-success-400' : 'bg-amber-400')} />
                  {hasCanonicalGeometry ? 'Canonical GLB (validated artifact)' : 'Illustrative preview only'}
                </p>
              </div>

              <div className="pointer-events-auto flex shrink-0 gap-1 rounded-lg border border-white/[0.08] bg-navy-950/75 p-1 backdrop-blur-sm">
                {MODES.map((mode) => (
                  <button
                    key={mode.id}
                    onClick={() => updateModel({ displayMode: mode.id })}
                    className={cn(
                      'rounded-md px-2.5 py-1.5 text-[10px] font-medium transition-colors',
                      model.displayMode === mode.id ? 'bg-electric-500/20 text-electric-400' : 'text-slate-500 hover:text-slate-200',
                    )}
                  >
                    {mode.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="pointer-events-none absolute inset-x-3 bottom-3 flex flex-wrap items-end justify-between gap-2 sm:inset-x-4 sm:bottom-4">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-lg border border-white/[0.08] bg-navy-950/75 px-3 py-2 text-[10px] text-slate-400 backdrop-blur-sm">
                <span className="flex items-center gap-1.5"><MousePointer2 className="h-3 w-3" />Drag to rotate</span>
                <span className="flex items-center gap-1.5"><Maximize2 className="h-3 w-3" />Scroll to zoom</span>
                <span className="hidden items-center gap-1.5 sm:flex"><Rotate3D className="h-3 w-3" />Right-drag to pan</span>
              </div>

              <button
                onClick={() => setResetKey((key) => key + 1)}
                className="pointer-events-auto rounded-lg border border-white/[0.08] bg-navy-950/80 px-2.5 py-1.5 text-[10px] text-slate-400 backdrop-blur-sm transition-colors hover:text-white"
              >
                Reset view
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 border-t border-white/[0.06] bg-cyanx-500/[0.04] px-3.5 py-2">
            <p className="flex items-center gap-2 text-[11px] text-cyanx-400">
              <Layers3 className="h-3.5 w-3.5 shrink-0" />
              {hasCanonicalGeometry
                ? 'Displaying the validated canonical GLB generated from the versioned geometry specification.'
                : 'Illustrative procedural preview only; production geometry is not available for this execution.'}
            </p>
            <span className="font-mono text-[10px] text-slate-600">RENDER MODE: {model.displayMode.toUpperCase()}</span>
          </div>
        </div>

        <div className="grid items-start gap-4 md:grid-cols-2 xl:grid-cols-3">
          {/* Column 1: geometry status + dimensions/view */}
          <div className="flex min-w-0 flex-col gap-4">
            <Panel title="Geometry status" subtitle="Canonical Geometry Agent" bodyClassName="p-3">
              <div className="mb-2 flex items-center justify-between gap-2">
                <span className="text-xs text-slate-400">Status</span>
                <span
                  className={cn(
                    'badge',
                    hasCanonicalGeometry ? 'badge-green' : geometryStatus === 'failed' ? 'badge-amber' : 'badge-neutral',
                  )}
                >
                  {geometryStatus.replace(/_/g, ' ')}
                </span>
              </div>
              <InfoRow label="Envelope" value={sizeLabel} />
              <InfoRow label="Material" value={materialName} />
              <InfoRow label="Geometry id" value={geometry?.geometry_id ?? 'not reported'} />
              <InfoRow label="Engine" value={engineLabel} />
              {geometryResult?.approval_required && (
                <p className="mt-2 flex items-start gap-1.5 rounded-md border border-amber-500/25 bg-amber-500/[0.04] px-2 py-1.5 text-[10px] text-amber-300">
                  <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" />
                  Assumptions recorded by the Geometry Agent require approval before downstream release.
                </p>
              )}
            </Panel>

            <Panel title="Dimensions & view" subtitle="Declared canonical dimensions and display options" bodyClassName="p-3">
              {dimensionRows.length > 0 ? (
                <div className="mb-2 grid grid-cols-2 gap-x-3">
                  {dimensionRows.map((row) => (
                    <InfoRow key={row.label} label={row.label} value={row.value} />
                  ))}
                </div>
              ) : (
                <>
                  <InfoRow label="Envelope" value={`${model.dimensions.length} x ${model.dimensions.width} mm`} />
                  <InfoRow label="Thickness" value={`${model.dimensions.thickness.toFixed(1)} mm`} />
                  <InfoRow label="Span" value={`${model.dimensions.span} mm`} />
                </>
              )}
              {hasCanonicalGeometry ? (
                <p className="mt-2 text-[10px] text-slate-600">
                  Canonical dimensions are read-only in the studio; update the geometry specification to regenerate.
                </p>
              ) : (
                <>
                  <div className="mt-3">
                    <label className="block">
                      <span className="field-label flex items-center gap-1.5"><Ruler className="h-3 w-3" /> Thickness - {model.dimensions.thickness.toFixed(1)} mm</span>
                      <input
                        type="range"
                        min={4}
                        max={30}
                        step={0.5}
                        value={model.dimensions.thickness}
                        onChange={(event) => updateModel({ dimensions: { ...model.dimensions, thickness: Number(event.target.value) } })}
                        className="w-full accent-[#2b8cff]"
                      />
                    </label>
                  </div>
                  <div className="mt-2">
                    <label className="block">
                      <span className="field-label">Material</span>
                      <select className="field text-xs" value={model.material} onChange={(event) => updateModel({ material: event.target.value })}>
                        {[model.material, 'Aluminum 7075-T6', 'Aluminum 2024-T3', 'Carbon Fiber Composite', 'Titanium Ti-6Al-4V', 'Steel 4340']
                          .filter((value, index, array) => array.indexOf(value) === index)
                          .map((material) => (
                            <option key={material} value={material}>{material}</option>
                          ))}
                      </select>
                    </label>
                  </div>
                </>
              )}
              <div className="divider my-2" />
              <p className="eyebrow mb-1">View options</p>
              <div className="space-y-0.5">
                <ToggleRow label="Ground grid" checked={model.showGrid} onChange={() => updateModel({ showGrid: !model.showGrid })} />
                <ToggleRow label="Axis indicator" checked={model.showAxes} onChange={() => updateModel({ showAxes: !model.showAxes })} />
              </div>
              {!hasCanonicalGeometry && (
                <div className="mt-1.5 flex items-center gap-2 text-[10px] text-slate-600">
                  <SlidersHorizontal className="h-3 w-3" />
                  Changes update the illustrative procedural preview only.
                </div>
              )}
            </Panel>
          </div>

          {/* Column 2: feature inventory / hierarchy + provenance */}
          <div className="flex min-w-0 flex-col gap-4">
            {hasCanonicalGeometry ? (
              <Panel title="Feature inventory" subtitle="Features realized in the canonical artifact" bodyClassName="p-2">
                {features.length === 0 ? (
                  <p className="px-1.5 py-2 text-[11px] text-slate-500">No discrete features reported.</p>
                ) : (
                  <div className="grid grid-cols-1 gap-0.5 2xl:grid-cols-2">
                    {features.map((feature) => (
                      <div key={feature.feature_id} className="rounded-md px-2 py-1.5 text-[11px] hover:bg-white/[0.03]">
                        <div className="flex items-center gap-2">
                          <CheckCircle2 className="h-3 w-3 shrink-0 text-success-400" />
                          <span className="flex-1 truncate font-medium text-slate-300">{feature.feature_id}</span>
                          {typeof feature.quantity === 'number' && feature.quantity > 1 && (
                            <span className="font-mono text-[9px] text-slate-500">x{feature.quantity}</span>
                          )}
                          <span className="text-[9px] text-slate-600">{feature.feature_type}</span>
                        </div>
                        {feature.description && (
                          <p className="ml-5 mt-0.5 text-[10px] leading-snug text-slate-500">{feature.description}</p>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </Panel>
            ) : (
              <Panel title="Component hierarchy" subtitle="Illustrative preview features" bodyClassName="p-2">
                <div className="space-y-0.5">
                  <div className="flex items-center gap-2 rounded-md bg-white/[0.03] px-2.5 py-2 text-xs font-medium text-slate-200">
                    <Boxes className="h-3.5 w-3.5 text-electric-400" />
                    {model.componentName}
                  </div>
                  <div className="ml-3 border-l border-white/[0.07] pl-2">
                    {model.features.map((feature) => (
                      <button
                        key={feature.id}
                        onClick={() => toggleFeature(feature.id)}
                        className="group flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-[11px] transition-colors hover:bg-white/[0.04]"
                      >
                        <span className={cn('h-1.5 w-1.5 rounded-full', feature.visible ? 'bg-success-400' : 'bg-slate-700')} />
                        <span className={cn('flex-1 truncate', feature.visible ? 'text-slate-300' : 'text-slate-600')}>{feature.name}</span>
                        <span className="hidden text-[9px] text-slate-600 group-hover:inline">{feature.type}</span>
                        {feature.visible ? <Eye className="h-3 w-3 text-slate-500" /> : <EyeOff className="h-3 w-3 text-slate-700" />}
                      </button>
                    ))}
                  </div>
                </div>
              </Panel>
            )}

            <Panel title="Geometry export & provenance" subtitle="STEP and GLB represent the same canonical geometry" bodyClassName="p-3">
              <InfoRow label="STEP" value={geometryResult?.step_artifact?.relative_path ? 'Available' : 'Not available'} />
              <InfoRow label="GLB" value={geometryResult?.glb_artifact?.relative_path ? 'Available' : 'Not available'} />
              <InfoRow label="Engine" value={engineLabel} />
              <InfoRow label="Spec version" value={provenance?.geometry_spec_version ?? geometryResult?.schema_version ?? 'not reported'} />
              <InfoRow label="Spec SHA-256" value={shortHash(provenance?.geometry_specification_sha256 ?? geometryResult?.specification_sha256)} />
              <InfoRow label="STEP SHA-256" value={shortHash(provenance?.source_step_sha256 ?? geometryResult?.step_sha256)} />
              <InfoRow label="GLB SHA-256" value={shortHash(provenance?.source_glb_sha256 ?? geometryResult?.glb_sha256)} />
              <div className="mt-3 grid grid-cols-2 gap-2">
                <button onClick={handleDownloadStep} className="btn-ghost justify-center text-[11px]" disabled={!stepAvailable || downloading !== null}>
                  <FileBox className="h-3.5 w-3.5" />
                  STEP
                </button>
                <button onClick={handleDownloadGlb} className="btn-ghost justify-center text-[11px]" disabled={!glbAvailable || downloading !== null}>
                  <Cpu className="h-3.5 w-3.5" />
                  GLB
                </button>
              </div>
              <p className="mt-2 text-[10px] leading-snug text-slate-600">
                {hasCanonicalGeometry
                  ? 'Downloads are served from the canonical Geometry Agent execution artifact and integrity-checked against recorded hashes.'
                  : 'Canonical geometry artifacts have not been generated yet. Create an execution with explicit geometry dimensions and features.'}
              </p>
            </Panel>
          </div>

          {/* Column 3: geometry validation */}
          <div className="flex min-w-0 flex-col gap-4 md:col-span-2 xl:col-span-1">
            <Panel title="Geometry validation" subtitle="Canonical specification and realization checks" bodyClassName="p-3">
              {validationReport ? (
                <>
                  <div className="mb-2 flex items-center justify-between gap-2">
                    <span className="flex items-center gap-1.5 text-xs text-slate-300">
                      <ShieldCheck className={cn('h-3.5 w-3.5', validationReport.status === 'passed' ? 'text-success-400' : 'text-amber-400')} />
                      Specification validation
                    </span>
                    <span className={cn('badge', validationReport.status === 'passed' ? 'badge-green' : 'badge-amber')}>
                      {validationReport.status.replace(/_/g, ' ')}
                    </span>
                  </div>
                  <p className="mb-2 text-[10px] leading-snug text-slate-500">{validationReport.summary}</p>
                  <div className="grid gap-1.5 md:grid-cols-2 xl:grid-cols-1">
                    {validationChecks.map((check) => (
                      <div key={check.check_id} className="rounded-md bg-white/[0.02] px-2 py-1.5">
                        <div className="flex items-center gap-1.5">
                          {check.status === 'passed' ? (
                            <CheckCircle2 className="h-3 w-3 shrink-0 text-success-400" />
                          ) : (
                            <AlertTriangle className="h-3 w-3 shrink-0 text-amber-400" />
                          )}
                          <span className="flex-1 truncate font-mono text-[10px] text-slate-300">{check.check_id}</span>
                          <span className="text-[9px] uppercase tracking-wide text-slate-500">{check.status.replace(/_/g, ' ')}</span>
                        </div>
                        <p className="ml-[18px] mt-0.5 text-[10px] leading-snug text-slate-500">{check.summary}</p>
                      </div>
                    ))}
                  </div>
                </>
              ) : (
                <p className="text-[11px] text-slate-500">No validation report is available for this execution.</p>
              )}
              {assumptions.length > 0 && (
                <>
                  <div className="divider my-2" />
                  <p className="eyebrow mb-1">Recorded assumptions</p>
                  <ul className="space-y-1 text-[10px] leading-snug text-amber-300/90">
                    {assumptions.map((assumption, index) => (
                      <li key={index} className="flex gap-1.5">
                        <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" />
                        <span>{assumption}</span>
                      </li>
                    ))}
                  </ul>
                </>
              )}
            </Panel>
          </div>
        </div>
      </div>
    </div>
  )
}

function ToggleRow({ label, checked, onChange }: { label: string; checked: boolean; onChange: () => void }) {
  return (
    <button onClick={onChange} className="flex w-full items-center justify-between rounded-md px-1 py-1 text-xs text-slate-300 hover:bg-white/[0.03]">
      {label}
      <span className={cn('relative h-4 w-8 rounded-full transition-colors', checked ? 'bg-electric-500/60' : 'bg-white/10')}>
        <span className={cn('absolute top-0.5 h-3 w-3 rounded-full bg-white transition-all', checked ? 'left-4' : 'left-0.5')} />
      </span>
    </button>
  )
}
