import { useEffect, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import {
  ArrowRight,
  Box,
  Download,
  FileText,
  Gauge,
  Layers3,
  Sparkles,
  Weight,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { useApp } from '../app/store'
import { createModelSpecification } from '../features/modeling/specification'
import {
  asCount,
  asText,
  describeEngineeringEvaluation,
  describeEngineeringResults,
  describeOptimizationResult,
  findMetric,
  latestTraceNode,
} from '../features/results/report'
import { summarizeRequirements } from '../features/requirements/requirements'
import { orchestrationApi, OrchestrationApiError } from '../services/orchestrationApi'
import { cn, formatNumber } from '../utils'
import {
  CheckLine,
  InfoRow,
  Modal,
  PageHeader,
  Panel,
  StatCard,
} from '../components/ui'

type CfdNumericalResult = {
  name: string
  value: string
  unit: string | null
  origin: string
  source_reference: string
  tool_execution_ref: string | null
}

export function findCfdResult(results: Record<string, unknown> | null | undefined, name: string): CfdNumericalResult | null {
  if (!results || typeof results !== 'object') return null
  const agentResults = results.agent_results
  if (!Array.isArray(agentResults)) return null
  for (const agentResult of agentResults) {
    if (typeof agentResult !== 'object' || agentResult === null) continue
    const numericalResults = agentResult.numerical_results
    if (!Array.isArray(numericalResults)) continue
    for (const nr of numericalResults) {
      if (typeof nr !== 'object' || nr === null) continue
      if (nr.name === name) {
        return nr as CfdNumericalResult
      }
    }
  }
  return null
}

export function formatValueOrUnavailable(result: CfdNumericalResult | null): string {
  if (!result) return '—'
  const { value, unit } = result
  const numeric = parseFloat(value)
  const formatted =
    Number.isFinite(numeric) && numeric !== 0 && Math.abs(numeric) < 0.001
      ? numeric.toExponential(3)
      : formatNumber(numeric, 4)
  return unit ? `${formatted} ${unit}` : formatted
}

export default function Results() {
  const { projectId } = useParams()
  const navigate = useNavigate()
  const { getProject, updateProject, showToast } = useApp()
  const project = getProject(projectId)
  const [execution, setExecution] = useState<any>(null)
  const [results, setResults] = useState<any>(null)
  const [loading, setLoading] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [showRequirements, setShowRequirements] = useState(false)
  const [refreshNonce, setRefreshNonce] = useState(0)

  useEffect(() => {
    if (!project) return
    loadExecution()
  }, [project?.id, refreshNonce])

  const loadExecution = async () => {
    if (!project) return
    // Find the latest execution for this project
    const executions = project.executions ?? []
    const exec = executions.length > 0 ? executions[executions.length - 1] : undefined
    if (!exec) {
      setError('No execution associated with this project. Submit requirements from New Design.')
      return
    }
    setLoading(true)
    setError(null)
    try {
      const state = await orchestrationApi.getExecution(exec.executionId)
      setExecution(state)
      if (state.status === 'completed') {
        await loadResults(exec.executionId)
      }
    } catch (err) {
      if (err instanceof OrchestrationApiError) {
        setError(err.status === 404 ? 'Execution not found on the orchestration backend.' : err.message)
      } else if (err instanceof Error) {
        setError(err.message)
      } else {
        setError('Unknown error loading execution.')
      }
    } finally {
      setLoading(false)
    }
  }

  const loadResults = async (executionId: string) => {
    setLoading(true)
    setError(null)
    try {
      const resultsData = await orchestrationApi.getResults(executionId)
      setResults(resultsData)
    } catch (err) {
      if (err instanceof OrchestrationApiError) {
        setError(err.status === 404 ? 'Results not found.' : err.message)
      } else if (err instanceof Error) {
        setError(err.message)
      } else {
        setError('Unknown error loading results.')
      }
    } finally {
      setLoading(false)
    }
  }

  const refresh = () => {
    setRefreshing(true)
    setError(null)
    setRefreshNonce((n) => n + 1)
  }

  // Extract CFD numerical results from aerodynamics agent
  const velocityMin = results ? findCfdResult(results, 'cfd_velocity_magnitude_min') : null
  const velocityMax = results ? findCfdResult(results, 'cfd_velocity_magnitude_max') : null
  const velocityMean = results ? findCfdResult(results, 'cfd_velocity_magnitude_mean') : null
  const velocityRms = results ? findCfdResult(results, 'cfd_velocity_magnitude_rms') : null
  const pressureMin = results ? findCfdResult(results, 'cfd_pressure_min') : null
  const pressureMax = results ? findCfdResult(results, 'cfd_pressure_max') : null
  const pressureMean = results ? findCfdResult(results, 'cfd_pressure_mean') : null
  const refVelocity = results ? findCfdResult(results, 'cfd_reference_velocity_magnitude') : null
  const refPressure = results ? findCfdResult(results, 'cfd_reference_outlet_pressure') : null
  const kinematicViscosity = results ? findCfdResult(results, 'cfd_kinematic_viscosity') : null

  const cfdTrace = latestTraceNode(execution?.trace, 'cfd_pipeline')
  const feaTrace = latestTraceNode(execution?.trace, 'fea_pipeline')

  const convergenceStatus =
    asText(cfdTrace?.openfoam_convergence) ?? asText(results?.convergence_status)
  const iterationCount =
    asCount(cfdTrace?.openfoam_iterations) ?? asCount(results?.iterations)
  const meshQualityStatus =
    asText(cfdTrace?.mesh_quality_status) ?? asText(results?.mesh_quality_status)
  const meshWorstIcn =
    asCount(cfdTrace?.mesh_worst_icn) ?? asCount(results?.mesh_worst_icn)
  const meshQualityThreshold =
    asCount(cfdTrace?.mesh_quality_threshold) ?? asCount(results?.mesh_quality_threshold)
  const cfdReported = Boolean(cfdTrace) || convergenceStatus !== null
  const cfdError = execution?.errors?.find((item: { category?: string; message?: string }) => item.category === 'cfd')?.message
  const cfdStatisticsReported = [
    velocityMin,
    velocityMax,
    velocityMean,
    velocityRms,
    pressureMin,
    pressureMax,
    pressureMean,
  ].some(Boolean)

  const report = describeEngineeringResults(results)
  const optimization = describeOptimizationResult(results)
  const evaluation = describeEngineeringEvaluation(results)
  const selectedCandidate =
    optimization.candidates.find((candidate) => candidate.selected) ?? null
  const feaDisplacement = findMetric(results, 'fea_maximum_displacement_m')
  const feaStress = findMetric(results, 'fea_maximum_von_mises_stress_pa')
  const feaNodeCount = findMetric(results, 'fea_node_count')
  const feaElementCount = findMetric(results, 'fea_element_count')
  const displacementMm = feaDisplacement ? Number(feaDisplacement.value) * 1000 : null
  const stressMpa = feaStress ? Number(feaStress.value) / 1_000_000 : null
  const feaReported =
    Boolean(feaTrace) ||
    [feaDisplacement, feaStress, feaNodeCount, feaElementCount].some(Boolean)

  const optimizedDimensions = results?.optimizedDimensions
  const materialProperties = Array.isArray(results?.materialProperties) ? results.materialProperties : []
  const configurationNotes = Array.isArray(results?.configurationNotes) ? results.configurationNotes : []
  const validationItems = Array.isArray(results?.validation) ? results.validation : []
  const references = Array.isArray(results?.references) ? results.references : []
  const comparisonItems = Array.isArray(results?.comparison) ? results.comparison : []

  if (!project) {
    return <div className="panel p-10 text-center text-slate-400">Project not found.</div>
  }

  if (loading && !execution) {
    return (
      <div className="flex min-h-[60vh] items-center justify-center">
        <div className="text-center">
          <Sparkles className="mx-auto h-6 w-6 animate-pulse text-electric-400" />
          <p className="mt-3 text-sm text-slate-300">Loading execution…</p>
        </div>
      </div>
    )
  }

  if (error) {
    return (
      <div className="flex min-h-[60vh] items-center justify-center">
        <div className="text-center">
          <div className="rounded-lg border border-danger-500/25 bg-danger-500/[0.06] p-6">
            <p className="text-xs font-medium text-danger-400">Unable to load execution</p>
            <p className="mt-1 text-[11px] text-slate-500">{error}</p>
            <button
              onClick={loadExecution}
              className="mt-4 btn-ghost btn-sm"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry
            </button>
          </div>
        </div>
      </div>
    )
  }

  if (!results) {
    return (
      <div className="flex min-h-[60vh] items-center justify-center">
        <div className="text-center">
          <Sparkles className="mx-auto h-6 w-6 animate-pulse text-electric-400" />
          <p className="mt-3 text-sm text-slate-300">Loading engineering results…</p>
        </div>
      </div>
    )
  }

  const nonConverged =
    convergenceStatus === 'not_converged' || convergenceStatus === 'solver_failed'

  const download = () => {
    const payload = {
      project: project.name,
      executionId: execution?.execution_id ?? execution?.executionId,
      generatedAt: execution?.timestamps?.completed || new Date().toISOString(),
      results,
    }
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = `${project.name.replace(/[^a-z0-9]+/gi, '-').toLowerCase()}-engineering-results.json`
    anchor.click()
    URL.revokeObjectURL(url)
    showToast('Results downloaded', 'Engineering results package saved as JSON.', 'success')
  }

  const proceed = () => {
    updateProject(project.id, (current) => ({
      ...current,
      stage: 'modeling',
      status: 'Completed',
      model: current.model ?? createModelSpecification(current.requirements, results, current.name),
    }))
    showToast('Modeling studio ready', 'Illustrative parametric geometry loaded.', 'success')
    navigate(`/studio/${project.id}`)
  }

  const solverBadge = cfdReported
    ? {
        label:
          convergenceStatus === 'converged'
            ? 'Solver converged'
            : convergenceStatus === 'solver_failed'
              ? 'Solver failed'
              : convergenceStatus === 'not_converged'
                ? 'Solver not converged'
                : 'CFD not reported',
        tone:
          convergenceStatus === 'converged'
            ? 'badge-green'
            : convergenceStatus === 'solver_failed' || convergenceStatus === 'not_converged'
              ? 'badge-amber'
              : 'badge-neutral',
      }
    : feaReported
      ? { label: 'FEA completed', tone: 'badge-green' }
      : { label: 'No solver results', tone: 'badge-neutral' }

  return (
    <div className="animate-fade-in">
      <PageHeader
        eyebrow="Engineering results"
        title={project.name}
        description="Report generated by the AeroGuard orchestration backend, including CFD, FEA and agent findings."
        actions={
          <>
            <span className={cn('badge', solverBadge.tone)}>
              {solverBadge.label}
            </span>
            {report.overallStatus && (
              <span className={cn('badge', report.overallStatus === 'pass' ? 'badge-green' : 'badge-amber')}>
                Report: {report.overallStatus}
              </span>
            )}
            <button onClick={refresh} className="btn-ghost btn-sm" disabled={refreshing}>
              <ArrowRight className={cn('h-4 w-4', refreshing && 'animate-spin')} />
              Refresh
            </button>
            <button onClick={() => setShowRequirements(true)} className="btn-ghost">
              <FileText className="h-4 w-4" />
              View Requirements
            </button>
            <button onClick={download} className="btn-ghost">
              <Download className="h-4 w-4" />
              Download
            </button>
            <button onClick={proceed} className="btn-solid">
              <Box className="h-4 w-4" />
              Proceed to 3D Modeling
              <ArrowRight className="h-4 w-4" />
            </button>
          </>
        }
      />

      {error && (
        <div className="rounded-lg border border-danger-500/25 bg-danger-500/[0.06] p-3 mb-4">
          <p className="text-xs font-medium text-danger-400">Results error</p>
          <p className="mt-1 text-[11px] text-slate-500">{error}</p>
        </div>
      )}

      {Boolean(execution?.aerodynamics_requested) && !cfdReported && (
        <div className="mb-4 rounded-lg border border-warn-400/25 bg-warn-400/[0.06] p-3">
          <CheckLine tone="warning">
            CFD was requested for this execution, but no CFD convergence data was reported.
            {cfdError ? ` Reported cause: ${cfdError}` : ''}
            Structural and agent results are still shown below.
          </CheckLine>
        </div>
      )}
      {cfdReported && !nonConverged && (
        <div className="rounded-lg border border-success-500/25 bg-success-500/[0.06] p-3 mb-4">
          <CheckLine tone="pass">
            Solver converged within the configured residual tolerances.
          </CheckLine>
        </div>
      )}
      {cfdReported && nonConverged && (
        <div className="rounded-lg border border-warn-400/25 bg-warn-400/[0.06] p-3 mb-4">
          <CheckLine tone="warning">
            {convergenceStatus === 'solver_failed'
              ? 'The OpenFOAM solver did not produce usable convergence data. Results below are diagnostic only.'
              : `The OpenFOAM solver did not converge within ${iterationCount ?? 'the reported'} iterations (status: ${convergenceStatus}). Results below are diagnostic, not validated engineering conclusions.`}
          </CheckLine>
        </div>
      )}

      {report.hasReport && (
        <Panel
          className="mb-4"
          title="Engineering report"
          subtitle={report.overallStatus ? `Overall status: ${report.overallStatus}` : 'Backend engineering assessment'}
          bodyClassName="space-y-3 p-3"
        >
          {report.summary && <p className="text-xs leading-relaxed text-slate-300">{report.summary}</p>}
          {report.agentKeyResults.length > 0 && (
            <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              {report.agentKeyResults.map((group) => (
                <div key={group.agent} className="rounded-md border border-white/[0.06] bg-navy-950/50 p-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <p className="text-[11px] font-medium capitalize text-slate-200">{group.agent}</p>
                    <span
                      className={cn(
                        'badge',
                        group.status === 'completed'
                          ? 'badge-green'
                          : group.status === 'degraded'
                            ? 'badge-amber'
                            : group.status === 'failed'
                              ? 'border-danger-500/25 bg-danger-500/10 text-danger-400'
                              : 'badge-neutral',
                      )}
                    >
                      {group.status ?? 'not reported'}
                    </span>
                  </div>
                  <div className="mt-1.5 space-y-1">
                    {group.metrics.slice(0, 5).map((metric) => (
                      <div key={metric.name} className="flex items-baseline justify-between gap-2 text-[10px]">
                        <span className="truncate text-slate-500" title={metric.name}>{metric.name}</span>
                        <span className="shrink-0 font-mono text-slate-300">
                          {metric.value}{metric.unit ? ` ${metric.unit}` : ''}
                        </span>
                      </div>
                    ))}
                    {group.metrics.length === 0 && (
                      <p className="text-[10px] text-slate-600">No numerical results reported.</p>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
          {(report.recommendations.length > 0 || report.limitations.length > 0) && (
            <div className="grid gap-3 sm:grid-cols-2">
              {report.recommendations.length > 0 && (
                <div>
                  <p className="eyebrow mb-1.5">Recommendations</p>
                  <ul className="space-y-1">
                    {report.recommendations.map((item) => (
                      <li key={item} className="text-[11px] leading-relaxed text-slate-400">• {item}</li>
                    ))}
                  </ul>
                </div>
              )}
              {report.limitations.length > 0 && (
                <div>
                  <p className="eyebrow mb-1.5">Reported limitations</p>
                  <ul className="space-y-1">
                    {report.limitations.map((item) => (
                      <li key={item} className="text-[11px] leading-relaxed text-slate-400">• {item}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </Panel>
      )}

      {feaReported && (
        <Panel
          className="mb-4"
          title="Structural (FEA) results"
          subtitle="CalculiX linear static analysis reported by the backend"
          bodyClassName="p-3"
        >
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
            <InfoRow
              label="Maximum displacement"
              value={displacementMm !== null && Number.isFinite(displacementMm)
                ? `${formatNumber(displacementMm, 4)} mm`
                : 'Not reported'}
            />
            <InfoRow
              label="Maximum von Mises stress"
              value={stressMpa !== null && Number.isFinite(stressMpa)
                ? `${formatNumber(stressMpa, 3)} MPa`
                : 'Not reported'}
            />
            <InfoRow label="Nodes" value={feaNodeCount?.value ?? 'Not reported'} />
            <InfoRow label="Elements" value={feaElementCount?.value ?? 'Not reported'} />
          </div>
        </Panel>
      )}

      {evaluation.hasEvaluation && (
        <Panel
          className="mb-4"
          title="Engineering evaluation"
          subtitle={
            evaluation.overallStatus
              ? `Criteria status: ${evaluation.overallStatus}`
              : 'Criteria evaluation'
          }
          bodyClassName="p-3"
        >
          {evaluation.summary && (
            <p className="text-xs leading-relaxed text-slate-300">{evaluation.summary}</p>
          )}
          {evaluation.criteria.length > 0 && (
            <div className="mt-2 overflow-x-auto">
              <table className="w-full min-w-[560px] text-left text-[11px]">
                <thead>
                  <tr className="border-b border-white/[0.06] text-[10px] uppercase tracking-wider text-slate-500">
                    <th className="py-1.5 pr-3 font-medium">Criterion</th>
                    <th className="py-1.5 pr-3 font-medium">Discipline</th>
                    <th className="py-1.5 pr-3 font-medium">Measured</th>
                    <th className="py-1.5 pr-3 font-medium">Requirement</th>
                    <th className="py-1.5 font-medium">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.04]">
                  {evaluation.criteria.map((criterion) => (
                    <tr key={criterion.name}>
                      <td className="py-1.5 pr-3 text-slate-300">{criterion.name}</td>
                      <td className="py-1.5 pr-3 text-slate-500">{criterion.discipline ?? '—'}</td>
                      <td className="py-1.5 pr-3 font-mono text-slate-200">
                        {criterion.measured !== null
                          ? `${formatNumber(criterion.measured, 4)}${criterion.unit ? ` ${criterion.unit}` : ''}`
                          : 'Not reported'}
                      </td>
                      <td className="py-1.5 pr-3 font-mono text-slate-300">
                        {criterion.threshold !== null
                          ? `${criterion.operator ?? ''} ${formatNumber(criterion.threshold, 4)}${criterion.unit ? ` ${criterion.unit}` : ''}`.trim()
                          : '—'}
                      </td>
                      <td className="py-1.5">
                        <span
                          className={cn(
                            'badge',
                            criterion.status === 'PASS'
                              ? 'badge-green'
                              : criterion.status === 'FAIL'
                                ? 'border-danger-500/25 bg-danger-500/10 text-danger-400'
                                : 'badge-neutral',
                          )}
                        >
                          {criterion.status ?? 'Not assessed'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      )}

      {optimization.hasResult && (
        <Panel
          className="mb-4"
          title="Optimization results"
          subtitle="Exploratory discrete grid; the selected candidate is the highest-ranked feasible candidate, not a global optimum."
          bodyClassName="p-3"
        >
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
            <InfoRow label="Selected candidate" value={optimization.bestCandidateId ?? 'None'} />
            <InfoRow
              label="Feasible candidates"
              value={
                optimization.totalCandidates !== null
                  ? `${optimization.feasibleCandidates ?? 0} / ${optimization.totalCandidates}`
                  : optimization.feasibleCandidates?.toString() ?? 'Not reported'
              }
            />
            <InfoRow
              label="Selected mass"
              value={
                selectedCandidate?.massKg !== null && selectedCandidate?.massKg !== undefined
                  ? `${formatNumber(selectedCandidate.massKg, 3)} kg`
                  : 'Not reported'
              }
            />
            <InfoRow
              label="Selected design variables"
              value={
                selectedCandidate
                  ? `height ${selectedCandidate.heightMm ?? '—'} mm / flange ${selectedCandidate.flangeThicknessMm ?? '—'} mm`
                  : 'Not reported'
              }
            />
          </div>
          {optimization.summary && (
            <p className="mt-2 text-xs leading-relaxed text-slate-300">{optimization.summary}</p>
          )}
          {optimization.candidates.length > 0 && (
            <div className="mt-2 overflow-x-auto">
              <table className="w-full min-w-[640px] text-left text-[11px]">
                <thead>
                  <tr className="border-b border-white/[0.06] text-[10px] uppercase tracking-wider text-slate-500">
                    <th className="py-1.5 pr-3 font-medium">Candidate</th>
                    <th className="py-1.5 pr-3 font-medium">Height (mm)</th>
                    <th className="py-1.5 pr-3 font-medium">Flange thickness (mm)</th>
                    <th className="py-1.5 pr-3 font-medium">Mass (kg)</th>
                    <th className="py-1.5 pr-3 font-medium">Feasible</th>
                    <th className="py-1.5 font-medium">Constraint notes</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.04]">
                  {optimization.candidates.map((candidate) => (
                    <tr
                      key={candidate.candidateId}
                      className={candidate.selected ? 'bg-electric-400/[0.06]' : undefined}
                    >
                      <td className="py-1.5 pr-3 text-slate-300">
                        {candidate.candidateId}
                        {candidate.selected && (
                          <span className="ml-2 badge badge-green">selected</span>
                        )}
                      </td>
                      <td className="py-1.5 pr-3 font-mono text-slate-200">
                        {candidate.heightMm !== null ? formatNumber(candidate.heightMm, 3) : '—'}
                      </td>
                      <td className="py-1.5 pr-3 font-mono text-slate-200">
                        {candidate.flangeThicknessMm !== null
                          ? formatNumber(candidate.flangeThicknessMm, 3)
                          : '—'}
                      </td>
                      <td className="py-1.5 pr-3 font-mono text-slate-200">
                        {candidate.massKg !== null ? formatNumber(candidate.massKg, 3) : '—'}
                      </td>
                      <td className="py-1.5 pr-3">
                        <span className={cn('badge', candidate.feasible ? 'badge-green' : 'badge-amber')}>
                          {candidate.feasible ? 'yes' : 'no'}
                        </span>
                      </td>
                      <td className="py-1.5 text-[10px] leading-relaxed text-slate-500">
                        {candidate.violations.length > 0
                          ? candidate.violations.join('; ')
                          : 'All evaluated constraints satisfied.'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      )}

      {report.numericalParameters.length > 0 && (
        <Panel
          className="mb-4"
          title="Requirements parameters"
          subtitle="Validated values supplied to the engineering agents"
          bodyClassName="p-3"
        >
          <div className="overflow-x-auto">
            <table className="w-full min-w-[520px] text-left text-[11px]">
              <thead>
                <tr className="border-b border-white/[0.06] text-[10px] uppercase tracking-wider text-slate-500">
                  <th className="py-1.5 pr-3 font-medium">Parameter</th>
                  <th className="py-1.5 pr-3 font-medium">Value</th>
                  <th className="py-1.5 pr-3 font-medium">Unit</th>
                  <th className="py-1.5 font-medium">Source</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.04]">
                {report.numericalParameters.map((parameter) => (
                  <tr key={`${parameter.name}-${parameter.value}`}>
                    <td className="py-1.5 pr-3 text-slate-300">{parameter.name}</td>
                    <td className="py-1.5 pr-3 font-mono text-slate-200">{parameter.value}</td>
                    <td className="py-1.5 pr-3 font-mono text-slate-500">{parameter.unit ?? '—'}</td>
                    <td className="py-1.5 text-slate-500">{parameter.sourceText ?? 'Not reported'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}

      {cfdStatisticsReported ? (
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
          <StatCard
            label="Velocity magnitude (min)"
            value={formatValueOrUnavailable(velocityMin)}
            unit="m/s"
            icon={<Weight className="h-4 w-4" />}
            tone="blue"
          />
          <StatCard
            label="Velocity magnitude (max)"
            value={formatValueOrUnavailable(velocityMax)}
            unit="m/s"
            icon={<Weight className="h-4 w-4" />}
            tone="blue"
          />
          <StatCard
            label="Velocity magnitude (mean)"
            value={formatValueOrUnavailable(velocityMean)}
            unit="m/s"
            icon={<Weight className="h-4 w-4" />}
            tone="cyan"
          />
          <StatCard
            label="Velocity magnitude (RMS)"
            value={formatValueOrUnavailable(velocityRms)}
            unit="m/s"
            icon={<Weight className="h-4 w-4" />}
            tone="cyan"
          />
          <StatCard
            label="Kinematic pressure (min)"
            value={formatValueOrUnavailable(pressureMin)}
            unit="m²/s²"
            icon={<Gauge className="h-4 w-4" />}
            tone="cyan"
          />
          <StatCard
            label="Kinematic pressure (max)"
            value={formatValueOrUnavailable(pressureMax)}
            unit="m²/s²"
            icon={<Gauge className="h-4 w-4" />}
            tone="cyan"
          />
          <StatCard
            label="Kinematic pressure (mean)"
            value={formatValueOrUnavailable(pressureMean)}
            unit="m²/s²"
            icon={<Gauge className="h-4 w-4" />}
            tone="cyan"
          />
        </div>
      ) : (
        <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-3">
          <p className="text-[11px] text-slate-500">
            Field statistics were not reported for this CFD run. Reference boundary
            conditions and solver convergence are shown below.
          </p>
        </div>
      )}

      {Array.isArray(results.optimizationProgress) && results.optimizationProgress.length > 0 && (
        <div className="mt-4 xl:col-span-full">
        <Panel
          title="Optimization progress"
          subtitle="Mass, stress and objective convergence over design iterations"
          bodyClassName="p-3"
        >
          <div className="h-[300px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={results.optimizationProgress}
                margin={{ top: 20, right: 30, left: 20, bottom: 20 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#ffffff08" vertical={false} />
                <XAxis dataKey="iteration" type="number" name="Iteration" axisLine={false} tick={{ fontSize: 10, fill: '#94a3b8' }} />
                <YAxis name="Value" axisLine={false} tick={{ fontSize: 10, fill: '#94a3b8' }} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0d1729', border: '1px solid rgba(255,255,255,0.1)', borderRadius: 8, fontSize: 11, color: '#e2e8f0' }}
                  labelStyle={{ fontSize: 11, fill: '#94a3b8' }}
                  itemStyle={{ fontSize: 11, fill: '#e2e8f0' }}
                />
                <Legend verticalAlign="top" align="right" height={36} />
                <Line type="monotone" dataKey="mass" stroke="#22c55e" strokeWidth={2} dot={false} name="Mass (kg)" />
                <Line type="monotone" dataKey="stress" stroke="#2b8cff" strokeWidth={2} dot={false} name="Max stress (MPa)" />
                <Line type="monotone" dataKey="objective" stroke="#4fd8e8" strokeWidth={2} dot={false} name="Objective" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Panel>
        </div>
      )}

      <div className="mt-3 grid gap-3 xl:grid-cols-3">
        <Panel title="Solver diagnostics" subtitle="OpenFOAM simpleFoam convergence">
          <div className="space-y-2">
            <InfoRow label="Solver" value="simpleFoam (incompressibleFluid)" />
            <InfoRow label="Convergence status" value={convergenceStatus ?? 'Not reported'} />
            <InfoRow label="Iterations" value={iterationCount ?? 'Not reported'} />
            <InfoRow label="Kinematic viscosity" value={formatValueOrUnavailable(kinematicViscosity)} />
          </div>
          {meshQualityStatus && (
            <div className="mt-3 rounded-lg border border-white/[0.06] p-2">
              <p className="eyebrow text-[10px] text-slate-500">Mesh quality</p>
              <InfoRow label="Status" value={meshQualityStatus} />
              {typeof meshWorstIcn === 'number' && (
                <InfoRow label="Worst ICN" value={meshWorstIcn.toFixed(3)} />
              )}
              {typeof meshQualityThreshold === 'number' && (
                <InfoRow label="Threshold" value={meshQualityThreshold.toFixed(3)} />
              )}
            </div>
          )}
        </Panel>

        <Panel title="Reference configuration" subtitle="Boundary conditions and fluid properties">
          <div className="space-y-2">
            <InfoRow label="Reference velocity magnitude" value={formatValueOrUnavailable(refVelocity)} />
            <InfoRow label="Outlet pressure" value={formatValueOrUnavailable(refPressure)} />
            <InfoRow label="Kinematic viscosity" value={formatValueOrUnavailable(kinematicViscosity)} />
          </div>
        </Panel>

        {Array.isArray(results.limitations) && results.limitations.length > 0 && (
          <Panel title="Engineering limitations" subtitle="Solver-reported caveats">
            <ul className="space-y-1.5">
              {results.limitations.map((limitation: string, index: number) => (
                <li key={index} className="text-[11px] text-slate-500">• {limitation}</li>
              ))}
            </ul>
          </Panel>
        )}
      </div>

      {(optimizedDimensions || materialProperties.length > 0 || configurationNotes.length > 0) && (
        <div className="mt-3 grid gap-3 xl:grid-cols-3">
          {optimizedDimensions && (
            <Panel title="Optimized dimensions" subtitle="Updated geometry envelope">
              <InfoRow label="Length" value={`${optimizedDimensions.length ?? '—'} mm`} />
              <InfoRow label="Width / chord" value={`${optimizedDimensions.width ?? '—'} mm`} />
              <InfoRow label="Web thickness" value={`${optimizedDimensions.thickness ?? '—'} mm`} />
              <InfoRow label="Span" value={`${optimizedDimensions.span ?? '—'} mm`} />
            </Panel>
          )}

          {materialProperties.length > 0 && (
            <Panel title="Material properties" subtitle={results.overview?.material ?? 'Not reported'}>
              {materialProperties.map((property: any) => (
                <InfoRow key={property.property} label={property.property} value={property.value} />
              ))}
            </Panel>
          )}

          {configurationNotes.length > 0 && (
            <Panel title="Structural configuration" subtitle="Optimization notes">
              <ul className="space-y-2">
                {configurationNotes.map((note: string, index: number) => (
                  <li key={index} className="flex gap-2 text-[11px]">
                    <Layers3 className="mt-0.5 h-3 w-3 shrink-0 text-electric-400" />
                    {note}
                  </li>
                ))}
              </ul>
            </Panel>
          )}
        </div>
      )}

      {(validationItems.length > 0 || references.length > 0) && (
        <div className="mt-3 grid gap-3 xl:grid-cols-3">
          {validationItems.length > 0 && (
            <Panel title="Validation checklist" subtitle="Consistency and provenance review">
              <div className="space-y-2">
                {validationItems.map((item: any) => (
                  <div key={item.label}>
                    <CheckLine tone={item.status}>{item.label}</CheckLine>
                    <p className="ml-5 mt-0.5 font-mono text-[10px] text-slate-600">{item.detail}</p>
                  </div>
                ))}
              </div>
            </Panel>
          )}

          {references.length > 0 && (
            <Panel title="Engineering references" subtitle="Sources attached by the RAG agent">
              <div className="space-y-2">
                {references.map((reference: any) => (
                  <div key={reference.id} className="rounded-md border border-white/[0.06] bg-white/[0.02] p-2.5">
                    <p className="text-[11px] font-medium text-slate-300">{reference.title}</p>
                    <p className="mt-0.5 text-[10px] text-slate-500">{reference.source} · {reference.type} · {reference.year}</p>
                  </div>
                ))}
              </div>
            </Panel>
          )}
        </div>
      )}

      {comparisonItems.length > 0 && (
        <div className="mt-4 xl:col-span-full">
        <Panel
          title="Design comparison"
          subtitle="Original vs optimized component metrics"
          bodyClassName="p-3"
        >
          <div className="h-[300px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={comparisonItems}
                margin={{ top: 20, right: 30, left: 20, bottom: 20 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#ffffff08" vertical={false} />
                <XAxis dataKey="metric" axisLine={false} tick={{ fontSize: 10, fill: '#94a3b8' }} />
                <YAxis axisLine={false} tick={{ fontSize: 10, fill: '#94a3b8' }} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0d1729', border: '1px solid rgba(255,255,255,0.1)', borderRadius: 8, fontSize: 11, color: '#e2e8f0' }}
                  labelStyle={{ fontSize: 11, fill: '#94a3b8' }}
                  itemStyle={{ fontSize: 11, fill: '#e2e8f0' }}
                />
                <Legend verticalAlign="top" align="right" height={36} />
                <Bar dataKey="before" fill="#64748b" radius={[4, 4, 0, 0]} stackId="a" name="Original" />
                <Bar dataKey="after" fill="#2b8cff" radius={[4, 4, 0, 0]} stackId="a" name="Optimized" />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-3 grid gap-2 sm:grid-cols-2">
            {comparisonItems.map((item: any) => (
              <div key={item.metric} className="rounded-md border border-white/[0.06] bg-white/[0.02] p-2.5">
                <p className="text-[10px] font-medium text-slate-300">{item.metric}</p>
                <div className="mt-1 flex gap-2 text-xs font-mono">
                  <span className="text-slate-500">Before: {item.before}{item.unit ? ' ' + item.unit : ''}</span>
                  <span className="text-electric-400">After: {item.after}{item.unit ? ' ' + item.unit : ''}</span>
                </div>
              </div>
            ))}
          </div>
        </Panel>
        </div>
      )}

      <Modal open={showRequirements} onClose={() => setShowRequirements(false)} title="Approved requirements" subtitle={project.name}>
        <pre className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-slate-300">{summarizeRequirements(project.requirements)}</pre>
      </Modal>
    </div>
  )
}

function RefreshCw({ className }: { className?: string }) {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      width="24"
      className={className}
      height="24"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M1 4v6h6" />
      <path d="M23 4v-6h-6" />
      <path d="M20.49 9A9 9 0 0 0 5.64 4.64L2 8l4 4 4-4" />
    </svg>
  )
}
