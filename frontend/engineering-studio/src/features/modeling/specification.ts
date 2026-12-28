import type { DesignRequirements, EngineeringResults, ModelSpecification } from '../../types'

type UnknownRecord = Record<string, unknown>

function asRecord(value: unknown): UnknownRecord | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as UnknownRecord)
    : null
}

function normalizeName(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, '')
}

/** Read a supplied numerical parameter when the backend result carries one. */
function suppliedParameter(results: unknown, labels: string[]): number | null {
  const root = asRecord(results)
  const parameters = root?.numerical_parameters
  if (!Array.isArray(parameters)) return null

  for (const label of labels) {
    const target = normalizeName(label)
    for (const item of parameters) {
      const parameter = asRecord(item)
      if (!parameter) continue
      if (normalizeName(String(parameter.name ?? '')) !== target) continue
      const parsed = Number(String(parameter.value ?? '').replace(',', '.'))
      if (Number.isFinite(parsed) && parsed > 0) return parsed
    }
  }
  return null
}

/** Pull a preferred material from the text list produced by the Requirements Agent. */
function preferredMaterial(results: unknown): string | null {
  const root = asRecord(results)
  const specifications = root?.available_specifications
  if (!Array.isArray(specifications)) return null
  for (const item of specifications) {
    if (typeof item !== 'string') continue
    const match = /preferred material\s*:\s*(.+)/i.exec(item)
    if (match) return match[1].trim()
  }
  return null
}

/** Detect geometry kind from requirements or backend results. */
export function detectGeometryKind(
  req: DesignRequirements,
  results: EngineeringResults | undefined,
): 'wing_rib' | 'i_beam' | 'box_beam' | 'rectangular_plate' | 'unknown' {
  const overview = asRecord(asRecord(results)?.overview)
  const config = typeof overview?.configuration === 'string' ? overview.configuration : ''
  const componentType = (req.componentType || '').toLowerCase()

  // Normalize: replace spaces/hyphens with underscores for matching
  const norm = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, '_')
  const text = `${norm(config)} ${norm(componentType)} ${norm(req.objectives)} ${norm(req.performanceRequirements)}`

  if (text.includes('i_beam') || text.includes('ibeam')) return 'i_beam'
  if (text.includes('box_beam') || text.includes('boxbeam')) return 'box_beam'
  if (text.includes('rectangular_plate') || text.includes('plate')) return 'rectangular_plate'
  if (text.includes('wing_rib') || text.includes('wingrib') || text.includes('rib')) return 'wing_rib'
  return 'unknown'
}

/**
 * Procedural preview geometry only represents a wing rib. Other kinds
 * (i_beam, box_beam, rectangular_plate) must be shown from their canonical
 * GLB artifact or not at all.
 */
export function supportsIllustrativeRibPreview(geometryKind?: string | null): boolean {
  return !geometryKind || geometryKind === 'wing_rib' || geometryKind === 'unknown'
}

/** Build feature list appropriate for the geometry kind. */
export function geometryFeatures(kind: string): ModelSpecification['features'] {
  const base = [
    { id: 'outer-profile', name: 'Outer profile', type: 'Sketch', visible: true },
  ]
  if (kind === 'wing_rib') {
    return [
      ...base,
      { id: 'spar-openings', name: 'Spar openings', type: 'Cutout', visible: true },
      { id: 'lightening-holes', name: 'Lightening holes', type: 'Cutout', visible: true },
      { id: 'cap-flange', name: 'Cap flange', type: 'Structural feature', visible: true },
      { id: 'fastener-pattern', name: 'Fastener pattern', type: 'Detail', visible: true },
      { id: 'stiffener-ribs', name: 'Stiffener ribs', type: 'Structural feature', visible: false },
    ]
  }
  if (kind === 'i_beam') {
    return [
      ...base,
      { id: 'web', name: 'Web', type: 'Cross-section', visible: true },
      { id: 'flange-pair', name: 'Flange pair', type: 'Cross-section', visible: true },
      { id: 'extrusion', name: 'Extrusion', type: 'Extrusion', visible: true },
    ]
  }
  if (kind === 'box_beam') {
    return [
      ...base,
      { id: 'outer-section', name: 'Outer section', type: 'Cross-section', visible: true },
      { id: 'inner-cutout', name: 'Inner cutout', type: 'Cutout', visible: true },
      { id: 'extrusion', name: 'Extrusion', type: 'Extrusion', visible: true },
    ]
  }
  // rectangular_plate
  return [
    ...base,
    { id: 'extrusion', name: 'Extrusion', type: 'Extrusion', visible: true },
  ]
}

export function createModelSpecification(
  req: DesignRequirements,
  results: EngineeringResults | undefined,
  projectName: string,
): ModelSpecification {
  const overview = asRecord(asRecord(results)?.overview)
  const dims = results?.optimizedDimensions ?? req.dimensions
  const geometryKind = detectGeometryKind(req, results)

  // Distinguish wing chord from spar cross-sectional dimensions.
  // Wing rib: chord_mm, height_mm, sheet_thickness_mm
  // I-beam: length_mm, height_mm, flange_width_mm, web_thickness_mm, flange_thickness_mm
  // Box beam: length_mm, outer_width_mm, outer_height_mm, wall_thickness_mm
  // Rectangular plate: length_mm, width_mm, thickness_mm
  const length =
    dims.length ||
    suppliedParameter(results, ['Envelope length', 'Length', 'chord_mm', 'length_mm']) ||
    420
  const width =
    dims.width ||
    suppliedParameter(results, ['Envelope width', 'Width', 'Chord', 'flange_width_mm', 'width_mm', 'outer_width_mm']) ||
    180
  const thickness =
    dims.thickness ||
    suppliedParameter(results, ['Envelope thickness', 'Web thickness', 'Thickness', 'sheet_thickness_mm', 'web_thickness_mm', 'thickness_mm', 'wall_thickness_mm']) ||
    12
  const span = dims.span || suppliedParameter(results, ['Span', 'height_mm', 'outer_height_mm']) || 1800

  return {
    componentName:
      (typeof overview?.componentName === 'string' && overview.componentName.trim()) ||
      projectName ||
      req.componentType ||
      'Aircraft component',
    material:
      (typeof overview?.material === 'string' && overview.material.trim()) ||
      preferredMaterial(results) ||
      req.materialPreference ||
      'Aluminum 7075-T6',
    dimensions: {
      length,
      width,
      thickness,
      span,
    },
    geometryKind,
    displayMode: 'solid',
    showGrid: true,
    showAxes: true,
    features: geometryFeatures(geometryKind),
  }
}
