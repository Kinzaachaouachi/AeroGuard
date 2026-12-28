import { describe, it, expect } from 'vitest'
import {
  detectGeometryKind,
  geometryFeatures,
  createModelSpecification,
  supportsIllustrativeRibPreview,
} from './specification'
import type { DesignRequirements, EngineeringResults } from '../../types'

const baseRequirements: DesignRequirements = {
  description: '',
  componentType: '',
  objectives: '',
  operatingConditions: '',
  performanceRequirements: '',
  constraints: '',
  images: [],
  dimensions: { length: 100, width: 50, thickness: 10, span: 200 },
  materialPreference: 'Aluminum 7075-T6',
  appliedLoad: 0,
  maxAllowableStress: 0,
  maxWeight: 0,
  manufacturingConstraints: '',
}

describe('detectGeometryKind', () => {
  it('detects i_beam from component type', () => {
    const req = { ...baseRequirements, componentType: 'I-beam spar' }
    expect(detectGeometryKind(req, undefined)).toBe('i_beam')
  })

  it('detects i_beam from objectives', () => {
    const req = { ...baseRequirements, componentType: 'Spar', objectives: 'Design an I-beam spar for wing carry-through' }
    expect(detectGeometryKind(req, undefined)).toBe('i_beam')
  })

  it('detects box_beam from component type', () => {
    const req = { ...baseRequirements, componentType: 'Box beam spar' }
    expect(detectGeometryKind(req, undefined)).toBe('box_beam')
  })

  it('detects rectangular_plate from component type', () => {
    const req = { ...baseRequirements, componentType: 'Rectangular plate' }
    expect(detectGeometryKind(req, undefined)).toBe('rectangular_plate')
  })

  it('detects wing_rib from component type', () => {
    const req = { ...baseRequirements, componentType: 'Wing rib' }
    expect(detectGeometryKind(req, undefined)).toBe('wing_rib')
  })

  it('defaults to unknown', () => {
    const req = { ...baseRequirements, componentType: 'Unknown component' }
    expect(detectGeometryKind(req, undefined)).toBe('unknown')
  })
})

describe('supportsIllustrativeRibPreview', () => {
  it('allows the procedural wing-rib preview only for rib/unknown kinds', () => {
    expect(supportsIllustrativeRibPreview('wing_rib')).toBe(true)
    expect(supportsIllustrativeRibPreview('unknown')).toBe(true)
    expect(supportsIllustrativeRibPreview(undefined)).toBe(true)
  })

  it('rejects canonical non-rib geometry kinds', () => {
    expect(supportsIllustrativeRibPreview('i_beam')).toBe(false)
    expect(supportsIllustrativeRibPreview('box_beam')).toBe(false)
    expect(supportsIllustrativeRibPreview('rectangular_plate')).toBe(false)
  })
})

describe('geometryFeatures', () => {
  it('returns wing rib features', () => {
    const features = geometryFeatures('wing_rib')
    expect(features.some(f => f.id === 'spar-openings')).toBe(true)
    expect(features.some(f => f.id === 'lightening-holes')).toBe(true)
    expect(features.some(f => f.id === 'cap-flange')).toBe(true)
    expect(features.some(f => f.id === 'fastener-pattern')).toBe(true)
    expect(features.some(f => f.id === 'stiffener-ribs')).toBe(true)
  })

  it('returns I-beam features (no wing rib features)', () => {
    const features = geometryFeatures('i_beam')
    expect(features.some(f => f.id === 'web')).toBe(true)
    expect(features.some(f => f.id === 'flange-pair')).toBe(true)
    expect(features.some(f => f.id === 'extrusion')).toBe(true)
    expect(features.some(f => f.id === 'spar-openings')).toBe(false)
    expect(features.some(f => f.id === 'lightening-holes')).toBe(false)
    expect(features.some(f => f.id === 'cap-flange')).toBe(false)
  })

  it('returns box beam features', () => {
    const features = geometryFeatures('box_beam')
    expect(features.some(f => f.id === 'outer-section')).toBe(true)
    expect(features.some(f => f.id === 'inner-cutout')).toBe(true)
    expect(features.some(f => f.id === 'extrusion')).toBe(true)
  })

  it('returns rectangular plate features', () => {
    const features = geometryFeatures('rectangular_plate')
    expect(features.some(f => f.id === 'outer-profile')).toBe(true)
    expect(features.some(f => f.id === 'extrusion')).toBe(true)
    expect(features.some(f => f.id === 'spar-openings')).toBe(false)
  })

  it('returns empty features for unknown kind', () => {
    const features = geometryFeatures('unknown')
    expect(features.length).toBe(2) // base + extrusion
    expect(features[0].id).toBe('outer-profile')
  })
})

describe('createModelSpecification', () => {
  it('creates I-beam specification with spar dimensions', () => {
    const results = {
      overview: { componentName: 'I-beam Spar', material: 'Steel 4340', configuration: 'I-beam spar with flanges' },
      optimizedDimensions: { length: 200, width: 60, thickness: 6, span: 0 },
    } as EngineeringResults
    const req = { ...baseRequirements, componentType: 'I-beam spar' }
    const spec = createModelSpecification(req, results, 'Test Spar')

    expect(spec.componentName).toBe('I-beam Spar')
    expect(spec.material).toBe('Steel 4340')
    expect(spec.geometryKind).toBe('i_beam')
    expect(spec.dimensions.length).toBe(200)
    expect(spec.dimensions.width).toBe(60) // flange_width_mm
    expect(spec.dimensions.thickness).toBe(6) // web_thickness_mm
    expect(spec.dimensions.span).toBe(1800) // height_mm mapped to span in fallback
  })

  it('creates wing rib specification with chord/height dimensions', () => {
    const results = {
      overview: { componentName: 'Wing Rib A12', material: 'Aluminum 7075-T6', configuration: 'NACA 2412 wing rib' },
      optimizedDimensions: { length: 150, width: 60, thickness: 3, span: 0 },
    } as EngineeringResults
    const req = { ...baseRequirements, componentType: 'Wing rib' }
    const spec = createModelSpecification(req, results, 'Test Rib')

    expect(spec.componentName).toBe('Wing Rib A12')
    expect(spec.geometryKind).toBe('wing_rib')
    expect(spec.dimensions.length).toBe(150) // chord_mm
    expect(spec.dimensions.width).toBe(60) // height_mm
    expect(spec.dimensions.thickness).toBe(3) // sheet_thickness_mm
  })

  it('creates rectangular plate specification', () => {
    const results = {
      overview: { componentName: 'Plate', material: 'Aluminum 7075-T6', configuration: 'Rectangular plate' },
      optimizedDimensions: { length: 100, width: 50, thickness: 5, span: 0 },
    } as EngineeringResults
    const req = { ...baseRequirements, componentType: 'Rectangular plate' }
    const spec = createModelSpecification(req, results, 'Test Plate')

    expect(spec.geometryKind).toBe('rectangular_plate')
    expect(spec.dimensions.length).toBe(100)
    expect(spec.dimensions.width).toBe(50)
    expect(spec.dimensions.thickness).toBe(5)
  })

  it('uses fallback defaults when no results provided', () => {
    const req = { ...baseRequirements, componentType: 'Rectangular plate' }
    const spec = createModelSpecification(req, undefined, 'Test')

    expect(spec.geometryKind).toBe('rectangular_plate') // plate keyword
    expect(spec.dimensions.length).toBe(100) // from req.dimensions.length
    expect(spec.dimensions.width).toBe(50) // from req.dimensions.width
    expect(spec.dimensions.thickness).toBe(10) // from req.dimensions.thickness
  })
})
