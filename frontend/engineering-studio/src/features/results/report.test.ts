import { describe, it, expect } from 'vitest'
import { describeEngineeringEvaluation, describeOptimizationResult } from './report'

describe('describeOptimizationResult', () => {
  it('projects candidates, feasibility, and selection without inventing data', () => {
    const view = describeOptimizationResult({
      optimization_result: {
        summary: "Selected candidate 'candidate_002' (mass=95.7kg). 1/2 candidates feasible.",
        total_candidates: 2,
        feasible_candidates: 1,
        best_candidate: {
          candidate_id: 'candidate_002',
          design_variables: { height_mm: 360, flange_thickness_mm: 24 },
          feasible: true,
          selected: true,
          objective_values: { minimize_structural_mass: 95.697 },
        },
        all_selections: [
          {
            candidate_id: 'candidate_001',
            design_variables: { height_mm: 180, flange_thickness_mm: 6 },
            feasible: false,
            selected: false,
            constraint_violations: ['allowable_von_mises_stress violated'],
            objective_values: { minimize_structural_mass: 32.27 },
          },
          {
            candidate_id: 'candidate_002',
            design_variables: { height_mm: 360, flange_thickness_mm: 24 },
            feasible: true,
            selected: true,
            constraint_violations: [],
            objective_values: { minimize_structural_mass: 95.697 },
          },
        ],
      },
    })

    expect(view.hasResult).toBe(true)
    expect(view.bestCandidateId).toBe('candidate_002')
    expect(view.feasibleCandidates).toBe(1)
    expect(view.totalCandidates).toBe(2)
    expect(view.candidates).toHaveLength(2)
    expect(view.candidates[0]).toMatchObject({
      candidateId: 'candidate_001',
      heightMm: 180,
      flangeThicknessMm: 6,
      massKg: 32.27,
      feasible: false,
      selected: false,
    })
    expect(view.candidates[1]).toMatchObject({
      candidateId: 'candidate_002',
      heightMm: 360,
      flangeThicknessMm: 24,
      feasible: true,
      selected: true,
    })
  })

  it('reports absence when no optimization result exists', () => {
    expect(describeOptimizationResult({}).hasResult).toBe(false)
    expect(describeOptimizationResult(undefined).candidates).toEqual([])
  })
})

describe('describeEngineeringEvaluation', () => {
  it('projects criteria statuses and measured values', () => {
    const view = describeEngineeringEvaluation({
      engineering_evaluation: {
        overall_status: 'PASS',
        summary: 'All 1 criterion(ia) satisfied.',
        passed_count: 1,
        failed_count: 0,
        indeterminate_count: 0,
        criterion_evaluations: [
          {
            name: 'max_von_mises_stress',
            discipline: 'structures',
            unit: 'Pa',
            operator: '<=',
            threshold: 250000000,
            measured_value: 120000000,
            status: 'PASS',
            mandatory: true,
          },
        ],
      },
    })

    expect(view.hasEvaluation).toBe(true)
    expect(view.overallStatus).toBe('PASS')
    expect(view.criteria).toEqual([
      {
        name: 'max_von_mises_stress',
        discipline: 'structures',
        unit: 'Pa',
        operator: '<=',
        threshold: 250000000,
        measured: 120000000,
        status: 'PASS',
        mandatory: true,
      },
    ])
  })
})
