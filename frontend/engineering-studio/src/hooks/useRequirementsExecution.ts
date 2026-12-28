import { useEffect, useRef } from 'react'
import { useApp } from '../app/store'
import type { ApiMode } from '../config/env'
import {
  applyPollOutcome,
  executionNeedsPolling,
  latestExecution,
  patchExecution,
} from '../features/requirements/execution'
import { pollRequirementsExecution } from '../features/requirements/polling'
import { orchestrationApi } from '../services/orchestrationApi'
import type { DesignProject } from '../types'

/**
 * Resumes polling for the project's active requirements execution.
 *
 * The effect is keyed by execution ID rather than live status so a status
 * update does not abort and restart polling. Component unmounts abort the
 * current request; a later mount resumes from the persisted execution record.
 */
export function useRequirementsExecution(
  project: DesignProject | undefined,
  mode: ApiMode,
): void {
  const { updateProject } = useApp()
  const projectRef = useRef(project)
  projectRef.current = project

  const execution = project ? latestExecution(project) : undefined
  const executionId = execution?.executionId

  useEffect(() => {
    if (mode === 'mock' || !project?.id || !executionId) return

    const current = projectRef.current
    const currentExecution = current ? latestExecution(current) : undefined
    if (!currentExecution || currentExecution.executionId !== executionId) return
    if (!executionNeedsPolling(currentExecution)) return

    const projectId = project.id
    const controller = new AbortController()
    let cancelled = false

    const recordSnapshot = (status: string) => {
      if (cancelled) return
      updateProject(projectId, (currentProject) =>
        patchExecution(currentProject, executionId, {
          status,
          lastPolledAt: new Date().toISOString(),
          error: undefined,
        }),
      )
    }

    pollRequirementsExecution(executionId, {
      api: orchestrationApi,
      signal: controller.signal,
      onSnapshot: (state) => recordSnapshot(state.status),
    })
      .then((outcome) => {
        if (cancelled || outcome.kind === 'aborted') return
        updateProject(projectId, (currentProject) =>
          applyPollOutcome(
            currentProject,
            executionId,
            outcome,
            new Date().toISOString(),
          ),
        )
      })
      .catch((error: unknown) => {
        if (cancelled) return
        if (error instanceof Error && error.name === 'AbortError') return
        updateProject(projectId, (currentProject) =>
          patchExecution(currentProject, executionId, {
            lastPolledAt: new Date().toISOString(),
            error:
              error instanceof Error
                ? error.message
                : 'Requirements execution polling failed.',
          }),
        )
      })

    return () => {
      cancelled = true
      controller.abort()
    }
  }, [executionId, mode, project?.id, updateProject])
}
