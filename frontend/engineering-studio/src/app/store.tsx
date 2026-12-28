import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'
import type { DesignProject, ProjectStage, ProjectStatus, ToastMessage } from '../types'
import { workspaceStore } from '../services/workspaceStore'
import { createInitialAgents } from '../features/agents/workflow'
import { emptyRequirements } from '../features/requirements/requirements'
import { makeId } from '../utils'

export const statusForStage = (stage: ProjectStage): ProjectStatus => {
  switch (stage) {
    case 'requirements':
      return 'Requirements'
    case 'workflow':
      return 'Optimizing'
    case 'results':
      return 'Results Ready'
    case 'modeling':
      return 'Completed'
  }
}

export function createNewProject(): DesignProject {
  const now = new Date().toISOString()
  return {
    id: makeId('proj'),
    name: 'Untitled Design',
    componentType: '',
    stage: 'requirements',
    status: 'Requirements',
    createdAt: now,
    updatedAt: now,
    requirements: emptyRequirements(),
    conversation: [],
    agents: createInitialAgents(),
    events: [],
    workflowStep: 0,
  }
}

interface AppContextValue {
  projects: DesignProject[]
  activeProjectId: string | null
  toasts: ToastMessage[]
  getProject: (id: string | undefined) => DesignProject | undefined
  createProject: () => DesignProject
  updateProject: (id: string, update: Partial<DesignProject> | ((project: DesignProject) => DesignProject)) => void
  deleteProject: (id: string) => void
  setActiveProject: (id: string | null) => void
  showToast: (title: string, description?: string, tone?: ToastMessage['tone']) => void
  dismissToast: (id: string) => void
}

const AppContext = createContext<AppContextValue | null>(null)

export function AppProvider({ children }: { children: ReactNode }) {
  const [projects, setProjects] = useState<DesignProject[]>(() => workspaceStore.loadProjects())
  const [activeProjectId, setActiveProjectId] = useState<string | null>(() => workspaceStore.loadActiveProjectId())
  const [toasts, setToasts] = useState<ToastMessage[]>([])

  useEffect(() => {
    workspaceStore.saveProjects(projects)
  }, [projects])

  useEffect(() => {
    workspaceStore.saveActiveProjectId(activeProjectId)
  }, [activeProjectId])

  const getProject = useCallback(
    (id: string | undefined) => (id ? projects.find((project) => project.id === id) : undefined),
    [projects],
  )

  const createProject = useCallback(() => {
    const project = createNewProject()
    setProjects((current) => [project, ...current])
    setActiveProjectId(project.id)
    return project
  }, [])

  const updateProject = useCallback(
    (id: string, update: Partial<DesignProject> | ((project: DesignProject) => DesignProject)) => {
      setProjects((current) =>
        current.map((project) => {
          if (project.id !== id) return project
          const next = typeof update === 'function' ? update(project) : { ...project, ...update }
          return { ...next, id: project.id, updatedAt: new Date().toISOString() }
        }),
      )
    },
    [],
  )

  const deleteProject = useCallback((id: string) => {
    setProjects((current) => current.filter((project) => project.id !== id))
    setActiveProjectId((current) => (current === id ? null : current))
  }, [])

  const showToast = useCallback((title: string, description?: string, tone: ToastMessage['tone'] = 'info') => {
    const toast: ToastMessage = { id: makeId('toast'), title, description, tone }
    setToasts((current) => [...current, toast])
    window.setTimeout(() => {
      setToasts((current) => current.filter((item) => item.id !== toast.id))
    }, 3800)
  }, [])

  const dismissToast = useCallback((id: string) => {
    setToasts((current) => current.filter((item) => item.id !== id))
  }, [])

  const value = useMemo<AppContextValue>(
    () => ({
      projects,
      activeProjectId,
      toasts,
      getProject,
      createProject,
      updateProject,
      deleteProject,
      setActiveProject: setActiveProjectId,
      showToast,
      dismissToast,
    }),
    [
      projects,
      activeProjectId,
      toasts,
      getProject,
      createProject,
      updateProject,
      deleteProject,
      showToast,
      dismissToast,
    ],
  )

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>
}

export function useApp(): AppContextValue {
  const context = useContext(AppContext)
  if (!context) throw new Error('useApp must be used within AppProvider')
  return context
}
