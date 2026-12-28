import type { ConversationMessage, DesignProject } from '../types'

function restoreConversation(value: unknown): ConversationMessage[] {
  if (!Array.isArray(value)) return []
  return value.filter(
    (message): message is ConversationMessage =>
      Boolean(message) &&
      typeof message === 'object' &&
      typeof (message as ConversationMessage).id === 'string' &&
      ((message as ConversationMessage).role === 'user' ||
        (message as ConversationMessage).role === 'assistant') &&
      typeof (message as ConversationMessage).content === 'string',
  )
}

const STORAGE_KEY = 'aeroguard.projects.v1'
const ACTIVE_KEY = 'aeroguard.activeProject.v1'

/**
 * Browser-side drafts and references to backend executions.
 *
 * Real user projects are stripped of legacy simulation fields on load.
 */
export const workspaceStore = {
  loadProjects(): DesignProject[] {
    try {
      const raw = localStorage.getItem(STORAGE_KEY)
      let projects: DesignProject[] = []
      if (raw) {
        const parsed: unknown = JSON.parse(raw)
        if (Array.isArray(parsed)) {
          projects = (parsed as DesignProject[]).filter(
            (project) => project && typeof project.id === 'string' && !project.id.startsWith('demo-'),
          )
        }
      }

      const cleaned = projects.map((project) => ({
        ...project,
        conversation: restoreConversation(project.conversation),
        events: [],
        results: undefined,
        ...(project.executions?.length ? {} : { stage: 'requirements' as const, status: 'Requirements' as const, workflowStep: 0 }),
      }))

      return cleaned
    } catch {
      return []
    }
  },

  saveProjects(projects: DesignProject[]): void {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(projects))
    } catch {
      // Workspace state remains available in memory for this browser session.
    }
  },

  clear(): void {
    try {
      localStorage.removeItem(STORAGE_KEY)
      localStorage.removeItem(ACTIVE_KEY)
    } catch {
      // Ignore browser storage restrictions.
    }
  },

  loadActiveProjectId(): string | null {
    try {
      return localStorage.getItem(ACTIVE_KEY) || null
    } catch {
      return null
    }
  },

  saveActiveProjectId(id: string | null): void {
    try {
      if (id) localStorage.setItem(ACTIVE_KEY, id)
      else localStorage.removeItem(ACTIVE_KEY)
    } catch {
      // Ignore browser storage restrictions.
    }
  },
}
