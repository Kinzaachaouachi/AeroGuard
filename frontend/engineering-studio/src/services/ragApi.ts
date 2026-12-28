import {
  DEFAULT_RAG_API_BASE_URL,
  getEnvironment,
} from '../config/env'
import type {
  RagChunk,
  RagDocument,
  RagDocumentDetail,
  RagDocumentList,
  RagHealth,
  RagSearchRequest,
  RagSearchResponse,
} from '../types/rag'

const DEFAULT_BASE_URL = DEFAULT_RAG_API_BASE_URL

function baseUrl(): string {
  return getEnvironment().ragApiBaseUrl
}

export { DEFAULT_BASE_URL }

class RagApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
    public readonly body: unknown,
  ) {
    super(message)
    this.name = 'RagApiError'
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), 90000)

  try {
    const response = await fetch(`${baseUrl()}${path}`, {
      ...init,
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        ...(init?.headers ?? {}),
      },
    })

    if (!response.ok) {
      let body: unknown = null
      try {
        body = await response.json()
      } catch {
        body = await response.text()
      }
      throw new RagApiError(
        `Knowledge API request failed (${response.status})`,
        response.status,
        body,
      )
    }

    if (response.status === 204) return null as unknown as T
    return (await response.json()) as T
  } catch (error) {
    if (error instanceof RagApiError) throw error
    if (error instanceof Error && error.name === 'AbortError') {
      throw new RagApiError('Knowledge API request timed out', 504, null)
    }
    throw new RagApiError(
      error instanceof Error ? error.message : 'Unknown Knowledge API error',
      0,
      null,
    )
  } finally {
    clearTimeout(timeoutId)
  }
}

export const ragApi = {
  health(): Promise<RagHealth> {
    return request<RagHealth>('/health')
  },

  live(): Promise<{ status: string }> {
    return request<{ status: string }>('/health/live')
  },

  ready(): Promise<RagHealth> {
    return request<RagHealth>('/health/ready')
  },

  search(payload: RagSearchRequest): Promise<RagSearchResponse> {
    return request<RagSearchResponse>('/retrieval/search', {
      method: 'POST',
      body: JSON.stringify(payload),
    })
  },

  listDocuments(params?: {
    domain?: string | null
    year_min?: number | null
    year_max?: number | null
    limit?: number
    offset?: number
  }): Promise<RagDocumentList> {
    const search = new URLSearchParams()
    if (params?.domain) search.set('domain', params.domain)
    if (params?.year_min != null) search.set('year_min', String(params.year_min))
    if (params?.year_max != null) search.set('year_max', String(params.year_max))
    if (params?.limit != null) search.set('limit', String(params.limit))
    if (params?.offset != null) search.set('offset', String(params.offset))
    const query = search.toString()
    return request<RagDocumentList>(`/documents${query ? `?${query}` : ''}`)
  },

  getDocument(documentId: number): Promise<RagDocumentDetail> {
    return request<RagDocumentDetail>(`/documents/${documentId}`)
  },

  getDocumentChunks(
    documentId: number,
    params?: { level?: string | null; limit?: number; offset?: number },
  ): Promise<RagChunk[]> {
    const search = new URLSearchParams()
    if (params?.level) search.set('level', params.level)
    if (params?.limit != null) search.set('limit', String(params.limit))
    if (params?.offset != null) search.set('offset', String(params.offset))
    const query = search.toString()
    return request<RagChunk[]>(
      `/documents/${documentId}/chunks${query ? `?${query}` : ''}`,
    )
  },
}

export { RagApiError }
export type { RagChunk, RagDocument, RagDocumentDetail, RagDocumentList }
