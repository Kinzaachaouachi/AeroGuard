/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_ORCHESTRATION_API_URL?: string
  readonly VITE_ORCHESTRATION_API_BASE_URL?: string
  readonly VITE_RAG_API_BASE_URL?: string
  readonly VITE_RAG_API_URL?: string
  readonly VITE_API_MODE?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
