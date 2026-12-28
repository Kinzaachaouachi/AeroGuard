import { lazy } from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { AppProvider } from './store'
import { AppLayout } from '../layouts/AppLayout'
import Dashboard from '../pages/Dashboard'
import NewDesign from '../pages/NewDesign'
import Projects from '../pages/Projects'
import Settings from '../pages/Settings'
import ReturnToAeroGuard from '../pages/ReturnToAeroGuard'

const AgenticWorkflow = lazy(() => import('../pages/AgenticWorkflow'))
const Results = lazy(() => import('../pages/Results'))
const ModelingStudio = lazy(() => import('../pages/ModelingStudio'))
const KnowledgeBase = lazy(() => import('../pages/KnowledgeBase'))
const RagPlayground = lazy(() => import('../pages/RagPlayground'))

export default function App() {
  return (
    <BrowserRouter basename={import.meta.env.BASE_URL}>
      <AppProvider>
        <Routes>
          <Route element={<AppLayout />}>
            <Route index element={<Dashboard />} />
            <Route path="design" element={<NewDesign />} />
            <Route path="workflow/:projectId" element={<AgenticWorkflow />} />
            <Route path="results/:projectId" element={<Results />} />
            <Route path="studio/:projectId" element={<ModelingStudio />} />
            <Route path="projects" element={<Projects />} />
            <Route path="knowledge" element={<KnowledgeBase />} />
            <Route path="developer/rag-playground" element={<RagPlayground />} />
            <Route path="settings" element={<Settings />} />
            <Route path="return" element={<ReturnToAeroGuard />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </AppProvider>
    </BrowserRouter>
  )
}
