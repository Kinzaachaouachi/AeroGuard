import { Suspense, useState } from 'react'
import { Outlet } from 'react-router-dom'
import { Sidebar } from '../components/layout/Sidebar'
import { Topbar } from '../components/layout/Topbar'
import { ToastHost } from '../components/ui'

export function AppLayout() {
  const [mobileOpen, setMobileOpen] = useState(false)

  return (
    <div className="flex h-full min-h-screen">
      <Sidebar mobileOpen={mobileOpen} onClose={() => setMobileOpen(false)} />
      <div className="workspace flex min-w-0 flex-1 flex-col lg:pl-[272px]">
        <Topbar onMenu={() => setMobileOpen(true)} />
        <main className="flex-1 overflow-x-hidden px-4 py-4 sm:px-5 lg:px-6">
          <div className="mx-auto max-w-[1600px]">
            <Suspense
              fallback={
                <div className="flex min-h-[50vh] flex-col items-center justify-center gap-3">
                  <div className="h-7 w-7 animate-spin rounded-full border-2 border-white/10 border-t-electric-400" />
                  <p className="text-xs text-slate-500">Loading workspace module…</p>
                </div>
              }
            >
              <Outlet />
            </Suspense>
          </div>
        </main>
      </div>
      <ToastHost />
    </div>
  )
}
