/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        navy: {
          950: '#f3f6f7',
          900: '#0a1c2c',
          850: '#ffffff',
          800: '#edf3f6',
          750: '#f8fafb',
          700: '#e7eef2',
          600: '#dce5eb',
        },
        electric: {
          400: '#286e91',
          500: '#246c91',
          600: '#1d5878',
        },
        cyanx: {
          400: '#4fd8e8',
          500: '#2ec4d9',
        },
        success: {
          400: '#4ade80',
          500: '#22c55e',
        },
        warn: {
          400: '#fbbf24',
        },
        danger: {
          400: '#f87171',
        },
      },
      fontFamily: {
        sans: ['Inter', 'Segoe UI', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', '"SF Mono"', 'Consolas', 'monospace'],
      },
      boxShadow: {
        panel: '0 1px 0 rgba(255,255,255,0.04) inset, 0 8px 30px rgba(0,0,0,0.25)',
        glow: '0 0 0 1px rgba(43,140,255,0.35), 0 0 24px rgba(43,140,255,0.15)',
      },
      keyframes: {
        'fade-in': {
          from: { opacity: '0', transform: 'translateY(6px)' },
          to: { opacity: '1', transform: 'translateY(0)' },
        },
        'pulse-dot': {
          '0%, 100%': { opacity: '1' },
          '50%': { opacity: '0.35' },
        },
        shimmer: {
          '100%': { transform: 'translateX(100%)' },
        },
      },
      animation: {
        'fade-in': 'fade-in 0.35s ease-out both',
        'pulse-dot': 'pulse-dot 1.4s ease-in-out infinite',
        shimmer: 'shimmer 1.6s infinite',
      },
    },
  },
  plugins: [],
}
