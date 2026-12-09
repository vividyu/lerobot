/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{vue,ts,tsx}'],
  theme: {
    extend: {
      colors: {
        studio: {
          bg: '#0b111b',
          panel: '#111a2b',
          border: '#1f2e47',
        },
      },
      fontFamily: {
        sans: ['"Microsoft YaHei UI"', 'Inter', 'system-ui', 'sans-serif'],
        mono: ['Consolas', '"JetBrains Mono"', 'ui-monospace', 'monospace'],
      },
    },
  },
  plugins: [],
}
