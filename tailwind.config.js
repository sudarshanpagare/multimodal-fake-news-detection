/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        cyber: {
          space: "#080c14",
          card: "rgba(21, 27, 44, 0.7)",
          border: "rgba(59, 130, 246, 0.2)",
          glow: "rgba(59, 130, 246, 0.4)",
          text: "#f8fafc",
          muted: "#94a3b8"
        },
        brand: {
          primary: "#2563eb",
          success: "#10b981",
          danger: "#ef4444",
          warning: "#f59e0b",
          accent: "#8b5cf6"
        }
      },
      fontFamily: {
        sans: ['Outfit', 'Inter', 'sans-serif'],
      },
      backdropBlur: {
        xs: '2px',
      }
    },
  },
  plugins: [],
}
