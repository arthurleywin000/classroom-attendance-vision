import React from 'react'
import { createRoot } from 'react-dom/client'
import './styles.css'

function App() {
  const [apiStatus, setApiStatus] = React.useState('Checking...')
  React.useEffect(() => {
    fetch(`${import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'}/api/health`)
      .then(r => r.json()).then(() => setApiStatus('Connected'))
      .catch(() => setApiStatus('API unavailable'))
  }, [])
  return <main className="shell">
    <header><div><p className="eyebrow">AI & DATA SCIENCE · CAPSTONE</p><h1>Classroom Attendance</h1><p className="sub">Quality-aware recognition · Track-level evidence · Session presence</p></div><span className="status">{apiStatus}</span></header>
    <section className="grid">
      <article className="panel"><p className="eyebrow">SYSTEM OVERVIEW</p><h2>Prototype workspace</h2><p>Connect a phone camera stream, validate detection and tracking, then integrate recognition and session attendance.</p><div className="steps">{['Camera input','Person + face detection','Tracking & association','FIQA + ArcFace','Open-set matching','Session presence'].map((s,i)=><div className="step" key={s}><b>{String(i+1).padStart(2,'0')}</b>{s}</div>)}</div></article>
      <article className="panel"><p className="eyebrow">SAFETY RULE</p><h2>Track is not identity</h2><p>A tracker ID preserves temporary continuity only. Student identity must be supported by reliable facial evidence. Unknown or ambiguous observations go to teacher review.</p><div className="notice">Recognition and attendance decisions are not implemented in this starter UI.</div></article>
    </section>
    <footer>Starter scaffold · React + FastAPI + PostgreSQL / pgvector</footer>
  </main>
}
createRoot(document.getElementById('root')).render(<App />)
