import { useEffect, useState } from 'react'
import './_brutalist.css'

type Camera = {
  id: string
  name: string
  seen: string
  status: string
  resolution: string
  source: string
  enabled: string
  address: string
}

const CAMERAS: Camera[] = [
  { id: 'CAM 01', name: 'Front entrance', seen: '2 seconds ago', status: 'Healthy · sample', resolution: '1920 × 1080', source: 'RTSP', enabled: 'Yes', address: '10.0.0.21' },
  { id: 'CAM 02', name: 'Driveway', seen: '4 seconds ago', status: 'Healthy · sample', resolution: '2560 × 1440', source: 'RTSP', enabled: 'Yes', address: '10.0.0.22' },
  { id: 'CAM 03', name: 'Back garden', seen: '3 seconds ago', status: 'Healthy · sample', resolution: '1920 × 1080', source: 'RTSP', enabled: 'Yes', address: '10.0.0.23' },
]

const NAVIGATION = [
  { label: 'Live', code: '01' },
  { label: 'Events', code: '02' },
  { label: 'Settings', code: '03' },
  { label: 'System', code: '04' },
]

export function Brutalist() {
  const [selected, setSelected] = useState('ALL')
  const [activeNav, setActiveNav] = useState('Live')
  const [refreshing, setRefreshing] = useState(false)
  const [notice, setNotice] = useState('')

  useEffect(() => {
    if (!notice) return
    const timer = window.setTimeout(() => setNotice(''), 2800)
    return () => window.clearTimeout(timer)
  }, [notice])

  useEffect(() => {
    if (!refreshing) return
    const timer = window.setTimeout(() => {
      setRefreshing(false)
      setNotice('Preview refreshed. Camera data remains sample-only.')
    }, 700)
    return () => window.clearTimeout(timer)
  }, [refreshing])

  const visibleCameras = selected === 'ALL' ? CAMERAS : CAMERAS.filter(camera => camera.id === selected)

  function navigate(label: string) {
    setActiveNav(label)
    if (label !== 'Live') setNotice(`${label} is outside this live-view preview.`)
  }

  return (
    <div className="hsb">
      <div className="hsb__layout">
        <aside className="hsb__rail" aria-label="HomeSec navigation">
          <div className="hsb__brand"><span className="hsb__brand-mark">HS</span>HOMESEC<small>Operator console / 04</small></div>
          <p className="hsb__rail-label">Workspace</p>
          <nav className="hsb__nav" aria-label="Primary">
            {NAVIGATION.map(item => (
              <button key={item.label} className="hsb__nav-button" type="button" aria-current={activeNav === item.label ? 'page' : undefined} onClick={() => navigate(item.label)}>
                <span className="hsb__nav-index">{item.code}</span>{item.label}
              </button>
            ))}
          </nav>
          <div className="hsb__rail-bottom">
            <div className="hsb__health-tile">
              <div className="hsb__health-kicker">System health / sample</div>
              <div className="hsb__health-row"><span className="hsb__health-dot" /> NOMINAL</div>
            </div>
            <div className="hsb__build">LOCAL DESIGN PREVIEW<br />NO SERVER CONNECTION</div>
          </div>
        </aside>

        <main className="hsb__main">
          <div className="hsb__topline">
            <div className="hsb__preview-stamp">Design preview / sample camera data / not connected</div>
            <span className="hsb__theme-label">Dark mode</span>
          </div>

          <section aria-labelledby="live-heading">
            <div className="hsb__title-row">
              <div><p className="hsb__eyebrow">Home security / Camera wall</p><h1 className="hsb__title" id="live-heading">LIVE<em>.</em></h1></div>
              <p className="hsb__subtitle">Direct visibility. No guesswork. These camera viewports are intentionally offline in this preview.</p>
            </div>

            <div className="hsb__controlbar">
              <div className="hsb__filter" role="group" aria-label="Filter cameras">
                <button className="hsb__filter-btn" type="button" aria-pressed={selected === 'ALL'} onClick={() => setSelected('ALL')}>All / 03</button>
                {CAMERAS.map(camera => <button key={camera.id} className="hsb__filter-btn" type="button" aria-pressed={selected === camera.id} onClick={() => setSelected(camera.id)}>{camera.id}</button>)}
              </div>
              <button className="hsb__button hsb__refresh" type="button" disabled={refreshing} onClick={() => setRefreshing(true)} aria-live="polite">
                <span aria-hidden="true">{refreshing ? '↻' : '↻'}</span>{refreshing ? 'Refreshing sample' : 'Refresh cameras'}
              </button>
            </div>

            <div className="hsb__grid" aria-live="polite">
              {visibleCameras.map((camera, index) => (
                <article className={`hsb__camera${index === 0 && selected === 'ALL' ? ' hsb__camera--primary' : ''}`} key={camera.id}>
                  <header className="hsb__camera-head">
                    <div className="hsb__camera-ident"><span className="hsb__camera-id">{camera.id}</span><h2 className="hsb__camera-name">{camera.name}</h2></div>
                    <span className="hsb__status"><i className="hsb__status-mark" />{camera.status}</span>
                  </header>
                  <div className="hsb__viewport" role="img" aria-label={`${camera.name} offline sample viewport`}>
                    <span className="hsb__viewport-code">NO SIGNAL / PREVIEW</span>
                    <span className="hsb__frame-corners" aria-hidden="true" />
                    <div className="hsb__offline"><strong>VIEWPORT OFFLINE</strong>SAMPLE FRAME / NO CAMERA CONNECTION</div>
                  </div>
                  <div className="hsb__camera-foot">
                    <div className="hsb__seen">LAST SEEN <b>{camera.seen} · sample</b></div>
                    <div className="hsb__actions">
                      <button className="hsb__button hsb__button--solid" type="button" onClick={() => setNotice('Events view is outside this live-view preview.')}>View events</button>
                      <button className="hsb__button" type="button" onClick={() => setNotice('Camera settings are outside this live-view preview.')}>Camera settings</button>
                    </div>
                  </div>
                  <details className="hsb__technical">
                    <summary>Technical details</summary>
                    <dl className="hsb__details">
                      <div className="hsb__detail"><dt>Source</dt><dd>{camera.source}</dd></div>
                      <div className="hsb__detail"><dt>Enabled</dt><dd>{camera.enabled}</dd></div>
                      <div className="hsb__detail"><dt>Resolution</dt><dd>{camera.resolution}</dd></div>
                      <div className="hsb__detail"><dt>Local address</dt><dd>{camera.address}</dd></div>
                    </dl>
                  </details>
                </article>
              ))}
              {visibleCameras.length === 0 && <div className="hsb__selection-empty">NO CAMERA MATCHES THIS FILTER.</div>}
            </div>
          </section>
        </main>
      </div>
      <nav className="hsb__mobile-nav" aria-label="Mobile navigation">
        {NAVIGATION.map(item => <button key={item.label} type="button" aria-current={activeNav === item.label ? 'page' : undefined} onClick={() => navigate(item.label)}>{item.label}</button>)}
      </nav>
      {notice && <div className="hsb__notice" role="status">{notice}</div>}
    </div>
  )
}
