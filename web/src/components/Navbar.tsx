import { useEffect, useState } from 'react';

const NAV_ITEMS = [
  { id: 'demo', label: 'Try it' },
  { id: 'how-it-works', label: 'How it works' },
  { id: 'results', label: 'Results' },
  { id: 'finding', label: 'Research finding' },
  { id: 'team', label: 'Team' },
];

export function Navbar() {
  const [menuOpen, setMenuOpen] = useState(false);
  const [activeId, setActiveId] = useState<string>('');

  useEffect(() => {
    const sections = NAV_ITEMS.map((item) => document.getElementById(item.id)).filter(
      (el): el is HTMLElement => el !== null,
    );
    if (sections.length === 0) return;

    let rafId = 0;
    const updateActive = () => {
      rafId = 0;
      const offset = 120;
      let current = '';
      for (const section of sections) {
        if (section.getBoundingClientRect().top <= offset) {
          current = section.id;
        }
      }
      setActiveId(current);
    };

    const onScroll = () => {
      if (!rafId) {
        rafId = window.requestAnimationFrame(updateActive);
      }
    };

    updateActive();
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll, { passive: true });
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
    };
  }, []);

  return (
    <header className="site-nav dark-surface">
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>
      <div className="container site-nav-inner">
        <a className="nav-brand" href="#top" aria-label="FrostLeaf home">
          <svg width="24" height="24" viewBox="0 0 64 64" fill="none" aria-hidden="true">
            <path
              d="M15 49C15 29.5 27.5 15 49 14C48 35.5 34.5 49 15 49Z"
              fill="#1B6540"
              stroke="#7AD6A2"
              strokeWidth="3"
              strokeLinejoin="round"
            />
            <path
              d="M14 50C22.5 41.5 32.5 31.5 45 19"
              stroke="#F4F6F1"
              strokeWidth="2.6"
              strokeLinecap="round"
            />
          </svg>
          <span>FrostLeaf</span>
        </a>

        <nav aria-label="Primary navigation">
          <ul className="nav-links">
            {NAV_ITEMS.map((item) => (
              <li key={item.id}>
                <a
                  className="nav-link"
                  href={`#${item.id}`}
                  aria-current={activeId === item.id ? 'true' : undefined}
                >
                  {item.label}
                </a>
              </li>
            ))}
          </ul>
        </nav>

        <button
          type="button"
          className="nav-menu-btn"
          aria-expanded={menuOpen}
          aria-controls="mobile-nav-drawer"
          aria-label={menuOpen ? 'Close navigation menu' : 'Open navigation menu'}
          onClick={() => setMenuOpen((prev) => !prev)}
        >
          {menuOpen ? (
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path
                d="M6 6L18 18M18 6L6 18"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
              />
            </svg>
          ) : (
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path
                d="M4 7H20M4 12H20M4 17H20"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
              />
            </svg>
          )}
        </button>
      </div>

      <div
        id="mobile-nav-drawer"
        className={`nav-mobile-drawer ${menuOpen ? 'is-open' : ''}`}
      >
        <nav aria-label="Mobile navigation">
          <ul className="nav-mobile-list">
            {NAV_ITEMS.map((item) => (
              <li key={item.id}>
                <a
                  className="nav-link"
                  href={`#${item.id}`}
                  aria-current={activeId === item.id ? 'true' : undefined}
                  onClick={() => setMenuOpen(false)}
                >
                  {item.label}
                </a>
              </li>
            ))}
          </ul>
        </nav>
      </div>
    </header>
  );
}
