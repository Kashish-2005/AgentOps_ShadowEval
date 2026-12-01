import type { Theme } from "../hooks/useTheme";

interface HeaderProps {
  runCount: number;
  backendOnline: boolean;
  theme: Theme;
  onToggleTheme: () => void;
  onOpenAdmin: () => void;
  hasAdminKey: boolean;
}

export function Header({
  runCount,
  backendOnline,
  theme,
  onToggleTheme,
  onOpenAdmin,
  hasAdminKey,
}: HeaderProps) {
  return (
    <header className="app-header">
      <div className="app-header__left">
        <div className="app-header__brand">
          <span className="app-header__logo" aria-hidden="true">
            <svg viewBox="0 0 24 24" width="22" height="22">
              <path
                d="M12 2L3 7v6c0 5 3.8 9.3 9 10 5.2-.7 9-5 9-10V7l-9-5z"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinejoin="round"
              />
              <path
                d="M8 12.5l2.8 2.8L16 10"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </span>
          <span className="app-header__name mono">AgentOps</span>
          <span className="app-header__accent mono">ShadowEval</span>
        </div>
        <span className="app-header__version mono">v1.0.0</span>
      </div>

      <div className="app-header__right">
        <div className="app-header__status">
          <span
            className={`status-dot ${backendOnline ? "status-dot--online" : "status-dot--offline"}`}
            aria-label={backendOnline ? "Backend online" : "Backend offline"}
          />
          <span className="status-label">
            {backendOnline ? "Backend Online" : "Backend Offline"}
          </span>
        </div>
        <div className="app-header__divider" aria-hidden="true" />
        <span className="app-header__runs mono">
          {runCount} {runCount === 1 ? "run" : "runs"}
        </span>

        <div className="app-header__divider" aria-hidden="true" />

        <button
          type="button"
          className="icon-btn"
          onClick={onToggleTheme}
          aria-label={
            theme === "dark" ? "Switch to light theme" : "Switch to dark theme"
          }
          title={theme === "dark" ? "Light mode" : "Dark mode"}
        >
          {theme === "dark" ? (
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
              <circle cx="12" cy="12" r="4" />
              <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41" />
            </svg>
          ) : (
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
              <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
            </svg>
          )}
        </button>

        <button
          type="button"
          className={`icon-btn ${hasAdminKey ? "icon-btn--active" : ""}`}
          onClick={onOpenAdmin}
          aria-label="Admin session"
          title={hasAdminKey ? "Admin session active" : "Set admin key"}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <rect x="3" y="11" width="18" height="11" rx="2" />
            <path d="M7 11V7a5 5 0 0 1 10 0v4" />
          </svg>
        </button>
      </div>
    </header>
  );
}
