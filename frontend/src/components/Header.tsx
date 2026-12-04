import { useEffect, useRef, useState } from "react";
import { Loader2, LogOut, Trash2, User, Zap } from "lucide-react";
import type { AuthUser } from "../api/client";

interface HeaderProps {
  loadingDemo: boolean;
  user: AuthUser | null;
  credits: number;
  devUnlimited: boolean;
  onLogoClick: () => void;
  onHowItWorksClick: () => void;
  onPrivacyClick: () => void;
  onTryDemoClick: () => void;
  onSignInClick: () => void;
  onCreditsClick: () => void;
  onMyCreditsClick: () => void;
  onSignOutClick: () => void;
  onDeleteAccountClick: () => void;
}

export function Header({
  loadingDemo,
  user,
  credits,
  devUnlimited,
  onLogoClick,
  onHowItWorksClick,
  onPrivacyClick,
  onTryDemoClick,
  onSignInClick,
  onCreditsClick,
  onMyCreditsClick,
  onSignOutClick,
  onDeleteAccountClick,
}: HeaderProps) {
  const [scrolled, setScrolled] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 20);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    if (!menuOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    window.addEventListener("mousedown", onDocClick);
    return () => window.removeEventListener("mousedown", onDocClick);
  }, [menuOpen]);

  const initials = (user?.display_name || user?.email || "F").slice(0, 1).toUpperCase();

  return (
    <header className="pill-nav-wrap">
      <nav
        className={`pill-nav ${scrolled ? "pill-nav--compact" : ""}`}
        aria-label="Primary navigation"
      >
        <button
          type="button"
          className="brand-btn"
          onClick={onLogoClick}
          aria-label="Go to Fravi home"
        >
          <span className="brand-diamond" aria-hidden="true">
            <span className="brand-diamond-inner" />
          </span>
          <span className="brand-name">fravi</span>
        </button>

        <div className="pill-nav-links">
          <button type="button" className="pill-nav-link" onClick={onHowItWorksClick}>
            How it works
          </button>
          <button type="button" className="pill-nav-link" onClick={onPrivacyClick}>
            Privacy
          </button>
        </div>

        <div className="pill-nav-right">
          <button
            type="button"
            className="pill-nav-demo"
            disabled={loadingDemo}
            onClick={onTryDemoClick}
          >
            {loadingDemo && <Loader2 size={13} className="spin-icon" />}
            <span>{loadingDemo ? "Loading…" : "Try demo"}</span>
          </button>

          {user ? (
            <>
              <button
                type="button"
                className="credits-pill"
                onClick={onCreditsClick}
                title="View pricing and get more credits"
              >
                <Zap size={12} />
                <span>{devUnlimited ? "∞ credits" : `${credits} credits`}</span>
              </button>

              <div className="avatar-menu-wrap" ref={menuRef}>
                <button
                  type="button"
                  className="avatar-btn"
                  aria-label="Account menu"
                  aria-expanded={menuOpen}
                  onClick={() => setMenuOpen((p) => !p)}
                >
                  {initials}
                </button>

                {menuOpen && (
                  <div className="avatar-dropdown" role="menu">
                    <button
                      type="button"
                      className="avatar-menu-item"
                      role="menuitem"
                      onClick={() => {
                        setMenuOpen(false);
                        onMyCreditsClick();
                      }}
                    >
                      <User size={14} />
                      <span>My credits</span>
                    </button>
                    <button
                      type="button"
                      className="avatar-menu-item"
                      role="menuitem"
                      onClick={() => {
                        setMenuOpen(false);
                        onCreditsClick();
                      }}
                    >
                      <Zap size={14} />
                      <span>Upgrade</span>
                    </button>
                    <button
                      type="button"
                      className="avatar-menu-item"
                      role="menuitem"
                      onClick={() => {
                        setMenuOpen(false);
                        onSignOutClick();
                      }}
                    >
                      <LogOut size={14} />
                      <span>Sign out</span>
                    </button>
                    <button
                      type="button"
                      className="avatar-menu-item avatar-menu-item--danger"
                      role="menuitem"
                      onClick={() => {
                        setMenuOpen(false);
                        onDeleteAccountClick();
                      }}
                    >
                      <Trash2 size={14} />
                      <span>Delete my account</span>
                    </button>
                  </div>
                )}
              </div>
            </>
          ) : (
            <button type="button" className="pill-nav-signin" onClick={onSignInClick}>
              Sign in
            </button>
          )}
        </div>
      </nav>
    </header>
  );
}
