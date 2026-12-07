import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";

interface HeaderProps {
  loadingDemo: boolean;
  onLogoClick: () => void;
  onHowItWorksClick: () => void;
  onPrivacyClick: () => void;
  onTryDemoClick: () => void;
}

export function Header({
  loadingDemo,
  onLogoClick,
  onHowItWorksClick,
  onPrivacyClick,
  onTryDemoClick,
}: HeaderProps) {
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 20);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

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
          <button
            type="button"
            className="pill-nav-link"
            onClick={onHowItWorksClick}
          >
            How it works
          </button>
          <button
            type="button"
            className="pill-nav-link"
            onClick={onPrivacyClick}
          >
            Privacy
          </button>
        </div>

        <button
          type="button"
          className="pill-nav-demo"
          disabled={loadingDemo}
          onClick={onTryDemoClick}
        >
          {loadingDemo && <Loader2 size={13} className="spin-icon" />}
          <span>{loadingDemo ? "Loading…" : "Try demo"}</span>
        </button>
      </nav>
    </header>
  );
}
