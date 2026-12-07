import { Component, type ErrorInfo, type ReactNode } from "react";

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
}

export class ErrorBoundary extends Component<
  ErrorBoundaryProps,
  ErrorBoundaryState
> {
  state: ErrorBoundaryState = { hasError: false };

  static getDerivedStateFromError(): ErrorBoundaryState {
    return { hasError: true };
  }

  componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Error captured cleanly; fallback UI rendered below
  }

  render() {
    if (this.state.hasError) {
      return (
        <main
          className="app-shell"
          style={{ justifyContent: "center", alignItems: "center" }}
        >
          <section className="premium-card empty-album-card" role="alert">
            <h1 className="screen-title">something broke, try again</h1>
            <p className="screen-subtitle">
              hit reload to jump right back into fravi.
            </p>
            <button
              type="button"
              className="btn-keycap"
              onClick={() => {
                this.setState({ hasError: false });
                window.location.reload();
              }}
            >
              try again
            </button>
          </section>
        </main>
      );
    }
    return this.props.children;
  }
}
