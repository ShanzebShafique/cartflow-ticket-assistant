import { useState, useEffect } from "react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const PRESETS = [
  {
    label: "✅ Valid Ticket (Disambiguation)",
    text: "I know you normally issue refunds later, but right now just cancel order #CF-1049 before the courier picks it up.",
  },
  {
    label: "⚠️ Blank / Invalid Input (422)",
    text: "    ",
  },
  {
    label: "💥 Bad Model Output (502)",
    text: "Please check my order __SIMULATE_BAD_OUTPUT__",
  },
  {
    label: "🔌 Backend Failure (503)",
    text: "Where is my parcel? __SIMULATE_BACKEND_DOWN__",
  },
];

export default function App() {
  const [ticket, setTicket] = useState("");
  const [promptVersion, setPromptVersion] = useState("v2");
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetch(`${API_URL}/health`)
      .then((res) => res.json())
      .then((data) => setHealth(data))
      .catch(() => setHealth({ status: "offline" }));
  }, []);

  const handleAnalyze = async (e) => {
    e.preventDefault();
    setLoading(true);
    setResult(null);
    setError(null);

    try {
      const response = await fetch(`${API_URL}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ticket,
          prompt_version: promptVersion,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        let message = `HTTP ${response.status} Error`;
        if (response.status === 422 && Array.isArray(data.detail)) {
          message = `Input Validation Error (422): ${data.detail[0]?.msg || "Invalid input"}`;
        } else if (data.detail) {
          message = `Backend / Model Error (${response.status}): ${data.detail}`;
        }
        setError(message);
      } else {
        setResult(data);
      }
    } catch (err) {
      setError(`Connection Error: Unable to reach FastAPI backend at ${API_URL}.`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <header className="header">
        <div>
          <h1>🎫 CartFlow Support Ticket Assistant</h1>
          <p className="subtitle">Module 5 AI Triage • 10-Category Classification & Grounded Summary</p>
        </div>
        <div className={`status-badge ${health?.status === "ok" ? "online" : "offline"}`}>
          {health?.status === "ok"
            ? `API Online • ${health.mode.toUpperCase()} (${health.categories_count} cats)`
            : "API Offline"}
        </div>
      </header>

      <section className="presets-box">
        <span className="presets-label">Demo Presets:</span>
        <div className="presets-grid">
          {PRESETS.map((preset) => (
            <button
              key={preset.label}
              type="button"
              className="preset-btn"
              onClick={() => {
                setTicket(preset.text);
                setResult(null);
                setError(null);
              }}
            >
              {preset.label}
            </button>
          ))}
        </div>
      </section>

      <form onSubmit={handleAnalyze} className="card">
        <div className="controls-row">
          <label htmlFor="prompt-select">Prompt Version:</label>
          <select
            id="prompt-select"
            value={promptVersion}
            onChange={(e) => setPromptVersion(e.target.value)}
          >
            <option value="v2">v2 (Disambiguated + Injection-Safe)</option>
            <option value="v1">v1 (Zero-Shot Baseline)</option>
          </select>
        </div>

        <label htmlFor="ticket-input" className="field-label">
          Customer Support Ticket
        </label>
        <textarea
          id="ticket-input"
          rows={4}
          value={ticket}
          onChange={(e) => setTicket(e.target.value)}
          placeholder="Paste a fictional support ticket here..."
        />

        <button type="submit" className="primary-btn" disabled={loading}>
          {loading ? "Analyzing Ticket..." : "Analyze Ticket"}
        </button>
      </form>

      {error && (
        <div className="alert error-alert">
          <strong>Request Failed:</strong> {error}
        </div>
      )}

      {result && (
        <section className="card result-card">
          <div className="metrics-grid">
            <div className="metric">
              <span className="metric-label">Predicted Category</span>
              <span className="category-pill">{result.category}</span>
            </div>
            <div className="metric">
              <span className="metric-label">Prompt Version</span>
              <strong>{result.prompt_version}</strong>
            </div>
            <div className="metric">
              <span className="metric-label">Mode</span>
              <strong>{result.mode.toUpperCase()}</strong>
            </div>
          </div>

          <div className="summary-box">
            <strong>Factual Summary:</strong>
            <p>{result.summary}</p>
          </div>

          <div className="alert warning-alert">
            ⚠️ <strong>Human Review Required:</strong> This assistant only recommends triage metadata. No refund, cancellation, or account modification has been executed.
          </div>
        </section>
      )}
    </div>
  );
}
