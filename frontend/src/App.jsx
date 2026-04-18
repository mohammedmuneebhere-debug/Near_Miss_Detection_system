import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";

const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8001";
const MAX_VIOLATIONS = 100;
const SEVERITY_COLORS = {
  critical: "#ef4444",
  high: "#f97316",
  medium: "#eab308",
  low: "#22c55e",
  unknown: "#64748b"
};

function StatCard({ label, value }) {
  return (
    <div className="stat-card">
      <p>{label}</p>
      <h2>{value}</h2>
    </div>
  );
}

function App() {
  const [page, setPage] = useState("violations");
  const [videoFile, setVideoFile] = useState(null);
  const [station, setStation] = useState("station-1");
  const [skipFrames, setSkipFrames] = useState(5);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [warningState, setWarningState] = useState({});

  const violations = useMemo(
    () => (result?.violations || []).slice(0, MAX_VIOLATIONS),
    [result]
  );

  const severityData = useMemo(() => {
    const buckets = {};
    for (const v of violations) {
      const key = v.severity || "unknown";
      buckets[key] = (buckets[key] || 0) + 1;
    }
    return Object.entries(buckets).map(([name, value]) => ({ name, value }));
  }, [violations]);

  const violationTypeData = useMemo(() => {
    const buckets = {};
    for (const v of violations) {
      const key = v.action_type || "Unclassified";
      buckets[key] = (buckets[key] || 0) + 1;
    }
    return Object.entries(buckets)
      .map(([name, count]) => ({ name, count }))
      .sort((a, b) => b.count - a.count)
      .slice(0, 10);
  }, [violations]);

  const riskByVehicleData = useMemo(() => {
    return violations
      .map((v) => ({ vehicle: String(v.vehicle_id), risk: v.risk_count || 0 }))
      .sort((a, b) => b.risk - a.risk)
      .slice(0, 12);
  }, [violations]);

  const onDetect = async (event) => {
    event.preventDefault();
    if (!videoFile) {
      setError("Select a video file before processing.");
      return;
    }

    const formData = new FormData();
    formData.append("file", videoFile);
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const response = await fetch(
        `${API_BASE}/api/detect/video?station=${encodeURIComponent(station)}&skip_frames=${skipFrames}`,
        {
          method: "POST",
          body: formData
        }
      );
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Video detection failed");
      }
      setResult(payload);
    } catch (err) {
      setError(err.message || "Unexpected error during detection");
    } finally {
      setLoading(false);
    }
  };

  const sendWarningAlert = async (alertId) => {
    setWarningState((prev) => ({ ...prev, [alertId]: "sending..." }));
    try {
      const res = await fetch(`${API_BASE}/alerts/${alertId}/send-warning`, {
        method: "POST"
      });
      if (!res.ok) {
        throw new Error("Failed to send alert");
      }
      setWarningState((prev) => ({ ...prev, [alertId]: "alert sent" }));
    } catch {
      setWarningState((prev) => ({ ...prev, [alertId]: "failed" }));
    }
  };

  return (
    <main className="container">
      <header className="header-row">
        <h2>Near-Miss AI Traffic Monitoring System</h2>
        <h1>Video Detect</h1>
        <p>Upload a clip to detect violations, snapshots, and risk events.</p>
        <div className="tab-row">
          <button
            className={page === "violations" ? "tab active" : "tab"}
            onClick={() => setPage("violations")}
          >
            Vehicle Violations
          </button>
          <button
            className={page === "analytics" ? "tab active" : "tab"}
            onClick={() => setPage("analytics")}
          >
            Analytics
          </button>
        </div>
      </header>

      <section className="panel">
        <form className="actions" onSubmit={onDetect}>
          <input
            type="file"
            accept=".mp4,.avi,.mov,.mkv"
            onChange={(e) => setVideoFile(e.target.files?.[0] || null)}
          />
          <input
            type="text"
            placeholder="station"
            value={station}
            onChange={(e) => setStation(e.target.value)}
          />
          <input
            type="number"
            min={1}
            value={skipFrames}
            onChange={(e) => setSkipFrames(Number(e.target.value) || 1)}
          />
          <button type="submit" disabled={loading}>
            {loading ? "Processing..." : "Upload & Detect"}
          </button>
        </form>
        {error ? <p className="error">{error}</p> : null}
      </section>

      {result ? (
        <>
          <section className="stats-grid">
            <StatCard label="FPS" value={result.fps} />
            <StatCard label="Duration (s)" value={result.duration_sec} />
            <StatCard label="Total Frames" value={result.total_frames} />
            <StatCard label="Violations (showing)" value={violations.length} />
          </section>

          {page === "violations" ? (
            <section className="panel">
              <h3>Vehicle Violations</h3>
              {(result.violations || []).length > MAX_VIOLATIONS ? (
                <p>
                  Showing first {MAX_VIOLATIONS} of {(result.violations || []).length} violations for faster
                  rendering.
                </p>
              ) : null}
              {violations.length === 0 ? (
                <p>No violations captured for this video.</p>
              ) : (
                <table>
                  <thead>
                    <tr>
                      <th>Vehicle</th>
                      <th>Risk</th>
                      <th>Violation Type</th>
                      <th>Screenshot</th>
                      <th>Owner Alert</th>
                    </tr>
                  </thead>
                  <tbody>
                    {violations.map((v) => (
                      <tr key={v.id}>
                        <td>{v.vehicle_id}</td>
                        <td className={`sev-${v.severity}`}>{v.severity}</td>
                        <td>{v.action_type || "Unclassified"}</td>
                        <td>
                          {v.image_path ? (
                            <img
                              src={`${API_BASE}/media/${v.image_path}`}
                              alt={`Vehicle ${v.vehicle_id}`}
                              style={{ width: 120, height: 80, objectFit: "cover", borderRadius: 6 }}
                            />
                          ) : (
                            "No image"
                          )}
                        </td>
                        <td>
                          <button onClick={() => sendWarningAlert(v.id)}>Send sample alert</button>
                          <span style={{ marginLeft: 8 }}>{warningState[v.id] || ""}</span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </section>
          ) : (
            <>
              <section className="panel">
                <h3>Severity Distribution</h3>
                <div style={{ width: "100%", height: 320 }}>
                  <ResponsiveContainer>
                    <PieChart>
                      <Pie data={severityData} dataKey="value" nameKey="name" outerRadius={100} label>
                        {severityData.map((entry) => (
                          <Cell
                            key={`severity-${entry.name}`}
                            fill={SEVERITY_COLORS[entry.name] || SEVERITY_COLORS.unknown}
                          />
                        ))}
                      </Pie>
                      <Tooltip />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              </section>
              <section className="panel">
                <h3>Top Violation Types</h3>
                <div style={{ width: "100%", height: 320 }}>
                  <ResponsiveContainer>
                    <BarChart data={violationTypeData}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="name" interval={0} angle={-20} textAnchor="end" height={80} />
                      <YAxis />
                      <Tooltip />
                      <Bar dataKey="count" fill="#ef4444" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </section>
              <section className="panel">
                <h3>Highest Risk Vehicles</h3>
                <div style={{ width: "100%", height: 320 }}>
                  <ResponsiveContainer>
                    <BarChart data={riskByVehicleData}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="vehicle" />
                      <YAxis />
                      <Tooltip />
                      <Bar dataKey="risk" fill="#2563eb" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </section>
            </>
          )}
        </>
      ) : null}
    </main>
  );
}

export default App;
