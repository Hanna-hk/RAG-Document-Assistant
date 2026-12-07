import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import "./App.css";

const API_URL = "http://localhost:8000";

export default function App() {
  const [files, setFiles] = useState([]);
  const [activeFile, setActiveFile] = useState(null);
  const [uploading, setUploading] = useState(false);

  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);

  // Loading list of pdf
  useEffect(() => {
    fetch(`${API_URL}/documents`)
      .then((res) => res.json())
      .then((data) => setFiles(data.documents || []))
      .catch(console.error);
  }, []);

  // Loading new PDF
  async function handleUpload(e) {
    const file = e.target.files[0];
    if (!file) return;

    setUploading(true);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${API_URL}/documents`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) throw new Error("Upload failed");

      const data = await res.json();
      setFiles((prev) => (prev.includes(data.filename) ? prev : [...prev, data.filename]));
      setActiveFile(data.filename);
    } catch (err) {
      alert(err.message);
    } finally {
      setUploading(false);
    }
  }

  // Question sending
  async function handleAsk(e) {
    e.preventDefault();
    if (!question.trim() || loading) return;

    const userText = question;
    setMessages((prev) => [...prev, { role: "user", text: userText }]);
    setQuestion("");
    setLoading(true);

    try {
      const res = await fetch(`${API_URL}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: userText, source: activeFile }),
      });
      const data = await res.json();

      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: data.answer, sources: data.sources || [] },
      ]);
    } catch {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: "Error connecting to server.", sources: [] },
      ]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app">
      <header className="header">
        <h1>RAG Document Assistant</h1>
        <p>Upload a PDF and ask questions</p>
      </header>

      {/*Uploading file */}
      <section className="card">
        <label className="upload-btn">
          {uploading ? "Uploading..." : "Choose PDF"}
          <input type="file" accept="application/pdf" onChange={handleUpload} hidden disabled={uploading} />
        </label>

        {files.length > 0 && (
          <div className="chips" style={{ marginTop: "0.75rem" }}>
            <button
              className={`chip ${activeFile === null ? "active" : ""}`}
              onClick={() => setActiveFile(null)}
            >
              All ({files.length})
            </button>
            {files.map((f) => (
              <button
                key={f}
                className={`chip ${activeFile === f ? "active" : ""}`}
                onClick={() => setActiveFile(f)}
              >
                {f}
              </button>
            ))}
          </div>
        )}
      </section>

      {/* Chat */}
      <section className="card">
        <div className="messages">
          {messages.length === 0 && <p className="empty">No messages yet.</p>}

          {messages.map((m, i) => (
            <div key={i} className={`bubble ${m.role}`}>
              <ReactMarkdown>{m.text}</ReactMarkdown>

              {m.sources?.length > 0 && (
                <details className="sources">
                  <summary>Sources ({m.sources.length})</summary>
                  <div className="chips">
                    {m.sources.map((s, idx) => (
                      <span key={idx} className="chip">
                        {s.metadata.source}, p. {s.metadata.page} ({s.similarity.toFixed(2)})
                      </span>
                    ))}
                  </div>
                </details>
              )}
            </div>
          ))}

          {loading && <p className="typing">Thinking...</p>}
        </div>

        <form className="chat-form" onSubmit={handleAsk}>
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a question..."
          />
          <button type="submit" disabled={loading}>Ask</button>
        </form>
      </section>
    </div>
  );
}