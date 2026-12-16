import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import "./App.css";

/**
 * Base URL for the FastAPI backend.
 * Falls back to local development server when VITE_API_URL is not set.
 */
const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

/**
 * Parse a FastAPI JSON error response into a human-readable string.
 */
async function extractErrorMessage(response, fallbackMessage) {
  try {
    const data = await response.json();
    if (data?.detail) {
      return typeof data.detail === "string"
        ? data.detail
        : JSON.stringify(data.detail);
    }
  } catch {
    // Response body is not valid JSON; fall back to status text
  }
  return `${fallbackMessage} (HTTP ${response.status})`;
}

export default function App() {
  const [documents, setDocuments] = useState([]);
  const [selectedSource, setSelectedSource] = useState("");
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const [isUploading, setIsUploading] = useState(false);
  const [isAsking, setIsAsking] = useState(false);
  const [error, setError] = useState("");

  /**
   * Fetch all indexed document filenames on initial mount.
   */
  const fetchDocuments = async () => {
    try {
      const res = await fetch(`${API_URL}/documents`);
      if (!res.ok) {
        throw new Error(await extractErrorMessage(res, "Failed to load documents"));
      }
      const data = await res.json();
      setDocuments(data);
    } catch (err) {
      setError(err.message);
    }
  };

  useEffect(() => {
    fetchDocuments();
  }, []);

  /**
   * Upload a PDF file to POST /documents and refresh the document filter list.
   */
  const handleUpload = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    setError("");
    setIsUploading(true);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${API_URL}/documents`, {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        throw new Error(await extractErrorMessage(res, "Upload failed"));
      }

      const result = await res.json();
      await fetchDocuments();
      setSelectedSource(result.filename);
    } catch (err) {
      setError(err.message);
    } finally {
      setIsUploading(false);
      // Reset input so the same filename can be re-uploaded to trigger replacement
      event.target.value = "";
    }
  };

  /**
   * Submit a user question to POST /ask and append both user and assistant messages.
   */
  const handleAsk = async (event) => {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || isAsking) return;

    setError("");
    const userMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: trimmed,
    };

    setMessages((prev) => [...prev, userMessage]);
    setQuestion("");
    setIsAsking(true);

    try {
      const res = await fetch(`${API_URL}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: trimmed,
          source: selectedSource || null,
        }),
      });

      if (!res.ok) {
        throw new Error(await extractErrorMessage(res, "Failed to get answer"));
      }

      const data = await res.json();
      const assistantMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: data.answer,
        sources: data.sources || [],
      };
      setMessages((prev) => [...prev, assistantMessage]);
    } catch (err) {
      setError(err.message);
    } finally {
      setIsAsking(false);
    }
  };

  return (
    <div className="app-container">
      <header className="app-header">
        <h1>RAG Document Assistant</h1>
        <div className="controls">
          <label className="upload-btn">
            {isUploading ? "Uploading..." : "Upload PDF"}
            <input
              type="file"
              accept="application/pdf,.pdf"
              onChange={handleUpload}
              disabled={isUploading}
              hidden
            />
          </label>

          <select
            value={selectedSource}
            onChange={(e) => setSelectedSource(e.target.value)}
            aria-label="Filter by document"
          >
            <option value="">All documents</option>
            {documents.map((doc) => (
              <option key={doc} value={doc}>
                {doc}
              </option>
            ))}
          </select>
        </div>
      </header>

      {error && (
        <div className="error-banner" role="alert">
          {error}
        </div>
      )}

      <main className="chat-window">
        {messages.map((msg) => (
          <div key={msg.id} className={`message ${msg.role}`}>
            <div className="message-content">
              {msg.role === "assistant" ? (
                <ReactMarkdown>{msg.content}</ReactMarkdown>
              ) : (
                <p>{msg.content}</p>
              )}
            </div>

            {msg.sources && msg.sources.length > 0 && (
              <details className="sources-box">
                <summary>Sources ({msg.sources.length})</summary>
                <ul>
                  {msg.sources.map((src, idx) => (
                    <li key={`${msg.id}-${src.source}-${src.page}-${idx}`}>
                      <strong>{src.source}</strong> — p. {src.page} (similarity:{" "}
                      {Number(src.similarity).toFixed(3)})
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        ))}
      </main>

      <form className="chat-form" onSubmit={handleAsk}>
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question about your documents..."
          disabled={isAsking}
        />
        <button type="submit" disabled={isAsking || !question.trim()}>
          {isAsking ? "Thinking..." : "Ask"}
        </button>
      </form>
    </div>
  );
}