import ReactMarkdown from "react-markdown";
import { useEffect, useRef, useState } from "react";
import { askQuestion } from "./api";
import Sources from "./Sources";

function Chat({ source }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function handleSubmit(event) {
    event.preventDefault();
    const question = input.trim();
    if (!question || loading) return;

    setMessages((prev) => [...prev, { role: "user", text: question }]);
    setInput("");
    setLoading(true);

    try {
      const result = await askQuestion(question, source);
      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: result.answer, sources: result.sources },
      ]);
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: `Error: ${error.message}`, sources: [] },
      ]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
        {source && <p className="status">Asking about: {source}</p>}
      <div className="messages">
        {messages.length === 0 && (
          <p className="empty">Upload a PDF, then ask your first question.</p>
        )}

        {messages.map((m, index) => (
          <div key={index} className={`bubble ${m.role}`}>
            {m.role === "assistant" ? (
              <ReactMarkdown>{m.text}</ReactMarkdown>
            ) : (
              m.text
            )}
            {m.role === "assistant" && <Sources sources={m.sources} />}
          </div>
        ))}

        {loading && <p className="typing">Searching for the answer...</p>}
        <div ref={bottomRef} />
      </div>

      <form className="chat-form" onSubmit={handleSubmit}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a question about your documents"
        />
        <button type="submit" disabled={loading}>
          Ask
        </button>
      </form>
    </div>
  );
}

export default Chat;