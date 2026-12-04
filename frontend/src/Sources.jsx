function Sources({ sources }) {
  if (!sources || sources.length === 0) return null;

  return (
    <details className="sources">
      <summary>Sources ({sources.length})</summary>
      <div className="chips">
        {sources.map((s, index) => (
          <span key={index} className="chip">
            {s.metadata.source}
            {s.metadata.page ? `, p. ${s.metadata.page}` : ""} ·{" "}
            {s.similarity.toFixed(2)}
          </span>
        ))}
      </div>
    </details>
  );
}

export default Sources;