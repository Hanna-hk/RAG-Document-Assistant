import { useState } from "react";
import { uploadDocument } from "./api";

function UploadForm({ onUploaded }) {
  const [status, setStatus] = useState("idle"); // idle | loading | success | error
  const [message, setMessage] = useState("");
  const [fileName, setFileName] = useState("");

  async function handleChange(event) {
    const file = event.target.files[0];
    if (!file) return;

    setFileName(file.name);
    setStatus("loading");
    try {
      const result = await uploadDocument(file);
      setStatus("success");
      setMessage(`${result.chunks} chunks stored`);
      onUploaded?.(result.filename);
    } catch (error) {
      setStatus("error");
      setMessage(error.message);
    }
  }

  return (
    <div>
      <label className="upload-btn">
        Choose PDF
        <input type="file" accept="application/pdf" onChange={handleChange} hidden />
      </label>
      {fileName && <span className="file-name">{fileName}</span>}

      {status === "loading" && <p className="status">Processing document...</p>}
      {status === "success" && <p className="status success">✓ {message}</p>}
      {status === "error" && <p className="status error">✗ {message}</p>}
    </div>
  );
}

export default UploadForm;