const API_URL = "http://localhost:8000";

export async function uploadDocument(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_URL}/documents`, {
    method: "POST",
    body: formData,
  });
  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || "Upload failed");
  }
  return response.json();
}
export async function askQuestion(question, source) {
  const response = await fetch(`${API_URL}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, source }),
  });
  if (!response.ok) {
    throw new Error("Request failed");
  }
  return response.json();
}
export async function fetchDocuments() {
  const response = await fetch(`${API_URL}/documents`);
  if (!response.ok) throw new Error("Failed to load documents");
  return response.json();
}