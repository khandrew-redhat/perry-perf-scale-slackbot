import { useState, useEffect } from 'react'

import './App.css'
import "./index.css"
import axios from "axios";

function App() {
  const [question, setQuestion] = useState("");
  const [chat, setChat] = useState([]);
  const [loading, setLoading] = useState(false);
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState("");

  // Fetch available models on component mount
  useEffect(() => {
    const fetchModels = async () => {
      try {
        const res = await axios.get("http://localhost:8000/models");
        if (res.data.models && res.data.models.length > 0) {
          setModels(res.data.models);
          // Default to first model
          setSelectedModel(res.data.models[0].id);
        }
      } catch (error) {
        console.error("Error fetching models:", error);
      }
    };
    fetchModels();
  }, []);

  const ask = async () => {
    if (!question.trim()) return;
    setLoading(true);
    try {
      const res = await axios.post("http://localhost:8000/ask", { 
        question,
        model_id: selectedModel || undefined
      });
      setChat([...chat, {
        user: question,
        bot: res.data.answer,
        sources: res.data.sources
      }]);
      setQuestion("");
    } catch (error) {
      console.error("Error asking question:", error);
      setChat([...chat, {
        user: question,
        bot: "❌ Sorry, an error occurred while processing your question.",
        sources: []
      }]);
    } finally {
      setLoading(false);
    }
  };  

  return (
    <>
      <div className="p-6 max-w-2xl mx-auto">
      <h1 className="text-2xl font-bold mb-4">Perry the Perf & Scale Chatbot</h1>
      
      {/* Model Selection Dropdown */}
      <div className="mb-4">
        <label htmlFor="model-select" className="block text-sm font-medium text-gray-700 mb-2">
          Select Model (models.corp):
        </label>
        <select
          id="model-select"
          value={selectedModel}
          onChange={(e) => setSelectedModel(e.target.value)}
          className="w-full p-2 border rounded bg-white"
          disabled={models.length === 0 || loading}
        >
          {models.length === 0 ? (
            <option value="">{loading ? "Loading models..." : "No models available"}</option>
          ) : (
            models.map((model) => (
              <option key={model.id} value={model.id}>
                {model.name || model.id}
              </option>
            ))
          )}
        </select>
        {models.length > 0 && (
          <p className="text-xs text-gray-500 mt-1">
            {models.length} model{models.length !== 1 ? 's' : ''} available from models.corp
          </p>
        )}
      </div>

      {chat.map((entry, i) => (
        <div key={i} className="mb-4">
          <p><strong>You:</strong> {entry.user}</p>
          <p><strong>Bot:</strong> {entry.bot}</p>
          {entry.sources?.length > 0 && (
            <div className="text-sm text-gray-500">
              Sources:
              <ul className="list-disc ml-5">
                {entry.sources.map((src, j) => (
                  <li key={j}><a href={src.source} className="text-blue-500 underline" target="_blank">{src.source}</a></li>
                ))}
              </ul>
            </div>
          )}
        </div>
      ))}

      <div className="flex gap-2 mt-6">
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && ask()}
          className="flex-1 p-2 border rounded"
          placeholder="Ask something..."
        />
        <button onClick={ask} className="bg-blue-600 text-white px-4 py-2 rounded" disabled={loading}>
          {loading ? "..." : "Ask"}
        </button>
      </div>
    </div>
      
    </>
  )
}

export default App
