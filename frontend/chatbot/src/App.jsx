import { useState } from 'react'

import './App.css'
import "./index.css"
import axios from "axios";

function App() {
  const [question, setQuestion] = useState("");
  const [chat, setChat] = useState([]);
  const [loading, setLoading] = useState(false);

  const ask = async () => {
    if (!question.trim()) return;
    setLoading(true);
    const res = await axios.post("http://localhost:8000/ask", { question });
    setChat([...chat, {
      user: question,
      bot: res.data.answer,
      sources: res.data.sources
    }]);
    setQuestion("");
    setLoading(false);
  };  

  return (
    <>
      <div className="p-6 max-w-2xl mx-auto">
      <h1 className="text-2xl font-bold mb-4">Perf & Scale Chatbot</h1>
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
        <button onClick={ask} className="bg-blue-600 text-white px-4 py-2 rounded">
          {loading ? "..." : "Ask"}
        </button>
      </div>
    </div>
      
    </>
  )
}

export default App
