import { AlertTriangle, BookOpen, CheckCircle2, Send } from "lucide-react";
import { useEffect, useState, type FormEvent } from "react";

import { apiClient, ApiError } from "../api/client";
import type { DocumentResponse, RagCitation, RagQueryResponse } from "../types/api";

interface ChatTurn {
  id: string;
  query: string;
  response: RagQueryResponse;
}

export function ChatPage() {
  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [activeCitation, setActiveCitation] = useState<RagCitation | null>(null);

  useEffect(() => {
    let active = true;
    const loadDocs = async () => {
      try {
        const list = await apiClient.listDocuments();
        if (active) {
          setDocuments(list.filter((doc) => doc.status === "ready"));
        }
      } catch {
        // Document filter is optional; chat still operates across all ready documents.
      }
    };
    void loadDocs();
    return () => {
      active = false;
    };
  }, []);

  const toggleDocument = (docId: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId],
    );
  };

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const cleaned = query.trim();
    if (cleaned.length < 2) return;

    setSubmitting(true);
    setError(null);
    try {
      const response = await apiClient.queryRag({
        query: cleaned,
        top_k: topK,
        document_ids: selectedDocIds.length > 0 ? selectedDocIds : undefined,
      });
      const turn: ChatTurn = {
        id: `${Date.now()}-${Math.random().toString(16).slice(2)}`,
        query: cleaned,
        response,
      };
      setTurns((prev) => [...prev, turn]);
      setActiveCitation(response.citations[0] ?? null);
      setQuery("");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to execute RAG query.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Knowledge Chat &amp; Cited Search</h1>
        <p className="text-sm text-slate-500 mt-1">
          Ask questions in English or Persian. Answers are grounded strictly in indexed organization
          documents with verifiable page and section citations.
        </p>
      </div>

      {error && (
        <div className="rounded-lg bg-rose-50 border border-rose-200 px-4 py-3 text-sm text-rose-700">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 space-y-4">
          <form
            onSubmit={(e) => void handleSubmit(e)}
            className="bg-white rounded-xl border border-slate-200 p-4 space-y-3"
          >
            <div>
              <label htmlFor="rag-query-input" className="sr-only">
                Ask a question
              </label>
              <textarea
                id="rag-query-input"
                rows={3}
                dir="auto"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Ask a question about policies, contracts, or proposals..."
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
              />
            </div>

            {documents.length > 0 && (
              <div className="space-y-1.5">
                <p className="text-xs font-medium text-slate-600">
                  Optional document scope ({selectedDocIds.length || "all"} selected):
                </p>
                <div className="flex flex-wrap gap-2">
                  {documents.map((doc) => {
                    const checked = selectedDocIds.includes(doc.id);
                    return (
                      <button
                        key={doc.id}
                        type="button"
                        onClick={() => toggleDocument(doc.id)}
                        className={`px-2.5 py-1 rounded-full text-xs border transition-colors ${
                          checked
                            ? "bg-indigo-50 border-indigo-300 text-indigo-700 font-medium"
                            : "bg-slate-50 border-slate-200 text-slate-600 hover:bg-slate-100"
                        }`}
                        dir="auto"
                      >
                        {doc.filename}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <label className="inline-flex items-center gap-2 text-xs text-slate-600">
                <span>Top-K chunks</span>
                <select
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                  className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs"
                >
                  {[3, 5, 8, 10].map((val) => (
                    <option key={val} value={val}>
                      {val}
                    </option>
                  ))}
                </select>
              </label>

              <button
                type="submit"
                disabled={submitting || query.trim().length < 2}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 text-white text-sm font-medium"
              >
                <Send className="h-4 w-4" />
                <span>{submitting ? "Searching..." : "Ask Knowledge Base"}</span>
              </button>
            </div>
          </form>

          {turns.length === 0 ? (
            <div className="bg-white rounded-xl border border-slate-200 p-8 text-center text-sm text-slate-500">
              Submit a question above to retrieve evidence and inspect inline citations.
            </div>
          ) : (
            <div className="space-y-4">
              {turns.map((turn) => (
                <div
                  key={turn.id}
                  className="bg-white rounded-xl border border-slate-200 p-5 space-y-4"
                >
                  <div className="border-b border-slate-100 pb-3">
                    <p className="text-xs uppercase tracking-wide text-slate-400 font-semibold">
                      Question
                    </p>
                    <p className="text-sm font-medium text-slate-900 mt-1" dir="auto">
                      {turn.query}
                    </p>
                  </div>

                  <div className="space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      {turn.response.grounded ? (
                        <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-medium bg-emerald-50 text-emerald-700 border border-emerald-200">
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          <span>Grounded Answer</span>
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-medium bg-amber-50 text-amber-800 border border-amber-200">
                          <AlertTriangle className="h-3.5 w-3.5" />
                          <span>Insufficient Evidence</span>
                        </span>
                      )}

                      <span className="text-xs text-slate-500" dir="ltr">
                        {turn.response.usage.total_tokens} tokens &middot; $
                        {turn.response.usage.estimated_cost_usd.toFixed(6)} &middot;{" "}
                        {turn.response.latency_ms} ms
                      </span>
                    </div>

                    <p
                      className="text-sm text-slate-800 leading-relaxed whitespace-pre-wrap"
                      dir="auto"
                    >
                      {turn.response.answer}
                    </p>

                    {turn.response.citations.length > 0 && (
                      <div className="pt-2 space-y-2">
                        <p className="text-xs font-semibold text-slate-500 uppercase tracking-wide">
                          Citations ({turn.response.citations.length})
                        </p>
                        <div className="flex flex-wrap gap-2">
                          {turn.response.citations.map((citation) => {
                            const selected = activeCitation?.chunk_id === citation.chunk_id;
                            return (
                              <button
                                key={`${turn.id}-${citation.chunk_id}`}
                                type="button"
                                onClick={() => setActiveCitation(citation)}
                                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs transition-colors ${
                                  selected
                                    ? "bg-indigo-600 text-white border-indigo-600"
                                    : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-indigo-50"
                                }`}
                              >
                                <span className="font-bold">[{citation.citation_index}]</span>
                                <span dir="auto">{citation.filename}</span>
                                <span className="opacity-75">p.{citation.page_number}</span>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <aside className="bg-white rounded-xl border border-slate-200 p-5 h-fit space-y-4">
          <div className="flex items-center gap-2 border-b border-slate-100 pb-3">
            <BookOpen className="h-4 w-4 text-indigo-600" />
            <h2 className="text-sm font-semibold text-slate-900">Source Viewer</h2>
          </div>

          {activeCitation ? (
            <div className="space-y-3 text-sm">
              <div>
                <p className="text-xs text-slate-500">Document</p>
                <p className="font-semibold text-slate-900" dir="auto">
                  {activeCitation.filename}
                </p>
              </div>

              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-lg bg-slate-50 p-2.5">
                  <p className="text-slate-500">Page</p>
                  <p className="font-semibold text-slate-800">{activeCitation.page_number}</p>
                </div>
                <div className="rounded-lg bg-slate-50 p-2.5">
                  <p className="text-slate-500">Similarity</p>
                  <p className="font-semibold text-slate-800">
                    {(activeCitation.score * 100).toFixed(1)}%
                  </p>
                </div>
              </div>

              {activeCitation.section_title && (
                <div>
                  <p className="text-xs text-slate-500">Section</p>
                  <p className="text-xs font-medium text-slate-800" dir="auto">
                    {activeCitation.section_title}
                  </p>
                </div>
              )}

              <div>
                <p className="text-xs text-slate-500 mb-1">
                  Excerpt (chars {activeCitation.char_start}&ndash;{activeCitation.char_end})
                </p>
                <div
                  className="rounded-lg bg-slate-50 border border-slate-200 p-3 text-xs text-slate-800 leading-relaxed whitespace-pre-wrap"
                  dir="auto"
                >
                  {activeCitation.excerpt}
                </div>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-500">
              Select a citation badge in an answer to inspect its exact document page, section, and
              source excerpt.
            </p>
          )}
        </aside>
      </div>
    </div>
  );
}
