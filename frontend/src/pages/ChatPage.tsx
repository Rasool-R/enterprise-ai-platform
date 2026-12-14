import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  MessageSquarePlus,
  Send,
  Sparkles,
  Trash2,
} from "lucide-react";
import { useCallback, useEffect, useState, type FormEvent } from "react";

import { apiClient, ApiError } from "../api/client";
import type {
  ConversationDetailResponse,
  ConversationMessageResponse,
  ConversationResponse,
  DocumentResponse,
  RagCitation,
  RagQueryResponse,
  RetrievalMode,
} from "../types/api";

interface ChatTurn {
  id: string;
  query: string;
  answer: string;
  grounded: boolean;
  insufficientEvidence: boolean;
  citations: RagCitation[];
  rewrittenQuery: string | null;
  retrievalMode: RetrievalMode | null;
  reranked: boolean;
  promptLabel: string | null;
  totalTokens: number;
  estimatedCostUsd: number;
  latencyMs: number | null;
}

function messagesToTurns(messages: ConversationMessageResponse[]): ChatTurn[] {
  const turns: ChatTurn[] = [];
  for (let i = 0; i < messages.length; i += 1) {
    const current = messages[i];
    if (current.role !== "user") continue;
    const next = messages[i + 1];
    if (next && next.role === "assistant") {
      const grounded = Boolean(next.grounded);
      turns.push({
        id: next.id,
        query: current.content,
        answer: next.content,
        grounded,
        insufficientEvidence: !grounded,
        citations: next.citations ?? [],
        rewrittenQuery: next.rewritten_query,
        retrievalMode: null,
        reranked: false,
        promptLabel:
          next.prompt_id && next.prompt_version ? `${next.prompt_id}@${next.prompt_version}` : null,
        totalTokens: next.token_count,
        estimatedCostUsd: next.estimated_cost_usd,
        latencyMs: null,
      });
      i += 1;
    }
  }
  return turns;
}

function responseToTurn(query: string, response: RagQueryResponse): ChatTurn {
  return {
    id: `${Date.now()}-${Math.random().toString(16).slice(2)}`,
    query,
    answer: response.answer,
    grounded: response.grounded,
    insufficientEvidence: response.insufficient_evidence,
    citations: response.citations,
    rewrittenQuery: response.rewritten_query,
    retrievalMode: response.retrieval_mode,
    reranked: response.reranked,
    promptLabel: `${response.prompt_id}@${response.prompt_version}`,
    totalTokens: response.usage.total_tokens,
    estimatedCostUsd: response.usage.estimated_cost_usd,
    latencyMs: response.latency_ms,
  };
}

export function ChatPage() {
  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [conversations, setConversations] = useState<ConversationResponse[]>([]);
  const [activeConversation, setActiveConversation] = useState<ConversationDetailResponse | null>(
    null,
  );

  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid");
  const [useReranker, setUseReranker] = useState(true);
  const [enableStreaming, setEnableStreaming] = useState(true);

  const [submitting, setSubmitting] = useState(false);
  const [streamingStage, setStreamingStage] = useState<string | null>(null);
  const [streamingDraft, setStreamingDraft] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [activeCitation, setActiveCitation] = useState<RagCitation | null>(null);

  const refreshConversations = useCallback(async () => {
    try {
      const list = await apiClient.listConversations();
      setConversations(list);
    } catch {
      // Conversation list is optional when running in minimal stateless mode.
    }
  }, []);

  useEffect(() => {
    let active = true;
    const loadInitial = async () => {
      const [docsRes, convRes] = await Promise.allSettled([
        apiClient.listDocuments(),
        apiClient.listConversations(),
      ]);
      if (!active) return;
      if (docsRes.status === "fulfilled") {
        setDocuments(docsRes.value.filter((doc) => doc.status === "ready"));
      }
      if (convRes.status === "fulfilled") {
        setConversations(convRes.value);
      }
    };
    void loadInitial();
    return () => {
      active = false;
    };
  }, []);

  const handleCreateConversation = async () => {
    setError(null);
    try {
      const created = await apiClient.createConversation();
      setConversations((prev) => [created, ...prev]);
      setActiveConversation({ ...created, messages: [] });
      setTurns([]);
      setActiveCitation(null);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to create conversation.");
    }
  };

  const handleSelectConversation = async (conversationId: string) => {
    setError(null);
    try {
      const detail = await apiClient.getConversation(conversationId);
      setActiveConversation(detail);
      const parsedTurns = messagesToTurns(detail.messages);
      setTurns(parsedTurns);
      const lastCitations = parsedTurns[parsedTurns.length - 1]?.citations ?? [];
      setActiveCitation(lastCitations[0] ?? null);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load conversation history.");
    }
  };

  const handleDeleteConversation = async (conversationId: string) => {
    setError(null);
    try {
      await apiClient.deleteConversation(conversationId);
      setConversations((prev) => prev.filter((item) => item.id !== conversationId));
      if (activeConversation?.id === conversationId) {
        setActiveConversation(null);
        setTurns([]);
        setActiveCitation(null);
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to delete conversation.");
    }
  };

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
    setStreamingDraft("");
    setStreamingStage(enableStreaming ? "retrieving" : null);

    const requestPayload = {
      query: cleaned,
      top_k: topK,
      document_ids: selectedDocIds.length > 0 ? selectedDocIds : undefined,
      retrieval_mode: retrievalMode,
      use_reranker: useReranker,
    };

    try {
      let response: RagQueryResponse;
      if (activeConversation) {
        response = enableStreaming
          ? await apiClient.streamConversationMessage(activeConversation.id, requestPayload, {
              onStatus: (stage) => setStreamingStage(stage),
              onDelta: (text) => setStreamingDraft((prev) => prev + text),
            })
          : await apiClient.sendConversationMessage(activeConversation.id, requestPayload);
      } else {
        response = enableStreaming
          ? await apiClient.streamRagQuery(requestPayload, {
              onStatus: (stage) => setStreamingStage(stage),
              onDelta: (text) => setStreamingDraft((prev) => prev + text),
            })
          : await apiClient.queryRag(requestPayload);
      }

      const turn = responseToTurn(cleaned, response);
      setTurns((prev) => [...prev, turn]);
      setActiveCitation(response.citations[0] ?? null);
      setQuery("");

      if (activeConversation) {
        void refreshConversations();
        try {
          const updated = await apiClient.getConversation(activeConversation.id);
          setActiveConversation(updated);
        } catch {
          // Keep current turns rendered even if metadata refresh fails.
        }
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to execute RAG query.");
    } finally {
      setSubmitting(false);
      setStreamingStage(null);
      setStreamingDraft("");
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Knowledge Chat &amp; Cited Search</h1>
          <p className="text-sm text-slate-500 mt-1">
            Hybrid dense + full-text retrieval with multi-turn memory, follow-up rewriting, verified
            SSE streaming, and clickable citations.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void handleCreateConversation()}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white text-sm font-medium"
        >
          <MessageSquarePlus className="h-4 w-4" />
          <span>New Thread</span>
        </button>
      </div>

      {error && (
        <div className="rounded-lg bg-rose-50 border border-rose-200 px-4 py-3 text-sm text-rose-700">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-4 gap-6">
        <aside className="bg-white rounded-xl border border-slate-200 p-4 h-fit space-y-3">
          <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
            <h2 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Conversations ({conversations.length})
            </h2>
            {activeConversation && (
              <button
                type="button"
                onClick={() => {
                  setActiveConversation(null);
                  setTurns([]);
                  setActiveCitation(null);
                }}
                className="text-xs text-indigo-600 hover:underline"
              >
                Single-turn
              </button>
            )}
          </div>

          {conversations.length === 0 ? (
            <p className="text-xs text-slate-500">
              Click &ldquo;New Thread&rdquo; to save multi-turn memory and follow-up rewrites, or ask
              a single-turn question directly.
            </p>
          ) : (
            <div className="space-y-1.5 max-h-96 overflow-y-auto">
              {conversations.map((conv) => {
                const selected = activeConversation?.id === conv.id;
                return (
                  <div
                    key={conv.id}
                    className={`flex items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-xs transition-colors ${
                      selected
                        ? "bg-indigo-50 text-indigo-900 border border-indigo-200"
                        : "hover:bg-slate-50 text-slate-700 border border-transparent"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => void handleSelectConversation(conv.id)}
                      className="min-w-0 flex-1 text-start"
                    >
                      <p className="font-medium truncate" dir="auto">
                        {conv.title}
                      </p>
                      <p className="text-[11px] text-slate-400" dir="ltr">
                        {conv.total_tokens_used} tok &middot; ${conv.total_cost_usd.toFixed(5)}
                      </p>
                    </button>
                    <button
                      type="button"
                      aria-label={`Delete conversation ${conv.title}`}
                      onClick={() => void handleDeleteConversation(conv.id)}
                      className="p-1 rounded hover:bg-rose-100 text-slate-400 hover:text-rose-600"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                );
              })}
            </div>
          )}

          {activeConversation?.summary && (
            <div className="pt-2 border-t border-slate-100 space-y-1">
              <p className="text-[11px] font-semibold uppercase text-slate-500">
                Rolling Summary ({activeConversation.summarized_message_count} older msgs)
              </p>
              <p className="text-xs text-slate-600 whitespace-pre-wrap" dir="auto">
                {activeConversation.summary}
              </p>
            </div>
          )}
        </aside>

        <div className="xl:col-span-2 space-y-4">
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
                placeholder={
                  activeConversation
                    ? "Ask a follow-up question in this thread..."
                    : "Ask a question about policies, contracts, or proposals..."
                }
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
              />
            </div>

            {documents.length > 0 && (
              <div className="space-y-1.5">
                <p className="text-xs font-medium text-slate-600">
                  Document scope ({selectedDocIds.length || "all"} selected):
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
              <div className="flex flex-wrap items-center gap-3 text-xs text-slate-600">
                <label className="inline-flex items-center gap-1.5">
                  <span>Mode</span>
                  <select
                    aria-label="Retrieval mode"
                    value={retrievalMode}
                    onChange={(e) => setRetrievalMode(e.target.value as RetrievalMode)}
                    className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs"
                  >
                    <option value="hybrid">Hybrid (RRF)</option>
                    <option value="dense">Dense</option>
                    <option value="keyword">Keyword (FTS)</option>
                  </select>
                </label>

                <label className="inline-flex items-center gap-1.5">
                  <span>Top-K</span>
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

                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={useReranker}
                    onChange={(e) => setUseReranker(e.target.checked)}
                    className="rounded border-slate-300 text-indigo-600"
                  />
                  <span>Rerank</span>
                </label>

                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={enableStreaming}
                    onChange={(e) => setEnableStreaming(e.target.checked)}
                    className="rounded border-slate-300 text-indigo-600"
                  />
                  <span>Stream</span>
                </label>
              </div>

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

          {submitting && (
            <div className="bg-indigo-50 rounded-xl border border-indigo-200 p-4 space-y-2">
              <p className="text-xs font-semibold text-indigo-700 uppercase">
                {streamingStage === "streaming"
                  ? "Streaming verified answer..."
                  : "Retrieving and verifying sources..."}
              </p>
              {streamingDraft && (
                <p className="text-sm text-slate-800 whitespace-pre-wrap" dir="auto">
                  {streamingDraft}
                </p>
              )}
            </div>
          )}

          {turns.length === 0 && !submitting ? (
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
                  <div className="border-b border-slate-100 pb-3 space-y-1.5">
                    <p className="text-xs uppercase tracking-wide text-slate-400 font-semibold">
                      Question
                    </p>
                    <p className="text-sm font-medium text-slate-900" dir="auto">
                      {turn.query}
                    </p>
                    {turn.rewrittenQuery && (
                      <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-indigo-50 text-indigo-800 text-xs">
                        <Sparkles className="h-3.5 w-3.5 shrink-0" />
                        <span dir="auto">Rewritten search: {turn.rewrittenQuery}</span>
                      </div>
                    )}
                  </div>

                  <div className="space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        {turn.grounded ? (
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
                        {turn.retrievalMode && (
                          <span className="px-2 py-0.5 rounded bg-slate-100 text-slate-600 text-[11px] uppercase">
                            {turn.retrievalMode}
                            {turn.reranked ? " + rerank" : ""}
                          </span>
                        )}
                        {turn.promptLabel && (
                          <span className="px-2 py-0.5 rounded bg-slate-100 text-slate-500 font-mono text-[11px]">
                            {turn.promptLabel}
                          </span>
                        )}
                      </div>

                      <span className="text-xs text-slate-500" dir="ltr">
                        {turn.totalTokens} tokens &middot; ${turn.estimatedCostUsd.toFixed(6)}
                        {turn.latencyMs !== null ? ` · ${turn.latencyMs} ms` : ""}
                      </span>
                    </div>

                    <p
                      className="text-sm text-slate-800 leading-relaxed whitespace-pre-wrap"
                      dir="auto"
                    >
                      {turn.answer}
                    </p>

                    {turn.citations.length > 0 && (
                      <div className="pt-2 space-y-2">
                        <p className="text-xs font-semibold text-slate-500 uppercase tracking-wide">
                          Citations ({turn.citations.length})
                        </p>
                        <div className="flex flex-wrap gap-2">
                          {turn.citations.map((citation) => {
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
                  <p className="text-slate-500">Relevance</p>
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
