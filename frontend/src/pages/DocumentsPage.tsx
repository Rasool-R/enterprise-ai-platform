import { Clock, Eye, Play, RefreshCw, Trash2, Upload, X } from "lucide-react";
import { useCallback, useEffect, useState, type ChangeEvent } from "react";

import { apiClient, ApiError } from "../api/client";
import { useAuth } from "../context/AuthContext";
import type {
  DocumentChunkResponse,
  DocumentResponse,
  DocumentStatus,
  IngestionJobResponse,
  IngestionJobStatus,
} from "../types/api";

const STATUS_BADGE: Record<DocumentStatus, string> = {
  uploaded: "bg-slate-100 text-slate-700",
  processing: "bg-amber-100 text-amber-800",
  ready: "bg-emerald-100 text-emerald-800",
  failed: "bg-rose-100 text-rose-800",
};

const JOB_BADGE: Record<IngestionJobStatus, string> = {
  queued: "bg-slate-100 text-slate-700",
  running: "bg-sky-100 text-sky-800",
  retrying: "bg-amber-100 text-amber-800",
  succeeded: "bg-emerald-100 text-emerald-800",
  failed: "bg-rose-100 text-rose-800",
};

export function DocumentsPage() {
  const { session } = useAuth();
  const role = session?.organization.role;
  const canWrite = role !== "viewer";
  const canDelete = role === "owner" || role === "admin";

  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [jobs, setJobs] = useState<IngestionJobResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [busyDocId, setBusyDocId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [inspectedDoc, setInspectedDoc] = useState<DocumentResponse | null>(null);
  const [chunks, setChunks] = useState<DocumentChunkResponse[]>([]);
  const [loadingChunks, setLoadingChunks] = useState(false);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    const [docsRes, jobsRes] = await Promise.allSettled([
      apiClient.listDocuments(),
      apiClient.listJobs(),
    ]);
    if (docsRes.status === "fulfilled") {
      setDocuments(docsRes.value);
    } else {
      const reason = docsRes.reason;
      setError(reason instanceof ApiError ? reason.message : "Failed to load documents.");
    }
    if (jobsRes.status === "fulfilled") {
      setJobs(jobsRes.value);
    }
    setLoading(false);
  }, []);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const latestJobByDoc = new Map<string, IngestionJobResponse>();
  for (const job of jobs) {
    if (!latestJobByDoc.has(job.document_id)) {
      latestJobByDoc.set(job.document_id, job);
    }
  }

  const handleFileChange = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;

    setUploading(true);
    setError(null);
    setNotice(null);
    try {
      const created = await apiClient.uploadDocument(file);
      setDocuments((prev) => [created, ...prev]);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Document upload failed.");
    } finally {
      setUploading(false);
    }
  };

  const handleIngest = async (doc: DocumentResponse) => {
    setBusyDocId(doc.id);
    setError(null);
    setNotice(null);
    try {
      const updated = await apiClient.ingestDocument(doc.id);
      setDocuments((prev) => prev.map((item) => (item.id === doc.id ? updated : item)));
      setNotice(`Document '${doc.filename}' ingested synchronously.`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Document ingestion failed.");
    } finally {
      setBusyDocId(null);
    }
  };

  const handleEnqueueAsync = async (doc: DocumentResponse) => {
    setBusyDocId(doc.id);
    setError(null);
    setNotice(null);
    try {
      const job = await apiClient.enqueueDocumentIngestion(doc.id);
      setJobs((prev) => [job, ...prev.filter((item) => item.id !== job.id)]);
      setNotice(`Queued background ingestion job (${job.status}) for '${doc.filename}'.`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to enqueue async ingestion.");
    } finally {
      setBusyDocId(null);
    }
  };

  const handleInspectChunks = async (doc: DocumentResponse) => {
    setInspectedDoc(doc);
    setChunks([]);
    setLoadingChunks(true);
    setError(null);
    try {
      const result = await apiClient.listDocumentChunks(doc.id);
      setChunks(result);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load document chunks.");
    } finally {
      setLoadingChunks(false);
    }
  };

  const handleDelete = async (doc: DocumentResponse) => {
    setBusyDocId(doc.id);
    setError(null);
    try {
      await apiClient.deleteDocument(doc.id);
      setDocuments((prev) => prev.filter((item) => item.id !== doc.id));
      setJobs((prev) => prev.filter((item) => item.document_id !== doc.id));
      if (inspectedDoc?.id === doc.id) {
        setInspectedDoc(null);
        setChunks([]);
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Document deletion failed.");
    } finally {
      setBusyDocId(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Document Ingestion</h1>
          <p className="text-sm text-slate-500 mt-1">
            Upload PDF, DOCX, XLSX, CSV, or TXT files, run synchronous or Celery background
            ingestion, and inspect verifiable citation chunks.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => void loadData()}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-sm font-medium text-slate-700"
          >
            <RefreshCw className="h-4 w-4" />
            <span>Refresh</span>
          </button>

          {canWrite && (
            <label className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white text-sm font-medium cursor-pointer">
              <Upload className="h-4 w-4" />
              <span>{uploading ? "Uploading..." : "Upload Document"}</span>
              <input
                type="file"
                accept=".pdf,.txt,.csv,.docx,.xlsx"
                disabled={uploading}
                onChange={(e) => void handleFileChange(e)}
                className="hidden"
              />
            </label>
          )}
        </div>
      </div>

      {notice && (
        <div className="rounded-lg bg-emerald-50 border border-emerald-200 px-4 py-3 text-sm text-emerald-800">
          {notice}
        </div>
      )}

      {error && (
        <div className="rounded-lg bg-rose-50 border border-rose-200 px-4 py-3 text-sm text-rose-700">
          {error}
        </div>
      )}

      <div className="bg-white rounded-xl border border-slate-200 overflow-hidden">
        {loading ? (
          <div className="p-6 text-sm text-slate-500">Loading documents...</div>
        ) : documents.length === 0 ? (
          <div className="p-8 text-center text-sm text-slate-500">
            No documents uploaded in this organization yet.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-start">
              <thead className="bg-slate-50 border-b border-slate-200 text-xs uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-3 text-start">Filename</th>
                  <th className="px-4 py-3 text-start">Type</th>
                  <th className="px-4 py-3 text-start">Status</th>
                  <th className="px-4 py-3 text-start">Background Job</th>
                  <th className="px-4 py-3 text-end">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {documents.map((doc) => {
                  const latestJob = latestJobByDoc.get(doc.id);
                  return (
                    <tr key={doc.id} className="hover:bg-slate-50">
                      <td className="px-4 py-3 font-medium text-slate-900">
                        <span dir="auto">{doc.filename}</span>
                        <p className="text-[11px] text-slate-400">stage: {doc.current_stage}</p>
                        {doc.error_message && (
                          <p className="text-xs text-rose-600 mt-0.5">{doc.error_message}</p>
                        )}
                      </td>
                      <td className="px-4 py-3 uppercase text-xs text-slate-600">
                        {doc.document_type}
                      </td>
                      <td className="px-4 py-3">
                        <span
                          className={`inline-flex px-2.5 py-0.5 rounded-full text-xs font-medium ${STATUS_BADGE[doc.status]}`}
                        >
                          {doc.status}
                        </span>
                      </td>
                      <td className="px-4 py-3 text-xs">
                        {latestJob ? (
                          <div className="space-y-0.5">
                            <span
                              className={`inline-flex px-2 py-0.5 rounded-full font-medium ${JOB_BADGE[latestJob.status]}`}
                            >
                              {latestJob.status}
                            </span>
                            <p className="text-[11px] text-slate-400">
                              attempts: {latestJob.attempt_count}/{latestJob.max_retries + 1}
                            </p>
                          </div>
                        ) : (
                          <span className="text-slate-400">—</span>
                        )}
                      </td>
                      <td className="px-4 py-3">
                        <div className="flex flex-wrap items-center justify-end gap-1.5">
                          {canWrite && (
                            <>
                              <button
                                type="button"
                                disabled={busyDocId === doc.id}
                                onClick={() => void handleIngest(doc)}
                                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md bg-indigo-50 hover:bg-indigo-100 text-indigo-700 text-xs font-medium disabled:opacity-50"
                              >
                                <Play className="h-3.5 w-3.5" />
                                <span>Ingest</span>
                              </button>
                              <button
                                type="button"
                                disabled={busyDocId === doc.id}
                                onClick={() => void handleEnqueueAsync(doc)}
                                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md bg-sky-50 hover:bg-sky-100 text-sky-700 text-xs font-medium disabled:opacity-50"
                              >
                                <Clock className="h-3.5 w-3.5" />
                                <span>Queue Async</span>
                              </button>
                            </>
                          )}
                          <button
                            type="button"
                            onClick={() => void handleInspectChunks(doc)}
                            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-medium"
                          >
                            <Eye className="h-3.5 w-3.5" />
                            <span>Chunks</span>
                          </button>
                          {canDelete && (
                            <button
                              type="button"
                              disabled={busyDocId === doc.id}
                              onClick={() => void handleDelete(doc)}
                              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md bg-rose-50 hover:bg-rose-100 text-rose-700 text-xs font-medium disabled:opacity-50"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                              <span>Delete</span>
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {inspectedDoc && (
        <div className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
          <div className="flex items-center justify-between gap-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900" dir="auto">
                Chunks: {inspectedDoc.filename}
              </h2>
              <p className="text-xs text-slate-500">
                Verifiable page, section, and character offsets stored in PostgreSQL
              </p>
            </div>
            <button
              type="button"
              onClick={() => {
                setInspectedDoc(null);
                setChunks([]);
              }}
              className="p-1.5 rounded-md hover:bg-slate-100 text-slate-500"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          {loadingChunks ? (
            <p className="text-sm text-slate-500">Loading chunks...</p>
          ) : chunks.length === 0 ? (
            <p className="text-sm text-slate-500">
              No chunks indexed yet. Click &ldquo;Ingest&rdquo; or &ldquo;Queue Async&rdquo; to
              process this document.
            </p>
          ) : (
            <div className="space-y-3 max-h-96 overflow-y-auto">
              {chunks.map((chunk) => (
                <div
                  key={chunk.id}
                  className="rounded-lg border border-slate-200 bg-slate-50 p-4 space-y-1.5"
                >
                  <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
                    <span className="font-semibold text-slate-700">#{chunk.chunk_index}</span>
                    <span>Page {chunk.page_number}</span>
                    {chunk.section_title && <span>&middot; {chunk.section_title}</span>}
                    <span>
                      &middot; chars {chunk.char_start}&ndash;{chunk.char_end}
                    </span>
                    <span className="uppercase">&middot; {chunk.language}</span>
                  </div>
                  <p className="text-sm text-slate-800 whitespace-pre-wrap" dir="auto">
                    {chunk.content}
                  </p>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
