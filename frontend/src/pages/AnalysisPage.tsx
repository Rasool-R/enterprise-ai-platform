import {
  AlertTriangle,
  BookOpen,
  CalendarClock,
  CheckCircle2,
  Scale,
  SearchCheck,
} from "lucide-react";
import { useEffect, useState, type FormEvent } from "react";

import { apiClient, ApiError } from "../api/client";
import type {
  ContractExpiryAnalysisResponse,
  ContractExpiryStatus,
  DocumentResponse,
  EvidenceReference,
  ProposalComparisonResponse,
  RetrievalMode,
} from "../types/api";

type AnalysisTab = "contracts" | "proposals";

const EXPIRY_STATUS_BADGE: Record<ContractExpiryStatus, string> = {
  expiring_within_window: "bg-amber-100 text-amber-800",
  expired: "bg-rose-100 text-rose-800",
  active_outside_window: "bg-emerald-100 text-emerald-800",
  undetermined: "bg-slate-100 text-slate-700",
};

export function AnalysisPage() {
  const [tab, setTab] = useState<AnalysisTab>("contracts");
  const [readyDocs, setReadyDocs] = useState<DocumentResponse[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [activeEvidence, setActiveEvidence] = useState<EvidenceReference | null>(null);

  // Contract analysis controls
  const [windowDays, setWindowDays] = useState(90);
  const [referenceDate, setReferenceDate] = useState("");
  const [useLlmFallback, setUseLlmFallback] = useState(true);
  const [includeNonExpiring, setIncludeNonExpiring] = useState(true);
  const [runningContracts, setRunningContracts] = useState(false);
  const [contractReport, setContractReport] = useState<ContractExpiryAnalysisResponse | null>(null);

  // Proposal comparison controls
  const [selectedProposalIds, setSelectedProposalIds] = useState<string[]>([]);
  const [criteriaText, setCriteriaText] = useState(
    "Annual Pricing\nUptime SLA\nSecurity & Compliance",
  );
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid");
  const [runningComparison, setRunningComparison] = useState(false);
  const [proposalReport, setProposalReport] = useState<ProposalComparisonResponse | null>(null);

  useEffect(() => {
    let active = true;
    const loadDocs = async () => {
      try {
        const list = await apiClient.listDocuments();
        if (active) {
          setReadyDocs(list.filter((doc) => doc.status === "ready"));
        }
      } catch {
        // Handled when user triggers analysis if needed.
      }
    };
    void loadDocs();
    return () => {
      active = false;
    };
  }, []);

  const toggleProposalDoc = (docId: string) => {
    setSelectedProposalIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId],
    );
  };

  const handleRunContractAnalysis = async (event: FormEvent) => {
    event.preventDefault();
    setRunningContracts(true);
    setError(null);
    try {
      const report = await apiClient.analyzeExpiringContracts({
        window_days: windowDays,
        reference_date: referenceDate.trim() || undefined,
        use_llm_fallback: useLlmFallback,
        include_non_expiring: includeNonExpiring,
      });
      setContractReport(report);
      const firstEvidence = report.contracts.find((row) => row.evidence)?.evidence ?? null;
      setActiveEvidence(firstEvidence);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Contract analysis failed.");
    } finally {
      setRunningContracts(false);
    }
  };

  const handleRunProposalComparison = async (event: FormEvent) => {
    event.preventDefault();
    const criteria = criteriaText
      .split(/\r?\n|,/)
      .map((item) => item.trim())
      .filter((item) => item.length >= 2);
    if (selectedProposalIds.length < 2 || criteria.length === 0) {
      setError("Select at least 2 ready documents and provide at least 1 comparison criterion.");
      return;
    }

    setRunningComparison(true);
    setError(null);
    try {
      const report = await apiClient.compareProposals({
        document_ids: selectedProposalIds,
        criteria,
        retrieval_mode: retrievalMode,
        use_reranker: true,
      });
      setProposalReport(report);
      const firstCitation =
        report.criteria_matrix
          .flatMap((row) => row.entries)
          .find((entry) => entry.citations.length > 0)?.citations[0] ?? null;
      setActiveEvidence(firstCitation);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Proposal comparison failed.");
    } finally {
      setRunningComparison(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Structured Document Analysis</h1>
        <p className="text-sm text-slate-500 mt-1">
          Deterministic Gregorian &amp; Shamsi contract expiration scanning and evidence-backed
          cross-document proposal comparisons.
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => {
            setTab("contracts");
            setError(null);
          }}
          className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-colors ${
            tab === "contracts"
              ? "bg-indigo-600 text-white"
              : "bg-white border border-slate-200 text-slate-700 hover:bg-slate-50"
          }`}
        >
          <CalendarClock className="h-4 w-4" />
          <span>Contract Expiry Analysis</span>
        </button>
        <button
          type="button"
          onClick={() => {
            setTab("proposals");
            setError(null);
          }}
          className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-colors ${
            tab === "proposals"
              ? "bg-indigo-600 text-white"
              : "bg-white border border-slate-200 text-slate-700 hover:bg-slate-50"
          }`}
        >
          <Scale className="h-4 w-4" />
          <span>Proposal Comparison</span>
        </button>
      </div>

      {error && (
        <div className="rounded-lg bg-rose-50 border border-rose-200 px-4 py-3 text-sm text-rose-700">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-4 gap-6">
        <div className="xl:col-span-3 space-y-5">
          {tab === "contracts" ? (
            <>
              <form
                onSubmit={(e) => void handleRunContractAnalysis(e)}
                className="bg-white rounded-xl border border-slate-200 p-5 space-y-4"
              >
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                  <div>
                    <label
                      htmlFor="contract-window-days"
                      className="block text-xs font-medium text-slate-700 mb-1"
                    >
                      Window (days)
                    </label>
                    <input
                      id="contract-window-days"
                      type="number"
                      min={1}
                      max={730}
                      value={windowDays}
                      onChange={(e) => setWindowDays(Number(e.target.value))}
                      className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="contract-ref-date"
                      className="block text-xs font-medium text-slate-700 mb-1"
                    >
                      Reference Date (optional)
                    </label>
                    <input
                      id="contract-ref-date"
                      type="date"
                      dir="ltr"
                      value={referenceDate}
                      onChange={(e) => setReferenceDate(e.target.value)}
                      className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                    />
                  </div>
                  <div className="flex flex-col justify-end gap-1.5 text-xs text-slate-700">
                    <label className="inline-flex items-center gap-2">
                      <input
                        type="checkbox"
                        checked={useLlmFallback}
                        onChange={(e) => setUseLlmFallback(e.target.checked)}
                      />
                      <span>Validated LLM fallback</span>
                    </label>
                    <label className="inline-flex items-center gap-2">
                      <input
                        type="checkbox"
                        checked={includeNonExpiring}
                        onChange={(e) => setIncludeNonExpiring(e.target.checked)}
                      />
                      <span>Include non-expiring docs</span>
                    </label>
                  </div>
                </div>

                <button
                  type="submit"
                  disabled={runningContracts}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 text-white text-sm font-medium"
                >
                  <SearchCheck className="h-4 w-4" />
                  <span>{runningContracts ? "Scanning..." : "Scan Contracts"}</span>
                </button>
              </form>

              {contractReport && (
                <div className="space-y-4">
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    <div className="bg-white rounded-xl border border-slate-200 p-4">
                      <p className="text-xs text-slate-500">Expiring in {contractReport.window_days}d</p>
                      <p className="text-2xl font-bold text-amber-600 mt-1">
                        {contractReport.expiring_count}
                      </p>
                    </div>
                    <div className="bg-white rounded-xl border border-slate-200 p-4">
                      <p className="text-xs text-slate-500">Already Expired</p>
                      <p className="text-2xl font-bold text-rose-600 mt-1">
                        {contractReport.expired_count}
                      </p>
                    </div>
                    <div className="bg-white rounded-xl border border-slate-200 p-4">
                      <p className="text-xs text-slate-500">Active Outside Window</p>
                      <p className="text-2xl font-bold text-emerald-600 mt-1">
                        {contractReport.active_outside_window_count}
                      </p>
                    </div>
                    <div className="bg-white rounded-xl border border-slate-200 p-4">
                      <p className="text-xs text-slate-500">Undetermined</p>
                      <p className="text-2xl font-bold text-slate-700 mt-1">
                        {contractReport.undetermined_count}
                      </p>
                    </div>
                  </div>

                  <div className="bg-white rounded-xl border border-slate-200 overflow-x-auto">
                    <table className="w-full text-xs text-start">
                      <thead className="bg-slate-50 border-b border-slate-200 text-slate-500 uppercase">
                        <tr>
                          <th className="px-4 py-3 text-start">Contract</th>
                          <th className="px-4 py-3 text-start">Status</th>
                          <th className="px-4 py-3 text-start">Gregorian</th>
                          <th className="px-4 py-3 text-start">Shamsi</th>
                          <th className="px-4 py-3 text-start">Days</th>
                          <th className="px-4 py-3 text-start">Owner / Notice</th>
                          <th className="px-4 py-3 text-end">Source</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {contractReport.contracts.map((item) => (
                          <tr key={item.document_id} className="hover:bg-slate-50">
                            <td className="px-4 py-3">
                              <p className="font-medium text-slate-900" dir="auto">
                                {item.filename}
                              </p>
                              {item.contract_reference && (
                                <p className="font-mono text-[11px] text-slate-500" dir="ltr">
                                  {item.contract_reference} &middot; {item.extraction_method}
                                </p>
                              )}
                            </td>
                            <td className="px-4 py-3">
                              <span
                                className={`inline-flex px-2 py-0.5 rounded-full font-medium ${EXPIRY_STATUS_BADGE[item.status]}`}
                              >
                                {item.status}
                              </span>
                            </td>
                            <td className="px-4 py-3 font-mono text-slate-700" dir="ltr">
                              {item.expiry_date_gregorian ?? "—"}
                            </td>
                            <td className="px-4 py-3 font-mono text-slate-700" dir="ltr">
                              {item.expiry_date_shamsi ?? "—"}
                            </td>
                            <td className="px-4 py-3 font-semibold text-slate-800" dir="ltr">
                              {item.days_until_expiry !== null ? `${item.days_until_expiry}d` : "—"}
                            </td>
                            <td className="px-4 py-3 text-slate-600">
                              <p dir="ltr">{item.owner_email ?? "—"}</p>
                              {item.renewal_notice_days !== null && (
                                <p className="text-[11px] text-slate-400">
                                  {item.renewal_notice_days}d notice
                                </p>
                              )}
                            </td>
                            <td className="px-4 py-3 text-end">
                              {item.evidence ? (
                                <button
                                  type="button"
                                  onClick={() => setActiveEvidence(item.evidence)}
                                  className="px-2.5 py-1 rounded-md bg-indigo-50 hover:bg-indigo-100 text-indigo-700 font-medium"
                                >
                                  p.{item.evidence.page_number}
                                </button>
                              ) : (
                                <span className="text-slate-400">—</span>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </>
          ) : (
            <>
              <form
                onSubmit={(e) => void handleRunProposalComparison(e)}
                className="bg-white rounded-xl border border-slate-200 p-5 space-y-4"
              >
                <div className="space-y-2">
                  <p className="text-xs font-medium text-slate-700">
                    Select 2 to 10 ready proposal documents ({selectedProposalIds.length} selected):
                  </p>
                  {readyDocs.length === 0 ? (
                    <p className="text-xs text-slate-500">
                      No ingested ready documents available yet. Upload and ingest proposals first.
                    </p>
                  ) : (
                    <div className="flex flex-wrap gap-2">
                      {readyDocs.map((doc) => {
                        const selected = selectedProposalIds.includes(doc.id);
                        return (
                          <button
                            key={doc.id}
                            type="button"
                            onClick={() => toggleProposalDoc(doc.id)}
                            className={`px-3 py-1.5 rounded-lg border text-xs transition-colors ${
                              selected
                                ? "bg-indigo-600 text-white border-indigo-600 font-medium"
                                : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
                            }`}
                            dir="auto"
                          >
                            {doc.filename}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>

                <div>
                  <label
                    htmlFor="proposal-criteria-input"
                    className="block text-xs font-medium text-slate-700 mb-1"
                  >
                    Comparison Criteria (one per line)
                  </label>
                  <textarea
                    id="proposal-criteria-input"
                    rows={3}
                    dir="auto"
                    value={criteriaText}
                    onChange={(e) => setCriteriaText(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                  />
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3">
                  <label className="inline-flex items-center gap-2 text-xs text-slate-600">
                    <span>Retrieval Mode</span>
                    <select
                      value={retrievalMode}
                      onChange={(e) => setRetrievalMode(e.target.value as RetrievalMode)}
                      className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs"
                    >
                      <option value="hybrid">Hybrid (RRF)</option>
                      <option value="dense">Dense</option>
                      <option value="keyword">Keyword (FTS)</option>
                    </select>
                  </label>

                  <button
                    type="submit"
                    disabled={runningComparison || selectedProposalIds.length < 2}
                    className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 text-white text-sm font-medium"
                  >
                    <Scale className="h-4 w-4" />
                    <span>{runningComparison ? "Comparing..." : "Compare Proposals"}</span>
                  </button>
                </div>
              </form>

              {proposalReport && (
                <div className="bg-white rounded-xl border border-slate-200 overflow-x-auto">
                  <div className="px-4 py-3 border-b border-slate-200 bg-slate-50 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
                    <span className="font-semibold">
                      Comparison Matrix ({proposalReport.prompt_id}@{proposalReport.prompt_version})
                    </span>
                    <span dir="ltr">
                      {proposalReport.usage.total_tokens} tokens &middot; $
                      {proposalReport.usage.estimated_cost_usd.toFixed(6)} &middot;{" "}
                      {proposalReport.latency_ms} ms
                    </span>
                  </div>

                  <table className="w-full text-xs text-start">
                    <thead className="bg-slate-50 border-b border-slate-200 text-slate-500 uppercase">
                      <tr>
                        <th className="px-4 py-3 text-start min-w-[140px]">Criterion</th>
                        {proposalReport.documents.map((doc) => (
                          <th key={doc.document_id} className="px-4 py-3 text-start min-w-[220px]">
                            <span dir="auto">{doc.filename}</span>
                            <span className="block font-normal text-[10px] text-slate-400">
                              {doc.grounded_criteria_count} grounded /{" "}
                              {doc.insufficient_evidence_count} missing
                            </span>
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {proposalReport.criteria_matrix.map((row) => (
                        <tr key={row.criterion} className="align-top">
                          <td className="px-4 py-3 font-semibold text-slate-900" dir="auto">
                            {row.criterion}
                          </td>
                          {row.entries.map((entry) => (
                            <td key={`${row.criterion}-${entry.document_id}`} className="px-4 py-3 space-y-2">
                              <div className="flex flex-wrap items-center gap-1.5">
                                {entry.grounded ? (
                                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 font-medium">
                                    <CheckCircle2 className="h-3 w-3" />
                                    <span>Grounded</span>
                                  </span>
                                ) : (
                                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-amber-50 text-amber-800 font-medium">
                                    <AlertTriangle className="h-3 w-3" />
                                    <span>Insufficient</span>
                                  </span>
                                )}
                                {entry.key_value && (
                                  <span
                                    className="px-2 py-0.5 rounded bg-indigo-50 text-indigo-800 font-semibold"
                                    dir="auto"
                                  >
                                    {entry.key_value}
                                  </span>
                                )}
                              </div>
                              <p className="text-slate-700 leading-relaxed" dir="auto">
                                {entry.assessment}
                              </p>
                              {entry.citations.length > 0 && (
                                <div className="flex flex-wrap gap-1.5">
                                  {entry.citations.map((cite) => (
                                    <button
                                      key={`${entry.document_id}-${cite.chunk_id}`}
                                      type="button"
                                      onClick={() => setActiveEvidence(cite)}
                                      className="px-2 py-0.5 rounded bg-slate-100 hover:bg-indigo-100 text-slate-700 font-medium"
                                    >
                                      [{cite.citation_index}] p.{cite.page_number}
                                    </button>
                                  ))}
                                </div>
                              )}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </div>

        <aside className="bg-white rounded-xl border border-slate-200 p-5 h-fit space-y-4">
          <div className="flex items-center gap-2 border-b border-slate-100 pb-3">
            <BookOpen className="h-4 w-4 text-indigo-600" />
            <h2 className="text-sm font-semibold text-slate-900">Evidence Inspector</h2>
          </div>

          {activeEvidence ? (
            <div className="space-y-3 text-xs">
              <div>
                <p className="text-slate-500">Document</p>
                <p className="font-semibold text-slate-900 text-sm" dir="auto">
                  {activeEvidence.filename}
                </p>
              </div>
              <div className="flex items-center gap-3 text-slate-600">
                <span>Page {activeEvidence.page_number}</span>
                {activeEvidence.section_title && (
                  <span dir="auto">&middot; {activeEvidence.section_title}</span>
                )}
              </div>
              <div
                className="rounded-lg bg-slate-50 border border-slate-200 p-3 text-slate-800 leading-relaxed whitespace-pre-wrap"
                dir="auto"
              >
                {activeEvidence.excerpt}
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-500">
              Select a source badge in a contract record or proposal cell to inspect the exact
              supporting passage.
            </p>
          )}
        </aside>
      </div>
    </div>
  );
}
