import { Check, RefreshCw, ShieldAlert, X } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { apiClient, ApiError } from "../api/client";
import { useAuth } from "../context/AuthContext";
import type { ApprovalRequestResponse, ApprovalStatus } from "../types/api";

type FilterStatus = ApprovalStatus | "all";

const STATUS_BADGE: Record<ApprovalStatus, string> = {
  pending: "bg-amber-100 text-amber-800",
  approved: "bg-emerald-100 text-emerald-800",
  rejected: "bg-rose-100 text-rose-800",
};

export function ApprovalsPage() {
  const { session } = useAuth();
  const role = session?.organization.role;
  const canDecide = role === "owner" || role === "admin" || role === "approver";

  const [filter, setFilter] = useState<FilterStatus>("pending");
  const [approvals, setApprovals] = useState<ApprovalRequestResponse[]>([]);
  const [comments, setComments] = useState<Record<string, string>>({});
  const [busyId, setBusyId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const loadApprovals = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const list = await apiClient.listApprovals(filter === "all" ? undefined : filter);
      setApprovals(list);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load approval requests.");
    } finally {
      setLoading(false);
    }
  }, [filter]);

  useEffect(() => {
    void loadApprovals();
  }, [loadApprovals]);

  const handleDecision = async (approval: ApprovalRequestResponse, decision: "approve" | "reject") => {
    setBusyId(approval.id);
    setError(null);
    setNotice(null);
    try {
      const comment = comments[approval.id]?.trim() || undefined;
      const result =
        decision === "approve"
          ? await apiClient.approveRequest(approval.id, comment)
          : await apiClient.rejectRequest(approval.id, comment);

      setNotice(
        decision === "approve"
          ? `Approved '${approval.tool_name}'. Workflow status is now '${result.workflow_run.status}'.`
          : `Rejected '${approval.tool_name}'. Workflow halted with zero side effects.`,
      );
      await loadApprovals();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to submit decision.");
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Approval Center (HITL)</h1>
          <p className="text-sm text-slate-500 mt-1">
            Review high-impact tool proposals before execution. Approved actions resume their
            LangGraph workflow immediately; rejected actions never execute side effects.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void loadApprovals()}
          className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-sm font-medium text-slate-700"
        >
          <RefreshCw className="h-4 w-4" />
          <span>Refresh</span>
        </button>
      </div>

      <div className="flex flex-wrap gap-2">
        {(["pending", "approved", "rejected", "all"] as FilterStatus[]).map((tab) => (
          <button
            key={tab}
            type="button"
            onClick={() => setFilter(tab)}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium capitalize transition-colors ${
              filter === tab
                ? "bg-indigo-600 text-white"
                : "bg-white border border-slate-200 text-slate-600 hover:bg-slate-50"
            }`}
          >
            {tab}
          </button>
        ))}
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

      {loading ? (
        <div className="bg-white rounded-xl border border-slate-200 p-6 text-sm text-slate-500">
          Loading approval requests...
        </div>
      ) : approvals.length === 0 ? (
        <div className="bg-white rounded-xl border border-slate-200 p-8 text-center text-sm text-slate-500">
          No {filter === "all" ? "" : `${filter} `}approval requests found.
        </div>
      ) : (
        <div className="space-y-4">
          {approvals.map((item) => (
            <div
              key={item.id}
              className="bg-white rounded-xl border border-slate-200 p-5 space-y-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <ShieldAlert className="h-4 w-4 text-amber-600" />
                  <span className="font-mono text-sm font-semibold text-slate-900" dir="ltr">
                    {item.tool_name}
                  </span>
                  <span className="px-2 py-0.5 rounded bg-rose-50 text-rose-700 text-[11px] font-semibold uppercase">
                    {item.risk_level}
                  </span>
                </div>
                <span
                  className={`px-2.5 py-0.5 rounded-full text-xs font-medium ${STATUS_BADGE[item.status]}`}
                >
                  {item.status}
                </span>
              </div>

              {item.rationale && (
                <p className="text-sm text-slate-700" dir="auto">
                  {item.rationale}
                </p>
              )}

              <div>
                <p className="text-xs font-semibold uppercase text-slate-500 mb-1">
                  Proposed Tool Arguments
                </p>
                <pre
                  className="rounded-lg bg-slate-900 text-slate-100 p-3 text-xs overflow-x-auto"
                  dir="ltr"
                >
                  {JSON.stringify(item.tool_arguments, null, 2)}
                </pre>
              </div>

              {item.execution_result && (
                <div>
                  <p className="text-xs font-semibold uppercase text-emerald-700 mb-1">
                    Execution Result
                  </p>
                  <pre
                    className="rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-900 p-3 text-xs overflow-x-auto"
                    dir="ltr"
                  >
                    {JSON.stringify(item.execution_result, null, 2)}
                  </pre>
                </div>
              )}

              {item.decision_comment && (
                <p className="text-xs text-slate-600" dir="auto">
                  <span className="font-semibold">Decision comment:</span> {item.decision_comment}
                </p>
              )}

              {item.status === "pending" &&
                (canDecide ? (
                  <div className="pt-2 border-t border-slate-100 space-y-3">
                    <input
                      type="text"
                      dir="auto"
                      value={comments[item.id] ?? ""}
                      onChange={(e) =>
                        setComments((prev) => ({ ...prev, [item.id]: e.target.value }))
                      }
                      placeholder="Optional reviewer comment for the audit trail..."
                      className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
                    />
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        disabled={busyId === item.id}
                        onClick={() => void handleDecision(item, "approve")}
                        className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-700 disabled:opacity-50 text-white text-xs font-medium"
                      >
                        <Check className="h-4 w-4" />
                        <span>Approve &amp; Execute</span>
                      </button>
                      <button
                        type="button"
                        disabled={busyId === item.id}
                        onClick={() => void handleDecision(item, "reject")}
                        className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-rose-600 hover:bg-rose-700 disabled:opacity-50 text-white text-xs font-medium"
                      >
                        <X className="h-4 w-4" />
                        <span>Reject</span>
                      </button>
                    </div>
                  </div>
                ) : (
                  <p className="text-xs text-slate-500 pt-2 border-t border-slate-100">
                    An Approver, Admin, or Owner must authorize or reject this request.
                  </p>
                ))}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
