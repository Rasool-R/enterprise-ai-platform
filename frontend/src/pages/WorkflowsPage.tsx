import { Ban, Clock, Play, RefreshCw, ShieldAlert } from "lucide-react";
import { useCallback, useEffect, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";

import { apiClient, ApiError } from "../api/client";
import { useAuth } from "../context/AuthContext";
import type { WorkflowRunResponse, WorkflowStatus } from "../types/api";

const STATUS_BADGE: Record<WorkflowStatus, string> = {
  pending: "bg-slate-100 text-slate-700",
  running: "bg-sky-100 text-sky-800",
  awaiting_approval: "bg-amber-100 text-amber-800",
  completed: "bg-emerald-100 text-emerald-800",
  rejected: "bg-rose-100 text-rose-800",
  cancelled: "bg-slate-200 text-slate-700",
  failed: "bg-rose-100 text-rose-800",
};

export function WorkflowsPage() {
  const { session } = useAuth();
  const role = session?.organization.role;
  const canRun = role !== "viewer";
  const canManageAll = role === "owner" || role === "admin" || role === "approver";

  const [runs, setRuns] = useState<WorkflowRunResponse[]>([]);
  const [selectedRun, setSelectedRun] = useState<WorkflowRunResponse | null>(null);
  const [goal, setGoal] = useState("");
  const [idempotencyKey, setIdempotencyKey] = useState("");
  const [maxSteps, setMaxSteps] = useState(5);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadRuns = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const list = await apiClient.listWorkflowRuns();
      setRuns(list);
      setSelectedRun((prev) => {
        if (!prev) return list[0] ?? null;
        return list.find((item) => item.id === prev.id) ?? list[0] ?? null;
      });
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load workflow runs.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadRuns();
  }, [loadRuns]);

  const handleStartRun = async (event: FormEvent) => {
    event.preventDefault();
    const cleaned = goal.trim();
    if (cleaned.length < 2) return;

    setSubmitting(true);
    setError(null);
    try {
      const created = await apiClient.startWorkflowRun(
        cleaned,
        maxSteps,
        idempotencyKey.trim() || undefined,
      );
      setRuns((prev) => [created, ...prev.filter((r) => r.id !== created.id)]);
      setSelectedRun(created);
      setGoal("");
      setIdempotencyKey("");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Workflow execution failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancelRun = async (run: WorkflowRunResponse) => {
    setCancelling(true);
    setError(null);
    try {
      const updated = await apiClient.cancelWorkflowRun(run.id, "Cancelled from workflow console.");
      setRuns((prev) => prev.map((item) => (item.id === updated.id ? updated : item)));
      setSelectedRun(updated);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to cancel workflow run.");
    } finally {
      setCancelling(false);
    }
  };

  const canCancelSelected =
    selectedRun !== null &&
    (selectedRun.status === "awaiting_approval" || selectedRun.status === "running") &&
    (canManageAll || selectedRun.created_by_user_id === session?.user.id);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Agent Workflows</h1>
          <p className="text-sm text-slate-500 mt-1">
            Launch bounded LangGraph workflows and inspect concise tool activity traces. High-impact
            actions pause automatically for human authorization.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void loadRuns()}
          className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-sm font-medium text-slate-700"
        >
          <RefreshCw className="h-4 w-4" />
          <span>Refresh</span>
        </button>
      </div>

      {error && (
        <div className="rounded-lg bg-rose-50 border border-rose-200 px-4 py-3 text-sm text-rose-700">
          {error}
        </div>
      )}

      {canRun ? (
        <form
          onSubmit={(e) => void handleStartRun(e)}
          className="bg-white rounded-xl border border-slate-200 p-5 space-y-3"
        >
          <label htmlFor="workflow-goal-input" className="block text-sm font-medium text-slate-800">
            Workflow Goal
          </label>
          <textarea
            id="workflow-goal-input"
            rows={2}
            dir="auto"
            value={goal}
            onChange={(e) => setGoal(e.target.value)}
            placeholder="e.g., Find contracts expiring next quarter, draft renewal emails, and request approval to send."
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
          />
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-3">
              <label className="inline-flex items-center gap-2 text-xs text-slate-600">
                <span>Max Steps</span>
                <select
                  value={maxSteps}
                  onChange={(e) => setMaxSteps(Number(e.target.value))}
                  className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs"
                >
                  {[3, 5, 8, 10].map((val) => (
                    <option key={val} value={val}>
                      {val}
                    </option>
                  ))}
                </select>
              </label>

              <input
                type="text"
                dir="ltr"
                value={idempotencyKey}
                onChange={(e) => setIdempotencyKey(e.target.value)}
                placeholder="Optional idempotency key"
                className="rounded-md border border-slate-300 px-2.5 py-1 text-xs"
              />
            </div>

            <button
              type="submit"
              disabled={submitting || goal.trim().length < 2}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 text-white text-sm font-medium"
            >
              <Play className="h-4 w-4" />
              <span>{submitting ? "Running..." : "Start Workflow"}</span>
            </button>
          </div>
        </form>
      ) : (
        <div className="rounded-lg bg-slate-100 border border-slate-200 px-4 py-3 text-xs text-slate-600">
          Your current role (viewer) can inspect workflow execution history but cannot start new
          workflow runs.
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-white rounded-xl border border-slate-200 overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-200 bg-slate-50 text-xs font-semibold uppercase text-slate-500">
            Execution History ({runs.length})
          </div>
          {loading ? (
            <div className="p-4 text-sm text-slate-500">Loading runs...</div>
          ) : runs.length === 0 ? (
            <div className="p-4 text-sm text-slate-500">No workflow runs recorded yet.</div>
          ) : (
            <div className="divide-y divide-slate-100 max-h-[32rem] overflow-y-auto">
              {runs.map((run) => {
                const active = selectedRun?.id === run.id;
                return (
                  <button
                    key={run.id}
                    type="button"
                    onClick={() => setSelectedRun(run)}
                    className={`w-full text-start p-4 transition-colors ${
                      active ? "bg-indigo-50" : "hover:bg-slate-50"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 mb-1">
                      <span
                        className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${STATUS_BADGE[run.status]}`}
                      >
                        {run.status}
                      </span>
                      <span className="text-[11px] text-slate-400">
                        {run.current_step}/{run.max_steps} steps
                      </span>
                    </div>
                    <p className="text-sm font-medium text-slate-900 line-clamp-2" dir="auto">
                      {run.goal}
                    </p>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <div className="lg:col-span-2 bg-white rounded-xl border border-slate-200 p-6 space-y-5">
          {selectedRun ? (
            <>
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-4">
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`px-2.5 py-0.5 rounded-full text-xs font-medium ${STATUS_BADGE[selectedRun.status]}`}
                    >
                      {selectedRun.status}
                    </span>
                    <span className="text-xs text-slate-500">
                      Step {selectedRun.current_step} of {selectedRun.max_steps}
                    </span>
                    {selectedRun.idempotency_key && (
                      <span className="text-[11px] font-mono text-slate-400" dir="ltr">
                        key:{selectedRun.idempotency_key}
                      </span>
                    )}
                  </div>
                  <h2 className="text-base font-semibold text-slate-900" dir="auto">
                    {selectedRun.goal}
                  </h2>
                </div>

                <div className="flex items-center gap-3">
                  {typeof selectedRun.usage_summary.total_tokens === "number" && (
                    <span className="text-xs text-slate-500" dir="ltr">
                      {String(selectedRun.usage_summary.total_tokens)} tokens
                      {typeof selectedRun.usage_summary.estimated_cost_usd === "number"
                        ? ` · $${selectedRun.usage_summary.estimated_cost_usd.toFixed(6)}`
                        : ""}
                    </span>
                  )}
                  {canCancelSelected && (
                    <button
                      type="button"
                      disabled={cancelling}
                      onClick={() => void handleCancelRun(selectedRun)}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-rose-200 bg-rose-50 hover:bg-rose-100 text-rose-700 text-xs font-medium disabled:opacity-50"
                    >
                      <Ban className="h-3.5 w-3.5" />
                      <span>Cancel Run</span>
                    </button>
                  )}
                </div>
              </div>

              {selectedRun.pending_approval && (
                <div className="rounded-lg bg-amber-50 border border-amber-200 p-4 flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-start gap-2.5">
                    <ShieldAlert className="h-5 w-5 text-amber-600 shrink-0 mt-0.5" />
                    <div className="text-sm">
                      <p className="font-semibold text-amber-900">
                        Paused awaiting human approval: {selectedRun.pending_approval.tool_name}
                      </p>
                      {selectedRun.pending_approval.rationale && (
                        <p className="text-xs text-amber-800 mt-0.5" dir="auto">
                          {selectedRun.pending_approval.rationale}
                        </p>
                      )}
                    </div>
                  </div>
                  <Link
                    to="/approvals"
                    className="px-3 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-700 text-white text-xs font-medium"
                  >
                    Open Approval Center
                  </Link>
                </div>
              )}

              {selectedRun.final_answer && (
                <div className="rounded-lg bg-slate-50 border border-slate-200 p-4 space-y-1">
                  <p className="text-xs font-semibold uppercase text-slate-500">Final Output</p>
                  <p className="text-sm text-slate-800 whitespace-pre-wrap" dir="auto">
                    {selectedRun.final_answer}
                  </p>
                </div>
              )}

              {selectedRun.error_message && (
                <div className="rounded-lg bg-rose-50 border border-rose-200 p-3 text-xs text-rose-700">
                  {selectedRun.error_message}
                </div>
              )}

              <div className="space-y-2.5">
                <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Tool Activity Trace ({selectedRun.steps.length})
                </h3>
                {selectedRun.steps.length === 0 ? (
                  <p className="text-xs text-slate-500">No tool calls recorded for this run.</p>
                ) : (
                  <div className="space-y-2">
                    {selectedRun.steps.map((step, index) => (
                      <div
                        key={`${selectedRun.id}-step-${index}`}
                        className="rounded-lg border border-slate-200 p-3.5 text-xs space-y-1.5"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <Clock className="h-3.5 w-3.5 text-slate-400" />
                            <span className="font-semibold text-slate-800">
                              Step {step.step}: {step.action}
                            </span>
                            {step.tool_name && (
                              <span
                                className="px-2 py-0.5 rounded bg-slate-100 text-slate-700 font-mono"
                                dir="ltr"
                              >
                                {step.tool_name}
                              </span>
                            )}
                          </div>
                          <span className="uppercase font-semibold text-slate-500">
                            {step.status}
                          </span>
                        </div>
                        {step.rationale && (
                          <p className="text-slate-600" dir="auto">
                            {step.rationale}
                          </p>
                        )}
                        {step.error && <p className="text-rose-600">{step.error}</p>}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          ) : (
            <p className="text-sm text-slate-500">
              Select a workflow run from the left panel to inspect its execution summary and tool
              activity.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
