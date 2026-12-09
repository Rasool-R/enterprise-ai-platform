import { CheckCircle2, Clock, FileText, GitBranch } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { apiClient, ApiError } from "../api/client";
import { useAuth } from "../context/AuthContext";
import type {
  ApprovalRequestResponse,
  DocumentResponse,
  OrganizationResponse,
  WorkflowRunResponse,
} from "../types/api";

export function DashboardPage() {
  const { session } = useAuth();
  const [org, setOrg] = useState<OrganizationResponse | null>(null);
  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [workflows, setWorkflows] = useState<WorkflowRunResponse[]>([]);
  const [pendingApprovals, setPendingApprovals] = useState<ApprovalRequestResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const load = async () => {
      setLoading(true);
      setError(null);
      try {
        const [orgRes, docRes, wfRes, appRes] = await Promise.allSettled([
          apiClient.getCurrentOrganization(),
          apiClient.listDocuments(),
          apiClient.listWorkflowRuns(),
          session?.organization.role !== "viewer"
            ? apiClient.listApprovals("pending")
            : Promise.resolve([]),
        ]);

        if (!active) return;

        if (orgRes.status === "fulfilled") setOrg(orgRes.value);
        if (docRes.status === "fulfilled") setDocuments(docRes.value);
        if (wfRes.status === "fulfilled") setWorkflows(wfRes.value);
        if (appRes.status === "fulfilled") setPendingApprovals(appRes.value);

        if (orgRes.status === "rejected" && docRes.status === "rejected") {
          const reason = orgRes.reason;
          setError(reason instanceof ApiError ? reason.message : "Failed to load dashboard data.");
        }
      } finally {
        if (active) setLoading(false);
      }
    };
    void load();
    return () => {
      active = false;
    };
  }, [session?.organization.role]);

  const readyDocs = documents.filter((doc) => doc.status === "ready").length;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Workspace Overview</h1>
        <p className="text-sm text-slate-500 mt-1">
          Organization:{" "}
          <span className="font-medium text-slate-700">
            {org?.name ?? session?.organization.name}
          </span>{" "}
          (<span dir="ltr">{org?.slug ?? session?.organization.slug}</span>)
        </p>
      </div>

      {error && (
        <div className="rounded-lg bg-rose-50 border border-rose-200 px-4 py-3 text-sm text-rose-700">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white rounded-xl border border-slate-200 p-5">
          <div className="flex items-center justify-between text-slate-500 text-xs font-medium">
            <span>Total Documents</span>
            <FileText className="h-4 w-4 text-indigo-500" />
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {loading ? "..." : documents.length}
          </p>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5">
          <div className="flex items-center justify-between text-slate-500 text-xs font-medium">
            <span>Indexed &amp; Ready</span>
            <CheckCircle2 className="h-4 w-4 text-emerald-500" />
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">{loading ? "..." : readyDocs}</p>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5">
          <div className="flex items-center justify-between text-slate-500 text-xs font-medium">
            <span>Workflow Runs</span>
            <GitBranch className="h-4 w-4 text-sky-500" />
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {loading ? "..." : workflows.length}
          </p>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5">
          <div className="flex items-center justify-between text-slate-500 text-xs font-medium">
            <span>Pending Approvals</span>
            <Clock className="h-4 w-4 text-amber-500" />
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {loading ? "..." : pendingApprovals.length}
          </p>
        </div>
      </div>

      <div className="bg-white rounded-xl border border-slate-200 p-6">
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-base font-semibold text-slate-900">Recent Documents</h2>
          <Link
            to="/documents"
            className="text-sm font-medium text-indigo-600 hover:text-indigo-700"
          >
            Manage documents
          </Link>
        </div>

        {loading ? (
          <p className="text-sm text-slate-500">Loading documents...</p>
        ) : documents.length === 0 ? (
          <p className="text-sm text-slate-500">
            No documents uploaded yet. Upload a PDF or TXT document to populate the knowledge base.
          </p>
        ) : (
          <div className="divide-y divide-slate-100">
            {documents.slice(0, 5).map((doc) => (
              <div key={doc.id} className="py-3 flex items-center justify-between gap-4">
                <div className="min-w-0">
                  <p className="text-sm font-medium text-slate-900 truncate" dir="auto">
                    {doc.filename}
                  </p>
                  <p className="text-xs text-slate-500">
                    {doc.document_type.toUpperCase()} &middot; {Math.max(1, Math.round(doc.size_bytes / 1024))} KB
                  </p>
                </div>
                <span className="px-2.5 py-1 rounded-full text-xs font-medium bg-slate-100 text-slate-700">
                  {doc.status}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
