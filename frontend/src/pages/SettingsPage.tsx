import { AlertTriangle, DatabaseZap, Save, Shield, Trash2, UserPlus } from "lucide-react";
import { useCallback, useEffect, useState, type FormEvent } from "react";

import { apiClient, ApiError } from "../api/client";
import { useAuth } from "../context/AuthContext";
import type {
  AuditLogResponse,
  MemberResponse,
  OrganizationResponse,
  OrganizationRole,
  RetentionPolicyResponse,
  RetentionPurgeResponse,
} from "../types/api";

export function SettingsPage() {
  const { session, logout } = useAuth();
  const role = session?.organization.role;
  const isOwner = role === "owner";
  const isAdminOrOwner = role === "owner" || role === "admin";
  const canReadMembers = role !== "viewer";

  const [org, setOrg] = useState<OrganizationResponse | null>(null);
  const [orgNameInput, setOrgNameInput] = useState("");
  const [members, setMembers] = useState<MemberResponse[]>([]);
  const [auditLogs, setAuditLogs] = useState<AuditLogResponse[]>([]);
  const [retention, setRetention] = useState<RetentionPolicyResponse | null>(null);
  const [lastPurge, setLastPurge] = useState<RetentionPurgeResponse | null>(null);

  const [memberEmail, setMemberEmail] = useState("");
  const [memberName, setMemberName] = useState("");
  const [memberPassword, setMemberPassword] = useState("");
  const [memberRole, setMemberRole] = useState<OrganizationRole>("member");
  const [confirmSlug, setConfirmSlug] = useState("");

  const [savingOrg, setSavingOrg] = useState(false);
  const [addingMember, setAddingMember] = useState(false);
  const [purging, setPurging] = useState(false);
  const [erasing, setErasing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setError(null);
    try {
      const [orgData, retentionData] = await Promise.all([
        apiClient.getCurrentOrganization(),
        apiClient.getRetentionPolicy().catch(() => null),
      ]);
      setOrg(orgData);
      setOrgNameInput(orgData.name);
      setRetention(retentionData);

      if (canReadMembers) {
        const memberList = await apiClient.listMembers();
        setMembers(memberList);
      }
      if (isAdminOrOwner) {
        const logs = await apiClient.listAuditLogs(25);
        setAuditLogs(logs);
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load organization settings.");
    }
  }, [canReadMembers, isAdminOrOwner]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const handleRenameOrg = async (event: FormEvent) => {
    event.preventDefault();
    if (!orgNameInput.trim()) return;
    setSavingOrg(true);
    setError(null);
    setNotice(null);
    try {
      const updated = await apiClient.updateCurrentOrganization(orgNameInput.trim());
      setOrg(updated);
      setNotice("Organization name updated.");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to update organization.");
    } finally {
      setSavingOrg(false);
    }
  };

  const handleAddMember = async (event: FormEvent) => {
    event.preventDefault();
    setAddingMember(true);
    setError(null);
    setNotice(null);
    try {
      const created = await apiClient.addMember({
        email: memberEmail.trim(),
        full_name: memberName.trim(),
        password: memberPassword || undefined,
        role: memberRole,
      });
      setMembers((prev) => [...prev, created]);
      setMemberEmail("");
      setMemberName("");
      setMemberPassword("");
      setNotice(`Added ${created.email} as ${created.role}.`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to add member.");
    } finally {
      setAddingMember(false);
    }
  };

  const handleRetentionPurge = async (dryRun: boolean) => {
    setPurging(true);
    setError(null);
    setNotice(null);
    try {
      const result = await apiClient.purgeRetentionData(dryRun);
      setLastPurge(result);
      setNotice(
        dryRun
          ? "Retention dry-run completed (no records deleted)."
          : "Expired tenant records purged according to retention windows.",
      );
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Retention purge failed.");
    } finally {
      setPurging(false);
    }
  };

  const handleDeleteUser = async () => {
    setErasing(true);
    setError(null);
    try {
      await apiClient.deleteCurrentUser();
      logout();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Account deletion failed.");
      setErasing(false);
    }
  };

  const handleDeleteOrg = async (event: FormEvent) => {
    event.preventDefault();
    if (!confirmSlug.trim()) return;
    setErasing(true);
    setError(null);
    try {
      await apiClient.deleteCurrentOrganization(confirmSlug.trim().toLowerCase());
      logout();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Organization deletion failed.");
      setErasing(false);
    }
  };

  const assignableRoles: OrganizationRole[] =
    role === "owner"
      ? ["viewer", "member", "approver", "admin", "owner"]
      : ["viewer", "member", "approver", "admin"];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Organization Settings &amp; Privacy</h1>
        <p className="text-sm text-slate-500 mt-1">
          Manage organization identity, RBAC memberships, data retention controls, and content-free
          audit logs.
        </p>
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

      <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
        <h2 className="text-base font-semibold text-slate-900">Organization Profile</h2>
        <form onSubmit={(e) => void handleRenameOrg(e)} className="flex flex-wrap gap-3 items-end">
          <div className="flex-1 min-w-[220px]">
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Organization Name
            </label>
            <input
              type="text"
              disabled={!isAdminOrOwner}
              value={orgNameInput}
              onChange={(e) => setOrgNameInput(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm disabled:bg-slate-50"
            />
          </div>
          <div className="min-w-[160px]">
            <label className="block text-xs font-medium text-slate-600 mb-1">Slug</label>
            <input
              type="text"
              disabled
              dir="ltr"
              value={org?.slug ?? session?.organization.slug ?? ""}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-500"
            />
          </div>
          {isAdminOrOwner && (
            <button
              type="submit"
              disabled={savingOrg}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 text-white text-sm font-medium"
            >
              <Save className="h-4 w-4" />
              <span>{savingOrg ? "Saving..." : "Save"}</span>
            </button>
          )}
        </form>
      </section>

      {canReadMembers && (
        <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-5">
          <h2 className="text-base font-semibold text-slate-900">Members ({members.length})</h2>

          {isAdminOrOwner && (
            <form
              onSubmit={(e) => void handleAddMember(e)}
              className="grid grid-cols-1 md:grid-cols-5 gap-3 bg-slate-50 p-4 rounded-lg border border-slate-200"
            >
              <input
                type="email"
                required
                dir="ltr"
                value={memberEmail}
                onChange={(e) => setMemberEmail(e.target.value)}
                placeholder="user@company.example"
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
              />
              <input
                type="text"
                required
                value={memberName}
                onChange={(e) => setMemberName(e.target.value)}
                placeholder="Full Name"
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
              />
              <input
                type="password"
                minLength={8}
                dir="ltr"
                value={memberPassword}
                onChange={(e) => setMemberPassword(e.target.value)}
                placeholder="Initial password"
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
              />
              <select
                value={memberRole}
                onChange={(e) => setMemberRole(e.target.value as OrganizationRole)}
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
              >
                {assignableRoles.map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
              <button
                type="submit"
                disabled={addingMember}
                className="inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 text-white text-sm font-medium"
              >
                <UserPlus className="h-4 w-4" />
                <span>Add Member</span>
              </button>
            </form>
          )}

          <div className="divide-y divide-slate-100">
            {members.map((member) => (
              <div
                key={member.membership_id}
                className="py-3 flex flex-wrap items-center justify-between gap-2"
              >
                <div>
                  <p className="text-sm font-medium text-slate-900">{member.full_name}</p>
                  <p className="text-xs text-slate-500" dir="ltr">
                    {member.email}
                  </p>
                </div>
                <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold uppercase bg-slate-100 text-slate-700">
                  {member.role}
                </span>
              </div>
            ))}
          </div>
        </section>
      )}

      {retention && (
        <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <DatabaseZap className="h-4 w-4 text-indigo-600" />
              <h2 className="text-base font-semibold text-slate-900">Data Retention &amp; Privacy</h2>
            </div>
            {isAdminOrOwner && (
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={purging}
                  onClick={() => void handleRetentionPurge(true)}
                  className="px-3 py-1.5 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-xs font-medium text-slate-700 disabled:opacity-50"
                >
                  Dry-Run Purge
                </button>
                <button
                  type="button"
                  disabled={purging}
                  onClick={() => void handleRetentionPurge(false)}
                  className="px-3 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-700 text-white text-xs font-medium disabled:opacity-50"
                >
                  Purge Expired Data
                </button>
              </div>
            )}
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-slate-500">Conversations</p>
              <p className="font-bold text-slate-900 mt-1">{retention.conversations_days} days</p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-slate-500">Workflow Runs</p>
              <p className="font-bold text-slate-900 mt-1">{retention.workflow_runs_days} days</p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-slate-500">Ingestion Jobs</p>
              <p className="font-bold text-slate-900 mt-1">{retention.ingestion_jobs_days} days</p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <p className="text-slate-500">Audit Logs</p>
              <p className="font-bold text-slate-900 mt-1">{retention.audit_logs_days} days</p>
            </div>
          </div>

          {lastPurge && (
            <div className="rounded-lg bg-slate-50 border border-slate-200 p-3 text-xs text-slate-700">
              {lastPurge.dry_run ? "Dry-run counts" : "Purged counts"}: {lastPurge.conversations_purged}{" "}
              conversations, {lastPurge.workflow_runs_purged} workflows, {lastPurge.ingestion_jobs_purged}{" "}
              jobs, {lastPurge.audit_logs_purged} audit logs.
            </div>
          )}
        </section>
      )}

      {isAdminOrOwner && (
        <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
          <div className="flex items-center gap-2">
            <Shield className="h-4 w-4 text-indigo-600" />
            <h2 className="text-base font-semibold text-slate-900">Recent Audit Logs</h2>
          </div>

          {auditLogs.length === 0 ? (
            <p className="text-sm text-slate-500">No audit events recorded yet.</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-start">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-500 uppercase">
                  <tr>
                    <th className="px-3 py-2 text-start">Action</th>
                    <th className="px-3 py-2 text-start">Resource</th>
                    <th className="px-3 py-2 text-start">Timestamp</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {auditLogs.map((log) => (
                    <tr key={log.id}>
                      <td className="px-3 py-2 font-mono text-slate-800" dir="ltr">
                        {log.action}
                      </td>
                      <td className="px-3 py-2 text-slate-600" dir="ltr">
                        {log.resource_type}
                      </td>
                      <td className="px-3 py-2 text-slate-500" dir="ltr">
                        {new Date(log.created_at).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      <section className="bg-white rounded-xl border border-rose-200 p-6 space-y-4">
        <div className="flex items-center gap-2 text-rose-700">
          <AlertTriangle className="h-4 w-4" />
          <h2 className="text-base font-semibold">Privacy Erasure (Irreversible)</h2>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-rose-100 pb-4">
          <div className="text-xs text-slate-600">
            <p className="font-semibold text-slate-800">Delete My Account</p>
            <p>
              Permanently erases your user account, memberships, and private conversations (blocked
              if you are the sole active owner of an organization).
            </p>
          </div>
          <button
            type="button"
            disabled={erasing}
            onClick={() => void handleDeleteUser()}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-rose-600 hover:bg-rose-700 disabled:opacity-50 text-white text-xs font-medium"
          >
            <Trash2 className="h-3.5 w-3.5" />
            <span>Delete Account</span>
          </button>
        </div>

        {isOwner && (
          <form
            onSubmit={(e) => void handleDeleteOrg(e)}
            className="flex flex-wrap items-end justify-between gap-3"
          >
            <div className="flex-1 min-w-[220px] space-y-1">
              <p className="text-xs font-semibold text-slate-800">
                Delete Organization &amp; All Derived Data
              </p>
              <p className="text-xs text-slate-500">
                Type <code className="font-mono text-rose-700">{org?.slug ?? session?.organization.slug}</code>{" "}
                to confirm permanent erasure of all documents, binaries, vectors, and workflows.
              </p>
              <input
                type="text"
                dir="ltr"
                value={confirmSlug}
                onChange={(e) => setConfirmSlug(e.target.value)}
                placeholder="Confirm organization slug"
                className="w-full max-w-xs rounded-lg border border-rose-300 px-3 py-1.5 text-xs"
              />
            </div>
            <button
              type="submit"
              disabled={erasing || !confirmSlug.trim()}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-rose-700 hover:bg-rose-800 disabled:opacity-50 text-white text-xs font-medium"
            >
              <Trash2 className="h-3.5 w-3.5" />
              <span>Erase Organization</span>
            </button>
          </form>
        )}
      </section>
    </div>
  );
}
