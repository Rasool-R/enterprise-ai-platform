import { Save, Shield, UserPlus } from "lucide-react";
import { useCallback, useEffect, useState, type FormEvent } from "react";

import { apiClient, ApiError } from "../api/client";
import { useAuth } from "../context/AuthContext";
import type {
  AuditLogResponse,
  MemberResponse,
  OrganizationResponse,
  OrganizationRole,
} from "../types/api";

export function SettingsPage() {
  const { session } = useAuth();
  const role = session?.organization.role;
  const isAdminOrOwner = role === "owner" || role === "admin";
  const canReadMembers = role !== "viewer";

  const [org, setOrg] = useState<OrganizationResponse | null>(null);
  const [orgNameInput, setOrgNameInput] = useState("");
  const [members, setMembers] = useState<MemberResponse[]>([]);
  const [auditLogs, setAuditLogs] = useState<AuditLogResponse[]>([]);

  const [memberEmail, setMemberEmail] = useState("");
  const [memberName, setMemberName] = useState("");
  const [memberPassword, setMemberPassword] = useState("");
  const [memberRole, setMemberRole] = useState<OrganizationRole>("member");

  const [savingOrg, setSavingOrg] = useState(false);
  const [addingMember, setAddingMember] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setError(null);
    try {
      const orgData = await apiClient.getCurrentOrganization();
      setOrg(orgData);
      setOrgNameInput(orgData.name);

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

  const assignableRoles: OrganizationRole[] =
    role === "owner"
      ? ["viewer", "member", "approver", "admin", "owner"]
      : ["viewer", "member", "approver", "admin"];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Organization Settings &amp; Access</h1>
        <p className="text-sm text-slate-500 mt-1">
          Manage organization identity, RBAC memberships, and content-free security audit logs.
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
    </div>
  );
}
