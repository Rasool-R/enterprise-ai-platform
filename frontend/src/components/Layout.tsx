import {
  CheckSquare,
  FileSearch2,
  FileText,
  GitBranch,
  Languages,
  LayoutDashboard,
  LogOut,
  MessageSquareText,
  Settings,
  ShieldCheck,
} from "lucide-react";
import { Link, Outlet, useLocation } from "react-router-dom";

import { useAuth } from "../context/AuthContext";
import { useDirection } from "../context/DirectionContext";

export function Layout() {
  const { session, logout } = useAuth();
  const { direction, toggleDirection } = useDirection();
  const location = useLocation();
  const role = session?.organization.role;

  const navItems = [
    { to: "/", label: "Dashboard", icon: LayoutDashboard },
    { to: "/documents", label: "Documents", icon: FileText },
    { to: "/chat", label: "Knowledge Chat", icon: MessageSquareText },
    { to: "/analysis", label: "Analysis", icon: FileSearch2 },
    { to: "/workflows", label: "Workflows", icon: GitBranch },
    ...(role !== "viewer" ? [{ to: "/approvals", label: "Approvals", icon: CheckSquare }] : []),
    { to: "/settings", label: "Settings", icon: Settings },
  ];

  return (
    <div className="min-h-screen flex flex-col md:flex-row bg-slate-50">
      <aside className="w-full md:w-64 bg-slate-900 text-slate-100 flex flex-col">
        <div className="p-5 border-b border-slate-800 flex items-center gap-2.5">
          <ShieldCheck className="h-6 w-6 text-indigo-400 shrink-0" />
          <div className="min-w-0">
            <p className="font-semibold text-sm truncate">Enterprise AI Platform</p>
            <p className="text-xs text-slate-400 truncate">
              {session?.organization.name ?? "Tenant Workspace"}
            </p>
          </div>
        </div>

        <nav className="flex-1 p-3 space-y-1">
          {navItems.map(({ to, label, icon: Icon }) => {
            const active = location.pathname === to;
            return (
              <Link
                key={to}
                to={to}
                className={`flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors ${
                  active
                    ? "bg-indigo-600 text-white"
                    : "text-slate-300 hover:bg-slate-800 hover:text-white"
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{label}</span>
              </Link>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-800 space-y-3">
          <div className="text-xs text-slate-300 space-y-0.5">
            <p className="font-medium truncate">{session?.user.full_name}</p>
            <p className="text-slate-400 truncate">{session?.user.email}</p>
            <span className="inline-block mt-1 px-2 py-0.5 rounded bg-slate-800 text-indigo-300 uppercase tracking-wide text-[10px] font-semibold">
              {role}
            </span>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={toggleDirection}
              className="flex-1 flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-md bg-slate-800 hover:bg-slate-700 text-xs text-slate-200"
              title="Toggle LTR / RTL layout"
            >
              <Languages className="h-3.5 w-3.5" />
              <span>{direction.toUpperCase()}</span>
            </button>
            <button
              type="button"
              onClick={logout}
              className="flex-1 flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-md bg-slate-800 hover:bg-rose-700 text-xs text-slate-200"
            >
              <LogOut className="h-3.5 w-3.5" />
              <span>Sign out</span>
            </button>
          </div>
        </div>
      </aside>

      <main className="flex-1 p-6 md:p-8 max-w-6xl w-full mx-auto">
        <Outlet />
      </main>
    </div>
  );
}
