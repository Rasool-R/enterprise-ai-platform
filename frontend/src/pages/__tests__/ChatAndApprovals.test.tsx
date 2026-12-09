import "@testing-library/jest-dom/vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { apiClient, saveStoredSession, type StoredSession } from "../../api/client";
import { AuthProvider } from "../../context/AuthContext";
import { DirectionProvider } from "../../context/DirectionContext";
import { ApprovalsPage } from "../ApprovalsPage";
import { AuthPage } from "../AuthPage";
import { ChatPage } from "../ChatPage";

function setMockSession(role: StoredSession["organization"]["role"]) {
  saveStoredSession({
    accessToken: "test-access-token",
    refreshToken: "test-refresh-token",
    user: { id: "u-1", email: "user@acme.example", full_name: "Test User" },
    organization: { id: "org-1", name: "Acme Corp", slug: "acme", role },
  });
}

describe("Frontend console pages", () => {
  beforeEach(() => {
    window.localStorage.clear();
    document.documentElement.dir = "ltr";
    vi.restoreAllMocks();
  });

  it("renders grounded citations and source viewer excerpt in ChatPage", async () => {
    vi.spyOn(apiClient, "listDocuments").mockResolvedValue([]);
    vi.spyOn(apiClient, "queryRag").mockResolvedValue({
      answer: "Full-time staff receive 20 days of annual leave [1].",
      grounded: true,
      insufficient_evidence: false,
      citations: [
        {
          citation_index: 1,
          document_id: "doc-1",
          filename: "hr_policy.pdf",
          chunk_id: "chunk-1",
          chunk_index: 0,
          page_number: 2,
          section_title: "Section 1: Annual Leave",
          char_start: 0,
          char_end: 58,
          score: 0.94,
          excerpt: "Full-time employees receive 20 days of paid annual leave.",
        },
      ],
      retrieved_chunks_count: 1,
      model: "gpt-4o-mini",
      embedding_model: "text-embedding-3-small",
      usage: {
        embedding_tokens: 12,
        prompt_tokens: 120,
        completion_tokens: 18,
        total_tokens: 150,
        estimated_cost_usd: 0.00003,
      },
      latency_ms: 42.5,
    });

    const user = userEvent.setup();
    render(<ChatPage />);

    await user.type(screen.getByLabelText(/ask a question/i), "How many annual leave days?");
    await user.click(screen.getByRole("button", { name: /ask knowledge base/i }));

    expect(
      await screen.findByText(/Full-time staff receive 20 days of annual leave/i),
    ).toBeInTheDocument();
    expect(screen.getByText("Grounded Answer")).toBeInTheDocument();
    expect(
      screen.getByText("Full-time employees receive 20 days of paid annual leave."),
    ).toBeInTheDocument();
  });

  it("displays insufficient evidence warning when RAG returns ungrounded refusal", async () => {
    vi.spyOn(apiClient, "listDocuments").mockResolvedValue([]);
    vi.spyOn(apiClient, "queryRag").mockResolvedValue({
      answer: "Insufficient evidence was found in the organization's indexed documents.",
      grounded: false,
      insufficient_evidence: true,
      citations: [],
      retrieved_chunks_count: 0,
      model: null,
      embedding_model: "text-embedding-3-small",
      usage: {
        embedding_tokens: 8,
        prompt_tokens: 0,
        completion_tokens: 0,
        total_tokens: 8,
        estimated_cost_usd: 0.000001,
      },
      latency_ms: 11.2,
    });

    const user = userEvent.setup();
    render(<ChatPage />);

    await user.type(screen.getByLabelText(/ask a question/i), "What is the CEO salary?");
    await user.click(screen.getByRole("button", { name: /ask knowledge base/i }));

    expect(await screen.findByText("Insufficient Evidence")).toBeInTheDocument();
  });

  it("allows approver to approve pending HITL request and hides action buttons from members", async () => {
    const pendingItem = {
      id: "apr-1",
      organization_id: "org-1",
      workflow_run_id: "wf-1",
      requested_by_user_id: "u-2",
      decided_by_user_id: null,
      tool_name: "create_compliance_ticket",
      risk_level: "high_impact" as const,
      tool_arguments: { title: "Renew SLA", priority: "high" },
      rationale: "Contract expires soon.",
      status: "pending" as const,
      decision_comment: null,
      decided_at: null,
      execution_result: null,
      created_at: "2026-12-09T10:00:00Z",
      updated_at: "2026-12-09T10:00:00Z",
    };

    const listSpy = vi.spyOn(apiClient, "listApprovals").mockResolvedValue([pendingItem]);
    const approveSpy = vi.spyOn(apiClient, "approveRequest").mockResolvedValue({
      approval: { ...pendingItem, status: "approved" },
      workflow_run: {
        id: "wf-1",
        organization_id: "org-1",
        created_by_user_id: "u-2",
        status: "completed",
        goal: "Renew SLA",
        max_steps: 5,
        current_step: 2,
        final_answer: "Ticket created.",
        error_message: null,
        steps: [],
        usage_summary: {},
        pending_approval: null,
        created_at: "2026-12-09T10:00:00Z",
        updated_at: "2026-12-09T10:01:00Z",
      },
    });

    setMockSession("approver");
    const user = userEvent.setup();
    const { unmount } = render(
      <AuthProvider>
        <ApprovalsPage />
      </AuthProvider>,
    );

    expect(await screen.findByText("create_compliance_ticket")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /approve & execute/i }));

    await waitFor(() => {
      expect(approveSpy).toHaveBeenCalledWith("apr-1", undefined);
    });
    unmount();

    // Member sees read-only notice without approve/reject controls.
    listSpy.mockResolvedValue([pendingItem]);
    setMockSession("member");
    render(
      <AuthProvider>
        <ApprovalsPage />
      </AuthProvider>,
    );

    expect(await screen.findByText(/must authorize or reject this request/i)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /approve & execute/i })).not.toBeInTheDocument();
  });

  it("toggles LTR and RTL document direction from AuthPage", async () => {
    const user = userEvent.setup();
    render(
      <DirectionProvider>
        <AuthProvider>
          <MemoryRouter>
            <AuthPage />
          </MemoryRouter>
        </AuthProvider>
      </DirectionProvider>,
    );

    expect(document.documentElement.dir).toBe("ltr");
    await user.click(screen.getByRole("button", { name: /ltr/i }));
    expect(document.documentElement.dir).toBe("rtl");
  });
});
