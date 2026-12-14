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

function setMockSession(role: StoredSession["organization"]["role"], userId = "u-1") {
  saveStoredSession({
    accessToken: "test-access-token",
    refreshToken: "test-refresh-token",
    user: { id: userId, email: "user@acme.example", full_name: "Test User" },
    organization: { id: "org-1", name: "Acme Corp", slug: "acme", role },
  });
}

describe("Frontend console pages", () => {
  beforeEach(() => {
    window.localStorage.clear();
    document.documentElement.dir = "ltr";
    vi.restoreAllMocks();
  });

  it("streams grounded citations, rewritten query, and source excerpt in ChatPage", async () => {
    vi.spyOn(apiClient, "listDocuments").mockResolvedValue([]);
    vi.spyOn(apiClient, "listConversations").mockResolvedValue([]);
    vi.spyOn(apiClient, "streamRagQuery").mockImplementation(async (_payload, callbacks) => {
      callbacks?.onStatus?.("streaming");
      callbacks?.onDelta?.("Full-time staff receive 20 days of annual leave [1].");
      return {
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
        retrieval_mode: "hybrid",
        reranked: true,
        conversation_id: null,
        rewritten_query: "Annual leave days for full-time staff",
        prompt_id: "rag_grounded_qa",
        prompt_version: "1.0.0",
        context_tokens_used: 95,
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
      };
    });

    const user = userEvent.setup();
    render(<ChatPage />);

    await user.type(screen.getByLabelText(/ask a question/i), "How many annual leave days?");
    await user.click(screen.getByRole("button", { name: /ask knowledge base/i }));

    expect(
      await screen.findByText(/Full-time staff receive 20 days of annual leave/i),
    ).toBeInTheDocument();
    expect(screen.getByText("Grounded Answer")).toBeInTheDocument();
    expect(screen.getByText(/rag_grounded_qa@1\.0\.0/i)).toBeInTheDocument();
    expect(screen.getByText(/Rewritten search: Annual leave days/i)).toBeInTheDocument();
    expect(
      screen.getByText("Full-time employees receive 20 days of paid annual leave."),
    ).toBeInTheDocument();
  });

  it("displays insufficient evidence warning when RAG returns ungrounded refusal", async () => {
    vi.spyOn(apiClient, "listDocuments").mockResolvedValue([]);
    vi.spyOn(apiClient, "listConversations").mockResolvedValue([]);
    vi.spyOn(apiClient, "streamRagQuery").mockResolvedValue({
      answer: "Insufficient evidence was found in the organization's indexed documents.",
      grounded: false,
      insufficient_evidence: true,
      citations: [],
      retrieved_chunks_count: 0,
      retrieval_mode: "hybrid",
      reranked: false,
      conversation_id: null,
      rewritten_query: null,
      prompt_id: "rag_grounded_qa",
      prompt_version: "1.0.0",
      context_tokens_used: 0,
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

  it("passes payload_hash on approve, disables expired requests, and lets requester cancel", async () => {
    const hashValue = "a".repeat(64);
    const pendingItem = {
      id: "apr-1",
      organization_id: "org-1",
      workflow_run_id: "wf-1",
      requested_by_user_id: "u-requester",
      decided_by_user_id: null,
      cancelled_by_user_id: null,
      tool_name: "create_compliance_ticket",
      risk_level: "high_impact" as const,
      tool_arguments: { title: "Renew SLA", priority: "high" },
      payload_hash: hashValue,
      rationale: "Contract expires soon.",
      status: "pending" as const,
      expires_at: "2026-12-20T10:00:00Z",
      is_expired: false,
      decision_comment: null,
      decided_at: null,
      cancelled_at: null,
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
        created_by_user_id: "u-requester",
        idempotency_key: null,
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
    const cancelSpy = vi.spyOn(apiClient, "cancelApprovalRequest").mockResolvedValue({
      approval: { ...pendingItem, status: "cancelled" },
      workflow_run: {
        id: "wf-1",
        organization_id: "org-1",
        created_by_user_id: "u-requester",
        idempotency_key: null,
        status: "cancelled",
        goal: "Renew SLA",
        max_steps: 5,
        current_step: 1,
        final_answer: "Cancelled.",
        error_message: null,
        steps: [],
        usage_summary: {},
        pending_approval: null,
        created_at: "2026-12-09T10:00:00Z",
        updated_at: "2026-12-09T10:01:00Z",
      },
    });

    setMockSession("approver", "u-approver");
    const user = userEvent.setup();
    const { unmount } = render(
      <AuthProvider>
        <ApprovalsPage />
      </AuthProvider>,
    );

    expect(await screen.findByText("create_compliance_ticket")).toBeInTheDocument();
    expect(screen.getByText(/SHA-256: aaaaaaaaaaaaaaaa/i)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /approve & execute/i }));

    await waitFor(() => {
      expect(approveSpy).toHaveBeenCalledWith("apr-1", undefined, hashValue);
    });
    unmount();

    // Requester (member role) cannot approve, but can cancel their own pending request.
    listSpy.mockResolvedValue([pendingItem]);
    setMockSession("member", "u-requester");
    const { unmount: unmountMember } = render(
      <AuthProvider>
        <ApprovalsPage />
      </AuthProvider>,
    );

    expect(await screen.findByText(/must authorize or reject this request/i)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /approve & execute/i })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /cancel request/i }));
    await waitFor(() => {
      expect(cancelSpy).toHaveBeenCalledWith("apr-1", undefined);
    });
    unmountMember();

    // Expired request disables Approve button even for an approver.
    listSpy.mockResolvedValue([{ ...pendingItem, is_expired: true }]);
    setMockSession("approver", "u-approver");
    render(
      <AuthProvider>
        <ApprovalsPage />
      </AuthProvider>,
    );
    const approveBtn = await screen.findByRole("button", { name: /approve & execute/i });
    expect(approveBtn).toBeDisabled();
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
