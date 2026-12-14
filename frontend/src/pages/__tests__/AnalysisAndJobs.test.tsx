import "@testing-library/jest-dom/vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { apiClient, saveStoredSession } from "../../api/client";
import { AuthProvider } from "../../context/AuthContext";
import { AnalysisPage } from "../AnalysisPage";
import { DocumentsPage } from "../DocumentsPage";

function setOwnerSession() {
  saveStoredSession({
    accessToken: "test-access-token",
    refreshToken: "test-refresh-token",
    user: { id: "u-owner", email: "owner@acme.example", full_name: "Owner User" },
    organization: { id: "org-1", name: "Acme Corp", slug: "acme", role: "owner" },
  });
}

describe("AnalysisPage and async DocumentsPage jobs", () => {
  beforeEach(() => {
    window.localStorage.clear();
    vi.restoreAllMocks();
  });

  it("renders Gregorian and Shamsi contract expiry report and proposal comparison matrix", async () => {
    const readyDocs = [
      {
        id: "doc-1",
        organization_id: "org-1",
        uploaded_by_user_id: "u-owner",
        filename: "proposal_alpha.txt",
        content_type: "text/plain",
        document_type: "txt" as const,
        size_bytes: 512,
        content_sha256: "1".repeat(64),
        status: "ready" as const,
        current_stage: "completed" as const,
        stage_statuses: {},
        doc_metadata: {},
        error_message: null,
        created_at: "2026-12-10T00:00:00Z",
        updated_at: "2026-12-10T00:00:00Z",
      },
      {
        id: "doc-2",
        organization_id: "org-1",
        uploaded_by_user_id: "u-owner",
        filename: "proposal_beta.txt",
        content_type: "text/plain",
        document_type: "txt" as const,
        size_bytes: 620,
        content_sha256: "2".repeat(64),
        status: "ready" as const,
        current_stage: "completed" as const,
        stage_statuses: {},
        doc_metadata: {},
        error_message: null,
        created_at: "2026-12-10T00:00:00Z",
        updated_at: "2026-12-10T00:00:00Z",
      },
    ];

    vi.spyOn(apiClient, "listDocuments").mockResolvedValue(readyDocs);
    vi.spyOn(apiClient, "analyzeExpiringContracts").mockResolvedValue({
      reference_date: "2026-12-11",
      window_days: 90,
      total_documents_scanned: 2,
      expiring_count: 1,
      expired_count: 0,
      active_outside_window_count: 0,
      undetermined_count: 1,
      contracts: [
        {
          document_id: "doc-fa",
          filename: "pars_contract_fa.txt",
          status: "expiring_within_window",
          extraction_method: "deterministic",
          contract_reference: "PRS-405",
          expiry_date_gregorian: "2027-03-20",
          expiry_date_shamsi: "1405/12/29",
          source_calendar: "shamsi",
          raw_date_text: "1405/12/29",
          days_until_expiry: 99,
          renewal_notice_days: 30,
          owner_email: "ops@acme.example",
          evidence: {
            citation_index: 1,
            document_id: "doc-fa",
            filename: "pars_contract_fa.txt",
            chunk_id: "ch-1",
            chunk_index: 0,
            page_number: 1,
            section_title: "ماده ۱",
            char_start: 0,
            char_end: 55,
            score: null,
            excerpt: "قرارداد شرکت پارس در تاریخ 1405/12/29 منقضی می‌شود.",
          },
          notes: null,
        },
      ],
      prompt_id: null,
      prompt_version: null,
      usage: {
        embedding_tokens: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        total_tokens: 0,
        estimated_cost_usd: 0,
      },
      latency_ms: 8.4,
    });

    vi.spyOn(apiClient, "compareProposals").mockResolvedValue({
      criteria: ["Annual Pricing"],
      retrieval_mode: "hybrid",
      reranked: true,
      documents: [
        {
          document_id: "doc-1",
          filename: "proposal_alpha.txt",
          grounded_criteria_count: 1,
          insufficient_evidence_count: 0,
          assessments: [],
        },
        {
          document_id: "doc-2",
          filename: "proposal_beta.txt",
          grounded_criteria_count: 1,
          insufficient_evidence_count: 0,
          assessments: [],
        },
      ],
      criteria_matrix: [
        {
          criterion: "Annual Pricing",
          entries: [
            {
              document_id: "doc-1",
              filename: "proposal_alpha.txt",
              criterion: "Annual Pricing",
              assessment: "Vendor Alpha quotes 45,000 USD annually [1].",
              key_value: "45,000 USD",
              grounded: true,
              insufficient_evidence: false,
              citations: [
                {
                  citation_index: 1,
                  document_id: "doc-1",
                  filename: "proposal_alpha.txt",
                  chunk_id: "ch-a",
                  chunk_index: 0,
                  page_number: 1,
                  section_title: "Pricing",
                  char_start: 0,
                  char_end: 40,
                  score: 0.91,
                  excerpt: "Annual cloud hosting fee is 45,000 USD.",
                },
              ],
            },
            {
              document_id: "doc-2",
              filename: "proposal_beta.txt",
              criterion: "Annual Pricing",
              assessment: "Vendor Beta quotes 38,000 USD annually [1].",
              key_value: "38,000 USD",
              grounded: true,
              insufficient_evidence: false,
              citations: [],
            },
          ],
        },
      ],
      prompt_id: "proposal_comparison",
      prompt_version: "1.0.0",
      usage: {
        embedding_tokens: 6,
        prompt_tokens: 100,
        completion_tokens: 40,
        total_tokens: 146,
        estimated_cost_usd: 0.00004,
      },
      latency_ms: 21.5,
    });

    const user = userEvent.setup();
    render(<AnalysisPage />);

    // 1. Run Contract Expiry scan.
    await user.click(screen.getByRole("button", { name: /scan contracts/i }));
    expect(await screen.findByText("1405/12/29")).toBeInTheDocument();
    expect(screen.getByText("2027-03-20")).toBeInTheDocument();
    expect(screen.getByText(/قرارداد شرکت پارس/i)).toBeInTheDocument();

    // 2. Switch to Proposal Comparison tab, select 2 docs, and compare.
    await user.click(screen.getByRole("button", { name: /proposal comparison/i }));
    await user.click(await screen.findByRole("button", { name: "proposal_alpha.txt" }));
    await user.click(screen.getByRole("button", { name: "proposal_beta.txt" }));
    await user.click(screen.getByRole("button", { name: /compare proposals/i }));

    expect(await screen.findByText("45,000 USD")).toBeInTheDocument();
    expect(screen.getByText("38,000 USD")).toBeInTheDocument();
  });

  it("enqueues asynchronous Celery ingestion job and renders job badge in DocumentsPage", async () => {
    setOwnerSession();
    vi.spyOn(apiClient, "listDocuments").mockResolvedValue([
      {
        id: "doc-async",
        organization_id: "org-1",
        uploaded_by_user_id: "u-owner",
        filename: "handbook.docx",
        content_type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        document_type: "docx",
        size_bytes: 4096,
        content_sha256: "3".repeat(64),
        status: "uploaded",
        current_stage: "upload",
        stage_statuses: {},
        doc_metadata: {},
        error_message: null,
        created_at: "2026-12-10T00:00:00Z",
        updated_at: "2026-12-10T00:00:00Z",
      },
    ]);
    vi.spyOn(apiClient, "listJobs").mockResolvedValue([]);
    const enqueueSpy = vi.spyOn(apiClient, "enqueueDocumentIngestion").mockResolvedValue({
      id: "job-1",
      organization_id: "org-1",
      document_id: "doc-async",
      requested_by_user_id: "u-owner",
      celery_task_id: "job-1",
      status: "queued",
      attempt_count: 0,
      max_retries: 3,
      started_at: null,
      completed_at: null,
      error_code: null,
      error_message: null,
      result_summary: {},
      created_at: "2026-12-10T00:01:00Z",
      updated_at: "2026-12-10T00:01:00Z",
    });

    const user = userEvent.setup();
    render(
      <AuthProvider>
        <DocumentsPage />
      </AuthProvider>,
    );

    expect(await screen.findByText("handbook.docx")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /queue async/i }));

    await waitFor(() => {
      expect(enqueueSpy).toHaveBeenCalledWith("doc-async");
    });
    expect(await screen.findByText("queued")).toBeInTheDocument();
  });
});
