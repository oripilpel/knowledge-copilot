"use client";

import { Fragment, useCallback, useEffect, useRef, useState } from "react";
import { RequestError, api } from "./api";
import { dateTime, duration, money, percent } from "./format";
import type { EvalResult, EvalRun, EvalSummary } from "./types";

const METRICS: { key: keyof EvalSummary; label: string; help: string }[] = [
  { key: "accuracy", label: "Accuracy", help: "Answerable questions whose answer matches the expected one." },
  { key: "groundedness", label: "Groundedness", help: "Answers in which every claim is supported by a cited passage." },
  { key: "retrieval_hit_rate", label: "Source found", help: "Questions where the agent retrieved the document that holds the answer." },
  { key: "citation_validity", label: "Valid citations", help: "Answers with no citation to a passage the agent never retrieved." },
  { key: "abstention_accuracy", label: "Correct refusals", help: "Unanswerable questions where the agent said it could not find the answer." },
];

interface Props {
  active: boolean;
  hasDocuments: boolean;
}

export function EvalsView({ active, hasDocuments }: Props) {
  const [runs, setRuns] = useState<EvalRun[] | null>(null);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [detail, setDetail] = useState<EvalRun | null>(null);
  const [expanded, setExpanded] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Polling and clicks can overlap; only the newest refresh may update the view.
  const latestRefresh = useRef(0);
  const refresh = useCallback((id: number | null): Promise<void> => {
    const ticket = ++latestRefresh.current;
    const current = (): boolean => ticket === latestRefresh.current;
    return api
      .evalRuns()
      .then((list) => {
        if (!current()) return null;
        setRuns(list);
        const target = id ?? list[0]?.id ?? null;
        if (target === null) return null;
        setSelectedId(target);
        return api.evalRun(target);
      })
      .then((run) => {
        if (!current()) return;
        if (run) setDetail(run);
        setError(null);
      })
      .catch((e: unknown) => {
        if (current()) setError(e instanceof RequestError ? e.message : "Could not load the eval runs.");
      });
  }, []);

  useEffect(() => {
    if (active) void refresh(selectedId);
    // Reload when the tab is opened; selection changes are handled by select().
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, refresh]);

  const running = runs?.some((r) => r.status === "running") ?? false;
  useEffect(() => {
    if (!active || !running) return;
    const timer = window.setInterval(() => void refresh(selectedId), 1500);
    return () => window.clearInterval(timer);
  }, [active, running, refresh, selectedId]);

  async function start(): Promise<void> {
    setStarting(true);
    try {
      const run = await api.startEvalRun();
      setExpanded(null);
      await refresh(run.id);
    } catch (e) {
      setError(e instanceof RequestError ? e.message : "Could not start the eval run.");
    } finally {
      setStarting(false);
    }
  }

  function select(id: number): void {
    setExpanded(null);
    setDetail(null);
    setSelectedId(id);
    void refresh(id);
  }

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h2>Evals</h2>
          <p className="muted">
            A fixed set of questions with known answers, including some the documents cannot answer. Run it after
            changing a prompt, a tool or the documents to see whether answers got better or worse.
          </p>
        </div>
        <div className="actions">
          <button type="button" className="button" disabled={starting || running || !hasDocuments} onClick={() => void start()}>
            {running ? "Eval run in progress" : "Run evals"}
          </button>
        </div>
      </div>

      {!hasDocuments && <p className="empty">Load the sample documents on the Documents tab before running evals.</p>}
      {error && (
        <p className="flag" role="alert">
          {error}
        </p>
      )}

      {runs && runs.length === 0 && hasDocuments && (
        <p className="empty">No eval runs yet. Run evals to score the copilot against the question set.</p>
      )}

      {runs && runs.length > 0 && (
        <div className="evals">
          <section aria-label="Eval run history" className="history">
            <h3>Runs</h3>
            <ol className="run-list">
              {runs.map((run) => (
                <li key={run.id}>
                  <button type="button" aria-current={run.id === selectedId || undefined} onClick={() => select(run.id)}>
                    <span className="run-title">
                      Run {run.id}
                      <span className="run-when">{dateTime(run.created_at)}</span>
                    </span>
                    <span className="meter" aria-hidden="true">
                      <span style={{ width: percent(run.summary.pass_rate) }} />
                    </span>
                    <span className="run-score">
                      {run.status === "running"
                        ? `${run.summary.completed} of ${run.summary.total}`
                        : run.status === "failed"
                          ? "Failed"
                          : `${percent(run.summary.pass_rate)} passed`}
                    </span>
                  </button>
                </li>
              ))}
            </ol>
          </section>

          {detail && detail.id === selectedId ? <RunReport run={detail} expanded={expanded} onExpand={setExpanded} /> : <p className="muted">Loading run</p>}
        </div>
      )}
    </div>
  );
}

function RunReport({ run, expanded, onExpand }: { run: EvalRun; expanded: string | null; onExpand: (id: string | null) => void }) {
  const s = run.summary;
  const results = run.results ?? [];
  return (
    <section className="report" aria-label={`Eval run ${run.id}`}>
      <div className="headline">
        <p className="headline-figure">
          {s.passed} of {s.completed}
        </p>
        <p className="headline-label">
          questions passed{run.status === "running" && `, ${s.total - s.completed} still running`}
        </p>
        <p className="muted">
          Model {run.model}, judged by {run.judge}. A question passes when the answer is correct, supported by its
          citations and free of invalid citations.
        </p>
        {run.status === "failed" && (
          <p className="flag" role="alert">
            This run stopped early. {run.error}
          </p>
        )}
      </div>

      <dl className="scorecard">
        {METRICS.map((metric) => (
          <div key={metric.key} title={metric.help}>
            <dt>{metric.label}</dt>
            <dd>
              <span className="meter" aria-hidden="true">
                <span style={{ width: percent(s[metric.key]) }} />
              </span>
              {percent(s[metric.key])}
            </dd>
            <p className="metric-help">{metric.help}</p>
          </div>
        ))}
      </dl>

      <dl className="run-stats">
        <div>
          <dt>Average time</dt>
          <dd>{duration(s.avg_latency_ms)}</dd>
        </div>
        <div>
          <dt>Slowest 5%</dt>
          <dd>{duration(s.p95_latency_ms)}</dd>
        </div>
        <div>
          <dt>Agent cost (judge not counted)</dt>
          <dd>{money(s.total_cost_usd)}</dd>
        </div>
        {s.judge_failures > 0 && (
          <div>
            <dt>Not graded (judge failed)</dt>
            <dd>{s.judge_failures}</dd>
          </div>
        )}
      </dl>

      <table className="table cases">
        <thead>
          <tr>
            <th scope="col">Result</th>
            <th scope="col">Question</th>
            <th scope="col">Answer</th>
            <th scope="col">Grounded</th>
            <th scope="col">Source found</th>
            <th scope="col" className="num">
              Time
            </th>
          </tr>
        </thead>
        <tbody>
          {results.map((r) => (
            <Fragment key={r.case_id}>
              <tr className="case" data-open={expanded === r.case_id || undefined}>
                <td>
                  <span className={r.passed ? "verdict verdict-pass" : "verdict verdict-fail"}>{r.passed ? "Pass" : "Fail"}</span>
                </td>
                <th scope="row">
                  <button
                    type="button"
                    className="case-toggle"
                    aria-expanded={expanded === r.case_id}
                    onClick={() => onExpand(expanded === r.case_id ? null : r.case_id)}
                  >
                    {r.question}
                  </button>
                </th>
                <td>{answerLabel(r)}</td>
                <td>{yesNo(r.grounded)}</td>
                <td>{r.retrieval_hit === null ? "Not applicable" : yesNo(r.retrieval_hit)}</td>
                <td className="num">{duration(r.latency_ms)}</td>
              </tr>
              {expanded === r.case_id && (
                <tr className="case-detail">
                  <td colSpan={6}>
                    <dl>
                      <dt>Answer</dt>
                      <dd>{r.answer || "No answer was produced."}</dd>
                      <dt>Expected</dt>
                      <dd>{r.expected_answer}</dd>
                      {r.judge_reasoning && (
                        <>
                          <dt>Judge</dt>
                          <dd>{r.judge_reasoning}</dd>
                        </>
                      )}
                      {!r.citation_valid && !r.error && (
                        <>
                          <dt>Citations</dt>
                          <dd>The answer cites a passage the agent never retrieved.</dd>
                        </>
                      )}
                      {r.error && (
                        <>
                          <dt>Error</dt>
                          <dd>{r.error}</dd>
                        </>
                      )}
                    </dl>
                  </td>
                </tr>
              )}
            </Fragment>
          ))}
        </tbody>
      </table>
    </section>
  );
}

const yesNo = (value: boolean): string => (value ? "Yes" : "No");

function answerLabel(r: EvalResult): string {
  if (r.judge_failed) return "Not graded: the judge failed";
  if (r.error) return "Error";
  if (!r.answerable) return r.abstained ? "Declined, as expected" : "Answered, should have declined";
  // An answer can be correct and still report a gap for a part the documents leave open.
  if (r.abstained && r.correctness !== "correct") return "Declined, should have answered";
  return r.correctness === "correct" ? "Correct" : r.correctness === "partial" ? "Partly correct" : "Incorrect";
}
