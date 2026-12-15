#!/usr/bin/env node
/**
 * Load test: fill a running backend with synthetic documents, then check that
 * answers still come from the right document and how long things take.
 *
 *   node scripts/load-test.mjs --url http://localhost:3000 --docs 5000 --questions 200 --users 1,5,20,50
 *
 * Each document is an office guide with facts that exist nowhere else, so every
 * question has exactly one correct source among all the look-alike documents.
 * Works against either backend. With LLM_MODE=mock it measures retrieval and the
 * pipeline; with the real model it also measures answer quality and cost.
 */

const args = Object.fromEntries(
  process.argv.slice(2).reduce((pairs, arg, i, all) => (arg.startsWith("--") ? [...pairs, [arg.slice(2), all[i + 1]]] : pairs), []),
);
const BASE = (args.url ?? "http://localhost:3000").replace(/\/$/, "");
const DOCS = Number(args.docs ?? 1000);
const QUESTIONS = Number(args.questions ?? 100);
const UPLOAD_CONCURRENCY = Number(args.concurrency ?? 8);

// A small deterministic generator, so every run creates the same documents.
function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}
const pick = (rand, list) => list[Math.floor(rand() * list.length)];

const CITIES = ["Haifa", "Porto", "Leeds", "Turku", "Graz", "Nantes", "Gdansk", "Bergen", "Malmo", "Brno", "Cork", "Bilbao"];
const DISTRICTS = ["Harbour", "Old Town", "Riverside", "North Park", "Market Hall", "Station", "Hillside", "Lakefront"];
const DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"];
const CATERERS = ["Olive & Thyme", "Green Fork", "Saffron Table", "Daily Bread Co", "Copper Pot", "Lemon Grove"];
const WORDS = ["amber", "birch", "cobalt", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kestrel", "lagoon"];

export function makeOffice(index) {
  const rand = rng(index * 7919 + 13);
  const id = String(index).padStart(4, "0");
  return {
    id,
    name: `office-guide-${id}.md`,
    label: `Office ${id}`,
    city: pick(rand, CITIES),
    district: pick(rand, DISTRICTS),
    wifi: `${pick(rand, WORDS)}-${pick(rand, WORDS)}-${1000 + Math.floor(rand() * 9000)}`,
    desks: 20 + Math.floor(rand() * 380),
    parking: 5 + Math.floor(rand() * 120),
    lunchDay: pick(rand, DAYS),
    caterer: pick(rand, CATERERS),
    lunchBudget: 8 + Math.floor(rand() * 20),
    extension: 2000 + Math.floor(rand() * 7000),
    quietFloor: 1 + Math.floor(rand() * 12),
    opens: `${6 + Math.floor(rand() * 3)}:${pick(rand, ["00", "15", "30", "45"])}`,
  };
}

export function officeDocument(o) {
  return `# ${o.label} Guide

## Location and access
${o.label} is in the ${o.district} district of ${o.city}. The building opens at ${o.opens} on working days and closes at 20:00. Employees enter with their badge; a lost badge is replaced at the front desk, extension ${o.extension}. Visitors must be registered one working day in advance and are escorted at all times.

## Desks and quiet space
${o.label} has ${o.desks} bookable desks. Desks are booked in the workplace app up to 14 days ahead and are released if not checked in by 10:30. Floor ${o.quietFloor} is the quiet floor of ${o.label}: no calls and no meetings are allowed there.

## Network
The visitor wifi password at ${o.label} is ${o.wifi}. It changes on the first Monday of every quarter. Company laptops join the staff network automatically and must not use the visitor network.

## Parking and commuting
${o.label} has ${o.parking} parking spaces, allocated by a monthly draw. Bicycle storage is in the basement and needs no booking. Public transport passes are reimbursed up to the local monthly cap.

## Food
Team lunch at ${o.label} is every ${o.lunchDay}, catered by ${o.caterer}, with a budget of ${o.lunchBudget} USD per person. Dietary requirements are collected in the workplace app by noon on the previous working day.
`;
}

/** Questions whose answer exists in exactly one document. */
export function officeQuestions(o) {
  return [
    { question: `What is the visitor wifi password at ${o.label}?`, expect: o.wifi },
    { question: `How many parking spaces does ${o.label} have?`, expect: String(o.parking) },
    { question: `Which floor is the quiet floor of ${o.label}?`, expect: `Floor ${o.quietFloor}` },
    { question: `Who caters the team lunch at ${o.label}?`, expect: o.caterer },
  ];
}

async function request(path, init) {
  const response = await fetch(BASE + path, init);
  if (!response.ok) throw new Error(`${init?.method ?? "GET"} ${path} answered ${response.status}: ${await response.text()}`);
  return response;
}

/** True when the answer states the fact as a whole value: "11" must not match inside "0411", "[c11]" or "110". */
export function statesFact(answer, fact) {
  const escaped = fact.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return new RegExp(`(?<![\\p{L}\\p{N}-])${escaped}(?![\\p{L}\\p{N}-])`, "u").test(answer);
}

const timed = async (work) => {
  const started = performance.now();
  const value = await work();
  return { value, ms: performance.now() - started };
};

function stats(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const at = (p) => sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * p) - 1)] ?? 0;
  const mean = sorted.reduce((a, b) => a + b, 0) / (sorted.length || 1);
  return { mean: Math.round(mean), p50: Math.round(at(0.5)), p95: Math.round(at(0.95)), max: Math.round(at(1)) };
}

async function ask(question) {
  // Timed until the whole stream has been read: the response headers arrive long before the answer does.
  const { value: body, ms } = await timed(async () => {
    const response = await request("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    return response.text();
  });
  const lines = body.split("\n").filter(Boolean).map((line) => JSON.parse(line));
  const failure = lines.find((event) => event.type === "error");
  if (failure) throw new Error(failure.message);
  const passages = lines.filter((e) => e.type === "tool_result").flatMap((e) => e.chunks ?? []);
  return { run: lines.find((event) => event.type === "done").run, passages, ms };
}

/**
 * Three kinds of question per office:
 * - exact: the document's own wording, the easy case for keyword search;
 * - paraphrase: the same fact asked in words the document does not use;
 * - absent: a fact no document holds, about an office that exists. The right behaviour is to decline.
 */
export function buildCases(offices, count) {
  const step = Math.max(1, Math.floor(offices.length / count));
  const paraphrases = (o) => [
    { question: `How do guests get online at ${o.label}?`, expect: o.wifi, section: "Network" },
    { question: `Where can I leave my car at ${o.label}, and how much room is there?`, expect: String(o.parking), section: "Parking" },
    { question: `I need silence to concentrate at ${o.label}. Where should I sit?`, expect: `Floor ${o.quietFloor}`, section: "Desks" },
    { question: `Which company brings the food on the weekly meal day at ${o.label}?`, expect: o.caterer, section: "Food" },
  ];
  const absent = (o) => [
    `What time does the gym at ${o.label} open?`,
    `Who is the fire warden for ${o.label}?`,
    `What is the helicopter landing fee at ${o.label}?`,
    `Does ${o.label} have a nap room?`,
  ];
  const cases = [];
  for (let i = 0; i < count; i += 1) {
    const office = offices[(i * step) % offices.length];
    const kind = ["exact", "exact", "paraphrase", "paraphrase", "absent"][i % 5];
    if (kind === "exact") cases.push({ kind, office, ...officeQuestions(office)[i % 4] });
    else if (kind === "paraphrase") cases.push({ kind, office, ...paraphrases(office)[i % 4] });
    else cases.push({ kind, office, question: absent(office)[i % 4] });
  }
  return cases;
}

function grade(testCase, { run, passages }) {
  // Declining may still cite a related passage ("ask the front desk [c12]"); what matters is that the gap was reported.
  // This trusts the agent's own flag: an answer that reports a gap and then invents the fact would still pass here.
  if (testCase.kind === "absent") return { ok: run.abstained };
  const name = testCase.office.name;
  const retrieved = run.retrieved_docs.includes(name);
  const cited = run.citations.some((c) => c.doc_name === name);
  const answered = statesFact(run.answer, testCase.expect);
  // For paraphrases, also check the right section of the right document came back, not just any passage of it.
  const section = !testCase.section || passages.some((c) => c.doc_name === name && c.heading.includes(testCase.section));
  return { ok: retrieved && cited && answered && section, retrieved, cited, answered, section };
}

/** Run every case with `users` requests in flight at once. */
async function runWave(cases, users) {
  const queue = cases.map((testCase, index) => ({ testCase, index }));
  const results = new Array(cases.length);
  const started = performance.now();
  await Promise.all(
    Array.from({ length: users }, async () => {
      for (let next = queue.shift(); next; next = queue.shift()) {
        try {
          const outcome = await ask(next.testCase.question);
          results[next.index] = {
            ...grade(next.testCase, outcome),
            ms: outcome.ms,
            invalid: outcome.run.invalid_citations.length,
            answer: outcome.run.answer,
          };
        } catch (error) {
          results[next.index] = { ok: false, error: error.message, ms: 0, invalid: 0 };
        }
      }
    }),
  );
  return { results, seconds: (performance.now() - started) / 1000 };
}

async function uploadAll(offices, concurrency) {
  const queue = [...offices];
  const times = [];
  const total = await timed(() =>
    Promise.all(
      Array.from({ length: concurrency }, async () => {
        for (let office = queue.shift(); office; office = queue.shift()) {
          const body = JSON.stringify({ name: office.name, content: officeDocument(office) });
          const { ms } = await timed(async () => {
            const response = await request("/api/documents", { method: "POST", headers: { "Content-Type": "application/json" }, body });
            await response.arrayBuffer();
          });
          times.push(ms);
        }
      }),
    ),
  );
  return { times, ms: total.ms };
}

const pct = (n, of) => `${n} of ${of} (${of ? Math.round((n / of) * 100) : 0}%)`;

async function main() {
  const health = await (await request("/api/health")).json();
  console.log(`Backend: ${health.backend}, model: ${health.model} (${health.llm_mode})`);
  const USERS = String(args.users ?? "1,5,20,50").split(",").map(Number).filter((n) => n > 0);
  let failed = false;

  // 1. Upload
  const offices = Array.from({ length: DOCS }, (_, i) => makeOffice(i + 1));
  const upload = await uploadAll(offices, UPLOAD_CONCURRENCY);
  console.log(`\nUpload: ${DOCS} documents in ${(upload.ms / 1000).toFixed(1)} s (${Math.round(DOCS / (upload.ms / 1000))} per second, ${UPLOAD_CONCURRENCY} at a time)`);
  console.log(`  per document, first 100: mean ${stats(upload.times.slice(0, 100)).mean} ms; last 100: mean ${stats(upload.times.slice(-100)).mean} ms`);

  // 2. Listing
  const listing = await timed(async () => (await request("/api/documents")).json());
  const passages = listing.value.reduce((sum, doc) => sum + doc.chunk_count, 0);
  console.log(`\nList: ${listing.value.length} documents, ${passages} passages, in ${Math.round(listing.ms)} ms`);

  // 3. Answer quality by kind of question, one user
  const cases = buildCases(offices, QUESTIONS);
  const solo = await runWave(cases, 1);
  console.log(`\nAnswer quality: ${cases.length} questions, one user`);
  for (const kind of ["exact", "paraphrase", "absent"]) {
    const rows = solo.results.filter((_, i) => cases[i].kind === kind);
    if (kind === "absent") {
      console.log(`  absent fact, correctly declined:      ${pct(rows.filter((r) => r.ok).length, rows.length)}`);
      continue;
    }
    const label = kind === "exact" ? "exact wording" : "paraphrase   ";
    console.log(`  ${label}: right document retrieved ${pct(rows.filter((r) => r.retrieved).length, rows.length)}, right section ${pct(rows.filter((r) => r.section).length, rows.length)}, cited ${pct(rows.filter((r) => r.cited).length, rows.length)}, fact stated ${pct(rows.filter((r) => r.answered).length, rows.length)}`);
  }
  const invalid = solo.results.reduce((sum, r) => sum + r.invalid, 0);
  console.log(`  invalid citations: ${invalid}; request errors: ${solo.results.filter((r) => r.error).length}`);
  const misses = solo.results.map((r, i) => ({ r, c: cases[i] })).filter(({ r }) => !r.ok && !r.error).slice(0, 5);
  for (const { r, c } of misses) {
    console.log(`  miss (${c.kind}): "${c.question}"${c.expect ? ` expected "${c.expect}"` : " expected a refusal"}; got: ${String(r.answer).slice(0, 160).replace(/\s+/g, " ")}`);
  }
  const exact = solo.results.filter((_, i) => cases[i].kind === "exact");
  if (exact.some((r) => !r.ok) || invalid > 0) failed = true;

  // 4. Concurrent users: same questions, more requests in flight
  console.log(`\nConcurrent users: ${cases.length} questions per level`);
  console.log(`  users | per second | median ms | p95 ms | max ms | errors | verdicts that changed`);
  for (const users of USERS) {
    const wave = users === 1 ? solo : await runWave(cases, users);
    const t = stats(wave.results.filter((r) => !r.error).map((r) => r.ms));
    const errors = wave.results.filter((r) => r.error).length;
    // The same question must get the same verdict under load as it did alone.
    const changed = wave.results.filter((r, i) => r.ok !== solo.results[i].ok).length;
    console.log(`  ${String(users).padStart(5)} | ${(cases.length / wave.seconds).toFixed(1).padStart(10)} | ${String(t.p50).padStart(9)} | ${String(t.p95).padStart(6)} | ${String(t.max).padStart(6)} | ${String(errors).padStart(6)} | ${changed}`);
    if (errors > 0 || changed > 0) failed = true;
    const firstError = wave.results.find((r) => r.error);
    if (firstError) console.log(`        first error: ${firstError.error}`);
  }

  // 5. Mixed workload: people asking while documents are replaced, the list is refreshed and an eval runs
  const mixedUsers = Math.min(20, Math.max(...USERS));
  let polls = 0;
  let pollErrors = 0;
  let polling = true;
  const poller = (async () => {
    while (polling) {
      try {
        await (await request("/api/documents")).arrayBuffer();
        await (await request("/api/evals/runs")).arrayBuffer();
        polls += 1;
      } catch {
        pollErrors += 1;
      }
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
  })();
  let evalNote = "not started";
  const evalStart = await fetch(`${BASE}/api/evals/runs`, { method: "POST" });
  const evalRun = evalStart.ok ? await evalStart.json() : null;
  const [mixed, reupload] = await Promise.all([runWave(cases, mixedUsers), uploadAll(offices.slice(0, Math.min(500, DOCS)), UPLOAD_CONCURRENCY)]);
  if (evalRun) {
    // Wait for the final score; a real model can need minutes. An unfinished run is reported as unfinished.
    const deadline = Date.now() + 15 * 60_000;
    for (;;) {
      const state = await (await request(`/api/evals/runs/${evalRun.id}`)).json();
      const score = `${state.summary.passed} of ${state.summary.completed} passed`;
      if (state.status !== "running") {
        evalNote = `${state.status}, ${score}`;
        break;
      }
      if (Date.now() > deadline) {
        evalNote = `still running after 15 minutes (${score} so far, of ${state.summary.total})`;
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, 500));
    }
  } else evalNote = `refused with ${evalStart.status}`;
  polling = false;
  await poller;
  const mt = stats(mixed.results.filter((r) => !r.error).map((r) => r.ms));
  const mixedErrors = mixed.results.filter((r) => r.error).length;
  const mixedChanged = mixed.results.filter((r, i) => r.ok !== solo.results[i].ok).length;
  console.log(`\nMixed workload: ${mixedUsers} users asking while ${reupload.times.length} documents are replaced, the lists are polled and an eval runs`);
  console.log(`  questions: ${(cases.length / mixed.seconds).toFixed(1)} per second, median ${mt.p50} ms, p95 ${mt.p95} ms, max ${mt.max} ms, errors ${mixedErrors}, verdicts that changed ${mixedChanged}`);
  console.log(`  uploads: ${reupload.times.length} in ${(reupload.ms / 1000).toFixed(1)} s, p95 ${stats(reupload.times).p95} ms`);
  console.log(`  list polls: ${polls} ok, ${pollErrors} failed; eval run: ${evalNote}`);
  const after = await (await request("/api/documents")).json();
  console.log(`  documents afterwards: ${after.length} (expected ${listing.value.length})`);
  if (mixedErrors > 0 || mixedChanged > 0 || pollErrors > 0 || after.length !== listing.value.length) failed = true;

  // Fail the process when a check fails, so the script can gate a release.
  if (failed) process.exitCode = 1;
}

if (import.meta.url === `file://${process.argv[1].replace(/\\/g, "/")}` || import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  main().catch((error) => {
    console.error(`Load test failed: ${error.message}`);
    process.exit(1);
  });
}
