#!/usr/bin/env node
/**
 * Load test: fill a running backend with synthetic documents, then check that
 * answers still come from the right document and how long things take.
 *
 *   node scripts/load-test.mjs --url http://localhost:3000 --docs 1000 --questions 100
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
  return { run: lines.find((event) => event.type === "done").run, ms };
}

async function main() {
  const health = await (await request("/api/health")).json();
  console.log(`Backend: ${health.backend}, model: ${health.model} (${health.llm_mode})`);

  const offices = Array.from({ length: DOCS }, (_, i) => makeOffice(i + 1));

  // 1. Upload
  const queue = [...offices];
  const uploadTimes = [];
  const upload = await timed(() =>
    Promise.all(
      Array.from({ length: UPLOAD_CONCURRENCY }, async () => {
        for (let office = queue.shift(); office; office = queue.shift()) {
          const body = JSON.stringify({ name: office.name, content: officeDocument(office) });
          const { ms } = await timed(async () => {
            const response = await request("/api/documents", { method: "POST", headers: { "Content-Type": "application/json" }, body });
            await response.arrayBuffer();
          });
          uploadTimes.push(ms);
        }
      }),
    ),
  );
  const firstHundred = stats(uploadTimes.slice(0, 100));
  const lastHundred = stats(uploadTimes.slice(-100));
  console.log(`\nUpload: ${DOCS} documents in ${(upload.ms / 1000).toFixed(1)} s (${Math.round(DOCS / (upload.ms / 1000))} per second)`);
  console.log(`  per document, first 100: mean ${firstHundred.mean} ms; last 100: mean ${lastHundred.mean} ms`);

  // 2. Listing
  const listing = await timed(async () => (await request("/api/documents")).json());
  const passages = listing.value.reduce((sum, doc) => sum + doc.chunk_count, 0);
  console.log(`\nList: ${listing.value.length} documents, ${passages} passages, in ${Math.round(listing.ms)} ms`);

  // 3. Questions, spread evenly over the documents
  const step = Math.max(1, Math.floor(DOCS / QUESTIONS));
  const cases = [];
  for (let i = 0; i < QUESTIONS; i += 1) {
    const office = offices[(i * step) % DOCS];
    cases.push({ office, ...officeQuestions(office)[i % 4] });
  }

  let allThree = 0;
  let retrieved = 0;
  let cited = 0;
  let answered = 0;
  let invalid = 0;
  const requestTimes = [];
  const searchTimes = [];
  const misses = [];
  for (const testCase of cases) {
    const { run, ms } = await ask(testCase.question);
    requestTimes.push(ms);
    for (const s of run.steps) if (s.name === "search_docs") searchTimes.push(s.duration_ms);
    const gotDoc = run.retrieved_docs.includes(testCase.office.name);
    const citedDoc = run.citations.some((c) => c.doc_name === testCase.office.name);
    const gotAnswer = statesFact(run.answer, testCase.expect);
    retrieved += gotDoc ? 1 : 0;
    cited += citedDoc ? 1 : 0;
    answered += gotAnswer ? 1 : 0;
    allThree += gotDoc && citedDoc && gotAnswer ? 1 : 0;
    invalid += run.invalid_citations.length;
    if (!(gotDoc && citedDoc && gotAnswer) && misses.length < 5) {
      misses.push(`  - "${testCase.question}" expected "${testCase.expect}" from ${testCase.office.name}; got: ${run.answer.slice(0, 140)}`);
    }
  }
  const share = (n) => `${n} of ${cases.length} (${Math.round((n / cases.length) * 100)}%)`;
  const req = stats(requestTimes);
  const search = stats(searchTimes);
  console.log(`\nQuestions: ${cases.length}`);
  console.log(`  right document retrieved: ${share(retrieved)}`);
  console.log(`  right document cited:     ${share(cited)}`);
  console.log(`  answer contains the fact: ${share(answered)}`);
  console.log(`  all three together:       ${share(allThree)}`);
  console.log(`  invalid citations:        ${invalid}`);
  console.log(`  note: every question names its office id, so this is an exact-identifier lookup, the easy case for keyword search.`);
  console.log(`  request time (to the end of the stream): mean ${req.mean} ms, median ${req.p50} ms, p95 ${req.p95} ms, max ${req.max} ms`);
  console.log(`  search step:  mean ${search.mean} ms, p95 ${search.p95} ms, max ${search.max} ms`);
  if (misses.length) console.log(`  first misses:\n${misses.join("\n")}`);

  // 4. A question no document answers must still be declined.
  const absent = await ask("What is the helicopter landing fee at Office 0042?");
  console.log(`\nUnanswerable question declined: ${absent.run.abstained ? "yes" : "no"} ("${absent.run.answer.slice(0, 100)}")`);

  // Fail the process when a check fails, so the script can gate a release.
  if (allThree < cases.length || invalid > 0 || !absent.run.abstained) process.exitCode = 1;
}

if (import.meta.url === `file://${process.argv[1].replace(/\\/g, "/")}` || import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"))) {
  main().catch((error) => {
    console.error(`Load test failed: ${error.message}`);
    process.exit(1);
  });
}
