const API_BASE = "";

const $ = (id) => document.getElementById(id);

function formatNumber(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "—";
  }

  return Number(value).toFixed(digits);
}

function formatContext(context) {
  if (!context) return "—";

  return context
    .replaceAll("_", " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function showError(message) {
  const banner = $("errorBanner");

  if (!banner) return;

  banner.textContent = message;
  banner.classList.remove("hidden");
}

function clearError() {
  const banner = $("errorBanner");

  if (!banner) return;

  banner.classList.add("hidden");
}

async function getJSON(path) {
  const response = await fetch(`${API_BASE}${path}`);

  if (!response.ok) {
    throw new Error(
      `${path} returned HTTP ${response.status}`
    );
  }

  return response.json();
}


/* =========================
   OVERVIEW
   ========================= */

function renderOverview(cluster, context, recommendation) {

  $("observedCpu").textContent =
    `${formatNumber(cluster.observed_cpu_m, 1)} m`;

  $("recommendedCpu").textContent =
    `${formatNumber(cluster.recommended_cpu_m, 1)} m`;

  $("throughput").textContent =
    `${formatNumber(cluster.observed_throughput_rps, 2)} RPS`;

  $("failureRate").textContent =
    `${formatNumber(cluster.observed_failure_rate_pct, 3)}%`;

  $("sptsScore").textContent =
    formatNumber(cluster.ca_spts_score, 3);

  const currentContext =
    cluster.current_context || context.latest?.Detected_Context;

  $("contextBadge").textContent =
    formatContext(currentContext);

  $("decisionContext").textContent =
    formatContext(recommendation.latest?.Context);

  $("candidateBadge").textContent =
    recommendation.latest?.Candidate || "—";

  $("ringCpu").textContent =
    formatNumber(cluster.recommended_cpu_m, 0);

  $("headroom").textContent =
    `${formatNumber(
      recommendation.latest?.Headroom_pct,
      1
    )}%`;

  $("phase").textContent =
    recommendation.latest?.Experimental_Phase || "—";

  $("decisionTime").textContent =
    recommendation.latest?.Timestamp || "—";

  $("lastUpdated").textContent =
    recommendation.latest?.Timestamp
      ? `Updated ${recommendation.latest.Timestamp}`
      : "Updated —";

  renderContextBars(context.contexts);
}


/* =========================
   CONTEXT BARS
   ========================= */

function renderContextBars(contexts) {

  const container = $("contextBars");

  if (!container) return;

  container.innerHTML = "";

  const entries = Object.entries(contexts || {});

  const total = entries.reduce(
    (sum, [, value]) => sum + Number(value),
    0
  );

  entries.forEach(([name, value]) => {

    const percentage =
      total > 0
        ? (Number(value) / total) * 100
        : 0;

    const row = document.createElement("div");

    row.className = "bar-row";

    row.innerHTML = `
      <span>${formatContext(name)}</span>

      <div class="bar-track">
        <div
          class="bar-fill"
          style="width:${percentage}%"
        ></div>
      </div>

      <strong class="bar-value">
        ${value}
      </strong>
    `;

    container.appendChild(row);
  });
}


/* =========================
   PREDICTION
   ========================= */

function renderPrediction(prediction) {

  const latest = prediction.latest;

  if (!latest) return;

  $("actualCpu").textContent =
    `${formatNumber(latest.Actual_CPU_m, 1)} m`;

  $("predictedCpu").textContent =
    `${formatNumber(latest.Predicted_CPU_m, 1)} m`;

  $("lowerCpu").textContent =
    `${formatNumber(latest.Lower_Bound_CPU_m, 1)} m`;

  $("upperCpu").textContent =
    `${formatNumber(latest.Upper_Bound_CPU_m, 1)} m`;

  $("intervalWidth").textContent =
    `${formatNumber(latest.Interval_Width_CPU_m, 1)} m`;

  $("predictionCount").textContent =
    prediction.total_predictions;

  $("coverageBadge").textContent =
    latest.Covered_90pct_Interval
      ? "90% interval covered"
      : "Outside interval";

  const lower =
    Number(latest.Lower_Bound_CPU_m);

  const upper =
    Number(latest.Upper_Bound_CPU_m);

  const actual =
    Number(latest.Actual_CPU_m);

  const predicted =
    Number(latest.Predicted_CPU_m);

  const range =
    Math.max(upper - lower, 1);

  const actualPosition =
    ((actual - lower) / range) * 100;

  const predictedPosition =
    ((predicted - lower) / range) * 100;

  const fill =
    $("rangeFill");

  const actualMarker =
    $("actualMarker");

  const predictedMarker =
    $("predictedMarker");

  if (fill) {
    fill.style.left = "0%";
    fill.style.width = "100%";
  }

  if (actualMarker) {
    actualMarker.style.left =
      `${Math.max(
        0,
        Math.min(100, actualPosition)
      )}%`;
  }

  if (predictedMarker) {
    predictedMarker.style.left =
      `${Math.max(
        0,
        Math.min(100, predictedPosition)
      )}%`;
  }
}


/* =========================
   CA-SPTS
   ========================= */

function renderRecommendation(recommendation) {

  const latest =
    recommendation.latest;

  if (!latest) return;

  renderObjectiveBars(latest);

  renderWeightBars(latest);

  renderCandidateBars(
    recommendation.candidate_distribution,
    recommendation.total_recommendations
  );

  $("recommendationCount").textContent =
    `${recommendation.total_recommendations} decisions`;
}


function renderObjectiveBars(latest) {

  const container =
    $("objectiveBars");

  if (!container) return;

  container.innerHTML = "";

  const objectives = [
    ["Performance", latest.Performance_Score],
    ["Energy", latest.Energy_Score],
    ["Cost", latest.Cost_Score],
    ["Reliability", latest.Reliability_Score]
  ];

  objectives.forEach(([name, value]) => {

    const score =
      Math.max(
        0,
        Math.min(1, Number(value))
      );

    const row =
      document.createElement("div");

    row.className =
      "objective-row";

    row.innerHTML = `
      <span>${name}</span>

      <div class="objective-track">
        <div
          class="objective-fill"
          style="width:${score * 100}%"
        ></div>
      </div>

      <strong class="objective-value">
        ${score.toFixed(3)}
      </strong>
    `;

    container.appendChild(row);
  });
}


function renderWeightBars(latest) {

  const container =
    $("weightBars");

  if (!container) return;

  container.innerHTML = "";

  const weights = [
    ["Performance", latest.Weight_Performance],
    ["Energy", latest.Weight_Energy],
    ["Cost", latest.Weight_Cost],
    ["Reliability", latest.Weight_Reliability]
  ];

  weights.forEach(([name, value]) => {

    const weight =
      Math.max(
        0,
        Math.min(1, Number(value))
      );

    const row =
      document.createElement("div");

    row.className =
      "objective-row";

    row.innerHTML = `
      <span>${name}</span>

      <div class="objective-track">
        <div
          class="objective-fill"
          style="width:${weight * 100}%"
        ></div>
      </div>

      <strong class="objective-value">
        ${(weight * 100).toFixed(0)}%
      </strong>
    `;

    container.appendChild(row);
  });
}


function renderCandidateBars(
  distribution,
  total
) {

  const container =
    $("candidateBars");

  if (!container) return;

  container.innerHTML = "";

  const candidates = [
    "aggressive",
    "balanced",
    "conservative"
  ];

  candidates.forEach((candidate) => {

    const count =
      Number(
        distribution?.[candidate] || 0
      );

    const percentage =
      total > 0
        ? (count / total) * 100
        : 0;

    const row =
      document.createElement("div");

    row.className =
      "bar-row";

    row.innerHTML = `
      <span>
        ${formatContext(candidate)}
      </span>

      <div class="bar-track">
        <div
          class="bar-fill"
          style="width:${percentage}%"
        ></div>
      </div>

      <strong class="bar-value">
        ${count}
      </strong>
    `;

    container.appendChild(row);
  });
}


/* =========================
   COMPARISON
   ========================= */

function renderComparison(comparison) {

  $("changeRate").textContent =
    `${formatNumber(
      comparison.change_rate_pct,
      2
    )}%`;

  $("matchedObs").textContent =
    comparison.matched_observations;

  $("sameCandidate").textContent =
    comparison.same_candidate;

  $("differentCandidate").textContent =
    comparison.different_candidate;

  $("staticCpu").textContent =
    `${formatNumber(
      comparison.mean_static_cpu_m,
      2
    )} m`;

  $("caCpu").textContent =
    `${formatNumber(
      comparison.mean_ca_cpu_m,
      2
    )} m`;

  const difference =
    Number(comparison.mean_cpu_difference_m);

  $("cpuDelta").textContent =
    `${difference >= 0 ? "+" : ""}${difference.toFixed(2)} m`;

  const maximum =
    Math.max(
      Number(comparison.mean_static_cpu_m),
      Number(comparison.mean_ca_cpu_m),
      1
    );

  $("staticBar").style.width =
    `${(
      Number(comparison.mean_static_cpu_m) /
      maximum
    ) * 100}%`;

  $("caBar").style.width =
    `${(
      Number(comparison.mean_ca_cpu_m) /
      maximum
    ) * 100}%`;
}


/* =========================
   SHAP
   ========================= */

function renderSHAP(data) {

  const container =
    $("shapBars");

  if (!container) return;

  container.innerHTML = "";

  const sorted =
    [...data].sort(
      (a, b) =>
        Number(b.Mean_Absolute_SHAP) -
        Number(a.Mean_Absolute_SHAP)
    );

  const top =
    sorted.slice(0, 10);

  const maximum =
    Math.max(
      ...top.map(
        item =>
          Number(
            item.Mean_Absolute_SHAP
          )
      ),
      1
    );

  top.forEach((item) => {

    const value =
      Number(
        item.Mean_Absolute_SHAP
      );

    const percentage =
      (value / maximum) * 100;

    const row =
      document.createElement("div");

    row.className =
      "shap-row";

    row.innerHTML = `
      <span>${item.Feature}</span>

      <div class="shap-track">
        <div
          class="shap-fill"
          style="width:${percentage}%"
        ></div>
      </div>

      <strong class="shap-value">
        ${value.toFixed(3)}
      </strong>
    `;

    container.appendChild(row);
  });
}


/* =========================
   DiCE
   ========================= */

function renderDICE(data) {

  const container =
    $("diceTable");

  if (!container) return;

  container.innerHTML = "";

  if (!Array.isArray(data) || data.length === 0) {
    container.textContent =
      "No counterfactual explanation available.";

    return;
  }

  const original =
    data[0].Original_Prediction;

  $("diceOriginal").textContent =
    `${formatNumber(original, 2)} m`;

  const columns =
    Object.keys(data[0]);

  const usefulColumns =
    columns.filter(
      column =>
        ![
          "Original_Prediction"
        ].includes(column)
    );

  const displayColumns =
    usefulColumns.slice(-4);

  const table =
    document.createElement("table");

  const header =
    document.createElement("thead");

  header.innerHTML = `
    <tr>
      ${displayColumns
        .map(
          column =>
            `<th>${column.replaceAll(
              "_",
              " "
            )}</th>`
        )
        .join("")}
    </tr>
  `;

  table.appendChild(header);

  const body =
    document.createElement("tbody");

  data.forEach((row) => {

    const tr =
      document.createElement("tr");

    tr.innerHTML =
      displayColumns
        .map((column) => {

          const value =
            row[column];

          return `
            <td>
              ${
                typeof value === "number"
                  ? value.toFixed(2)
                  : value ?? "—"
              }
            </td>
          `;

        })
        .join("");

    body.appendChild(tr);
  });

  table.appendChild(body);

  container.appendChild(table);
}


/* =========================
   APPROVAL
   ========================= */

function setupApproval() {

  const button =
    $("approveBtn");

  const message =
    $("approvalMessage");

  if (!button || !message) return;

  button.addEventListener(
    "click",
    () => {

      message.textContent =
        "Recommendation marked as approved for review. No Kubernetes resource was automatically changed.";

      message.classList.remove(
        "hidden"
      );

      button.textContent =
        "Approved";

      button.disabled = true;

      button.style.opacity =
        "0.65";
    }
  );
}


/* =========================
   APPLICATION STARTUP
   ========================= */

async function loadDashboard() {

  try {

    clearError();

    const [
      cluster,
      context,
      recommendation,
      comparison,
      prediction,
      shap,
      dice
    ] = await Promise.all([

      getJSON("/api/cluster"),

      getJSON("/api/context"),

      getJSON("/api/recommendation"),

      getJSON("/api/comparison"),

      getJSON("/api/prediction"),

      getJSON("/api/explainability/shap"),

      getJSON("/api/explainability/dice")

    ]);


    renderOverview(
      cluster,
      context,
      recommendation
    );

    renderPrediction(
      prediction
    );

    renderRecommendation(
      recommendation
    );

    renderComparison(
      comparison
    );

    renderSHAP(
      shap.data || []
    );

    renderDICE(
      dice.data || []
    );

    setupApproval();


    $("dataMode").textContent =
      cluster.data_mode === "experiment"
        ? "EXPERIMENT DATA"
        : "LIVE DATA";

  } catch (error) {

    console.error(error);

    showError(
      `Dashboard data connection failed: ${error.message}`
    );

  }
}


loadDashboard();
