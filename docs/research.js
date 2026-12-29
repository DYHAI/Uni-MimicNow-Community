(() => {
  const data = window.UNIMIMICNOW_RL_DATA;
  if (!data) {
    document.body.insertAdjacentHTML(
      "afterbegin",
      '<p style="padding:20px;background:#fee;color:#900">rl_data.js 未加载。</p>',
    );
    return;
  }

  const POLICY_LABELS = {
    warm_start: "Warm-start",
    live: "RL live",
    ema: "RL EMA",
  };
  const params = new URLSearchParams(window.location.search);
  const initialRobot = data.robots[params.get("robot")]
    ? params.get("robot")
    : "qyro_q1";
  const initialPolicy = ["warm_start", "live", "ema"].includes(
    params.get("policy"),
  )
    ? params.get("policy")
    : "live";
  const state = {
    robot: initialRobot,
    policy: initialPolicy,
  };

  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => [...document.querySelectorAll(selector)];
  const fmt = (value, digits = 4) =>
    Number(value).toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  const pct = (value, digits = 1) =>
    `${(Number(value) * 100).toFixed(digits)}%`;
  const integer = (value) =>
    Number(value).toLocaleString("en-US", {
      maximumFractionDigits: 0,
    });

  function populateRobotSelect() {
    const select = $("#robot-select");
    const groups = new Map();
    for (const name of data.robot_order) {
      const robot = data.robots[name];
      if (!groups.has(robot.group)) {
        const optgroup = document.createElement("optgroup");
        optgroup.label = robot.group;
        groups.set(robot.group, optgroup);
        select.append(optgroup);
      }
      const option = document.createElement("option");
      option.value = name;
      option.textContent = `${robot.display_name} · ${robot.active_dofs} DoF`;
      groups.get(robot.group).append(option);
    }
    select.value = state.robot;
  }

  function renderHeadline() {
    const aggregate = data.evaluation.aggregates;
    const live = aggregate.live.normalized_return;
    const improvement = data.evaluation.live_return_improvement;
    $("#hero-return").textContent = fmt(live, 4);
    $("#hero-improvement").textContent = `+${pct(improvement, 1)}`;
    $("#hero-env-steps").textContent = integer(
      data.training.environment_steps,
    );
    $("#metric-live-return").textContent = fmt(live, 4);
    $("#metric-live-caption").textContent =
      `+${pct(improvement, 1)} over warm-start`;
    $("#repo-link").href = data.repo_url;
    $("#footer-repo").href = data.repo_url;
  }

  function renderMorphology(robot) {
    for (const dot of $$(".joint-dot")) {
      const slot = Number(dot.dataset.slot);
      const hasJoint = Boolean(robot.joint_mask[slot]);
      const hasAction = Boolean(robot.action_mask[slot]);
      dot.classList.toggle("active", hasAction);
      dot.classList.toggle("joint-only", hasJoint && !hasAction);
      dot.classList.toggle("inactive", !hasJoint);
    }
    const active = robot.action_mask.filter(Boolean).length;
    $("#mask-count").textContent = `${active} / 32`;
  }

  function renderRobotFacts(robot) {
    $("#robot-title").textContent = robot.display_name;
    $("#robot-group").textContent = robot.group;
    $("#robot-id").textContent = String(robot.id);
    $("#robot-source").textContent = robot.source;
    $("#robot-dofs").textContent = `${robot.active_dofs} 个可执行通道`;
    $("#robot-height").textContent = `${fmt(robot.height_m, 3)} m`;
    $("#robot-mass").textContent = `${fmt(robot.mass_kg, 2)} kg`;
    $("#robot-license").textContent = robot.license;
    renderMorphology(robot);
  }

  function returnDeltaBadge(robot) {
    const baseline = robot.metrics.warm_start.normalized_return;
    const current = robot.metrics[state.policy].normalized_return;
    const delta = current - baseline;
    const badge = $("#return-delta");
    if (Math.abs(baseline) > 1e-6) {
      badge.textContent = `${delta >= 0 ? "+" : ""}${pct(delta / baseline, 1)}`;
    } else {
      badge.textContent = `${delta >= 0 ? "+" : ""}${fmt(delta, 4)}`;
    }
    badge.classList.toggle("negative", delta < 0);
  }

  function renderPolicyCards(robot) {
    for (const card of $$(".policy-card")) {
      const policy = card.dataset.policy;
      card.classList.toggle("selected", policy === state.policy);
      card.querySelector("strong").textContent = fmt(
        robot.metrics[policy].normalized_return,
        4,
      );
    }
    $("#policy-select").value = state.policy;
  }

  function renderComparisonBars(robot) {
    const metrics = ["normalized_return", "mean_survival_fraction"];
    for (const metric of metrics) {
      const values = Object.fromEntries(
        Object.keys(POLICY_LABELS).map((policy) => [
          policy,
          robot.metrics[policy][metric],
        ]),
      );
      const maxValue = Math.max(
        0.05,
        ...Object.values(values).map((v) => Math.max(0, v)),
      );
      for (const row of $$(`.bar-row[data-metric="${metric}"]`)) {
        const fill = row.querySelector("[data-bar]");
        const number = row.querySelector("[data-number]");
        const policy = fill.dataset.bar;
        const value = values[policy];
        const ratio = Math.max(0, value) / maxValue;
        fill.style.width = `${Math.max(ratio * 100, value > 0 ? 2 : 0)}%`;
        number.textContent = fmt(
          value,
          metric === "normalized_return" ? 4 : 3,
        );
      }
    }

    const selected = robot.metrics[state.policy];
    $("#selected-failure").textContent = pct(selected.failure_rate, 1);
    $("#selected-steps").textContent =
      `${fmt(selected.mean_clip_steps, 1)} / ${fmt(selected.full_reference_steps_mean, 1)}`;
    $("#selected-range").textContent =
      `${fmt(selected.normalized_return_p10, 3)} – ${fmt(selected.normalized_return_p90, 3)}`;
  }

  function renderWeightLink() {
    const weight =
      state.policy === "ema"
        ? data.weights.ema
        : state.policy === "live"
          ? data.weights.live
          : {
              name: "Universal supervised warm-start",
              file: "weights/universal13_policy.pt",
              url:
                data.repo_url +
                "/blob/main/weights/universal13_policy.pt",
            };
    $("#weight-link").href = weight.url;
    $("#weight-link").textContent = `下载 ${weight.name} ↗`;
    $("#weight-file").textContent = weight.file;
  }

  function renderTable() {
    const body = $("#robot-table-body");
    body.textContent = "";
    for (const name of data.robot_order) {
      const robot = data.robots[name];
      const row = document.createElement("tr");
      row.dataset.robot = name;
      row.classList.toggle("selected", name === state.robot);
      const delta = robot.return_delta;
      const cells = [
        robot.display_name,
        String(robot.active_dofs),
        fmt(robot.metrics.warm_start.normalized_return, 4),
        fmt(robot.metrics.live.normalized_return, 4),
        fmt(robot.metrics.ema.normalized_return, 4),
        `${delta >= 0 ? "+" : ""}${fmt(delta, 4)}`,
        fmt(robot.metrics.live.mean_survival_fraction, 3),
      ];
      cells.forEach((value, index) => {
        const cell = document.createElement("td");
        cell.textContent = value;
        if (index === 5) {
          cell.classList.add(delta >= 0 ? "positive" : "negative");
        }
        row.append(cell);
      });
      row.addEventListener("click", () => {
        state.robot = name;
        $("#robot-select").value = name;
        render();
        $("#playground").scrollIntoView({
          behavior: "smooth",
          block: "start",
        });
      });
      body.append(row);
    }
  }

  function updateUrl() {
    const url = new URL(window.location.href);
    url.searchParams.set("robot", state.robot);
    url.searchParams.set("policy", state.policy);
    try {
      window.history.replaceState({}, "", url);
    } catch {
      // Browsers may treat file:// as an opaque origin. The page still
      // works when opened directly; URL sharing is available over HTTP(S).
    }
  }

  function render() {
    const robot = data.robots[state.robot];
    $("#robot-select").value = state.robot;
    renderRobotFacts(robot);
    renderPolicyCards(robot);
    returnDeltaBadge(robot);
    renderComparisonBars(robot);
    renderWeightLink();
    for (const row of $$("#robot-table-body tr")) {
      row.classList.toggle("selected", row.dataset.robot === state.robot);
    }
    updateUrl();
  }

  function bindEvents() {
    $("#robot-select").addEventListener("change", (event) => {
      state.robot = event.target.value;
      render();
    });
    $("#policy-select").addEventListener("change", (event) => {
      state.policy = event.target.value;
      render();
    });
    for (const card of $$(".policy-card")) {
      card.addEventListener("click", () => {
        state.policy = card.dataset.policy;
        render();
      });
    }
  }

  populateRobotSelect();
  renderHeadline();
  renderTable();
  bindEvents();
  render();
})();
