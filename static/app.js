/* Client-side controller for RL-Blackjack Q-Learning Web Interface */

(() => {
  "use strict";

  const elements = {
    configBadge: document.getElementById("config-badge"),
    liveStatus: document.getElementById("live-status"),
    errorBanner: document.getElementById("error-banner"),
    roundOutcome: document.getElementById("round-outcome"),
    dealerSum: document.getElementById("dealer-sum"),
    dealerCards: document.getElementById("dealer-cards"),
    agentSum: document.getElementById("agent-sum"),
    agentCards: document.getElementById("agent-cards"),
    lastActionStrip: document.getElementById("last-action-strip"),
    btnStep: document.getElementById("btn-step"),
    btnEpisode: document.getElementById("btn-episode"),
    btnAutoplay: document.getElementById("btn-autoplay"),
    btnReset: document.getElementById("btn-reset"),
    speedSlider: document.getElementById("speed-slider"),
    speedValue: document.getElementById("speed-value"),
    presetSelect: document.getElementById("preset-select"),
    alphaSlider: document.getElementById("alpha-slider"),
    alphaValue: document.getElementById("alpha-value"),
    gammaSlider: document.getElementById("gamma-slider"),
    gammaValue: document.getElementById("gamma-value"),
    epsilonSlider: document.getElementById("epsilon-slider"),
    epsilonValue: document.getElementById("epsilon-value"),
    btnApplyConfig: document.getElementById("btn-apply-config"),
    statEpisodes: document.getElementById("stat-episodes"),
    statWinDrawRate: document.getElementById("stat-win-draw-rate"),
    statWdl: document.getElementById("stat-wdl"),
    statSteps: document.getElementById("stat-steps"),
    chartLine: document.getElementById("chart-line"),
    chartEmpty: document.getElementById("chart-empty"),
    deltaBadge: document.getElementById("delta-badge"),
    formulaLive: document.getElementById("formula-live"),
    qTbody: document.getElementById("q-tbody"),
    epochsCount: document.getElementById("epochs-count"),
    episodesPerEpoch: document.getElementById("episodes-per-epoch"),
    btnRunEpochs: document.getElementById("btn-run-epochs"),
    btnEpochs50: document.getElementById("btn-epochs-50"),
    btnEpochs100: document.getElementById("btn-epochs-100"),
    epochsSummary: document.getElementById("epochs-summary"),
    epochsTableContainer: document.getElementById("epochs-table-container"),
    epochsTbody: document.getElementById("epochs-tbody"),
  };

  let autoplayTimer = null;
  let requestInFlight = false;
  let presetsLoaded = false;
  let presetsCache = [];
  let liveAnnounceTimeout = null;

  const fmtNum = (n, decimals = 2) =>
    Number(n).toLocaleString("pt-BR", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });

  const fmtSigned = (n, decimals = 2) => {
    const prefix = n > 0 ? "+" : "";
    return `${prefix}${fmtNum(n, decimals)}`;
  };

  function syncSliderVars(slider) {
    slider.style.setProperty("--attr-min", slider.min || "0");
    slider.style.setProperty("--attr-max", slider.max || "100");
    slider.style.setProperty("--control-value", slider.value);
  }

  function showError(message) {
    if (!message) {
      elements.errorBanner.hidden = true;
      elements.errorBanner.textContent = "";
      return;
    }
    elements.errorBanner.textContent = message;
    elements.errorBanner.hidden = false;
  }

  function announcePolite(message) {
    if (autoplayTimer) return; // Avoid screen reader spam during continuous auto-play
    clearTimeout(liveAnnounceTimeout);
    liveAnnounceTimeout = setTimeout(() => {
      elements.liveStatus.textContent = message;
    }, 150);
  }

  async function apiRequest(path, method = "GET", body = null) {
    showError("");
    const options = { method, headers: {} };
    if (body !== null) {
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }
    const response = await fetch(path, options);
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || `Erro HTTP ${response.status}`);
    }
    return data;
  }

  function renderCards(container, cards) {
    container.textContent = "";
    for (const card of cards) {
      const el = document.createElement("div");
      if (card.hidden) {
        el.className = "playing-card card-hidden";
        el.setAttribute("aria-label", "Carta oculta");
        el.textContent = "?";
      } else {
        const isRed = card.suit === "♥" || card.suit === "♦";
        el.className = `playing-card${isRed ? " card-red" : ""}`;
        el.setAttribute("aria-label", `${card.rank} de ${card.suit}`);

        const top = document.createElement("span");
        top.className = "card-corner";
        top.textContent = card.rank;

        const suit = document.createElement("span");
        suit.className = "card-suit";
        suit.textContent = card.suit;

        const bottom = document.createElement("span");
        bottom.className = "card-corner";
        bottom.style.textAlign = "right";
        bottom.textContent = card.rank;

        el.append(top, suit, bottom);
      }
      container.appendChild(el);
    }
  }

  function renderTable(table, lastUpdate) {
    renderCards(elements.dealerCards, table.dealer_cards);
    renderCards(elements.agentCards, table.agent_cards);

    elements.dealerSum.textContent = table.dealer_revealed
      ? String(table.dealer_sum)
      : `${table.dealer_sum} + ?`;
    elements.agentSum.textContent = String(table.agent_sum);

    const outcomeMap = {
      win: { label: "Agente Venceu (+1000)", cls: "outcome-win" },
      draw: { label: "Empate (+1000)", cls: "outcome-draw" },
      loss: { label: "Agente Perdeu", cls: "outcome-loss" },
    };
    const info = table.done && table.outcome
      ? outcomeMap[table.outcome]
      : { label: "Rodada em andamento", cls: "outcome-active" };

    elements.roundOutcome.textContent = info.label;
    elements.roundOutcome.className = `outcome-pill ${info.cls}`;

    if (!lastUpdate) {
      elements.lastActionStrip.innerHTML =
        'Clique em <strong>Próximo Passo</strong> ou <strong>Auto-Play</strong> para observar o agente aprendendo.';
      return;
    }

    const modeLabels = {
      exploration: "Exploração (ε)",
      exploitation: "Explotação (melhor Q)",
      tie_break: "Desempate aleatório",
    };
    const cardNote = lastUpdate.drawn_card
      ? ` · Carta comprada: ${lastUpdate.drawn_card.rank}${lastUpdate.drawn_card.suit}`
      : "";
    const transitionNote = lastUpdate.next_state !== null
      ? `s = ${lastUpdate.state} → s' = ${lastUpdate.next_state}`
      : `s = ${lastUpdate.state} → Terminal`;

    elements.lastActionStrip.textContent =
      `Ação: ${lastUpdate.action_name} (${modeLabels[lastUpdate.decision_mode] || lastUpdate.decision_mode})` +
      ` · ${transitionNote}${cardNote} · Recompensa R = ${fmtSigned(lastUpdate.reward, 0)}`;
  }

  function renderFormula(lastUpdate) {
    if (!lastUpdate) {
      elements.deltaBadge.textContent = "Aguardando passo";
      elements.deltaBadge.className = "delta-pill delta-neutral";
      elements.formulaLive.textContent =
        "Nenhuma atualização realizada ainda. Execute um passo para acompanhar o cálculo numérico.";
      return;
    }

    const d = lastUpdate.delta;
    elements.deltaBadge.textContent = `ΔQ = ${fmtSigned(d, 2)}`;
    elements.deltaBadge.className =
      `delta-pill ${d > 0 ? "delta-pos" : d < 0 ? "delta-neg" : "delta-neutral"}`;

    const nextPart = lastUpdate.next_state !== null
      ? `${fmtNum(lastUpdate.max_next_q, 2)} (s'=${lastUpdate.next_state})`
      : "0,00 (terminal)";

    elements.formulaLive.textContent =
      `Q(${lastUpdate.state}, ${lastUpdate.action_name}) = ` +
      `${fmtNum(lastUpdate.q_old, 2)} + ${lastUpdate.alpha} × ` +
      `[${fmtNum(lastUpdate.reward, 0)} + ${lastUpdate.gamma} × ${nextPart} − ${fmtNum(lastUpdate.q_old, 2)}] ` +
      `= ${fmtNum(lastUpdate.q_new, 2)}`;
  }

  function heatColor(value, maxAbs) {
    if (value === 0 || maxAbs === 0) return "transparent";
    const ratio = Math.min(1, Math.abs(value) / maxAbs);
    const alpha = (0.08 + ratio * 0.28).toFixed(3);
    return value > 0
      ? `rgba(22, 163, 74, ${alpha})`
      : `rgba(220, 38, 38, ${alpha})`;
  }

  function renderQMatrix(qRows, table, lastUpdate) {
    const maxAbs = qRows.reduce(
      (acc, r) => Math.max(acc, Math.abs(r.q_hit), Math.abs(r.q_stand)),
      0
    );

    const activeState = !table.done ? table.agent_sum : null;
    elements.qTbody.textContent = "";

    for (const row of qRows) {
      const tr = document.createElement("tr");
      if (activeState === row.state) {
        tr.className = "q-row-current";
      }

      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = String(row.state);

      const tdHit = document.createElement("td");
      tdHit.className = "q-cell";
      tdHit.style.backgroundColor = heatColor(row.q_hit, maxAbs);
      tdHit.textContent = fmtNum(row.q_hit, 2);

      const tdStand = document.createElement("td");
      tdStand.className = "q-cell";
      tdStand.style.backgroundColor = heatColor(row.q_stand, maxAbs);
      tdStand.textContent = fmtNum(row.q_stand, 2);

      if (lastUpdate && lastUpdate.state === row.state) {
        const targetCell = lastUpdate.action === 0 ? tdHit : tdStand;
        targetCell.classList.add("q-cell-updated");
        const deltaSpan = document.createElement("span");
        deltaSpan.className =
          `cell-delta ${lastUpdate.delta >= 0 ? "cell-delta-pos" : "cell-delta-neg"}`;
        deltaSpan.textContent = fmtSigned(lastUpdate.delta, 1);
        targetCell.appendChild(deltaSpan);
      }

      const tdPolicy = document.createElement("td");
      const badge = document.createElement("span");
      badge.className =
        `policy-badge ${
          row.policy === "Comprar"
            ? "policy-hit"
            : row.policy === "Parar"
            ? "policy-stand"
            : "policy-tie"
        }`;
      badge.textContent = row.policy;
      tdPolicy.appendChild(badge);

      const tdVisits = document.createElement("td");
      tdVisits.className = "visits-cell";
      tdVisits.textContent = `${row.visits_hit} / ${row.visits_stand}`;

      tr.append(th, tdHit, tdStand, tdPolicy, tdVisits);
      elements.qTbody.appendChild(tr);
    }
  }

  function renderStatsAndChart(stats, history) {
    elements.statEpisodes.textContent = stats.episodes.toLocaleString("pt-BR");
    elements.statWinDrawRate.textContent = `${fmtNum(stats.win_draw_rate, 1)}%`;
    elements.statWdl.textContent = `${stats.wins} / ${stats.draws} / ${stats.losses}`;
    elements.statSteps.textContent = stats.total_steps.toLocaleString("pt-BR");

    if (!history || history.length < 2) {
      elements.chartLine.setAttribute("points", "");
      elements.chartEmpty.style.display = "block";
      return;
    }

    elements.chartEmpty.style.display = "none";
    const xMin = 42;
    const xMax = 504;
    const yTop = 16;
    const yBottom = 154;
    const maxEp = history[history.length - 1].episode;
    const minEp = history[0].episode;
    const epSpan = Math.max(1, maxEp - minEp);

    const points = history
      .map((pt) => {
        const x = xMin + ((pt.episode - minEp) / epSpan) * (xMax - xMin);
        const clampedRate = Math.max(0, Math.min(100, pt.win_draw_rate));
        const y = yBottom - (clampedRate / 100) * (yBottom - yTop);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

    elements.chartLine.setAttribute("points", points);
  }

  function renderPresetsAndConfig(presets, config) {
    if (!presetsLoaded && Array.isArray(presets)) {
      presetsCache = presets;
      elements.presetSelect.textContent = "";
      for (const preset of presets) {
        const opt = document.createElement("option");
        opt.value = preset.id;
        opt.textContent = `${preset.label} (α=${preset.alpha}, γ=${preset.gamma})`;
        elements.presetSelect.appendChild(opt);
      }
      const customOpt = document.createElement("option");
      customOpt.value = "custom";
      customOpt.textContent = "Personalizado";
      elements.presetSelect.appendChild(customOpt);
      presetsLoaded = true;
    }

    elements.configBadge.textContent =
      `α = ${config.alpha} · γ = ${config.gamma} · ε = ${config.epsilon}`;

    elements.alphaSlider.value = String(config.alpha);
    elements.gammaSlider.value = String(config.gamma);
    elements.epsilonSlider.value = String(config.epsilon);

    elements.alphaValue.textContent = Number(config.alpha).toFixed(2);
    elements.gammaValue.textContent = Number(config.gamma).toFixed(2);
    elements.epsilonValue.textContent = Number(config.epsilon).toFixed(2);

    syncSliderVars(elements.alphaSlider);
    syncSliderVars(elements.gammaSlider);
    syncSliderVars(elements.epsilonSlider);

    const matched = presetsCache.find(
      (p) =>
        Math.abs(p.alpha - config.alpha) < 1e-4 &&
        Math.abs(p.gamma - config.gamma) < 1e-4 &&
        Math.abs(p.epsilon - config.epsilon) < 1e-4
    );
    elements.presetSelect.value = matched ? matched.id : "custom";
  }

  function renderEpochs(epochsResult) {
    if (!epochsResult) {
      elements.epochsSummary.hidden = true;
      elements.epochsTableContainer.hidden = true;
      return;
    }

    elements.epochsSummary.hidden = false;
    elements.epochsTableContainer.hidden = false;
    elements.epochsSummary.innerHTML =
      `<strong>${epochsResult.num_epochs} épocas × ${epochsResult.episodes_per_epoch} episódios</strong> ` +
      `(α=${epochsResult.alpha}, γ=${epochsResult.gamma}, ε=${epochsResult.epsilon}) — ` +
      `Média Vit/Emp: <strong>${fmtNum(epochsResult.avg_win_draw, 2)}</strong> ` +
      `(<strong>${fmtNum(epochsResult.avg_win_draw_rate, 1)}%</strong>) · ` +
      `Melhor época: #${epochsResult.best_epoch} (${epochsResult.best_win_draw} Vit/Emp)`;

    elements.epochsTbody.textContent = "";
    for (const ep of epochsResult.epochs) {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = String(ep.epoch);

      const cells = [
        String(ep.wins),
        String(ep.draws),
        String(ep.losses),
        String(ep.win_draw),
        `${fmtNum(ep.win_draw_rate, 1)}%`,
      ];
      tr.appendChild(th);
      for (const text of cells) {
        const td = document.createElement("td");
        td.textContent = text;
        tr.appendChild(td);
      }
      elements.epochsTbody.appendChild(tr);
    }
  }

  function renderSnapshot(snapshot) {
    renderPresetsAndConfig(snapshot.presets, snapshot.config);
    renderTable(snapshot.table, snapshot.last_update);
    renderFormula(snapshot.last_update);
    renderQMatrix(snapshot.q_table, snapshot.table, snapshot.last_update);
    renderStatsAndChart(snapshot.stats, snapshot.history);
    renderEpochs(snapshot.last_epochs_result);
  }

  async function runAction(path, body = {}, announcement = "") {
    if (requestInFlight) return;
    requestInFlight = true;
    try {
      const snapshot = await apiRequest(path, "POST", body);
      renderSnapshot(snapshot);
      if (announcement) announcePolite(announcement);
    } catch (err) {
      stopAutoplay();
      showError(err.message);
    } finally {
      requestInFlight = false;
    }
  }

  function stopAutoplay() {
    if (autoplayTimer) {
      clearInterval(autoplayTimer);
      autoplayTimer = null;
    }
    elements.btnAutoplay.setAttribute("aria-pressed", "false");
    elements.btnAutoplay.textContent = "Auto-Play";
  }

  function startAutoplay() {
    stopAutoplay();
    const delay = Number(elements.speedSlider.value);
    elements.btnAutoplay.setAttribute("aria-pressed", "true");
    elements.btnAutoplay.textContent = "Pausar Auto-Play";
    autoplayTimer = setInterval(() => {
      if (!requestInFlight) {
        runAction("/api/step", {});
      }
    }, delay);
  }

  // Event listeners
  elements.btnStep.addEventListener("click", () => {
    stopAutoplay();
    runAction("/api/step", {}, "Passo executado e matriz Q atualizada.");
  });

  elements.btnEpisode.addEventListener("click", () => {
    stopAutoplay();
    runAction("/api/episode", {}, "Episódio concluído.");
  });

  elements.btnAutoplay.addEventListener("click", () => {
    if (autoplayTimer) {
      stopAutoplay();
      announcePolite("Auto-Play pausado.");
    } else {
      startAutoplay();
      announcePolite("Auto-Play iniciado.");
    }
  });

  elements.btnReset.addEventListener("click", () => {
    stopAutoplay();
    runAction("/api/reset", {}, "Matriz Q e estatísticas zeradas.");
  });

  elements.speedSlider.addEventListener("input", () => {
    syncSliderVars(elements.speedSlider);
    elements.speedValue.textContent = `${elements.speedSlider.value} ms`;
    if (autoplayTimer) startAutoplay();
  });

  document.querySelectorAll(".btn-batch").forEach((btn) => {
    btn.addEventListener("click", () => {
      stopAutoplay();
      const episodes = Number(btn.dataset.episodes);
      runAction("/api/train", { episodes }, `Treinamento de ${episodes} episódios concluído.`);
    });
  });

  [
    [elements.alphaSlider, elements.alphaValue],
    [elements.gammaSlider, elements.gammaValue],
    [elements.epsilonSlider, elements.epsilonValue],
  ].forEach(([slider, output]) => {
    slider.addEventListener("input", () => {
      syncSliderVars(slider);
      output.textContent = Number(slider.value).toFixed(2);
      elements.presetSelect.value = "custom";
    });
  });

  elements.presetSelect.addEventListener("change", () => {
    const selected = presetsCache.find((p) => p.id === elements.presetSelect.value);
    if (!selected) return;
    stopAutoplay();
    runAction(
      "/api/config",
      { alpha: selected.alpha, gamma: selected.gamma, epsilon: selected.epsilon },
      `Preset ${selected.label} aplicado.`
    );
  });

  elements.btnApplyConfig.addEventListener("click", () => {
    stopAutoplay();
    runAction(
      "/api/config",
      {
        alpha: Number(elements.alphaSlider.value),
        gamma: Number(elements.gammaSlider.value),
        epsilon: Number(elements.epsilonSlider.value),
      },
      "Parâmetros aplicados."
    );
  });

  function triggerEpochs(numEpochs, epsPerEpoch) {
    stopAutoplay();
    elements.epochsCount.value = String(numEpochs);
    elements.episodesPerEpoch.value = String(epsPerEpoch);
    runAction(
      "/api/epochs",
      { epochs: numEpochs, episodes_per_epoch: epsPerEpoch },
      `Simulação de ${numEpochs} épocas concluída.`
    );
  }

  elements.btnRunEpochs.addEventListener("click", () => {
    triggerEpochs(
      Number(elements.epochsCount.value),
      Number(elements.episodesPerEpoch.value)
    );
  });

  elements.btnEpochs50.addEventListener("click", () => triggerEpochs(10, 50));
  elements.btnEpochs100.addEventListener("click", () => triggerEpochs(10, 100));

  // Initial boot
  syncSliderVars(elements.speedSlider);
  apiRequest("/api/state")
    .then(renderSnapshot)
    .catch((err) => showError(`Não foi possível carregar o estado inicial: ${err.message}`));
})();
