(() => {
  "use strict";

  /*
   * NEURO-9 — browser-only online-learning RPS opponent
   * ----------------------------------------------------
   * This is an ensemble of small, explainable online predictors rather than
   * a remote AI service. It combines frequency, recency, 1–5 move n-grams,
   * periodic-pattern detection and responses to the previous AI move.
   * The ensemble scores its experts by their historical log-loss and updates
   * those scores after each revealed round. Only previous rounds are used.
   *
   * Fairness: commitAIMove() runs on page load and immediately after a round.
   * A committed decision is not recalculated when the player clicks a move.
   */

  const STORAGE_KEY = "predictiveRPS_v1";
  const SCHEMA_VERSION = 2;
  const MOVES = ["rock", "paper", "scissors"];
  const ICONS = { rock: "✊", paper: "✋", scissors: "✌️" };
  const BEATS = { rock: "scissors", paper: "rock", scissors: "paper" };
  const COUNTER = { rock: "paper", paper: "scissors", scissors: "rock" };
  const EXPERT_NAMES = ["frequency", "recency", "ngram1", "ngram2", "ngram3", "ngram4", "ngram5", "cycle", "response"];
  const MAX_LOG = 3000;
  const $ = id => document.getElementById(id);

  const freshState = () => ({
    version: SCHEMA_VERSION,
    rounds: 0,
    wins: 0,
    losses: 0,
    draws: 0,
    frequencies: { rock: 0, paper: 0, scissors: 0 },
    transitions: makeMatrix(),
    recentMoves: [],
    moveLog: [],
    roundsLog: [],
    history: [],
    predictionCorrect: 0,
    expertStats: Object.fromEntries(EXPERT_NAMES.map(name => [name, { emaLoss: Math.log(3), samples: 0 }])),
    settings: { sound: true, animations: true }
  });

  function makeMatrix() {
    return Object.fromEntries(MOVES.map(a => [a, Object.fromEntries(MOVES.map(b => [b, 0]))]));
  }

  const isCount = value => Number.isSafeInteger(value) && value >= 0;
  const isMove = value => MOVES.includes(value);
  const clamp = (n, min, max) => Math.max(min, Math.min(max, n));
  const sum = values => values.reduce((a, b) => a + b, 0);

  function cleanRound(round) {
    if (!round || !isMove(round.player) || !isMove(round.ai)) return null;
    const result = round.result || (round.player === round.ai ? "draw" : BEATS[round.player] === round.ai ? "win" : "loss");
    if (!["win", "loss", "draw"].includes(result)) return null;
    return { player: round.player, ai: round.ai, result, at: isCount(round.at) ? round.at : Date.now() };
  }

  function validateAndMigrate(raw) {
    if (!raw || typeof raw !== "object" || ![1, SCHEMA_VERSION].includes(raw.version)) return null;
    if (!["rounds", "wins", "losses", "draws"].every(key => isCount(raw[key]))) return null;
    if (raw.rounds !== raw.wins + raw.losses + raw.draws) return null;
    if (!raw.frequencies || !MOVES.every(m => isCount(raw.frequencies[m]))) return null;
    if (sum(MOVES.map(m => raw.frequencies[m])) !== raw.rounds) return null;

    const state = freshState();
    state.rounds = raw.rounds;
    state.wins = raw.wins;
    state.losses = raw.losses;
    state.draws = raw.draws;
    state.frequencies = Object.fromEntries(MOVES.map(m => [m, raw.frequencies[m]]));
    state.predictionCorrect = isCount(raw.predictionCorrect) ? Math.min(raw.predictionCorrect, raw.rounds) : 0;

    if (raw.transitions && MOVES.every(a => raw.transitions[a] && MOVES.every(b => isCount(raw.transitions[a][b])))) {
      state.transitions = Object.fromEntries(MOVES.map(a => [a, Object.fromEntries(MOVES.map(b => [b, raw.transitions[a][b]]))]));
    }

    const savedRounds = Array.isArray(raw.roundsLog) ? raw.roundsLog.map(cleanRound).filter(Boolean) : [];
    const legacyHistory = Array.isArray(raw.history) ? raw.history.map(cleanRound).filter(Boolean).reverse() : [];
    state.roundsLog = (savedRounds.length ? savedRounds : legacyHistory).slice(-MAX_LOG);

    const savedMoves = Array.isArray(raw.moveLog) ? raw.moveLog.filter(isMove) : [];
    const legacyMoves = Array.isArray(raw.recentMoves) ? raw.recentMoves.filter(isMove) : [];
    state.moveLog = (savedMoves.length ? savedMoves : legacyMoves).slice(-MAX_LOG);
    if (!state.moveLog.length && state.roundsLog.length) state.moveLog = state.roundsLog.map(r => r.player).slice(-MAX_LOG);
    state.recentMoves = (Array.isArray(raw.recentMoves) ? raw.recentMoves.filter(isMove) : state.moveLog).slice(-60);
    if (!state.recentMoves.length) state.recentMoves = state.moveLog.slice(-60);

    // Accept old expert records only when their shape is safe and numeric.
    if (raw.expertStats && typeof raw.expertStats === "object") {
      for (const name of EXPERT_NAMES) {
        const item = raw.expertStats[name];
        if (item && Number.isFinite(item.emaLoss) && item.emaLoss >= 0 && isCount(item.samples)) {
          state.expertStats[name] = { emaLoss: clamp(item.emaLoss, 0, 20), samples: item.samples };
        }
      }
    }
    state.settings = {
      sound: raw.settings?.sound !== false,
      animations: raw.settings?.animations !== false
    };
    return state;
  }

  function loadState() {
    try {
      const stored = localStorage.getItem(STORAGE_KEY);
      if (!stored) return freshState();
      const migrated = validateAndMigrate(JSON.parse(stored));
      if (!migrated) {
        console.warn("Neuro-9: saved data was invalid or from an unsupported version; starting fresh.");
        return freshState();
      }
      return migrated;
    } catch (error) {
      console.warn("Neuro-9: local storage could not be read.", error);
      return freshState();
    }
  }

  let state = loadState();
  let roundLocked = false;
  let committedAI = null;
  let lastIntel = null;
  let toastTimer = null;
  let audioContext = null;

  function save() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
      if ($("saveStatus")) $("saveStatus").textContent = "Autosave enabled · predictiveRPS_v1";
    } catch (error) {
      if ($("saveStatus")) $("saveStatus").textContent = "Storage unavailable · progress may not persist";
      console.warn("Neuro-9: could not save game data.", error);
    }
  }

  function normalizeDistribution(values) {
    const safe = MOVES.map(m => Math.max(0, Number(values[m]) || 0));
    const total = sum(safe);
    if (!total) return { rock: 1 / 3, paper: 1 / 3, scissors: 1 / 3 };
    return Object.fromEntries(MOVES.map((m, i) => [m, safe[i] / total]));
  }

  function smoothedDistribution(counts, prior = 1) {
    return normalizeDistribution(Object.fromEntries(MOVES.map(m => [m, (counts[m] || 0) + prior])));
  }

  function weightedCounts(items, weightAt) {
    const counts = { rock: 0, paper: 0, scissors: 0 };
    items.forEach((move, index) => { if (isMove(move)) counts[move] += weightAt(index); });
    return counts;
  }

  function frequencyExpert() {
    return smoothedDistribution(state.frequencies, 1.5);
  }

  function recencyExpert() {
    // Exponential decay means the latest observations dominate gradually,
    // without abruptly forgetting the player's longer-term tendencies.
    const moves = state.moveLog.slice(-100);
    const counts = weightedCounts(moves, index => Math.pow(0.965, moves.length - 1 - index));
    return smoothedDistribution(counts, 1.25);
  }

  function ngramExpert(order, baseDistribution) {
    const moves = state.moveLog;
    if (moves.length <= order) return baseDistribution;
    const context = moves.slice(-order);
    const counts = { rock: 0, paper: 0, scissors: 0 };
    let support = 0;

    // Look for earlier occurrences of the exact same context and observe what
    // followed them. More recent matches receive exponentially greater weight.
    for (let start = 0; start <= moves.length - order - 1; start++) {
      let matches = true;
      for (let offset = 0; offset < order; offset++) {
        if (moves[start + offset] !== context[offset]) { matches = false; break; }
      }
      if (!matches) continue;
      const following = moves[start + order];
      const age = moves.length - (start + order);
      const weight = Math.pow(0.985, age);
      counts[following] += weight;
      support += weight;
    }

    // Back off to broader evidence when the context has barely occurred.
    const empirical = smoothedDistribution(counts, 0.8);
    const reliability = support / (support + 3.5);
    return normalizeDistribution(Object.fromEntries(MOVES.map(m => [m,
      empirical[m] * reliability + baseDistribution[m] * (1 - reliability)
    ])));
  }

  function cycleExpert(baseDistribution) {
    const moves = state.moveLog;
    if (moves.length < 7) return baseDistribution;
    let best = null;
    // Test short repeating cycles (periods 2–5), requiring enough agreement
    // across recent observations so one accidental match is not overtrusted.
    for (let period = 2; period <= 5; period++) {
      const compareCount = Math.min(period * 2, moves.length - period);
      if (compareCount < period + 1) continue;
      let matches = 0;
      for (let j = 0; j < compareCount; j++) {
        if (moves[moves.length - 1 - j] === moves[moves.length - 1 - j - period]) matches++;
      }
      const agreement = matches / compareCount;
      if (!best || agreement > best.agreement) best = { period, agreement };
    }
    if (!best || best.agreement < 0.78) return baseDistribution;
    const predicted = moves[moves.length - best.period];
    const strength = clamp((best.agreement - 0.65) * 1.8, 0, 0.82);
    return normalizeDistribution(Object.fromEntries(MOVES.map(m => [m,
      baseDistribution[m] * (1 - strength) + (m === predicted ? strength : 0)
    ])));
  }

  function responseExpert(baseDistribution) {
    // Learns whether the player tends to answer a previous visible AI move
    // with a particular move. It only uses completed, earlier rounds.
    const priorAI = state.roundsLog.at(-1)?.ai;
    if (!priorAI || state.roundsLog.length < 3) return baseDistribution;
    const matches = [];
    for (let i = 0; i < state.roundsLog.length - 1; i++) {
      if (state.roundsLog[i].ai === priorAI) matches.push({ move: state.roundsLog[i + 1].player, age: state.roundsLog.length - 2 - i });
    }
    if (!matches.length) return baseDistribution;
    const counts = { rock: 0, paper: 0, scissors: 0 };
    let support = 0;
    matches.forEach(item => {
      const w = Math.pow(0.98, item.age);
      counts[item.move] += w; support += w;
    });
    const observed = smoothedDistribution(counts, 0.9);
    const reliability = support / (support + 4);
    return normalizeDistribution(Object.fromEntries(MOVES.map(m => [m,
      observed[m] * reliability + baseDistribution[m] * (1 - reliability)
    ])));
  }

  function expertPredictions() {
    const base = frequencyExpert();
    return {
      frequency: base,
      recency: recencyExpert(),
      ngram1: ngramExpert(1, base),
      ngram2: ngramExpert(2, base),
      ngram3: ngramExpert(3, base),
      ngram4: ngramExpert(4, base),
      ngram5: ngramExpert(5, base),
      cycle: cycleExpert(base),
      response: responseExpert(base)
    };
  }

  function currentExpertWeights() {
    const scores = {};
    for (const name of EXPERT_NAMES) {
      const stat = state.expertStats[name];
      // Lower historical log-loss earns more influence. The sample factor
      // prevents a brand-new expert's early lucky guess from dominating.
      const reliability = 0.30 + 0.70 * (stat.samples / (stat.samples + 5));
      scores[name] = Math.exp(-1.35 * stat.emaLoss) * reliability;
    }
    const total = sum(EXPERT_NAMES.map(name => scores[name]));
    return Object.fromEntries(EXPERT_NAMES.map(name => [name, scores[name] / total]));
  }

  function predictPlayer() {
    const experts = expertPredictions();
    const weights = currentExpertWeights();
    const combined = { rock: 0, paper: 0, scissors: 0 };
    for (const name of EXPERT_NAMES) {
      for (const move of MOVES) combined[move] += experts[name][move] * weights[name];
    }
    const probabilities = normalizeDistribution(combined);
    const ranked = [...MOVES].sort((a, b) => probabilities[b] - probabilities[a]);
    const observed = state.moveLog.length;
    const concentration = clamp((probabilities[ranked[0]] - 1 / 3) / (2 / 3), 0, 1);
    const evidence = 1 - Math.exp(-observed / 13);
    // This is a rough confidence estimate from sample volume and consensus,
    // not a calibrated promise that the top prediction will be correct.
    const confidence = clamp(0.34 + evidence * concentration * 0.54, 0.34, 0.88);
    return { predicted: ranked[0], probabilities, confidence, experts, weights, mode: observed < 5 ? "COLD START" : "ADAPTIVE" };
  }

  function sampleAIMove(prediction) {
    if (state.rounds < 3) return MOVES[Math.floor(Math.random() * MOVES.length)];

    // Choose the move with the best expected RPS payoff against the predicted
    // distribution. A softmax keeps close alternatives alive; a small uniform
    // exploration rate prevents a rigid, easy-to-game response.
    const expected = {};
    for (const aiMove of MOVES) {
      const wins = prediction.probabilities[BEATS[aiMove]];
      const losses = prediction.probabilities[COUNTER[aiMove]];
      expected[aiMove] = wins - losses;
    }
    const temperature = 0.22;
    const maxScore = Math.max(...MOVES.map(m => expected[m]));
    const soft = Object.fromEntries(MOVES.map(m => [m, Math.exp((expected[m] - maxScore) / temperature)]));
    const strategic = normalizeDistribution(soft);
    const exploration = 0.07;
    const finalDistribution = normalizeDistribution(Object.fromEntries(MOVES.map(m => [m,
      strategic[m] * (1 - exploration) + exploration / 3
    ])));
    const roll = Math.random();
    let cumulative = 0;
    for (const m of MOVES) {
      cumulative += finalDistribution[m];
      if (roll <= cumulative) return m;
    }
    return MOVES[2];
  }

  function commitAIMove() {
    const prediction = predictPlayer();
    const move = sampleAIMove(prediction);
    // Freeze the whole decision now. Nothing in playRound reads the player's
    // submitted move until after this object has already been committed.
    committedAI = { move, ...prediction };
    if ($("aiStatus")) $("aiStatus").textContent = "Move committed · waiting";
  }

  function updateExpertLearning(decision, actualMove) {
    // Score the exact probability distributions made before this round. The
    // log-loss rewards experts that assign high probability to what happened.
    for (const name of EXPERT_NAMES) {
      const distribution = decision.experts[name];
      const loss = -Math.log(Math.max(0.015, distribution[actualMove]));
      const stat = state.expertStats[name];
      const alpha = stat.samples === 0 ? 1 : 0.18;
      stat.emaLoss = stat.emaLoss * (1 - alpha) + loss * alpha;
      stat.samples++;
    }
  }

  function playTone(freq, duration = 0.08, type = "sine") {
    if (!state.settings.sound) return;
    try {
      audioContext ||= new (window.AudioContext || window.webkitAudioContext)();
      const oscillator = audioContext.createOscillator();
      const gain = audioContext.createGain();
      oscillator.type = type;
      oscillator.frequency.value = freq;
      gain.gain.setValueAtTime(0.055, audioContext.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, audioContext.currentTime + duration);
      oscillator.connect(gain);
      gain.connect(audioContext.destination);
      oscillator.start();
      oscillator.stop(audioContext.currentTime + duration);
    } catch (_) { /* Audio is optional; the game remains playable without it. */ }
  }

  function toast(message) {
    if (!$('toast')) return;
    $("toast").textContent = message;
    $("toast").classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => $("toast").classList.remove("show"), 2200);
  }

  function setMoveDisplay(id, move, revealed) {
    const element = $(id);
    if (!element) return;
    element.innerHTML = `<span>${revealed && isMove(move) ? ICONS[move] : "?"}</span>`;
    element.classList.toggle("revealed", Boolean(revealed));
  }

  function render() {
    if (!$("roundNumber")) return;
    $("roundNumber").textContent = String(state.rounds + 1).padStart(2, "0");
    $("wins").textContent = state.wins;
    $("losses").textContent = state.losses;
    $("draws").textContent = state.draws;
    const total = state.rounds;
    const rate = count => total ? `${(count / total * 100).toFixed(1)}%` : "—";
    $("winRate").innerHTML = `${total ? (state.wins / total * 100).toFixed(1) : "—"}<em>%</em>`;
    $("totalRounds").textContent = total;
    $("lossRate").textContent = rate(state.losses);
    $("drawRate").textContent = rate(state.draws);
    const highest = Math.max(...MOVES.map(m => state.frequencies[m]));
    $("mostUsed").textContent = total ? MOVES.filter(m => state.frequencies[m] === highest).map(m => m[0].toUpperCase() + m.slice(1)).join(" / ") : "—";
    $("accuracy").textContent = total ? rate(state.predictionCorrect) : "—";
    $("aiWinRate").textContent = rate(state.losses);
    $("learningMode").textContent = state.moveLog.length < 5 ? "COLD START" : "ADAPTIVE";

    $("moveBars").innerHTML = MOVES.map(move => `<div class="bar-row"><span>${move.toUpperCase()}</span><div class="bar-track"><div class="bar-fill ${move}-fill" style="width:${total ? state.frequencies[move] / total * 100 : 0}%"></div></div><span>${state.frequencies[move]}</span></div>`).join("");
    $("historyCount").textContent = `${state.history.length} SAVED`;
    $("historyList").innerHTML = state.history.length
      ? state.history.slice(0, 10).map((round, index) => `<div class="history-row"><span class="history-round">#${String(state.rounds - index).padStart(2, "0")}</span><span class="history-moves">You ${ICONS[round.player]} <span style="color:#727a95">vs</span> AI ${ICONS[round.ai]}</span><span class="history-moves">${round.player.toUpperCase()} / ${round.ai.toUpperCase()}</span><b class="history-result ${round.result}">${round.result.toUpperCase()}</b></div>`).join("")
      : '<div class="empty-state">No rounds yet. Your first match starts now.</div>';
    if ($("soundSetting")) $("soundSetting").checked = state.settings.sound;
    if ($("animationSetting")) $("animationSetting").checked = state.settings.animations;
    document.body.classList.toggle("reduced-motion", !state.settings.animations);
  }

  function showIntel(decision, actualAI) {
    if (!$("intelLock")) return;
    $("intelLock").classList.add("hidden");
    $("intelDetails").classList.remove("hidden");
    $("predictedMove").textContent = `${decision.predicted[0].toUpperCase() + decision.predicted.slice(1)} ${ICONS[decision.predicted]}`;
    $("confidence").textContent = `${Math.round(decision.confidence * 100)}% estimate`;
    $("counterMove").textContent = `${actualAI[0].toUpperCase() + actualAI.slice(1)} ${ICONS[actualAI]}`;
    $("learningRounds").textContent = state.rounds;
    $("learningMode").textContent = decision.mode;
    $("intelToggle").textContent = "Hide AI analysis ↗";
    $("intelToggle").setAttribute("aria-expanded", "true");
    lastIntel = { ...decision, ai: actualAI };
  }

  function particles() {
    const arena = $("battlefield");
    if (!arena || !state.settings.animations) return;
    for (let index = 0; index < 14; index++) {
      const particle = document.createElement("i");
      particle.textContent = "✦";
      Object.assign(particle.style, {
        position: "absolute", left: `${12 + Math.random() * 76}%`, top: `${25 + Math.random() * 45}%`,
        color: index % 2 ? "#80e0b0" : "#a99bff", fontSize: `${8 + Math.random() * 9}px`,
        pointerEvents: "none", zIndex: 3, transition: "transform .8s ease,opacity .8s ease"
      });
      arena.appendChild(particle);
      requestAnimationFrame(() => {
        particle.style.transform = `translate(${(Math.random() - 0.5) * 90}px,${-35 - Math.random() * 60}px) rotate(${Math.random() * 180}deg)`;
        particle.style.opacity = "0";
      });
      setTimeout(() => particle.remove(), 850);
    }
  }

  function recordRound(playerMove, decision) {
    const aiMove = decision.move;
    const result = playerMove === aiMove ? "draw" : BEATS[playerMove] === aiMove ? "win" : "loss";

    if (playerMove === decision.predicted) state.predictionCorrect++;
    updateExpertLearning(decision, playerMove);
    state.rounds++;
    state.frequencies[playerMove]++;
    const previousMove = state.moveLog[state.moveLog.length - 1];
    if (previousMove) state.transitions[previousMove][playerMove]++;
    state.moveLog.push(playerMove);
    state.moveLog = state.moveLog.slice(-MAX_LOG);
    state.recentMoves = state.moveLog.slice(-60);
    state.roundsLog.push({ player: playerMove, ai: aiMove, result, at: Date.now() });
    state.roundsLog = state.roundsLog.slice(-MAX_LOG);
    state[result === "win" ? "wins" : result === "loss" ? "losses" : "draws"]++;
    state.history.unshift({ player: playerMove, ai: aiMove, result, at: Date.now() });
    state.history = state.history.slice(0, 30);
    save();
    render();
    return result;
  }

  function revealResult(playerMove, decision) {
    const aiMove = decision.move;
    const result = recordRound(playerMove, decision);
    setMoveDisplay("playerReveal", playerMove, true);
    setMoveDisplay("aiReveal", aiMove, true);
    $("playerMoveName").textContent = playerMove.toUpperCase();
    $("aiMoveName").textContent = aiMove.toUpperCase();
    $("battleStatus").textContent = result === "win" ? "PLAYER WINS" : result === "loss" ? "AI WINS" : "DRAW";
    const banner = $("resultBanner");
    banner.className = `result-banner ${result}`;
    banner.textContent = result === "win" ? "You read the arena. Point to the player." : result === "loss" ? "Neuro-9 got the read this time." : "A perfect stalemate. No points this round.";
    $("battlefield").classList.toggle("win-flash", result === "win");
    $("battlefield").classList.toggle("loss-flash", result === "loss");
    playTone(result === "win" ? 740 : result === "loss" ? 190 : 420, 0.22, result === "loss" ? "triangle" : "sine");
    if (result === "win") particles();
    showIntel(decision, aiMove);
    $("playerStatus").textContent = result === "win" ? "Victory logged" : result === "loss" ? "Back to the drawing board" : "Even match";
    $("aiStatus").textContent = "Analysis updated · next move locked";
    $("roundHint").textContent = "Next AI move is already committed.";

    // The finished decision is discarded. Commit the following round using
    // the newly updated model, before any next player input can be accepted.
    committedAI = null;
    roundLocked = false;
    $("movePicker").querySelectorAll("button").forEach(button => { button.disabled = false; });
    commitAIMove();
  }

  async function playRound(playerMove) {
    if (roundLocked || !committedAI || !isMove(playerMove)) return;
    roundLocked = true;
    const decision = committedAI; // Immutable decision captured before player input.
    committedAI = null;
    $("movePicker").querySelectorAll("button").forEach(button => { button.disabled = true; });
    $("playerStatus").textContent = "Move locked";
    $("aiStatus").textContent = "Both moves locked";
    $("resultBanner").className = "result-banner";
    $("resultBanner").textContent = "Both moves are locked. Let's see what happens.";
    $("playerMoveName").textContent = "LOCKED";
    $("aiMoveName").textContent = "LOCKED";
    setMoveDisplay("playerReveal", null, false);
    setMoveDisplay("aiReveal", null, false);
    $("battleStatus").textContent = "BOTH MOVES LOCKED";
    const wait = ms => new Promise(resolve => setTimeout(resolve, state.settings.animations ? ms : Math.min(ms, 80)));

    for (const number of [3, 2, 1]) {
      $("countdown").textContent = number;
      $("countdown").classList.remove("show");
      void $("countdown").offsetWidth;
      if (state.settings.animations) $("countdown").classList.add("show");
      playTone(330 + number * 90, 0.08);
      await wait(650);
    }
    $("countdown").textContent = "";
    $("battleStatus").textContent = "REVEALING";
    await wait(450);
    $("battleStatus").textContent = "FIGHT!";
    await wait(300);
    revealResult(playerMove, decision);
  }

  function openSettings(open) {
    $("settingsDrawer").classList.toggle("open", open);
    $("settingsBackdrop").classList.toggle("hidden", !open);
    $("settingsDrawer").setAttribute("aria-hidden", String(!open));
  }

  // ----- Interface wiring (IDs match the supplied index.html) -----
  $("movePicker").addEventListener("click", event => {
    const button = event.target.closest("[data-move]");
    if (!button || roundLocked) return;
    playTone(520, 0.06);
    playRound(button.dataset.move);
  });
  $("settingsToggle").addEventListener("click", () => openSettings(true));
  $("settingsClose").addEventListener("click", () => openSettings(false));
  $("settingsBackdrop").addEventListener("click", () => openSettings(false));
  $("soundSetting").addEventListener("change", event => { state.settings.sound = event.target.checked; save(); });
  $("animationSetting").addEventListener("change", event => { state.settings.animations = event.target.checked; save(); render(); });

  $("intelToggle").addEventListener("click", () => {
    if ($("intelDetails").classList.contains("hidden")) {
      if (!lastIntel) return toast("Finish a round to unlock analysis.");
      $("intelLock").classList.add("hidden");
      $("intelDetails").classList.remove("hidden");
      $("intelToggle").textContent = "Hide AI analysis ↗";
      $("intelToggle").setAttribute("aria-expanded", "true");
    } else {
      $("intelDetails").classList.add("hidden");
      $("intelLock").classList.remove("hidden");
      $("intelToggle").textContent = "Show AI analysis ↗";
      $("intelToggle").setAttribute("aria-expanded", "false");
    }
  });

  $("exportBtn").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(state, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "predictive-rps-stats.json";
    anchor.click();
    URL.revokeObjectURL(url);
    toast("Statistics and AI learning exported.");
  });

  $("importFile").addEventListener("change", async event => {
    const file = event.target.files[0];
    if (!file) return;
    try {
      if (roundLocked) { toast("Finish the active round before importing data."); return; }
      const imported = validateAndMigrate(JSON.parse(await file.text()));
      if (!imported) throw new Error("Unsupported or invalid save format");
      if (!confirm("Replace current stats and AI learning data with this imported save?")) return;
      state = imported;
      save();
      render();
      lastIntel = null;
      $("intelLock").classList.remove("hidden");
      $("intelDetails").classList.add("hidden");
      $("intelToggle").textContent = "Show AI analysis ↗";
      $("intelToggle").setAttribute("aria-expanded", "false");
      commitAIMove();
      toast("Statistics and AI learning imported.");
    } catch (error) {
      toast("Import failed: invalid JSON or save format.");
    }
    event.target.value = "";
  });

  $("resetBtn").addEventListener("click", () => {
    if (roundLocked) return toast("Finish the active round before resetting data.");
    if (!confirm("Reset all scores, history and learned AI patterns? This cannot be undone.")) return;
    state = freshState();
    lastIntel = null;
    save();
    render();
    $("intelLock").classList.remove("hidden");
    $("intelDetails").classList.add("hidden");
    $("intelToggle").textContent = "Show AI analysis ↗";
    $("intelToggle").setAttribute("aria-expanded", "false");
    commitAIMove();
    $("resultBanner").textContent = "Fresh match. Neuro-9 is back to cold start.";
    toast("All local game data reset.");
  });

  // Load, migrate and save once so v1 data is upgraded to the richer model.
  render();
  save();
  commitAIMove(); // First AI decision exists before the first player selection.
})();
