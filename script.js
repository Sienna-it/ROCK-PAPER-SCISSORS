(() => {
  "use strict";
  const STORAGE_KEY = "predictiveRPS_v1";
  const MOVES = ["rock", "paper", "scissors"];
  const ICONS = { rock: "✊", paper: "✋", scissors: "✌️" };
  const BEATS = { rock: "scissors", paper: "rock", scissors: "paper" };
  const COUNTER = { rock: "paper", paper: "scissors", scissors: "rock" };
  const $ = id => document.getElementById(id);

  const freshState = () => ({
    version: 1, rounds: 0, wins: 0, losses: 0, draws: 0,
    frequencies: { rock: 0, paper: 0, scissors: 0 },
    transitions: { rock: { rock: 0, paper: 0, scissors: 0 }, paper: { rock: 0, paper: 0, scissors: 0 }, scissors: { rock: 0, paper: 0, scissors: 0 } },
    history: [], recentMoves: [], predictionCorrect: 0,
    settings: { sound: true, animations: true }
  });

  function validState(raw) {
    if (!raw || typeof raw !== "object" || raw.version !== 1) return null;
    const n = v => Number.isSafeInteger(v) && v >= 0;
    if (![raw.rounds, raw.wins, raw.losses, raw.draws, raw.predictionCorrect].every(n)) return null;
    if (raw.rounds !== raw.wins + raw.losses + raw.draws) return null;
    if (!raw.frequencies || !MOVES.every(m => n(raw.frequencies[m])) || MOVES.reduce((s,m)=>s+raw.frequencies[m],0) !== raw.rounds) return null;
    if (!raw.transitions || !MOVES.every(a => raw.transitions[a] && MOVES.every(b => n(raw.transitions[a][b])))) return null;
    if (!Array.isArray(raw.history) || !Array.isArray(raw.recentMoves) || !raw.settings) return null;
    const history = raw.history.filter(r => r && MOVES.includes(r.player) && MOVES.includes(r.ai) && ["win","loss","draw"].includes(r.result)).slice(0,30);
    const recentMoves = raw.recentMoves.filter(m => MOVES.includes(m)).slice(-60);
    return { ...freshState(), ...raw, history, recentMoves,
      settings: { sound: raw.settings.sound !== false, animations: raw.settings.animations !== false } };
  }

  function loadState() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return freshState();
      const parsed = validState(JSON.parse(raw));
      if (!parsed) { console.warn("Invalid or outdated RPS save; starting clean."); return freshState(); }
      return parsed;
    } catch (error) {
      console.warn("Could not load local save:", error);
      return freshState();
    }
  }

  let state = loadState();
  let roundLocked = false;
  let committedAI = null;
  let lastIntel = null;
  let toastTimer = null;
  let audioContext = null;

  // Prediction blends lifetime frequency, exponentially recency-weighted frequency,
  // and a first-order transition model. Laplace smoothing avoids zero-probability moves.
  function predictNext() {
    const total = state.rounds;
    const frequency = Object.fromEntries(MOVES.map(m => [m, (state.frequencies[m] + 1) / (total + 3)]));
    const recent = state.recentMoves.slice(-12);
    const weights = { rock: 1, paper: 1, scissors: 1 };
    recent.forEach((move, index) => { weights[move] += Math.pow(1.35, index / Math.max(1, recent.length - 1) * 5); });
    const recentTotal = MOVES.reduce((s,m)=>s+weights[m],0);
    const recentProb = Object.fromEntries(MOVES.map(m => [m, weights[m] / recentTotal]));
    const previous = state.recentMoves[state.recentMoves.length - 1];
    let transitionProb = { rock: 1/3, paper: 1/3, scissors: 1/3 };
    if (previous && state.rounds >= 2) {
      const row = state.transitions[previous];
      const denom = MOVES.reduce((s,m)=>s+row[m],0) + 3;
      transitionProb = Object.fromEntries(MOVES.map(m => [m, (row[m] + 1) / denom]));
    }
    const transitionWeight = previous && state.rounds >= 3 ? 0.35 : 0.08;
    const recentWeight = total >= 3 ? 0.38 : 0.22;
    const frequencyWeight = 1 - recentWeight - transitionWeight;
    const scores = Object.fromEntries(MOVES.map(m => [m,
      frequency[m] * frequencyWeight + recentProb[m] * recentWeight + transitionProb[m] * transitionWeight
    ]));
    const sorted = [...MOVES].sort((a,b)=>scores[b]-scores[a]);
    const top = sorted[0], second = sorted[1];
    const confidence = total < 3 ? 0.34 + total * 0.05 :
      Math.min(0.88, 0.34 + (scores[top] - scores[second]) * 1.7 + Math.min(total,20)*0.012);
    return { predicted: top, confidence, scores };
  }

  // Commit the AI move before the player can submit. A small exploration chance
  // and occasional alternative counter prevent a perfectly deterministic opponent.
  function commitAIMove() {
    const prediction = predictNext();
    const cold = state.rounds < 3;
    let aiMove;
    if (cold || Math.random() < 0.13) {
      aiMove = MOVES[Math.floor(Math.random() * MOVES.length)];
    } else {
      aiMove = COUNTER[prediction.predicted];
      if (Math.random() < 0.10) aiMove = MOVES.filter(m => m !== aiMove)[Math.floor(Math.random() * 2)];
    }
    committedAI = { move: aiMove, ...prediction, mode: cold ? "COLD START" : "ADAPTIVE" };
  }

  function save() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); $("saveStatus").textContent = "Autosave enabled · predictiveRPS_v1"; }
    catch (error) { $("saveStatus").textContent = "Storage unavailable · progress may not persist"; console.warn(error); }
  }

  function playTone(freq, duration=.08, type="sine") {
    if (!state.settings.sound) return;
    try {
      audioContext ||= new (window.AudioContext || window.webkitAudioContext)();
      const osc = audioContext.createOscillator(), gain = audioContext.createGain();
      osc.type = type; osc.frequency.value = freq; gain.gain.setValueAtTime(.055, audioContext.currentTime);
      gain.gain.exponentialRampToValueAtTime(.001, audioContext.currentTime + duration);
      osc.connect(gain); gain.connect(audioContext.destination); osc.start(); osc.stop(audioContext.currentTime + duration);
    } catch (_) {}
  }

  function toast(message) {
    $("toast").textContent = message; $("toast").classList.add("show");
    clearTimeout(toastTimer); toastTimer = setTimeout(()=>$("toast").classList.remove("show"), 2200);
  }

  function setMoveDisplay(id, move, revealed) {
    const el = $(id);
    el.innerHTML = `<span>${revealed ? ICONS[move] : "?"}</span>`;
    el.classList.toggle("revealed", !!revealed);
  }

  function render() {
    $("roundNumber").textContent = String(state.rounds + 1).padStart(2,"0");
    $("wins").textContent = state.wins; $("losses").textContent = state.losses; $("draws").textContent = state.draws;
    const total = state.rounds, pct = n => total ? `${(n / total * 100).toFixed(1)}%` : "—";
    $("winRate").innerHTML = `${total ? (state.wins/total*100).toFixed(1) : "—"}<em>%</em>`;
    $("totalRounds").textContent = total; $("lossRate").textContent = pct(state.losses); $("drawRate").textContent = pct(state.draws);
    const max = Math.max(...MOVES.map(m=>state.frequencies[m]));
    $("mostUsed").textContent = total ? (max === 0 ? "—" : MOVES.filter(m=>state.frequencies[m]===max).map(m=>m[0].toUpperCase()+m.slice(1)).join(" / ")) : "—";
    $("accuracy").textContent = total ? pct(state.predictionCorrect) : "—";
    $("aiWinRate").textContent = pct(state.losses);
    $("learningMode").textContent = total < 3 ? "COLD START" : "ADAPTIVE";
    $("moveBars").innerHTML = MOVES.map(m => `<div class="bar-row"><span>${m.toUpperCase()}</span><div class="bar-track"><div class="bar-fill ${m}-fill" style="width:${total ? state.frequencies[m]/total*100 : 0}%"></div></div><span>${state.frequencies[m]}</span></div>`).join("");
    $("historyCount").textContent = `${state.history.length} SAVED`;
    $("historyList").innerHTML = state.history.length ? state.history.slice(0,10).map((r,i)=>`<div class="history-row"><span class="history-round">#${String(state.rounds-i).padStart(2,"0")}</span><span class="history-moves">You ${ICONS[r.player]} <span style="color:#727a95">vs</span> AI ${ICONS[r.ai]}</span><span class="history-moves">${r.player.toUpperCase()} / ${r.ai.toUpperCase()}</span><b class="history-result ${r.result}">${r.result.toUpperCase()}</b></div>`).join("") : '<div class="empty-state">No rounds yet. Your first match starts now.</div>';
    $("soundSetting").checked = state.settings.sound; $("animationSetting").checked = state.settings.animations;
    document.body.classList.toggle("reduced-motion", !state.settings.animations);
  }

  function showIntel(info) {
    $("intelLock").classList.add("hidden"); $("intelDetails").classList.remove("hidden");
    $("predictedMove").textContent = `${info.predicted[0].toUpperCase()+info.predicted.slice(1)} ${ICONS[info.predicted]}`;
    $("confidence").textContent = `${Math.round(info.confidence*100)}% estimate`;
    $("counterMove").textContent = `${info.ai[0].toUpperCase()+info.ai.slice(1)} ${ICONS[info.ai]}`;
    $("learningRounds").textContent = state.rounds;
    $("learningMode").textContent = info.mode;
    $("intelToggle").textContent = "Hide AI analysis ↗";
    $("intelToggle").setAttribute("aria-expanded","true");
    lastIntel = info;
  }

  function revealResult(playerMove) {
    const aiMove = committedAI.move;
    let result = playerMove === aiMove ? "draw" : BEATS[playerMove] === aiMove ? "win" : "loss";
    // Record whether the prediction itself was correct, independently of outcome.
    if (playerMove === committedAI.predicted) state.predictionCorrect++;
    state.rounds++;
    state.frequencies[playerMove]++;
    const previous = state.recentMoves[state.recentMoves.length-1];
    if (previous) state.transitions[previous][playerMove]++;
    state.recentMoves.push(playerMove); state.recentMoves = state.recentMoves.slice(-60);
    state[result === "win" ? "wins" : result === "loss" ? "losses" : "draws"]++;
    state.history.unshift({ player: playerMove, ai: aiMove, result, at: Date.now() });
    state.history = state.history.slice(0,30);
    save(); render();

    setMoveDisplay("playerReveal",playerMove,true); setMoveDisplay("aiReveal",aiMove,true);
    $("playerMoveName").textContent = playerMove.toUpperCase();
    $("aiMoveName").textContent = aiMove.toUpperCase();
    $("battleStatus").textContent = result === "win" ? "PLAYER WINS" : result === "loss" ? "AI WINS" : "DRAW";
    const banner = $("resultBanner");
    banner.className = `result-banner ${result}`;
    banner.textContent = result === "win" ? "You read the arena. Point to the player." : result === "loss" ? "Neuro-9 got the read this time." : "A perfect stalemate. No points this round.";
    $("battlefield").classList.toggle("win-flash", result==="win");
    $("battlefield").classList.toggle("loss-flash", result==="loss");
    playTone(result==="win"?740:result==="loss"?190:420,.22,result==="loss"?"triangle":"sine");
    if (result==="win" && state.settings.animations) particles();
    showIntel({ ...committedAI, ai: aiMove });
    $("playerStatus").textContent = result === "win" ? "Victory logged" : result === "loss" ? "Back to the drawing board" : "Even match";
    $("aiStatus").textContent = "Analysis updated";
    $("roundHint").textContent = "Next AI move is already being prepared.";
    roundLocked = false;
    $("movePicker").querySelectorAll("button").forEach(b=>b.disabled=false);
    commitAIMove(); // Next round is committed now, before the next player input.
  }

  function particles() {
    const arena = $("battlefield");
    for (let i=0;i<14;i++) {
      const p=document.createElement("i"); p.textContent="✦";
      Object.assign(p.style,{position:"absolute",left:`${12+Math.random()*76}%`,top:`${25+Math.random()*45}%`,color:i%2?"#80e0b0":"#a99bff",fontSize:`${8+Math.random()*9}px`,pointerEvents:"none",zIndex:3,transition:"transform .8s ease,opacity .8s ease"});
      arena.appendChild(p); requestAnimationFrame(()=>{p.style.transform=`translate(${(Math.random()-.5)*90}px,${-35-Math.random()*60}px) rotate(${Math.random()*180}deg)`;p.style.opacity="0";});
      setTimeout(()=>p.remove(),850);
    }
  }

  async function playRound(playerMove) {
    if (roundLocked || !committedAI) return;
    roundLocked = true;
    $("movePicker").querySelectorAll("button").forEach(b=>b.disabled=true);
    $("playerStatus").textContent = "Move locked";
    $("aiStatus").textContent = "Revealing move…";
    $("resultBanner").className="result-banner";
    $("resultBanner").textContent="Both moves are locked. Let's see what happens.";
    $("playerMoveName").textContent="LOCKED"; $("aiMoveName").textContent="LOCKED";
    setMoveDisplay("playerReveal",null,false); setMoveDisplay("aiReveal",null,false);
    $("battleStatus").textContent="BOTH MOVES LOCKED";
    const wait = ms => new Promise(resolve=>setTimeout(resolve,state.settings.animations?ms:Math.min(ms,80)));
    for (const n of [3,2,1]) {
      $("countdown").textContent=n; $("countdown").classList.remove("show"); void $("countdown").offsetWidth; $("countdown").classList.add("show");
      playTone(330+n*90,.08); await wait(650);
    }
    $("countdown").textContent=""; $("battleStatus").textContent="REVEALING";
    await wait(450);
    $("battleStatus").textContent="FIGHT!";
    await wait(300);
    revealResult(playerMove);
  }

  function openSettings(open) {
    $("settingsDrawer").classList.toggle("open",open); $("settingsBackdrop").classList.toggle("hidden",!open);
    $("settingsDrawer").setAttribute("aria-hidden",String(!open));
  }

  $("movePicker").addEventListener("click", e => {
    const btn=e.target.closest("[data-move]"); if(!btn || roundLocked)return;
    playTone(520,.06); playRound(btn.dataset.move);
  });
  $("settingsToggle").addEventListener("click",()=>openSettings(true));
  $("settingsClose").addEventListener("click",()=>openSettings(false));
  $("settingsBackdrop").addEventListener("click",()=>openSettings(false));
  $("soundSetting").addEventListener("change",e=>{state.settings.sound=e.target.checked;save();});
  $("animationSetting").addEventListener("change",e=>{state.settings.animations=e.target.checked;save();render();});
  $("intelToggle").addEventListener("click",()=>{
    if ($("intelDetails").classList.contains("hidden")) {
      if (!lastIntel) return toast("Finish a round to unlock analysis.");
      $("intelLock").classList.add("hidden"); $("intelDetails").classList.remove("hidden");
      $("intelToggle").textContent="Hide AI analysis ↗"; $("intelToggle").setAttribute("aria-expanded","true");
    } else {
      $("intelDetails").classList.add("hidden"); $("intelLock").classList.remove("hidden");
      $("intelToggle").textContent="Show AI analysis ↗"; $("intelToggle").setAttribute("aria-expanded","false");
    }
  });
  $("exportBtn").addEventListener("click",()=>{
    const blob=new Blob([JSON.stringify(state,null,2)],{type:"application/json"});
    const url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download="predictive-rps-stats.json";a.click();URL.revokeObjectURL(url);toast("Statistics exported.");
  });
  $("importFile").addEventListener("change",async e=>{
    const file=e.target.files[0];if(!file)return;
    try {
      const imported=validState(JSON.parse(await file.text()));
      if(!imported)throw new Error("Invalid save format");
      if(!confirm("Replace current stats and learning data with this imported save?"))return;
      state=imported;save();render();lastIntel=null;$("intelLock").classList.remove("hidden");$("intelDetails").classList.add("hidden");toast("Statistics imported.");
    } catch(err){toast("Import failed: invalid JSON or save format.");}
    e.target.value="";
  });
  $("resetBtn").addEventListener("click",()=>{
    if(!confirm("Reset all scores, history and learned AI patterns? This cannot be undone."))return;
    state=freshState();lastIntel=null;save();render();$("intelLock").classList.remove("hidden");$("intelDetails").classList.add("hidden");$("intelToggle").textContent="Show AI analysis ↗";$("intelToggle").setAttribute("aria-expanded","false");commitAIMove();$("resultBanner").textContent="Fresh match. Neuro-9 is back to cold start.";toast("All local game data reset.");
  });

  render();
  commitAIMove(); // The first move is committed before any player selection is accepted.
})();