/**
 * Interactive Replay Controller for Onmyoji Tactical Helper (v2.2.0) HR Showcase.
 *
 * - Zero auto-play on load.
 * - Single centralized AnimationController prevents overlapping timers or ghost cursors.
 * - Binds Escape (Esc) cleanly for Stop Replay; NEVER binds F12 (preserves DevTools).
 * - Honors prefers-reduced-motion and supports keyboard hover/focus inspection.
 */
(function () {
  "use strict";

  var SVG_NS = "http://www.w3.org/2000/svg";

  function byId(id) {
    return document.getElementById(id);
  }

  function prefersReducedMotion() {
    return (
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );
  }

  function scrollElementIntoView(el, blockMode) {
    if (!el || typeof el.scrollIntoView !== "function") {
      return;
    }
    try {
      el.scrollIntoView({
        behavior: prefersReducedMotion() ? "auto" : "smooth",
        block: blockMode || "nearest",
      });
    } catch (err) {
      el.scrollIntoView(true);
    }
  }

  function isCompactMobileViewport() {
    if (typeof window.matchMedia === "function") {
      return window.matchMedia("(max-width: 639px)").matches;
    }
    return window.innerWidth < 640;
  }

  function extractShortCode(prefix, slotText, fallbackIdx) {
    var m = String(slotText || "").match(/(\d+)/);
    return prefix + (m ? m[1] : String(fallbackIdx));
  }

  function AnimationController() {
    this._timeouts = [];
    this._rafs = [];
  }

  AnimationController.prototype.setTimeout = function (fn, delayMs) {
    var id = window.setTimeout(fn, delayMs);
    this._timeouts.push(id);
    return id;
  };

  AnimationController.prototype.requestAnimationFrame = function (fn) {
    var id = window.requestAnimationFrame(fn);
    this._rafs.push(id);
    return id;
  };

  AnimationController.prototype.clearAll = function () {
    for (var i = 0; i < this._timeouts.length; i += 1) {
      window.clearTimeout(this._timeouts[i]);
    }
    for (var j = 0; j < this._rafs.length; j += 1) {
      window.cancelAnimationFrame(this._rafs[j]);
    }
    this._timeouts = [];
    this._rafs = [];
  };

  function createSvgEl(tag, attrs) {
    var el = document.createElementNS(SVG_NS, tag);
    for (var key in attrs) {
      if (Object.prototype.hasOwnProperty.call(attrs, key)) {
        el.setAttribute(key, String(attrs[key]));
      }
    }
    return el;
  }

  function initShowcase() {
    var data = window.HRDemoData;
    if (!data) {
      return;
    }

    var anim = new AnimationController();
    var state = {
      stageId: "stage1",
      scenarioKey: "normal",
      draftStepKey: "mid",
      unsafeIndex: -1,
      showVision: true,
      obstructionKey: "normal",
      sequenceActive: false,
      sequenceStopped: false,
      activeSeqStep: 0,
      tour: {
        active: false,
        paused: false,
        stepIndex: 0,
        stepStartedAt: 0,
        remainingMs: 0,
      },
    };

    var dom = {
      announcer: byId("live-announcer"),
      visualStageCard: document.querySelector(".visual-stage-card"),
      stageButtons: document.querySelectorAll(".stage-btn"),
      stagePanels: {
        stage1: byId("view-stage1"),
        stage2: byId("view-stage2"),
        stage3: byId("view-stage3"),
      },
      stageKicker: byId("stage-kicker"),
      stageHeading: byId("stage-heading"),
      stageSafetyBadge: byId("stage-safety-badge"),
      explainSee: byId("explain-see"),
      explainDecide: byId("explain-decide"),
      explainBoundary: byId("explain-boundary"),
      sidebarStage1: byId("sidebar-stage1-note"),
      sidebarFirewall: byId("sidebar-firewall"),
      sidebarTimeline: byId("sidebar-timeline"),
      // Stage 1
      draftBoard: byId("draft-board"),
      btnScenarioNormal: byId("btn-scenario-normal"),
      btnScenarioPivot: byId("btn-scenario-pivot"),
      draftStepBtns: document.querySelectorAll("[data-draft-step]"),
      draftEnemyBan: byId("draft-enemy-ban"),
      draftMyBan: byId("draft-my-ban"),
      draftPhaseBadge: byId("draft-phase-badge"),
      draftOppList: byId("draft-opp-list"),
      draftAllyList: byId("draft-ally-list"),
      draftOppPreds: byId("draft-opp-preds"),
      draftBackbone: byId("draft-backbone-label"),
      draftRecBox: byId("draft-rec-box"),
      draftScoreBadge: byId("draft-score-badge"),
      draftAltPick: byId("draft-alt-pick"),
      draftNextPick: byId("draft-next-pick"),
      draftStepNote: byId("draft-step-note"),
      // Stage 2 Firewall
      btnUnsafeAi: byId("btn-unsafe-ai"),
      btnResetLlm: byId("btn-reset-llm"),
      fwRuleBox: byId("fw-rule-box"),
      fwLockStatus: byId("fw-lock-status"),
      fwLlmBox: byId("fw-llm-box"),
      fwLlmBadge: byId("fw-llm-badge"),
      fwLlmText: byId("fw-llm-text"),
      fwLlmResult: byId("fw-llm-result"),
      // Stage 3
      svgStageWrap: byId("svg-stage-wrap"),
      stage3Legend: byId("stage3-legend"),
      btnVisionOn: byId("btn-vision-on"),
      btnVisionOff: byId("btn-vision-off"),
      obstructionBtns: document.querySelectorAll("[data-obstruction]"),
      btnPlaySequence: byId("btn-play-sequence"),
      btnStopReplay: byId("btn-stop-replay"),
      dryrunStrip: byId("stage3-dryrun-banner"),
      playbackStatus: byId("stage3-playback-status"),
      svgVisionLayer: byId("svg-vision-layer"),
      svgCutsceneVeil: byId("svg-cutscene-veil"),
      svgFlightArc: byId("svg-flight-arc"),
      svgRippleSkill: byId("svg-ripple-skill"),
      svgRippleTarget: byId("svg-ripple-target"),
      svgCursor: byId("svg-cursor"),
      inspectedUnitText: byId("inspected-unit-text"),
      obsCard: byId("obstruction-card"),
      obsBadge: byId("obs-badge"),
      obsHeadline: byId("obs-headline"),
      obsSummary: byId("obs-summary"),
      seqTimelineItems: document.querySelectorAll("#seq-timeline .seq-item"),
      // Guided Tour
      btnStartTour: byId("btn-start-tour"),
      tourBar: byId("tour-bar"),
      tourStepTitle: byId("tour-step-title"),
      tourStepCaption: byId("tour-step-caption"),
      tourDots: byId("tour-dots"),
      btnTourPause: byId("btn-tour-pause"),
      btnTourSkip: byId("btn-tour-skip"),
      btnTourExit: byId("btn-tour-exit"),
      // Proof Metrics
      metricsGrid: byId("metrics-grid"),
    };

    function announce(msg) {
      if (dom.announcer) {
        dom.announcer.textContent = msg;
      }
    }

    function dismissTourBar() {
      dom.tourBar.classList.add("is-hidden");
      document.body.classList.remove("tour-active");
      dom.btnStartTour.setAttribute("aria-pressed", "false");
    }

    function cancelGuidedTour(reasonMsg) {
      var wasVisible =
        state.tour.active ||
        (dom.tourBar && !dom.tourBar.classList.contains("is-hidden"));
      state.tour.active = false;
      state.tour.paused = false;
      dismissTourBar();
      if (wasVisible && reasonMsg) {
        announce(reasonMsg);
      }
    }

    function resetSequenceVisuals(statusText, stoppedFlag) {
      anim.clearAll();
      state.sequenceActive = false;
      state.sequenceStopped = Boolean(stoppedFlag);
      state.activeSeqStep = 0;

      dom.svgCursor.setAttribute("opacity", "0");
      dom.svgCursor.setAttribute("transform", "translate(1189, 835)");
      dom.svgFlightArc.setAttribute("opacity", "0");
      dom.svgRippleSkill.setAttribute("opacity", "0");
      dom.svgRippleSkill.setAttribute("r", "24");
      dom.svgRippleTarget.setAttribute("opacity", "0");
      dom.svgRippleTarget.setAttribute("r", "28");

      dom.dryrunStrip.classList.toggle("is-stopped", Boolean(stoppedFlag));
      dom.playbackStatus.textContent =
        statusText ||
        "Ready — press Play Two-Step Sequence or inspect any unit ring below";
      renderSequenceTimeline(0);
    }

    function renderSequenceTimeline(activeStep) {
      for (var i = 0; i < dom.seqTimelineItems.length; i += 1) {
        var item = dom.seqTimelineItems[i];
        var num = Number(item.getAttribute("data-seq"));
        item.classList.toggle("is-current", num === activeStep);
        item.classList.toggle("is-complete", activeStep > 0 && num < activeStep);
      }
    }

    function renderHeroAndMetrics() {
      byId("trust-badge").textContent = data.meta.trustBadge;
      byId("replay-notice").textContent = data.meta.replayNotice;
      byId("hero-headline").textContent = data.meta.headline;
      byId("hero-subtitle").textContent = data.meta.subtitle;
      byId("hero-author").textContent = data.meta.authorLine;
      byId("desktop-brake-caption").textContent = data.meta.desktopBrakeCaption;
      byId("stage2-caption").textContent = data.stage2Data.caption;

      dom.metricsGrid.innerHTML = "";
      for (var i = 0; i < data.proofMetrics.length; i += 1) {
        var m = data.proofMetrics[i];
        var card = document.createElement("article");
        card.className = "metric-card";

        var valEl = document.createElement("div");
        valEl.className = "metric-value";
        valEl.textContent = m.value;

        var lblEl = document.createElement("div");
        lblEl.className = "metric-label";
        lblEl.textContent = m.label;

        var details = document.createElement("details");
        details.className = "metric-details";
        var summary = document.createElement("summary");
        summary.textContent = "View test context";
        var p = document.createElement("p");
        p.textContent = m.context;
        details.appendChild(summary);
        details.appendChild(p);

        card.appendChild(valEl);
        card.appendChild(lblEl);
        card.appendChild(details);
        dom.metricsGrid.appendChild(card);
      }
    }

    function renderStage1() {
      var scenario = data.stage1Scenarios[state.scenarioKey];
      var steps = scenario.steps;
      var stepObj = steps[1];
      for (var i = 0; i < steps.length; i += 1) {
        if (steps[i].id === state.draftStepKey) {
          stepObj = steps[i];
          break;
        }
      }

      dom.btnScenarioNormal.classList.toggle("is-active", state.scenarioKey === "normal");
      dom.btnScenarioPivot.classList.toggle("is-active", state.scenarioKey === "pivot");
      for (var j = 0; j < dom.draftStepBtns.length; j += 1) {
        var sb = dom.draftStepBtns[j];
        sb.classList.toggle(
          "is-active",
          sb.getAttribute("data-draft-step") === state.draftStepKey
        );
      }

      dom.draftEnemyBan.textContent = scenario.enemyBan;
      dom.draftMyBan.textContent = scenario.myBan;
      dom.draftPhaseBadge.textContent = stepObj.phaseBadge;
      dom.draftBackbone.textContent = scenario.backboneLabel;

      function fillChipList(ul, items, emptyLabel) {
        ul.innerHTML = "";
        if (!items || !items.length) {
          var emptyLi = document.createElement("li");
          emptyLi.className = "hero-pill hero-pill-muted";
          emptyLi.textContent = emptyLabel;
          ul.appendChild(emptyLi);
          return;
        }
        for (var k = 0; k < items.length; k += 1) {
          var li = document.createElement("li");
          li.className = "hero-pill";
          li.textContent = items[k];
          ul.appendChild(li);
        }
      }

      fillChipList(dom.draftOppList, stepObj.oppDraft, "Waiting for enemy pick 1...");
      fillChipList(dom.draftAllyList, stepObj.myDraft, "Waiting for ally pick 1...");

      dom.draftOppPreds.textContent = stepObj.predictedEnemy.join(", ");
      dom.draftScoreBadge.textContent = stepObj.branchScore;
      dom.draftAltPick.textContent = stepObj.altNext;
      dom.draftNextPick.textContent = stepObj.recommendedNext;
      dom.draftStepNote.textContent = stepObj.note;
      dom.draftRecBox.classList.toggle("is-pivot", state.scenarioKey === "pivot");
    }

    function renderSafeLlmBox(s2) {
      dom.fwLlmBox.classList.remove("is-blocked");
      dom.fwLlmBadge.className = "fw-tag fw-tag-amber";
      dom.fwLlmBadge.textContent = s2.safeCommentary.badge;
      dom.fwLlmText.textContent = s2.safeCommentary.text;
      dom.fwLlmResult.textContent = s2.safeCommentary.firewallStatus;
      dom.fwLockStatus.textContent =
        "Action Plan Locked: Cast [S3] -> Enemy [Slot 1] Hatsune Miku";
      dom.btnResetLlm.classList.add("is-hidden");
    }

    function renderStage2Firewall() {
      var s2 = data.stage2Data;
      var challenges = s2.unsafeChallenges;

      if (state.unsafeIndex < 0) {
        renderSafeLlmBox(s2);
      } else {
        var ch = challenges[state.unsafeIndex % challenges.length];
        dom.fwLlmBox.classList.add("is-blocked");
        dom.fwLlmBadge.className = "fw-tag fw-tag-red";
        dom.fwLlmBadge.textContent = "Unsafe Suggestion Blocked";
        dom.fwLlmText.textContent = ch.label + ": " + ch.rawText;
        dom.fwLlmResult.textContent = ch.blockedReason;
        dom.fwLockStatus.textContent =
          "Action Plan Unchanged: Cast [S3] -> Enemy [Slot 1] Hatsune Miku";
        dom.btnResetLlm.classList.remove("is-hidden");
      }
    }

    function buildStage3SvgMarkers() {
      var s3 = data.stage3Data;
      var layer = dom.svgVisionLayer;
      var compact = isCompactMobileViewport();
      layer.innerHTML = "";

      function attachInspect(group, summaryText) {
        group.setAttribute("tabindex", "0");
        group.setAttribute("role", "button");
        group.setAttribute("aria-label", summaryText);
        group.classList.add("svg-marker");
        var updateInspect = function () {
          dom.inspectedUnitText.textContent = summaryText;
        };
        group.addEventListener("mouseenter", updateInspect);
        group.addEventListener("focus", updateInspect);
        group.addEventListener("click", updateInspect);
        group.addEventListener("keydown", function (ev) {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            updateInspect();
          }
        });
      }

      // Enemy units (red + gold reticle on Enemy Slot 1)
      for (var i = 0; i < s3.enemyUnits.length; i += 1) {
        var eu = s3.enemyUnits[i];
        var g = createSvgEl("g", {});
        var strokeCol = eu.priority ? "#fbbf24" : "#ef4444";
        var eCode = extractShortCode("E", eu.slot, i + 1);
        var summary =
          eu.slot +
          " · " +
          eu.name +
          " (" +
          eu.role +
          ") · Tracked on 1881x892 Frame";

        g.appendChild(
          createSvgEl("circle", {
            class: "marker-focus-ring",
            cx: eu.cx,
            cy: eu.cy,
            r: (eu.reticleR || eu.r) + 10,
            fill: "none",
            stroke: "#ffffff",
            "stroke-width": 4,
          })
        );
        g.appendChild(
          createSvgEl("circle", {
            cx: eu.cx,
            cy: eu.cy,
            r: eu.r,
            fill: eu.priority ? "rgba(251, 191, 36, 0.14)" : "rgba(239, 68, 68, 0.12)",
            stroke: strokeCol,
            "stroke-width": eu.priority ? 4 : 3,
          })
        );
        if (eu.priority && eu.reticleR) {
          g.appendChild(
            createSvgEl("circle", {
              cx: eu.cx,
              cy: eu.cy,
              r: eu.reticleR,
              fill: "none",
              stroke: "#fbbf24",
              "stroke-width": 3,
              "stroke-dasharray": "10 6",
            })
          );
        }
        var labelW = compact ? (eu.priority ? 118 : 86) : (eu.priority ? 250 : 196);
        var labelH = compact ? 50 : 28;
        var labelY = compact
          ? eu.cy - (eu.reticleR || eu.r) - labelH - 10
          : eu.cy - eu.r - 36;
        g.appendChild(
          createSvgEl("rect", {
            x: eu.cx - labelW / 2,
            y: labelY,
            width: labelW,
            height: labelH,
            rx: compact ? 10 : 6,
            fill: "rgba(11, 16, 32, 0.92)",
            stroke: strokeCol,
            "stroke-width": compact ? 3 : 1.8,
          })
        );
        var txtAttrs = {
          class: "svg-unit-label",
          x: eu.cx,
          y: labelY + (compact ? 37 : 19),
          "text-anchor": "middle",
          fill: eu.priority ? "#fde68a" : "#fecaca",
          "font-size": compact ? 36 : 15,
          "font-weight": 700,
          "font-family": "system-ui, sans-serif",
        };
        if (compact) {
          txtAttrs["paint-order"] = "stroke";
          txtAttrs.stroke = "#0b1020";
          txtAttrs["stroke-width"] = 7;
          txtAttrs["stroke-linejoin"] = "round";
        }
        var txt = createSvgEl("text", txtAttrs);
        txt.textContent = compact
          ? eu.priority
            ? eCode + " ★"
            : eCode
          : eu.priority
            ? "PRIORITY: " + eu.name
            : eCode + " · " + eu.name;
        g.appendChild(txt);
        attachInspect(g, summary);
        layer.appendChild(g);
      }

      // Ally units (cyan)
      for (var j = 0; j < s3.allyUnits.length; j += 1) {
        var au = s3.allyUnits[j];
        var ag = createSvgEl("g", {});
        var allyCol = au.active ? "#38bdf8" : "#22d3ee";
        var aCode = extractShortCode("A", au.slot, j + 1);
        var aSummary =
          au.slot +
          " · " +
          au.name +
          " (" +
          au.role +
          ") · Tracked on 1881x892 Frame";

        ag.appendChild(
          createSvgEl("circle", {
            class: "marker-focus-ring",
            cx: au.cx,
            cy: au.cy,
            r: au.r + 10,
            fill: "none",
            stroke: "#ffffff",
            "stroke-width": 4,
          })
        );
        ag.appendChild(
          createSvgEl("circle", {
            cx: au.cx,
            cy: au.cy,
            r: au.r,
            fill: "rgba(56, 189, 248, 0.14)",
            stroke: allyCol,
            "stroke-width": au.active ? 4.5 : 3,
          })
        );
        var aLabelW = compact ? (au.active ? 118 : 86) : (au.active ? 228 : 196);
        var aLabelH = compact ? 50 : 28;
        var aLabelX = Math.max(8, au.cx - aLabelW / 2);
        var aLabelY = compact
          ? au.cy - au.r - aLabelH - 10
          : au.cy - au.r - 36;
        ag.appendChild(
          createSvgEl("rect", {
            x: aLabelX,
            y: aLabelY,
            width: aLabelW,
            height: aLabelH,
            rx: compact ? 10 : 6,
            fill: "rgba(11, 16, 32, 0.92)",
            stroke: allyCol,
            "stroke-width": compact ? 3 : 1.8,
          })
        );
        var aTxtAttrs = {
          class: "svg-unit-label",
          x: aLabelX + aLabelW / 2,
          y: aLabelY + (compact ? 37 : 19),
          "text-anchor": "middle",
          fill: "#bae6fd",
          "font-size": compact ? 36 : 15,
          "font-weight": 700,
          "font-family": "system-ui, sans-serif",
        };
        if (compact) {
          aTxtAttrs["paint-order"] = "stroke";
          aTxtAttrs.stroke = "#0b1020";
          aTxtAttrs["stroke-width"] = 7;
          aTxtAttrs["stroke-linejoin"] = "round";
        }
        var aTxt = createSvgEl("text", aTxtAttrs);
        aTxt.textContent = compact
          ? au.active
            ? aCode + " ★"
            : aCode
          : au.active
            ? "ACTIVE: " + au.name
            : aCode + " · " + au.name;
        ag.appendChild(aTxt);
        attachInspect(ag, aSummary);
        layer.appendChild(ag);
      }

      // Bottom-Right Skill Bar Boxes (S1..S4)
      for (var s = 0; s < s3.skills.length; s += 1) {
        var sk = s3.skills[s];
        var sg = createSvgEl("g", {});
        var skSummary = sk.label + " · " + sk.status;

        sg.appendChild(
          createSvgEl("rect", {
            class: "marker-focus-ring",
            x: sk.x - 4,
            y: sk.y - 4,
            width: sk.w + 8,
            height: sk.h + 8,
            rx: 10,
            fill: "none",
            stroke: "#ffffff",
            "stroke-width": 4,
          })
        );
        sg.appendChild(
          createSvgEl("rect", {
            x: sk.x,
            y: sk.y,
            width: sk.w,
            height: sk.h,
            rx: 8,
            fill: sk.selected ? "rgba(34, 197, 94, 0.14)" : "rgba(15, 23, 42, 0.12)",
            stroke: sk.color,
            "stroke-width": sk.selected ? 4 : 2.5,
          })
        );
        var sPillW = compact ? (sk.selected ? 110 : 96) : 64;
        var sPillH = compact ? 48 : 22;
        var sPillX = compact
          ? Math.min(1360 - sPillW, Math.max(8, sk.cx - sPillW / 2))
          : sk.cx - 32;
        var sPillY = compact ? sk.y - sPillH - 6 : sk.y - 26;
        sg.appendChild(
          createSvgEl("rect", {
            x: sPillX,
            y: sPillY,
            width: sPillW,
            height: sPillH,
            rx: compact ? 8 : 5,
            fill: "rgba(11, 16, 32, 0.94)",
            stroke: sk.color,
            "stroke-width": compact ? 2.8 : 1.6,
          })
        );
        var sTxtAttrs = {
          class: "svg-skill-label",
          x: sPillX + sPillW / 2,
          y: sPillY + (compact ? 35 : 16),
          "text-anchor": "middle",
          fill: "#ffffff",
          "font-size": compact ? 36 : 14,
          "font-weight": 700,
          "font-family": "system-ui, sans-serif",
        };
        if (compact) {
          sTxtAttrs["paint-order"] = "stroke";
          sTxtAttrs.stroke = "#0b1020";
          sTxtAttrs["stroke-width"] = 7;
          sTxtAttrs["stroke-linejoin"] = "round";
        }
        var sTxt = createSvgEl("text", sTxtAttrs);
        sTxt.textContent = sk.selected ? sk.id + " ★" : sk.id;
        sg.appendChild(sTxt);
        attachInspect(sg, skSummary);
        layer.appendChild(sg);
      }
    }

    function renderStage3Legend() {
      if (!dom.stage3Legend) {
        return;
      }
      var s3 = data.stage3Data;
      dom.stage3Legend.innerHTML = "";

      function slotNum(item) {
        var m = String(item.slot || item.id || "").match(/(\d+)/);
        return m ? Number(m[1]) : 99;
      }

      function addRow(groupLabel, items) {
        var row = document.createElement("div");
        row.className = "legend-row";
        var title = document.createElement("span");
        title.className = "legend-group-title";
        title.textContent = groupLabel;
        row.appendChild(title);

        for (var i = 0; i < items.length; i += 1) {
          (function (entry) {
            var btn = document.createElement("button");
            btn.type = "button";
            btn.className = "legend-chip " + entry.chipClass;
            btn.setAttribute("aria-label", entry.summary);

            var codeSpan = document.createElement("span");
            codeSpan.className = "legend-code";
            codeSpan.textContent = entry.code;

            var nameText = document.createTextNode(" " + entry.label);
            btn.appendChild(codeSpan);
            btn.appendChild(nameText);

            var inspectFn = function () {
              dom.inspectedUnitText.textContent = entry.summary;
            };
            btn.addEventListener("click", inspectFn);
            btn.addEventListener("focus", inspectFn);
            row.appendChild(btn);
          })(items[i]);
        }
        dom.stage3Legend.appendChild(row);
      }

      var enemiesSorted = s3.enemyUnits.slice().sort(function (a, b) {
        return slotNum(a) - slotNum(b);
      });
      var enemyItems = [];
      for (var e = 0; e < enemiesSorted.length; e += 1) {
        var eu = enemiesSorted[e];
        var eCode = extractShortCode("E", eu.slot, e + 1);
        enemyItems.push({
          code: eu.priority ? eCode + " ★" : eCode,
          label: eu.name,
          chipClass: eu.priority ? "legend-chip-priority" : "legend-chip-enemy",
          summary:
            eu.slot +
            " · " +
            eu.name +
            " (" +
            eu.role +
            ") · Tracked on 1881x892 Frame",
        });
      }
      addRow("Enemies", enemyItems);

      var alliesSorted = s3.allyUnits.slice().sort(function (a, b) {
        return slotNum(a) - slotNum(b);
      });
      var allyItems = [];
      for (var a = 0; a < alliesSorted.length; a += 1) {
        var au = alliesSorted[a];
        var aCode = extractShortCode("A", au.slot, a + 1);
        allyItems.push({
          code: au.active ? aCode + " ★" : aCode,
          label: au.name,
          chipClass: "legend-chip-ally",
          summary:
            au.slot +
            " · " +
            au.name +
            " (" +
            au.role +
            ") · Tracked on 1881x892 Frame",
        });
      }
      addRow("Allies", allyItems);

      var skillItems = [];
      for (var k = 0; k < s3.skills.length; k += 1) {
        var sk = s3.skills[k];
        var shortDesc = sk.label.replace(/^S\d+\s*·\s*/, "");
        skillItems.push({
          code: sk.selected ? sk.id + " ★" : sk.id,
          label: shortDesc,
          chipClass: sk.selected ? "legend-chip-skill-active" : "legend-chip-skill",
          summary: sk.label + " · " + sk.status,
        });
      }
      addRow("Skills", skillItems);
    }

    function renderStage3State() {
      dom.btnVisionOn.classList.toggle("is-active", state.showVision);
      dom.btnVisionOn.setAttribute("aria-pressed", String(state.showVision));
      dom.btnVisionOff.classList.toggle("is-active", !state.showVision);
      dom.btnVisionOff.setAttribute("aria-pressed", String(!state.showVision));
      dom.svgVisionLayer.classList.toggle("is-faded", !state.showVision);

      for (var i = 0; i < dom.obstructionBtns.length; i += 1) {
        var b = dom.obstructionBtns[i];
        b.classList.toggle(
          "is-active",
          b.getAttribute("data-obstruction") === state.obstructionKey
        );
      }

      var obs = data.stage3Data.obstructionStates[state.obstructionKey];
      dom.obsBadge.textContent = obs.badge;
      dom.obsHeadline.textContent = obs.headline;
      dom.obsSummary.textContent = obs.summary;
      dom.obsCard.classList.toggle("is-cutscene", state.obstructionKey === "cutscene");
      dom.obsCard.classList.toggle("is-recovered", state.obstructionKey === "recovered");
      dom.svgCutsceneVeil.classList.toggle("is-hidden", state.obstructionKey !== "cutscene");
    }

    function animatePoint(fromX, fromY, toX, toY, durationMs, onDone) {
      if (prefersReducedMotion()) {
        dom.svgCursor.setAttribute("transform", "translate(" + toX + ", " + toY + ")");
        if (onDone) {
          anim.setTimeout(onDone, 180);
        }
        return;
      }
      var startTime = performance.now();
      function frame(now) {
        if (!state.sequenceActive) {
          return;
        }
        var t = Math.min(1, (now - startTime) / durationMs);
        // Smooth cubic ease
        var ease = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
        var cx = fromX + (toX - fromX) * ease;
        var cy = fromY + (toY - fromY) * ease - Math.sin(t * Math.PI) * 90 * (fromX !== toX ? 1 : 0);
        dom.svgCursor.setAttribute("transform", "translate(" + cx.toFixed(1) + ", " + cy.toFixed(1) + ")");
        if (t < 1) {
          anim.requestAnimationFrame(frame);
        } else if (onDone) {
          onDone();
        }
      }
      anim.requestAnimationFrame(frame);
    }

    function triggerRipple(el, baseR) {
      if (prefersReducedMotion()) {
        el.setAttribute("opacity", "0.9");
        el.setAttribute("r", String(baseR + 12));
        return;
      }
      var start = performance.now();
      function step(now) {
        if (!state.sequenceActive) {
          return;
        }
        var t = Math.min(1, (now - start) / 480);
        el.setAttribute("r", String((baseR + t * 32).toFixed(1)));
        el.setAttribute("opacity", String((1 - t).toFixed(2)));
        if (t < 1) {
          anim.requestAnimationFrame(step);
        }
      }
      anim.requestAnimationFrame(step);
    }

    function playTwoStepSequence(fromGuidedTour) {
      if (!fromGuidedTour) {
        cancelGuidedTour("Guided tour paused for manual action preview.");
        scrollElementIntoView(byId("svg-stage-wrap"));
      }
      if (state.obstructionKey === "cutscene") {
        state.obstructionKey = "normal";
        renderStage3State();
      }
      resetSequenceVisuals("Step 1/5 · Running Pre-Check guards...", false);
      state.sequenceActive = true;
      state.activeSeqStep = 1;
      renderSequenceTimeline(1);
      announce("Starting two-step deterministic sequence preview. Zero physical OS clicks.");

      // Step 2: Select Skill [S3]
      anim.setTimeout(function () {
        if (!state.sequenceActive) {
          return;
        }
        state.activeSeqStep = 2;
        renderSequenceTimeline(2);
        dom.playbackStatus.textContent =
          "Step 2/5 · Virtual Click #1: Selecting Skill [S3] (1189, 835 px)...";
        dom.svgCursor.setAttribute("opacity", "1");
        animatePoint(1040, 680, 1189, 835, 720, function () {
          if (!state.sequenceActive) {
            return;
          }
          triggerRipple(dom.svgRippleSkill, 26);

          // Step 3: Controlled Interval (0.24s)
          anim.setTimeout(function () {
            if (!state.sequenceActive) {
              return;
            }
            state.activeSeqStep = 3;
            renderSequenceTimeline(3);
            dom.playbackStatus.textContent =
              "Step 3/5 · Controlled Interval (0.24s) before targeting...";
            dom.svgFlightArc.setAttribute("opacity", "0.95");

            // Step 4: Select Target Enemy [Slot 1]
            anim.setTimeout(function () {
              if (!state.sequenceActive) {
                return;
              }
              state.activeSeqStep = 4;
              renderSequenceTimeline(4);
              dom.playbackStatus.textContent =
                "Step 4/5 · Virtual Click #2: Confirming Enemy [Slot 1] Hatsune Miku...";
              animatePoint(1189, 835, 748, 411, 880, function () {
                if (!state.sequenceActive) {
                  return;
                }
                triggerRipple(dom.svgRippleTarget, 34);

                // Step 5: Completed
                anim.setTimeout(function () {
                  if (!state.sequenceActive) {
                    return;
                  }
                  state.activeSeqStep = 5;
                  renderSequenceTimeline(5);
                  state.sequenceActive = false;
                  dom.playbackStatus.textContent =
                    "Step 5/5 · Sequence Completed cleanly — 0 Physical OS Clicks emitted.";
                  announce("Two-step deterministic sequence completed with zero OS clicks.");
                }, 460);
              });
            }, 340);
          }, 380);
        });
      }, 650);
    }

    function stopReplayNow() {
      if (state.tour.active || (dom.tourBar && !dom.tourBar.classList.contains("is-hidden"))) {
        cancelGuidedTour("Guided tour stopped cleanly.");
      }
      resetSequenceVisuals(
        "Stopped safely by user control — cursor reset, 0 OS clicks emitted.",
        true
      );
      announce("Replay stopped cleanly. Zero OS clicks emitted.");
    }

    function switchStage(stageId, fromTour) {
      if (!fromTour) {
        cancelGuidedTour("Guided tour exited — manual stage selected.");
      }
      resetSequenceVisuals();
      state.stageId = stageId;

      for (var i = 0; i < dom.stageButtons.length; i += 1) {
        var btn = dom.stageButtons[i];
        var active = btn.getAttribute("data-stage") === stageId;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-selected", String(active));
      }

      for (var key in dom.stagePanels) {
        if (Object.prototype.hasOwnProperty.call(dom.stagePanels, key)) {
          dom.stagePanels[key].classList.toggle("is-hidden", key !== stageId);
        }
      }

      var meta = data.stages[0];
      for (var j = 0; j < data.stages.length; j += 1) {
        if (data.stages[j].id === stageId) {
          meta = data.stages[j];
          break;
        }
      }

      dom.stageKicker.textContent = meta.originalTag;
      dom.stageHeading.textContent = meta.stepLabel;
      dom.explainSee.textContent = meta.plainExplanation.see;
      dom.explainDecide.textContent = meta.plainExplanation.decide;
      dom.explainBoundary.textContent = meta.plainExplanation.boundary;

      dom.sidebarStage1.classList.toggle("is-hidden", stageId !== "stage1");
      dom.sidebarFirewall.classList.toggle("is-hidden", stageId !== "stage2");
      dom.sidebarTimeline.classList.toggle("is-hidden", stageId !== "stage3");

      if (stageId === "stage1") {
        dom.stageSafetyBadge.textContent = "0 GPU VRAM · 0 OS Input";
        renderStage1();
      } else if (stageId === "stage2") {
        dom.stageSafetyBadge.textContent = "0 In-Game Overlays · 0 OS Input";
        renderStage2Firewall();
      } else {
        dom.stageSafetyBadge.textContent = "Virtual Red Mode · 0 OS Input";
        renderStage3State();
      }
      announce("Switched to " + meta.stepLabel + ".");
      if (!fromTour) {
        scrollElementIntoView(dom.visualStageCard);
      }
    }

    // Guided Tour Logic (explicit start only; Pause/Resume/Skip/Exit + manual preemption)
    function renderTourDots() {
      dom.tourDots.innerHTML = "";
      var steps = data.guidedTourSteps;
      for (var i = 0; i < steps.length; i += 1) {
        (function (idx) {
          var b = document.createElement("button");
          b.type = "button";
          b.className = "tour-dot-btn";
          b.setAttribute("aria-label", "Jump to tour step " + (idx + 1));
          if (idx < state.tour.stepIndex) {
            b.classList.add("is-done");
          } else if (idx === state.tour.stepIndex) {
            b.classList.add("is-active");
          }
          b.addEventListener("click", function () {
            if (!state.tour.active) {
              return;
            }
            anim.clearAll();
            runTourStep(idx);
          });
          dom.tourDots.appendChild(b);
        })(i);
      }
    }

    function scheduleNextTourTick(delayMs) {
      state.tour.stepStartedAt = performance.now();
      state.tour.remainingMs = delayMs;
      anim.setTimeout(function () {
        if (!state.tour.active || state.tour.paused) {
          return;
        }
        var nextIdx = state.tour.stepIndex + 1;
        if (nextIdx >= data.guidedTourSteps.length) {
          state.tour.active = false;
          dom.btnStartTour.setAttribute("aria-pressed", "false");
          dom.tourStepTitle.textContent = "Guided Tour Complete";
          dom.tourStepCaption.textContent =
            "All 3 stages demonstrated with zero OS clicks. Click Exit or explore any button below.";
          announce("45 second guided tour complete.");
          return;
        }
        runTourStep(nextIdx);
      }, delayMs);
    }

    function scrollTourStepTarget(step) {
      var targetEl = dom.visualStageCard;
      if (step.stage === "stage1") {
        targetEl = dom.draftBoard || dom.visualStageCard;
      } else if (step.stage === "stage2") {
        if (
          window.innerWidth < 1100 &&
          typeof step.triggerUnsafeIndex === "number" &&
          step.triggerUnsafeIndex >= 0 &&
          dom.sidebarFirewall
        ) {
          targetEl = dom.sidebarFirewall;
        } else {
          targetEl = dom.visualStageCard;
        }
      } else if (step.stage === "stage3") {
        targetEl = dom.svgStageWrap || dom.visualStageCard;
      }
      window.requestAnimationFrame(function () {
        scrollElementIntoView(targetEl, "center");
      });
    }

    function runTourStep(idx) {
      var step = data.guidedTourSteps[idx];
      state.tour.stepIndex = idx;
      dom.tourStepTitle.textContent = step.title;
      dom.tourStepCaption.textContent = step.caption;
      dom.btnTourPause.textContent = state.tour.paused ? "Resume" : "Pause";
      renderTourDots();

      if (step.stage === "stage1") {
        state.scenarioKey = step.scenario || "normal";
        state.draftStepKey = step.subStep || "mid";
        switchStage("stage1", true);
      } else if (step.stage === "stage2") {
        state.unsafeIndex =
          typeof step.triggerUnsafeIndex === "number" ? step.triggerUnsafeIndex : -1;
        switchStage("stage2", true);
      } else {
        state.showVision = step.showVision !== false;
        state.obstructionKey = step.obstruction || "normal";
        switchStage("stage3", true);
        if (step.playSequence) {
          playTwoStepSequence(true);
        }
      }

      scrollTourStepTarget(step);

      if (!state.tour.paused) {
        scheduleNextTourTick(step.durationMs);
      } else {
        state.tour.remainingMs = step.durationMs;
      }
    }

    function startGuidedTour() {
      anim.clearAll();
      state.tour.active = true;
      state.tour.paused = false;
      dom.tourBar.classList.remove("is-hidden");
      document.body.classList.add("tour-active");
      dom.btnStartTour.setAttribute("aria-pressed", "true");
      runTourStep(0);
      announce("Started 45 second guided tour.");
    }

    // Event Bindings
    for (var i = 0; i < dom.stageButtons.length; i += 1) {
      (function (btn) {
        btn.addEventListener("click", function () {
          switchStage(btn.getAttribute("data-stage"), false);
        });
      })(dom.stageButtons[i]);
    }

    dom.btnScenarioNormal.addEventListener("click", function () {
      cancelGuidedTour("Manual scenario selected.");
      state.scenarioKey = "normal";
      renderStage1();
    });

    dom.btnScenarioPivot.addEventListener("click", function () {
      cancelGuidedTour("Manual scenario selected.");
      state.scenarioKey = "pivot";
      state.draftStepKey = "mid";
      renderStage1();
      announce("Amaterasu banned: viability penalty applied, pivoting to SP Hououka.");
    });

    for (var d = 0; d < dom.draftStepBtns.length; d += 1) {
      (function (sb) {
        sb.addEventListener("click", function () {
          cancelGuidedTour("Manual draft step selected.");
          state.draftStepKey = sb.getAttribute("data-draft-step");
          renderStage1();
        });
      })(dom.draftStepBtns[d]);
    }

    dom.btnUnsafeAi.addEventListener("click", function () {
      cancelGuidedTour("Manual firewall test triggered.");
      state.unsafeIndex += 1;
      renderStage2Firewall();
      scrollElementIntoView(dom.sidebarFirewall);
      announce("Unsafe AI suggestion blocked by Rule Engine boundary. Action plan unchanged.");
    });

    dom.btnResetLlm.addEventListener("click", function () {
      cancelGuidedTour("Manual firewall reset.");
      state.unsafeIndex = -1;
      renderStage2Firewall();
      announce("Reset local AI commentary to safe baseline.");
    });

    dom.btnVisionOn.addEventListener("click", function () {
      cancelGuidedTour("Manual vision overlay toggled on.");
      state.showVision = true;
      renderStage3State();
    });

    dom.btnVisionOff.addEventListener("click", function () {
      cancelGuidedTour("Manual vision overlay toggled off.");
      state.showVision = false;
      renderStage3State();
    });

    for (var o = 0; o < dom.obstructionBtns.length; o += 1) {
      (function (ob) {
        ob.addEventListener("click", function () {
          cancelGuidedTour("Manual obstruction state selected.");
          resetSequenceVisuals();
          state.obstructionKey = ob.getAttribute("data-obstruction");
          renderStage3State();
          announce(
            "State switched to " + data.stage3Data.obstructionStates[state.obstructionKey].label
          );
        });
      })(dom.obstructionBtns[o]);
    }

    dom.btnPlaySequence.addEventListener("click", function () {
      playTwoStepSequence(false);
    });

    dom.btnStopReplay.addEventListener("click", stopReplayNow);

    // Bind Escape ONLY for Stop Replay — NEVER bind F12 so browser DevTools remain untouched
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape") {
        stopReplayNow();
      }
    });

    dom.btnStartTour.addEventListener("click", function () {
      if (state.tour.active) {
        cancelGuidedTour("Guided tour exited.");
        resetSequenceVisuals();
      } else {
        startGuidedTour();
      }
    });

    dom.btnTourPause.addEventListener("click", function () {
      if (!state.tour.active) {
        return;
      }
      if (!state.tour.paused) {
        state.tour.paused = true;
        var elapsed = performance.now() - state.tour.stepStartedAt;
        state.tour.remainingMs = Math.max(1200, state.tour.remainingMs - elapsed);
        anim.clearAll();
        dom.btnTourPause.textContent = "Resume";
        announce("Guided tour paused.");
      } else {
        state.tour.paused = false;
        dom.btnTourPause.textContent = "Pause";
        var cur = data.guidedTourSteps[state.tour.stepIndex];
        if (cur.playSequence && state.stageId === "stage3") {
          playTwoStepSequence(true);
        }
        scheduleNextTourTick(state.tour.remainingMs);
        announce("Guided tour resumed.");
      }
    });

    dom.btnTourSkip.addEventListener("click", function () {
      if (!state.tour.active) {
        return;
      }
      anim.clearAll();
      var nextIdx = (state.tour.stepIndex + 1) % data.guidedTourSteps.length;
      runTourStep(nextIdx);
    });

    dom.btnTourExit.addEventListener("click", function () {
      cancelGuidedTour("Guided tour exited.");
      resetSequenceVisuals();
    });

    // Re-render responsive SVG markers when crossing the 640px mobile breakpoint
    if (typeof window.matchMedia === "function") {
      var mobileMq = window.matchMedia("(max-width: 639px)");
      var onBreakpointChange = function () {
        buildStage3SvgMarkers();
      };
      if (typeof mobileMq.addEventListener === "function") {
        mobileMq.addEventListener("change", onBreakpointChange);
      } else if (typeof mobileMq.addListener === "function") {
        mobileMq.addListener(onBreakpointChange);
      }
    }

    // Initial Calm Render (No auto-play!)
    renderHeroAndMetrics();
    buildStage3SvgMarkers();
    renderStage3Legend();
    renderStage1();
    renderStage2Firewall();
    renderStage3State();
    switchStage("stage1", true);
  }

  document.addEventListener("DOMContentLoaded", initShowcase);
})();
