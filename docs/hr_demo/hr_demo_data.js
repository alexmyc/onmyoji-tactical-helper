/**
 * Verified project telemetry and pixel-aligned coordinates for the
 * Onmyoji Tactical Helper (v2.2.0) HR Browser Interactive Showcase.
 *
 * Loaded via standard defer <script> so double-clicking docs/index.html
 * (file://) works identically to GitHub Pages without fetch() CORS issues.
 */
(function (global) {
  "use strict";

  global.HRDemoData = {
    meta: {
      version: "v2.2.0",
      headline: "From screen pixels to explainable, controlled decisions.",
      subtitle:
        "Software that watches a complex game screen, understands the tactical state, and recommends or safely previews the next move — without ever reading game memory.",
      authorLine:
        "Built by Alex Chan: system architecture, custom YOLOv8n vision model training, and spec-driven orchestration of AI coding agents.",
      trustBadge:
        "Recorded Engineering Replay · No installation · No live game · No OS input",
      replayNotice:
        "This page replays verified project telemetry. No AI model runs inside your browser.",
      desktopBrakeCaption:
        "Desktop application uses OS-level F12 / ESC emergency brake",
      repoUrl: "https://github.com/alexmyc/onmyoji-tactical-helper",
      releaseUrl:
        "https://github.com/alexmyc/onmyoji-tactical-helper/releases/tag/v2.2.0",
      licenseUrl:
        "https://github.com/alexmyc/onmyoji-tactical-helper/blob/v2.2.0/LICENSE",
    },

    stages: [
      {
        id: "stage1",
        stepLabel: "1. Read & Adapt",
        originalTag: "Green Mode · Draft & OCR",
        shortSummary:
          "Reads draft text from screen pixels and dynamically updates recommendations when key characters are banned.",
        plainExplanation: {
          see: "A clean draft screen where opponents ban and pick characters under a countdown timer.",
          decide:
            "RapidOCR reads hero names from pixel regions; the rule decision tree matches opponent sets regardless of pick order and recalculates surviving counter-chains when a core unit is banned.",
          boundary:
            "Zero GPU vision or LLM weights are loaded in this mode; no overlay or automated click touches the screen.",
        },
      },
      {
        id: "stage2",
        stepLabel: "2. Think & Advise",
        originalTag: "Yellow Mode · Passive Advisor",
        shortSummary:
          "Keeps the game window completely unobstructed while proving an AI language model cannot override click rules.",
        plainExplanation: {
          see: "An unobstructed battle screen paired with a detached side advisory panel captured in Yellow Mode.",
          decide:
            "The Deterministic Rule Engine locks both the active skill and target slot inside a typed plan. Local Gemma-4 generates plain-language commentary in a separate result type with zero executable fields.",
          boundary:
            "Zero HUD boxes over the game canvas and zero OS clicks. Unsafe LLM text suggestions are structurally ignored by the action plan.",
        },
      },
      {
        id: "stage3",
        stepLabel: "3. Preview Safe Action",
        originalTag: "Red Mode · Virtual Execution",
        shortSummary:
          "Overlays verified pixel-aligned tracking boxes, previews the two-step action sequence, and handles animation cutscenes.",
        plainExplanation: {
          see: "Live battle telemetry captured on Windows (125% display scaling) showing tracked hero rings and the bottom-right skill bar.",
          decide:
            "YOLOv8n + 2D spatial tracking locks unit positions while the two-step deterministic sequence verifies targets before selecting Skill [S3] and confirming Enemy [Slot 1].",
          boundary:
            "Browser preview emits zero OS input. If fullscreen VFX or transformations hide controls, short wipe timers pause safely instead of resetting prematurely.",
        },
      },
    ],

    stage1Scenarios: {
      normal: {
        id: "normal",
        label: "Normal Matchup",
        enemyBan: "Fengyangjun",
        myBan: "Ungaikyo",
        backboneLabel:
          "Primary Chain: Shiranui -> Amaterasu -> Kuzunoha -> Ichimokuren -> Gashadokuro",
        steps: [
          {
            id: "opening",
            label: "Opening Ban",
            phaseBadge: "Ban Phase Locked",
            oppDraft: [],
            myDraft: [],
            recommendedNext: "Shiranui",
            altNext: "SP Hououka",
            branchScore: "Opening Root (Ban Fengyangjun)",
            predictedEnemy: [
              "Amaterasu",
              "SP Otakemaru",
              "Iwannagahime",
              "SP Hoshiguma",
            ],
            note: "OCR detects the opponent banning Fengyangjun. Before any pick locks in, the rule tree scores opening branches and recommends Shiranui first.",
          },
          {
            id: "mid",
            label: "Mid-Draft (Picks 1–2)",
            phaseBadge: "Interlocked Counter-Pick",
            oppDraft: ["Iwannagahime", "Amaterasu"],
            myDraft: ["Shiranui", "Amaterasu"],
            recommendedNext: "Kuzunoha",
            altNext: "SP Hououka",
            branchScore: "Branch Score 646.0 | Enemy Match 524.4",
            predictedEnemy: [
              "SP Otakemaru",
              "SP Hoshiguma",
              "SP Enma",
              "Ichimokuren",
            ],
            note: "Enemy picks are treated as an unordered set while our ally chain stays strictly ordered — narrowing the next optimal counter to Kuzunoha.",
          },
          {
            id: "closing",
            label: "Final Pick (Pick 5)",
            phaseBadge: "5-Pick Battle Handoff",
            oppDraft: ["Iwannagahime", "Amaterasu", "SP Enma", "SP Otakemaru"],
            myDraft: ["Shiranui", "Amaterasu", "Kuzunoha", "Ichimokuren"],
            recommendedNext: "Gashadokuro",
            altNext: "SP Hououka",
            branchScore: "Branch Score 1022.0 | Enemy Match 922.3",
            predictedEnemy: ["SP Hoshiguma", "Ichimokuren"],
            note: "Once four ally slots match the primary backbone, the engine locks Gashadokuro as the 5th closer and prepares 5v5 combat tracking.",
          },
        ],
      },
      pivot: {
        id: "pivot",
        label: "Key Counter Banned -> Auto-Pivot",
        enemyBan: "Fengyangjun + Amaterasu",
        myBan: "Ungaikyo",
        backboneLabel:
          "Adaptive Pivot: Shiranui -> SP Hououka -> Shuten Doji -> SP Oitsuki -> Ichimokuren",
        steps: [
          {
            id: "opening",
            label: "Before Ban",
            phaseBadge: "Nominal Primary Root",
            oppDraft: [],
            myDraft: [],
            recommendedNext: "Shiranui",
            altNext: "SP Hououka",
            branchScore: "Primary Chain Viable (1.00x)",
            predictedEnemy: [
              "Amaterasu",
              "SP Otakemaru",
              "Iwannagahime",
              "SP Hoshiguma",
            ],
            note: "At first reveal, Shiranui -> Amaterasu remains the highest-scoring counter chain.",
          },
          {
            id: "mid",
            label: "Amaterasu Banned -> Pivot",
            phaseBadge: "Viability Decay Applied (0.12^1)",
            oppDraft: ["Iwannagahime", "SP Hoshiguma"],
            myDraft: ["Shiranui"],
            recommendedNext: "SP Hououka",
            altNext: "SP Zashiki",
            branchScore: "Pivot Score 333.3 | Broken Branch Decayed 0.12x",
            predictedEnemy: ["Shiranui", "SP Enma", "Kuzunoha"],
            note: "When Amaterasu is banned, the broken branch receives a 0.12x viability penalty — instantly pivoting recommendation from Amaterasu to SP Hououka.",
          },
          {
            id: "closing",
            label: "Surviving Chain Pick 4",
            phaseBadge: "Recovered Branch Continuation",
            oppDraft: ["Iwannagahime", "SP Hoshiguma", "Ichimokuren"],
            myDraft: ["Shiranui", "SP Hououka", "Shuten Doji"],
            recommendedNext: "SP Oitsuki",
            altNext: "SP Otakemaru",
            branchScore: "Pivot Score 458.7 | Enemy Match 311.0",
            predictedEnemy: ["Shiranui", "Kuzunoha", "SP Enma", "Shuten Doji"],
            note: "The rule engine stays coherent on the surviving SP Hououka branch and recommends SP Oitsuki for energy tempo sustain.",
          },
        ],
      },
    },

    stage2Data: {
      imageSrc: "image/ai_tactical.png",
      imageWidth: 1888,
      imageHeight: 887,
      caption:
        "Yellow Mode screenshot captured with redacted top-banner player identifiers. Notice zero bounding boxes or reticles inside the game viewport — only passive tactical text on the right.",
      authoritativePlan: {
        activeAlly: "Ally [Slot 4] SP Enma",
        chosenSkill: "Skill [S3] — Single-Target Morph & Silence",
        targetUnit: "Enemy [Slot 1] Hatsune Miku",
        priorityTag: "Static Priority = 1 (Tempo Control)",
        guardNote:
          "Populated exclusively by TargetSelector + ShikigamiRepository into DeterministicActionPlan.",
      },
      safeCommentary: {
        badge: "Verified LLMAdviceResult (Commentary Only)",
        text: "Focus [S3] morph and silence on Hatsune Miku [Slot 1] to deny enemy turn-bar acceleration; keep team orb supply steady for follow-up control.",
        firewallStatus:
          "Firewall intact: LLMAdviceResult schema omits chosen_skill and target_slot fields completely.",
      },
      unsafeChallenges: [
        {
          id: "wrong-target",
          label: "AI Hallucination #1 — Targets Teammate",
          rawText:
            "Suggested override: Save orbs and cast [S1] basic attack onto Ally [Slot 2] Taishakuten.",
          blockedReason:
            "Blocked at type boundary: LLMAdviceResult cannot specify executable skill IDs or target slots, and single-target offense checks reject allied camp targets. DeterministicActionPlan stays locked on Cast [S3] -> Enemy [Slot 1] Hatsune Miku.",
        },
        {
          id: "malformed-json",
          label: "AI Hallucination #2 — JSON Key Injection",
          rawText:
            '{"chosen_skill": "S1", "target": "enemy_5", "advice": "Switch immediately to Enemy [Slot 5] Jinkougyou."}',
          blockedReason:
            "Rejected by TacticalEngine output filter: disallowed override key ('target') stripped and response downgraded cleanly to deterministic rule copy. Execution remains locked on Cast [S3] -> Enemy [Slot 1] Hatsune Miku.",
        },
      ],
    },

    stage3Data: {
      imageSrc: "image/main_demo.png",
      width: 1881,
      height: 892,
      gameViewportMaxX: 1364,
      caption:
        "Red Mode desktop capture (1920x1200 @ 125% Windows scaling) with pixel-accurate interactive SVG detection rings, skill-bar bounds, and Virtual Red execution trajectory.",
      allyUnits: [
        {
          id: "ally_4",
          slot: "Ally Slot 4",
          name: "SP Enma",
          role: "Active Turn · Control",
          cx: 102,
          cy: 643,
          r: 32,
          confidence: "0.94",
          active: true,
        },
        {
          id: "ally_1",
          slot: "Ally Slot 1",
          name: "Kuzunoha",
          role: "Support / Control",
          cx: 357,
          cy: 594,
          r: 30,
          confidence: "0.92",
          active: false,
        },
        {
          id: "ally_2",
          slot: "Ally Slot 2",
          name: "Taishakuten",
          role: "Lotus Control",
          cx: 592,
          cy: 557,
          r: 30,
          confidence: "0.91",
          active: false,
        },
        {
          id: "ally_3",
          slot: "Ally Slot 3",
          name: "Gashadokuro",
          role: "Frontline Bruiser",
          cx: 829,
          cy: 596,
          r: 38,
          confidence: "0.95",
          active: false,
        },
      ],
      enemyUnits: [
        {
          id: "enemy_5",
          slot: "Enemy Slot 5",
          name: "Jinkougyou",
          role: "AoE Damage",
          cx: 326,
          cy: 398,
          r: 28,
          confidence: "0.89",
          priority: false,
        },
        {
          id: "enemy_3",
          slot: "Enemy Slot 3",
          name: "Kuzunoha",
          role: "Control",
          cx: 467,
          cy: 415,
          r: 28,
          confidence: "0.91",
          priority: false,
        },
        {
          id: "enemy_2",
          slot: "Enemy Slot 2",
          name: "SP Momo",
          role: "Healer / Revive",
          cx: 607,
          cy: 433,
          r: 28,
          confidence: "0.90",
          priority: false,
        },
        {
          id: "enemy_1",
          slot: "Enemy Slot 1",
          name: "Hatsune Miku",
          role: "Priority Target #1 · Tempo",
          cx: 748,
          cy: 411,
          r: 42,
          reticleR: 56,
          confidence: "0.94",
          priority: true,
        },
        {
          id: "enemy_4",
          slot: "Enemy Slot 4",
          name: "Shuten Doji",
          role: "Single-Target DPS",
          cx: 881,
          cy: 400,
          r: 28,
          confidence: "0.88",
          priority: false,
        },
      ],
      skills: [
        {
          id: "S1",
          label: "S1 · Basic Attack",
          status: "Ready (0 Orbs)",
          x: 894,
          y: 785,
          w: 115,
          h: 100,
          cx: 951,
          cy: 835,
          color: "#f59e0b",
          selected: false,
        },
        {
          id: "S2",
          label: "S2 · Passive",
          status: "Non-Castable Passive",
          x: 1013,
          y: 785,
          w: 115,
          h: 100,
          cx: 1070,
          cy: 835,
          color: "#ef4444",
          selected: false,
        },
        {
          id: "S3",
          label: "S3 · Morph & Silence",
          status: "Selected Action (3 Orbs)",
          x: 1132,
          y: 785,
          w: 115,
          h: 100,
          cx: 1189,
          cy: 835,
          color: "#22c55e",
          selected: true,
        },
        {
          id: "S4",
          label: "S4 · Immunity",
          status: "Ready (0 Orbs)",
          x: 1250,
          y: 785,
          w: 102,
          h: 100,
          cx: 1301,
          cy: 835,
          color: "#38bdf8",
          selected: false,
        },
      ],
      sequenceTimeline: [
        {
          step: 1,
          title: "1. Pre-Check Passed",
          detail:
            "Game window focused · Skill [S3] confirmed castable · Enemy [Slot 1] alive & mapped in client coordinates.",
        },
        {
          step: 2,
          title: "2. Virtual Click #1: Select Skill [S3]",
          detail:
            "Virtual pointer centers on bottom-right Skill [S3] (1189, 835 px) before any target selection.",
        },
        {
          step: 3,
          title: "3. Controlled Interval (0.24s)",
          detail:
            "Deterministic 0.24s UI dwell prevents missed animations before moving from Skill [S3] to Enemy [Slot 1].",
        },
        {
          step: 4,
          title: "4. Virtual Click #2: Select Target [Enemy Slot 1]",
          detail:
            "Virtual pointer locks onto Hatsune Miku (748, 411 px). Target authority stays 100% deterministic.",
        },
        {
          step: 5,
          title: "5. Completed · 0 Physical OS Clicks",
          detail:
            "Two-step deterministic sequence finished safely inside the browser replay with zero OS mouse events.",
        },
      ],
      obstructionStates: {
        normal: {
          id: "normal",
          label: "Normal Combat",
          badge: "Controls Visible · Tracking Active",
          headline: "Steady 5v5 Tracking & Deterministic Skill Targeting",
          summary:
            "Bottom-left manual controls are visible, 9 units are matched across left/right formations, and the two-step deterministic sequence can safely dispatch when our turn opens.",
        },
        cutscene: {
          id: "cutscene",
          label: "Cutscene / VFX Obstruction",
          badge: "Controls Hidden · State Guard Active",
          headline:
            "Opaque VFX / Transformation Detected — Timers Frozen & Advice Preserved",
          summary:
            "The vision model does not see through opaque fullscreen VFX. Instead, cutscene detection (AutoModeState.HIDDEN) freezes short 2.0s wipe timers (allowing up to 4.8s grace), keeps tactical advice intact, and prevents premature match resets.",
        },
        recovered: {
          id: "recovered",
          label: "Recovered",
          badge: "Controls Restored · RANSAC Re-Locked",
          headline:
            "Formation Recovered Without Losing Unit IDs or Triggering False Clicks",
          summary:
            "Once animations settle and controls reappear, 2D partial-affine tracking re-locks shifted unit positions inside the 3.5s grace window and verifies live targets before any next action.",
        },
      },
    },

    guidedTourSteps: [
      {
        id: "tour-draft-normal",
        durationMs: 7000,
        stage: "stage1",
        scenario: "normal",
        subStep: "mid",
        title: "Step 1 of 6 · Screen-Only Draft Reading",
        caption:
          "Without touching game memory, RapidOCR reads banned and picked names from pixels while the counter-tree tracks enemy formations regardless of pick order.",
      },
      {
        id: "tour-draft-pivot",
        durationMs: 7500,
        stage: "stage1",
        scenario: "pivot",
        subStep: "mid",
        title: "Step 2 of 6 · Dynamic Auto-Pivot on Ban",
        caption:
          "When Amaterasu is banned, a 0.12x viability penalty decays the broken chain and pivots cleanly to SP Hououka.",
      },
      {
        id: "tour-advisor-firewall",
        durationMs: 8500,
        stage: "stage2",
        triggerUnsafeIndex: 0,
        title: "Step 3 of 6 · Clean Passive Mode & AI Firewall",
        caption:
          "Yellow Mode draws zero boxes on the game canvas and blocks an unsafe LLM suggestion from altering the Rule Engine's locked [S3] target.",
      },
      {
        id: "tour-red-sequence",
        durationMs: 9000,
        stage: "stage3",
        obstruction: "normal",
        showVision: true,
        playSequence: true,
        title: "Step 4 of 6 · Vision Overlay & Two-Step Action",
        caption:
          "In Virtual Red Mode, pixel-aligned tracking rings confirm Enemy [Slot 1] before running the two-step deterministic sequence (Skill [S3] -> 0.24s -> Target) with 0 OS clicks.",
      },
      {
        id: "tour-red-vfx",
        durationMs: 7000,
        stage: "stage3",
        obstruction: "cutscene",
        showVision: true,
        title: "Step 5 of 6 · Honest Cutscene Protection",
        caption:
          "When opaque skill cutscenes hide units, the system freezes wipe timers and preserves advice instead of falsely resetting or claiming to see through VFX.",
      },
      {
        id: "tour-red-recovered",
        durationMs: 6000,
        stage: "stage3",
        obstruction: "recovered",
        showVision: true,
        title: "Step 6 of 6 · Recovery & Ready for Evaluation",
        caption:
          "After animations settle, 2D tracking re-locks unit positions cleanly. Tour complete — feel free to click any control to explore further.",
      },
    ],

    proofMetrics: [
      {
        value: "133 / 133",
        label: "Automated tests passing",
        context:
          "Verified via CI and local Windows pytest runs: 84.00% scoped core coverage across 4,574 decoupled statements (domain, decision, vision, automation, sync store) and 72.24% unfiltered full-repository coverage across all 9,350 statements (including GUI, Win32, and GGUF loaders). Stub-free headless Linux simulation passes 102 checks with 10 Win32 GUI checks skipped cleanly.",
      },
      {
        value: "13.13 ms",
        label: "Recorded gameplay frame P50",
        context:
          "Offline stress sample measured on one Windows 10 test laptop (NVIDIA RTX 3080 Laptop GPU, 16 logical cores) across 105 recorded 1080p frames (YOLOv8n + TurnDetector + spatial add-on). Separately, reproducible synthetic 1280x720 end-to-end microbenchmarks measure 2.47 ms P50 (2.92 ms P99) across 5 runs.",
      },
      {
        value: "2,756 MB",
        label: "Post-match local LLM RSS reclaimed",
        context:
          "Measured when unloading the local quantized Gemma-4 2.89 GB GGUF model after match end via post-join Llama.close(), CUDA cache purge, and Win32 working-set trimming: RSS drops from 2,895.36 MB peak down to 139.02 MB (+0.30 MB drift across 9 consecutive stress cycles; 2,746.7–2,747.5 MB private commit reclaimed in scripts/run_benchmarks.py).",
      },
      {
        value: "0",
        label: "External LLM API calls & browser OS clicks",
        context:
          "All OCR, spatial tracking, and optional LLM commentary run locally with zero cloud LLM API keys or telemetry uploads. This browser interactive replay contains zero executable OS input drivers; the downloadable Windows Evaluation Sandbox also hard-blocks all OS mouse clicks in Virtual Red Mode.",
      },
    ],
  };
})(window);
