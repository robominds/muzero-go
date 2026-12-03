# Reanalyse Implementation Plan

Mark Castelluccio, planned with Claude Code (AI-assisted).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Optional MuZero Reanalyse for muzero-go: a per-generation pass that re-searches older replay games with the current network, plus an optional blended value target.

**Architecture:** `GameRecord` gains a `reanalysed` flag (replay format 3) and `fillSample` blends z with the stored root value when asked. A new `reanalyseGames` in `selfplay.cpp` replays recorded moves in lockstep groups, searching each position without noise, and overwrites policies and root values in place. The trainer runs that pass between adding a generation's games and training, controlled by two config keys, and logs it.

**Tech Stack:** C++17, CMake, ctest (one executable per `tests/test_*.cpp`, plain `assert`, `-UNDEBUG`), `tests/fake_model.hpp` for search tests.

**Spec:** `docs/superpowers/specs/2026-12-03-reanalyse-design.md`

## Global Constraints

- Keys: `reanalyse_games` (int, default 0 = off, valid 0..`replay_games`) and `value_target_mix` (float, default 0, valid 0..1). Both may change on resume.
- Value target at position p < T: `(1 − λ)·z + λ·v` when λ > 0 and v is usable, else z exactly. v usable ⇔ `g.reanalysed || g.policyTrainedAt(p)`. Positions p ≥ T, masks, reward and policy targets are unchanged by λ.
- At λ = 0 the batch and every Rng draw are exactly today's (compute nothing new when λ == 0).
- Reanalysis: no root Dirichlet noise; `cfg.simulations`; root actions `rootLegalActions(game, noPassBefore)`; fresh root per position; the recorded move is applied whatever the search chose; positions p < T only; overwrite `policies[p]` and `rootValues[p]` at every p (opponent positions too); `policyMask`, `moves`, `stones`, `resultForBlack`, `trainValue` unchanged; set `reanalysed = true`.
- Picked games: from the games in the window before this generation's were added; `min(reanalyse_games, candidates)` uniformly without replacement, Rng `deriveSeed(cfg.seed, g, 5)`; search seed `deriveSeed(cfg.seed, g, 6)`; the network is the one that played generation g's self-play (before training).
- Results independent of `workers` (game i draws from `Rng(deriveSeed(seed, i))`; groups of `cfg.group` consecutive indices).
- log.csv columns, appended after all existing ones when `reanalyse_games > 0`: `reanalyse_games,reanalyse_positions,seconds_reanalyse,reanalyse_policy_change,reanalyse_value_change`. A resumed run with reanalyse on whose header lacks them gets them appended to the header line; earlier rows untouched.
- Replay format version 3: one u8 `reanalysed` (0/1, other values throw) after the train-value flag; versions 1 and 2 load with `reanalysed = false`.
- With both keys at defaults, checkpoints, log.csv and SGFs are byte-identical to the build before this change. (Ruling: state.bin's replay section moves to format 3 regardless, one extra byte per game; the league change set the same precedent.)
- Repo hygiene: no host names, user names, IPs, `/Users/` or `/home/<name>` paths, or `clusteruser` in committed files. Builds use `nice -n 10` and `-j6`. Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. A league game reanalysed where the bot passed early under `no_pass_before`: the forced move must still be applied and the game must not end early or crash (test in Task 2).
2. A capped game (ended by the move cap, not passes): reanalysis searches p < T only and the record keeps `endedByPasses() == false` (test in Task 2).
3. `reanalyse_games` larger than the candidate count (e.g. the first generations, or a window smaller than one generation's games): picks all candidates, no crash (test in Task 3).
4. λ > 0 on a league game not yet reanalysed: opponent positions keep z, learner positions blend (test in Task 1).
5. Resume that turns reanalyse on mid-run: header gains the columns once, not again on a second resume (test in Task 3).

---

### Task 1: Record flag, replay format 3, value blend

**Files:**
- Modify: `include/mzgo/game_record.hpp`, `src/game_record.cpp` (fillSample), `include/mzgo/replay_buffer.hpp`, `src/replay_buffer.cpp`
- Test: `tests/test_game_record.cpp`, `tests/test_replay_buffer.cpp`

**Interfaces:**
- Produces:
  - `bool GameRecord::reanalysed = false;` (comment: every root value is the learner's search, from reanalysis)
  - `bool GameRecord::searchValueUsableAt(int p) const` → `reanalysed || policyTrainedAt(p)`
  - `void fillSample(const GameRecord& g, int t, int K, int history, bool passPlane, int sym, Rng& rng, TrainBatch& batch, int b, float valueMix = 0.0f);`
  - `void ReplayBuffer::sampleBatch(int B, int K, int history, bool passPlane, bool augment, Rng& rng, TrainBatch& out, float valueMix = 0.0f) const;`
  - `GameRecord& ReplayBuffer::mutableGame(int i);` (prefix sums unaffected: moves never change)

- [ ] **Step 1: Write failing tests** in `tests/test_game_record.cpp`:
  - `test_value_mix_blend`: a self-play record (empty policyMask) ended by passes, rootValues set to known values (e.g. 0.2 at every p), resultForBlack = +1. With valueMix 0.5, slot k (p = t+k < T) target == 0.5·outcomeFor(p) + 0.5·0.2 (exact float arithmetic as `(1 - m) * z + m * v`); p ≥ T targets equal those at valueMix 0 (absorbing 0).
  - `test_value_mix_zero_identical`: for several (t, sym) the whole TrainBatch at valueMix 0 equals the call without the argument, and the Rng state afterwards is equal (draw one more number from each and compare).
  - `test_value_mix_league_unreanalysed`: policyMask alternating 1/0, rootValues 0.6 everywhere, valueMix 1.0: positions with mask 1 get target 0.6, mask 0 get z; after setting `reanalysed = true`, every p < T gets 0.6.
  - `test_value_mix_capped`: a capped game (not ended by passes), valueMix 1.0: p < T blended, p == T target stays `outcomeFor(T)`, p > T value mask 0.
  - `test_value_mix_train_value_off`: `trainValue = false`, valueMix 0.5: every value mask 0.
- [ ] **Step 2:** Add to `tests/test_replay_buffer.cpp`: `test_replay_v3_roundtrip_reanalysed` (two games, one with `reanalysed = true`, save/load, flags preserved, other fields as in the v2 tests); `test_replay_v2_loads_unreanalysed` (hand-written version-2 bytes like `test_replay_v1_loads` does for v1, loads with `reanalysed == false`); a bad flag byte (2) throws `std::runtime_error`; `test_mutable_game` (change `policies` through `mutableGame(0)`, `game(0)` sees it, `positions()` unchanged).
- [ ] **Step 3: Run, expect compile failure:** `nice -n 10 cmake --build build -j6 2>&1 | tail -5`
- [ ] **Step 4: Implement.** Blend only inside `if (valueMix > 0.0f && g.searchValueUsableAt(p))` for p < T. Bump `kVersion` to 3; write the u8 after the train-value flag; read it only when version ≥ 3. Update the format comment in `replay_buffer.hpp`. `sampleBatch` passes valueMix through.
- [ ] **Step 5: Run:** `nice -n 10 cmake --build build -j6 && ctest --test-dir build -R "test_game_record|test_replay_buffer|test_trainer" --output-on-failure` — all pass (test_trainer covers state.bin round trips).
- [ ] **Step 6: Commit** `git commit -m "GameRecord.reanalysed (replay format 3) and value_target_mix blend in fillSample"`

### Task 2: `reanalyseGames`

**Files:**
- Modify: `include/mzgo/selfplay.hpp`, `src/selfplay.cpp`
- Test: `tests/test_selfplay.cpp`

**Interfaces:**
- Consumes: `GameRecord::reanalysed`, `GameRecord::searchValueUsableAt(int)` (Task 1).
- Produces (in `selfplay.hpp`):
```cpp
struct ReanalyseStats {
    double seconds = 0;        // wall time of the call
    int games = 0;
    long positions = 0;        // searches run (sum of T)
    double policyChange = 0;   // mean over positions where policyTrainedAt(p) of 0.5·Σ|new − old|
    double valueChange = 0;    // mean over positions where the old v was usable of |new v − old v|
};
// Re-searches every position p < T of each record with `model`, overwriting
// policies[p] and rootValues[p] in place and setting reanalysed. No root
// noise whatever cfg.mcts.addNoise says; cfg.mcts.simulations, cfg.noPassBefore,
// cfg.maxMoves and cfg.group apply. records[i] draws from Rng(deriveSeed(seed, i));
// groups of cfg.group consecutive indices go to `workers` threads, so the
// result does not depend on `workers`. Pointers must be distinct and non-null.
void reanalyseGames(const Model& model, const SelfPlayConfig& cfg, const std::vector<GameRecord*>& records,
                    uint64_t seed, int workers, ReanalyseStats* stats = nullptr);
```

- [ ] **Step 1: Write failing tests** in `tests/test_selfplay.cpp` using the fake model (a root hook giving a non-uniform policy and a nonzero value, so changes are visible):
  - `test_reanalyse_overwrites_targets`: play 4 self-play games, copy them, reanalyse the copies with a different fake (different root value). Each copy: `reanalysed`; `moves`, `stones`, `resultForBlack`, `policyMask`, `trainValue` equal to the original; `policies` and `rootValues` sizes unchanged; every policy row sums to 1 (±1e-5) with mass only on `rootLegalActions` of the replayed position; rootValues differ from the originals. Stats: `games == 4`, `positions == Σ T`.
  - `test_reanalyse_no_noise`: the same input reanalysed with `cfg.mcts.addNoise = true` and `false` gives identical records.
  - `test_reanalyse_workers_independent`: 9 games, group 2, workers 1 vs 3: identical records and identical stats except `seconds`.
  - `test_reanalyse_league_record`: league games against the random bot with `noPassBefore` set so the learner may not pass early (reuse `test_league_random_bot_never_passes_early`'s setup or one where the bot's recorded move is a pass before noPassBefore): reanalysis completes, `policyMask` unchanged, opponent positions now have policy rows summing to 1, length unchanged.
  - `test_reanalyse_capped_game`: a game stopped by a small `maxMoves`: reanalysed with the same maxMoves, `endedByPasses()` still false, `rootValues.size() == T`.
  - `test_reanalyse_stats`: one game reanalysed twice with the same model: second call `policyChange == 0` and `valueChange == 0`.
- [ ] **Step 2: Run, expect compile failure:** `nice -n 10 cmake --build build -j6 2>&1 | tail -5`
- [ ] **Step 3: Implement** a `reanalyseGroup` beside `playGroup`: per record a `Game(record.boardSize, record.komi, cfg.maxMoves)` and a `Search` built from a copy of `cfg.mcts` with `addNoise = false`; each step batches root initial inferences and one simulation per unfinished search exactly as `playGroup` does (learner session only); when a search finishes, compute the stats deltas against the stored row and value (old v usable ⇔ the record's `reanalysed` as it was when the call began `|| policyTrainedAt(p)`; set `reanalysed = true` only when the record is finished), write the new row and value, then `game.play(record.moves[p])`; a record is done when p reaches T. Reduce stats in record order like `reduceStats`.
- [ ] **Step 4: Run:** `nice -n 10 cmake --build build -j6 && ctest --test-dir build -R test_selfplay --output-on-failure` — pass.
- [ ] **Step 5: Commit** `git commit -m "reanalyseGames: re-search stored games in lockstep groups"`

### Task 3: Config keys, trainer pass, logging, docs

**Files:**
- Modify: `include/mzgo/config.hpp`, `src/config.cpp`, `src/trainer.cpp`, `apps/train.cpp` (usage text), `README.md` (keys and log columns)
- Test: `tests/test_config.cpp`, `tests/test_trainer.cpp`

**Interfaces:**
- Consumes: `reanalyseGames`, `ReanalyseStats` (Task 2); `sampleBatch(..., valueMix)`, `mutableGame` (Task 1).
- Produces: `int RunConfig::reanalyseGames = 0; float RunConfig::valueTargetMix = 0.0f;` keys `reanalyse_games`, `value_target_mix`; `logHeader(int K, bool league, bool reanalyse)`.

- [ ] **Step 1: Write failing tests.**
  - `tests/test_config.cpp`: both keys parse and print in `configToString`; validation rejects `reanalyse_games = -1`, `reanalyse_games = replay_games + 1`, `value_target_mix = -0.1` and `1.5`; defaults 0.
  - `tests/test_trainer.cpp`:
    - `test_reanalyse_generation`: tiny run (the helpers the other tests use), `reanalyse_games = 3`, `value_target_mix = 0.5`, 3 generations: log header ends with the five columns; generation 1's row has `reanalyse_games` 0 (no candidates yet), later rows > 0 and ≤ 3; some games in `replay()` have `reanalysed == true`; none of the last generation's own games do.
    - `test_reanalyse_more_than_candidates`: `reanalyse_games` = `replay_games` with a window that holds fewer older games: picks all candidates, no crash.
    - `test_reanalyse_resume_matches_uninterrupted`: like `test_resume_matches_uninterrupted` with reanalyse on: checkpoints and log rows identical (seconds columns excluded as that test already does).
    - `test_reanalyse_threads_independent`: like `test_threads_independent` with reanalyse on.
    - `test_reanalyse_turned_on_at_resume`: run 1 generation with defaults, resume with `reanalyse_games=2`, run 1: header gained the five columns once, row 1 unchanged; resume again (still on), run 1: header unchanged.
    - `test_reanalyse_defaults_identical`: extend or mirror an existing determinism test to show that a run with the two keys explicitly set to 0 produces the same checkpoints and log.csv as one without them.
- [ ] **Step 2: Run, expect failure:** `nice -n 10 cmake --build build -j6 2>&1 | tail -5`
- [ ] **Step 3: Implement.**
  - Config: two keys (Int, Float), validation as in Global Constraints, comment lines in `config.hpp` like the league keys.
  - `runGeneration`, between step 2 (replay add) and step 3 (training): `added = records.size() + leagueRecords.size()` (count before moving); candidates are indices `[0, max(0, replay_.games() − added))`; pick `min(reanalyseGames, candidates)` by partial Fisher–Yates with `Rng(deriveSeed(cfg_.seed, g, 5))`, sort the picks ascending, collect `&replay_.mutableGame(i)`; build `NetworkModel(*net_, *backend_)` and call `reanalyseGames(model, sp, picks, deriveSeed(cfg_.seed, g, 6), workers, &rstats)`. Skip all of it when `reanalyseGames == 0`.
  - Training: pass `cfg_.valueTargetMix` to `sampleBatch`.
  - Log: `logHeader(K, league, cfg.reanalyseGames > 0)` at startNew; in `resume`, when `cfg.reanalyseGames > 0` and the header's first line does not end with `,reanalyse_value_change`, rewrite the first line with the five names appended (atomically, rest of file unchanged). Each row appends the five values when `cfg_.reanalyseGames > 0` (games, positions, seconds, policy change, value change via `num`). Summary line appends `, reanalyse <games> games <seconds>s (policy change <x>, value change <y>)` when on.
  - `apps/train.cpp` usage: the two keys, one line each. `README.md`: the two keys in the keys list with the defaults and the rule for usable v; the five log columns in the log.csv description.
- [ ] **Step 4: Run the whole suite:** `nice -n 10 cmake --build build -j6 && ctest --test-dir build --output-on-failure` — all pass.
- [ ] **Step 5: Hygiene check:** `git diff main --stat` and `git diff main | grep -nE "/Users/|/home/|clusteruser"` → no output.
- [ ] **Step 6: Commit** `git commit -m "Reanalyse: reanalyse_games and value_target_mix keys, the per-generation pass, log columns"`
