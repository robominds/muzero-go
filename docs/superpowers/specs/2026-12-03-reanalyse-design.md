# Reanalyse: design

Mark Castelluccio, designed and written with Claude Code (AI-assisted).

## Why

The replay window holds 2,500 games and takes 400 new ones a generation, so
a game trains the network for about six generations. Its policy targets
are the visit counts of a search run by the network that played it, up to
six generations stale. Its value targets are the final result alone, which
carries the bias of the level the games were played at (`docs/results.md`,
"Why it loses as Black": self-play Black wins 48%, so the value rates
Black about 0.3 too high against stronger play). MuZero's Reanalyse
(Schrittwieser et al. 2020, Appendix H) re-runs the search on stored
positions with the latest network and trains on the fresh targets. Mark
wants it built, to learn what it does on Go, and tested from
`9x9-lgr400-s1` generation 650.

Goal: fresher policy targets from the current network, and optionally a
value target that blends the result with the search value.
Non-goals: changing how games are played; the paper's per-sample
reanalysis inside training; n-step value bootstrapping as in Atari
MuZero (Go games are short and the result is exact).
Anti-goal: a default that changes existing runs. With both new keys at
their defaults, every output is byte-identical to today's build.

## Approaches

1. **Per-generation pass (chosen).** After each generation's games are
   added, re-search a budgeted number of older games in the window with the
   current network and overwrite their stored targets. Cost is set by one
   key and is about that many self-play games' worth of search.
2. **Per-sample reanalysis (the paper's actor/learner form).** Search afresh
   for each sampled training position at batch time. With 400 steps × 256
   samples × 6 unroll positions × 200 simulations it is about five times
   this run's whole self-play search per generation on CPU. Rejected for
   cost.
3. **Value-only refresh (no search).** Re-evaluate stored positions with
   the network's value head and blend. Cheap, but it is not Reanalyse and
   gives no policy targets. Rejected.

Mark's choice (2026-12-03): build both target options, policy-only and
policy plus blended value, and test the blend at 0.5.

## The design

### Keys (`RunConfig`, config file, `--set`; both may change on resume)

- `reanalyse_games` (int, default 0 = off, 0..`replay_games`): games re-searched
  per generation.
- `value_target_mix` (float λ, default 0, 0..1): a position's value target
  is (1 − λ)·z + λ·v, where z is the result from the side to move's view
  (today's target) and v the stored root search value at that position, when
  v came from the learner's own search, at play or at reanalysis (below);
  otherwise z. The blend is applied when a batch is filled, from the stored
  z and v, so a change of λ on resume takes effect at once; at λ = 0 the
  batch and the Rng draws are exactly today's. Applies
  to every game in the window, reanalysed or not, so λ > 0 with
  `reanalyse_games = 0` is the Leela Zero / KataGo style blend on the
  self-play search values.

### When v is usable

`GameRecord` gains `bool reanalysed = false`. A stored root value is the
learner's search (possibly by a network a few generations old: that is the
Leela Zero / KataGo blend; reanalysis makes it current) when the game was reanalysed, or when `policyTrainedAt(p)`
(self-play positions, and the learner's own positions in league games). At
other positions (league opponents' moves: a bot's recorded 0, or an
earlier network's own search) the target stays z until the game is
reanalysed. Positions past T are unchanged (absorbing value 0, or z at
T for a capped game). `trainValue = false` still masks the value
everywhere in the game; reward and policy targets are unchanged by λ.

### The pass

Each generation, after the new self-play and league games are added and
before training:

- Candidates: games in the window that were there before this generation
  (never this generation's own, whose targets are already current).
- Pick `min(reanalyse_games, candidates)` of them uniformly at random
  without replacement, from an Rng derived from the run seed and the
  generation. A game may be picked again in a later generation.
- For each picked game, replay its recorded moves on a `Game` and at every
  position p < T run the search as the learner does in self-play
  (`simulations`, `rootLegalActions(game, no_pass_before)`), but **without
  root Dirichlet noise**. Store the visit distribution as `policies[p]` and
  the root value as `rootValues[p]`, at every position including league
  opponents' ones. Each position's search starts from a fresh root, as in
  self-play (no tree reuse). The recorded move is then applied to the `Game`
  whatever the search chose, even if it is outside the root's legal set
  (e.g. a bot's early pass under `no_pass_before`). A capped game has no
  search at T and its target there stays z. `policyMask` is not changed: opponent positions still do
  not train the policy. Set `reanalysed = true`.
- Batch it like self-play: a worker advances a group of games in lockstep,
  one simulation per step across the group, each move forced to the
  recorded one. Results are independent of the worker count.
- The network searched with is the one that played this generation's
  self-play (the one about to be trained).

### Logging

`log.csv`, when `reanalyse_games > 0`, appends after every existing column:
`reanalyse_games` (games done), `reanalyse_positions`, `seconds_reanalyse`,
`reanalyse_policy_change` (mean total variation distance between the old
and new policy rows, over positions the policy trains) and
`reanalyse_value_change` (mean |new v − old v| over positions where the old
v was usable). The generation's stdout line gains the same. Appending
keeps every existing column's index.

The header is written at run creation; a resumed run that turns
`reanalyse_games` on and whose header lacks these columns gets them appended
to the header line, and earlier rows stay shorter (Claude's call: it keeps
earlier rows byte-identical and lets the test run resume from an existing
log).

### Persistence

`state.bin`'s replay window stores `reanalysed` per game: replay format
version 3 (a u8 after the train-value flag). Versions 1 and 2 still load,
with `reanalysed = false`. Checkpoints (`.mzn`) are unchanged.

## The test run (after the code is merged)

`runs/9x9-rea-s1`, from `runs/9x9-lgr400-s1-state650.bin` (with its config,
log ≤ 650 and checkpoints 640–650), the same settings as
`9x9-lgr400-s1` generations 651–750 (league 0.5 of 400 games, random slot
with value targets, symmetry, the second learning rate cycle 0.002 → 0.0002)
plus `reanalyse_games = 200` and `value_target_mix = 0.5`, to generation 750.
That run's 651–750 is the control. Evaluations at 700 and 750: 200 games
against the random bot and `rollout:1000`, the pass check, and the
`alphazero-go` ladder (generations 50, 75, 100, 125, 150, 200) at 750, with
the color split, and the value check on Black (empty-board value and the
opening disagreement with `alphazero-go`). Generation 650's ladder is the
baseline. The run is exploratory, with no pass mark; the comparisons that
matter are against the control's generation 750 on the pooled score
against `alphazero-go` generations 100–200 (0.125; generation 650: 0.21),
the color split, and the bots.

## Left to the builder

The Rng stream layout, the function names and where the pass lives
(`selfplay.cpp` beside `playLeagueGames` is natural), how stats are
gathered, and tests: blend arithmetic at the edges (λ = 0, 1; masked
positions; capped and ended games), the picked-games rule, worker-count
independence, byte-identity with the keys at their defaults, and replay
format 2 → 3 loading.
