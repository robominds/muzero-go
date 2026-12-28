// Run configuration.
//
// One RunConfig holds every knob of a training run: the game, the network
// shape, self-play search, training and the arena. A run is described by a
// plain text file ("key = value" lines, '#' starts a comment) and any number
// of command-line overrides ("--set key=value"). Keeping the whole run in one
// printable struct makes an experiment reproducible: configToString() writes
// every key in a canonical form that parses back to an identical config.
//
// Keys are the snake_case spelling of the field names (boardSize -> board_size).
// The "architecture keys" are the ones that fix the shape of the network's
// weights and buffers (unroll_steps among them: batch norm keeps running
// statistics per unroll step); a checkpoint can only be loaded into a run
// that agrees on them.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace mzgo {

struct RunConfig {
    // run
    uint64_t seed = 1; int generations = 60; int workers = 0; int trainThreads = 0; std::string backend = "blas";
    // game
    int boardSize = 5; float komi = 24.5f; int maxMoves = 0;              // 0 -> 2*n*n
    // network (architecture keys)
    int history = 8, reprBlocks = 3, dynBlocks = 3, filters = 32, valueHidden = 32; bool rewardHead = false, passPlane = false;
    // search / self-play
    int gamesPerGeneration = 200, simulations = 200, selfplayGroup = 8;
    float dirichletScale = 10, noiseFraction = 0.25f; int temperatureMoves = 8;
    float pbCInit = 1.25f;              // c1 of the pUCT exploration term (self-play, league, reanalyse, arena); may change on resume
    bool unvisitedParentValue = false;  // true: an unvisited child is scored at its parent's mean value, not 0; may change on resume
    // league (league.hpp; league_size 0 = off). league_size cannot change on resume.
    int leagueSize = 0; float leagueFraction = 0.5f, leagueReplaceScore = 0.6f; int leagueMinGames = 20;
    bool leagueValue = true;   // false: league games give no value targets; may change on resume
    int leagueNetworkWins = 2; // consecutive generations a network member must be beaten to be replaced (1..2); may change on resume
    bool leagueResetOnReplace = true;   // a replacement clears every slot's strike; false: other slots keep theirs; may change on resume
    int leagueRandomSlots = 0;   // slots 0..N-1 always hold the random bot, never replaced (0..league_size); may change on resume
    bool leagueRandomValue = false;   // true: league games against a random member keep their value targets even with league_value=false; may change on resume
    // Reanalyse (selfplay.hpp reanalyseGames): each generation, re-search this many stored games with the network that just played; 0 = off (0..replay_games); may change on resume
    int reanalyseGames = 0;
    float valueTargetMix = 0.0f;   // 0..1: value target (1 - mix) * z + mix * v for positions whose search value v is usable; may change on resume
    int noPassBefore = 0;      // self-play/league: a searching player may not pass before this move (0 = off); may change on resume
    // training
    int replayGames = 2000, trainSteps = 200, batchSize = 128, unrollSteps = 5;
    float lrInit = 0.02f, lrDecayRate = 0.1f; int lrDecaySteps = 12000;
    int lrDecayStart = 0;      // training step the decay counts from (lr = lr_init before it); may change on resume
    float momentum = 0.9f, weightDecay = 1e-4f; bool symmetryAugment = false; bool bnCalibrate = false;
    // arena
    int arenaEvery = 1, arenaGames = 20, arenaGap = 5, arenaSimulations = 100, arenaTemperatureMoves = 2, rolloutBotSimulations = 200;
    // output
    int sgfPerGeneration = 2;

    // maxMoves, or 2*n*n when maxMoves is 0.
    int resolvedMaxMoves() const;
};

// All of these throw std::invalid_argument; the message names the offending key.
RunConfig parseConfigFile(const std::string& path);          // '#' comments, "key = value"
RunConfig parseConfigString(const std::string& text);        // same, from memory
void applyOverride(RunConfig& cfg, const std::string& keyEqualsValue);  // --set key=value
std::string configToString(const RunConfig& cfg);            // every key, canonical, re-parseable
std::vector<std::string> architectureKeys();                 // keys that fix the network's tensor shapes
void validate(const RunConfig& cfg);                         // range checks

}  // namespace mzgo
