// train: runs MuZero's generation loop (trainer.hpp) for a new or a resumed run.
//
//   train --config configs/5x5.cfg --run runs/name [--set key=value]...
//   train --resume runs/name [--set key=value]...
#include <cstdio>
#include <exception>
#include <iostream>
#include <string>
#include <vector>
#include "mzgo/config.hpp"
#include "mzgo/trainer.hpp"

using namespace mzgo;

namespace {

const char* const kUsage =
    "usage:\n"
    "  train --config FILE --run DIR [--set key=value]...\n"
    "  train --resume DIR [--set key=value]...\n"
    "\n"
    "A new run needs an empty or missing DIR; it saves FILE plus the overrides\n"
    "as DIR/config.cfg. --resume continues DIR from its state.bin; overrides may\n"
    "change any key but the architecture keys (board_size, history, repr_blocks,\n"
    "dyn_blocks, filters, value_hidden, reward_head, pass_plane, unroll_steps) and\n"
    "league_size. Training stops at the config's `generations`, e.g.\n"
    "--set generations=80 to go on.\n"
    "\n"
    "League play (off by default): --set league_size=3 (slots, 0..8) plays\n"
    "league_fraction (0.5) of each generation's games against the slots'\n"
    "members, all the random bot at first; a member the network scores\n"
    "league_replace_score (0.6) against over league_min_games (20) games is\n"
    "replaced by it, one per generation; the random bot, and a network member\n"
    "unless league_network_wins=1 (default 2, may change on resume), only after\n"
    "two such generations in a row; a replacement clears all the slots' wins\n"
    "(league_reset_on_replace=false keeps them; may change on resume). --set league_value=false keeps the league games from\n"
    "training the value (policy and reward/dynamics only); it may change on resume.\n"
    "--set league_random_slots=N (0..league_size) keeps slots 0..N-1 the random bot, never replaced\n"
    "(on resume it turns network members there back into it), and league_random_value=true keeps the\n"
    "value targets of league games against a random member despite league_value=false; both may change on resume.\n"
    "--set no_pass_before=N (0 = off) forbids a searching player to pass before move\n"
    "N in self-play and league games (unless pass is its only legal move); it may\n"
    "change on resume.\n"
    "--set reanalyse_games=N (0 = off, 0..replay_games) re-searches N older stored games a generation with the network that just played.\n"
    "--set value_target_mix=X (0..1, default 0) trains the value on (1 - X) * outcome + X * search value where one is usable.\n"
    "--set pb_c_init=C (default 1.25) and --set unvisited_parent_value=true change every search the trainer runs.\n";

int usageError(const std::string& message) {
    std::fprintf(stderr, "error: %s\n\n%s", message.c_str(), kUsage);
    return 1;
}

} // namespace

int main(int argc, char** argv) {
    std::string configFile, runDir, resumeDir;
    std::vector<std::string> sets;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            std::fputs(kUsage, stdout);
            return 0;
        }
        if (arg != "--config" && arg != "--run" && arg != "--resume" && arg != "--set")
            return usageError("unknown argument '" + arg + "'");
        if (i + 1 >= argc) return usageError(arg + " requires a value");
        const std::string value = argv[++i];
        if (arg == "--set") {
            sets.push_back(value);
        } else {
            std::string* target = arg == "--config" ? &configFile : arg == "--run" ? &runDir : &resumeDir;
            if (!target->empty()) return usageError(arg + " given more than once");
            *target = value;
        }
    }
    const bool resume = !resumeDir.empty();
    if (resume && (!configFile.empty() || !runDir.empty()))
        return usageError("--resume DIR cannot be combined with --config or --run (the run's config.cfg is used)");
    if (!resume && (configFile.empty() || runDir.empty()))
        return usageError("a new run needs --config FILE and --run DIR (or --resume DIR to continue one)");

    try {
        Trainer trainer = [&] {
            if (resume) return Trainer::resume(resumeDir, sets);
            RunConfig cfg = parseConfigFile(configFile);
            for (const std::string& s : sets) applyOverride(cfg, s);
            return Trainer::startNew(cfg, runDir);
        }();
        std::cout << (resume ? "resuming " : "starting ") << trainer.runDir() << " at generation "
                  << trainer.generation() << " of " << trainer.config().generations << std::endl;
        trainer.setLog(&std::cout);
        trainer.run();
        std::cout << "done: generation " << trainer.generation() << " in " << trainer.runDir() << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
