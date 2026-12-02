#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "bogowinplayer.h"
#include "computerplayercollection.h"
#include "datamanager.h"
#include "game.h"
#include "lexiconparameters.h"
#include "opponentmodel.h"
#include "resolvent.h"
#include "strategyparameters.h"

#include "trademarkedboards.h"

namespace
{

struct Options
{
	int games = 400;
	int fixedIterationsPerCandidate = 100;
	int threads = 1;
	std::uint32_t seed = 20261201U;
	std::string experiment = "A";
	std::string opponent = "twentysecond";
	std::string lexicon = "nwl23";
	std::string alphabet = "english";
	std::string dataDirectory = "data";
	std::string csvPath = "inference_vs_20s_champion_400.csv";
	std::string likelihood = "softmax";
	int inferenceSamples = 2048;
	int inferenceMilliseconds = 1000;
	double softmaxTemperature = 12.0;
	double likelihoodFloor = 0.0001;
	int staticCandidates = 14;
	bool quickCheck = false;
};

struct ExperimentTotals
{
	std::string name;
	int games = 0;
	int inferenceWins = 0;
	int baselineWins = 0;
	int draws = 0;
	long long inferenceScore = 0;
	long long baselineScore = 0;
	long long totalTurns = 0;
	double totalSeconds = 0.0;
	std::vector<double> scoreDifferences;
	std::uint64_t inferenceAttempts = 0;
	std::uint64_t inferenceSuccesses = 0;
	std::uint64_t inferenceFallbacks = 0;
	std::uint64_t candidatesEvaluated = 0;
	std::uint64_t candidateSamples = 0;
	std::uint64_t samplingBudgetStops = 0;
	std::uint64_t timeBudgetStops = 0;
	std::uint64_t timeBudgetFallbacks = 0;
	std::uint64_t partialBudgetPosteriors = 0;
	std::uint64_t exactEnumerationAttempts = 0;
	std::uint64_t exactCandidatesEnumerated = 0;
	std::uint64_t observedMovesOutsideStaticTopK = 0;
	std::uint64_t uninformativeObservations = 0;
	std::uint64_t actualLeaveKnown = 0;
	std::uint64_t actualLeaveCandidateHits = 0;
	std::uint64_t actualLeaveTopOneHits = 0;
	std::uint64_t actualLeaveLikelihoodEvaluations = 0;
	double actualLeavePriorProposalMass = 0.0;
	double actualLeaveLikelihoodSum = 0.0;
	double actualLeaveLogLikelihoodSum = 0.0;
	double actualLeavePosteriorMass = 0.0;
	double actualLeavePosteriorMassWhenEvaluated = 0.0;
	double inferenceMilliseconds = 0.0;
	double inferencePlayerSeconds = 0.0;
	double baselinePlayerSeconds = 0.0;
	long long inferencePlayerTurns = 0;
	long long baselinePlayerTurns = 0;
};

void usage()
{
	std::cout <<
		"Usage: opponentmodel_tournament [options]\n"
		"  --experiment=A|B|both   A=fixed iterations; B=time-limited (default A)\n"
		"  --opponent=twentysecond|championship|five-minute (default twentysecond)\n"
		"                          twentysecond=20s; championship=66s; five-minute=300s\n"
		"  --games=400             Games per experiment; default 400, minimum 100\n"
		"                          Use an even number: each matched seed block has 2 games\n"
		"  --quick-check           Allow a 2-game smoke test; not statistical evidence\n"
		"  --iterations=100        Fixed iterations per move candidate for A\n"
		"  --threads=1             Worker threads per player (default 1)\n"
		"  --seed=20261201         Base random seed\n"
		"  --lexicon=nwl23         Lexicon name\n"
		"  --alphabet=english      Alphabet name\n"
		"  --data-dir=data         Quackle data directory\n"
		"  --csv=inference_vs_20s_champion_400.csv  Output CSV path\n"
		"  --likelihood=softmax|binary  Opponent likelihood model (default softmax)\n"
		"  --samples=2048            Prior rack samples per inference attempt\n"
		"  --inference-ms=1000       Maximum inference time per turn in ms\n"
		"  --temperature=12          Softmax temperature in equity points\n"
		"  --static-candidates=14    Number of static move candidates in likelihood\n"
		"  --likelihood-floor=0.0001 Minimum nonzero soft likelihood\n";
}

bool parseOptions(int argc, char **argv, Options *options)
{
	for (int i = 1; i < argc; ++i)
	{
		const std::string arg(argv[i]);
		auto value = [&](const char *name) -> std::string {
			const std::string prefix = std::string(name) + "=";
			return arg.compare(0, prefix.size(), prefix) == 0 ? arg.substr(prefix.size()) : std::string();
		};
		if (arg == "--quick-check") options->quickCheck = true;
		else if (arg == "--help" || arg == "-h")
		{
			usage();
			return false;
		}
		else if (!value("--experiment").empty()) options->experiment = value("--experiment");
		else if (!value("--opponent").empty()) options->opponent = value("--opponent");
		else if (!value("--games").empty()) options->games = std::stoi(value("--games"));
		else if (!value("--iterations").empty()) options->fixedIterationsPerCandidate = std::stoi(value("--iterations"));
		else if (!value("--threads").empty()) options->threads = std::stoi(value("--threads"));
		else if (!value("--seed").empty()) options->seed = static_cast<std::uint32_t>(std::stoul(value("--seed")));
		else if (!value("--lexicon").empty()) options->lexicon = value("--lexicon");
		else if (!value("--alphabet").empty()) options->alphabet = value("--alphabet");
		else if (!value("--data-dir").empty()) options->dataDirectory = value("--data-dir");
		else if (!value("--csv").empty()) options->csvPath = value("--csv");
		else if (!value("--likelihood").empty()) options->likelihood = value("--likelihood");
		else if (!value("--samples").empty()) options->inferenceSamples = std::stoi(value("--samples"));
		else if (!value("--inference-ms").empty()) options->inferenceMilliseconds = std::stoi(value("--inference-ms"));
		else if (!value("--temperature").empty()) options->softmaxTemperature = std::stod(value("--temperature"));
		else if (!value("--static-candidates").empty()) options->staticCandidates = std::stoi(value("--static-candidates"));
		else if (!value("--likelihood-floor").empty()) options->likelihoodFloor = std::stod(value("--likelihood-floor"));
		else
		{
			std::cerr << "Unknown option: " << arg << "\n";
			usage();
			return false;
		}
	}

	if (options->games < (options->quickCheck ? 2 : 100) || options->fixedIterationsPerCandidate < 1 || options->threads < 1
		|| options->inferenceSamples < 1 || options->inferenceMilliseconds < 1 || options->softmaxTemperature <= 0.0
		|| options->staticCandidates < 1 || options->likelihoodFloor <= 0.0 || options->likelihoodFloor > 1.0
		|| (options->likelihood != "softmax" && options->likelihood != "binary")
		|| (options->opponent != "championship" && options->opponent != "five-minute" && options->opponent != "twentysecond")
		|| (options->games % 2) != 0
		|| (options->experiment != "A" && options->experiment != "B" && options->experiment != "both"))
	{
		std::cerr << "Invalid options: games must be even and >=" << (options->quickCheck ? 2 : 100)
			<< (options->quickCheck ? " (quick-check)" : " (regular pilot)")
			<< "; iterations/threads positive; experiment A|B|both.\n";
		return false;
	}
	return true;
}

bool initializeQuackle(Quackle::DataManager &dataManager, const Options &options)
{
	using namespace Quackle;
	dataManager.setComputerPlayers(ComputerPlayerCollection::fullCollection());
	dataManager.setBackupLexicon(options.lexicon);
	dataManager.setAppDataDirectory(options.dataDirectory);
	dataManager.setUserDataDirectory(options.dataDirectory);

	// The tournament is intentionally English-only and uses libquackle's
	// built-in English tile distribution. This keeps the executable headless
	// (no Qt dependency) while matching the standard English Quackle alphabet.
	if (options.alphabet != "english")
	{
		std::cerr << "The headless tournament currently supports --alphabet=english only.\n";
		return false;
	}
	dataManager.setBoardParameters(new ScrabbleBoard());
	dataManager.setBackupLexicon("default_english");

	const std::string dawg = LexiconParameters::findDictionaryFile(options.lexicon + ".dawg");
	const std::string gaddag = LexiconParameters::findDictionaryFile(options.lexicon + ".gaddag");
	if (dawg.empty())
	{
		std::cerr << "Could not find DAWG for lexicon " << options.lexicon
			<< ". Check --data-dir and --lexicon.\n";
		return false;
	}
	dataManager.lexiconParameters()->loadDawg(dawg);
	if (!dataManager.lexiconParameters()->hasDawg())
	{
		std::cerr << "Could not load DAWG for lexicon " << options.lexicon
			<< ". Check the dictionary file and --data-dir.\n";
		return false;
	}
	if (!gaddag.empty())
		dataManager.lexiconParameters()->loadGaddag(gaddag);
	if (!dataManager.lexiconParameters()->hasGaddag())
		std::cout << "GADDAG not found or not loadable for " << options.lexicon
			<< "; continuing with DAWG-only move generation (slower).\n";
	dataManager.strategyParameters()->initialize(options.lexicon);
	return true;
}

int scoreForName(const Quackle::PlayerList &players, const UVString &name)
{
	for (const Quackle::Player &player : players)
		if (player.name() == name)
			return player.score();
	return std::numeric_limits<int>::min();
}

double exactTwoSidedBinomialPValue(int wins, int losses)
{
	// Exact two-sided sign test over non-drawn outcomes. Draws are excluded
	// from the test and remain worth 0.5 in the reported overall win rate.
	const int n = wins + losses;
	if (n == 0)
		return 1.0;
	const int tail = std::min(wins, losses);
	const double logTwo = std::log(2.0);
	double lowerTail = 0.0;
	for (int k = 0; k <= tail; ++k)
	{
		const double logProbability = std::lgamma(n + 1.0) - std::lgamma(k + 1.0)
			- std::lgamma(n - k + 1.0) - n * logTwo;
		lowerTail += std::exp(logProbability);
	}
	return std::min(1.0, 2.0 * lowerTail);
}

int estimatedGamesForScoreEffect(double pairedBlockSd, double targetScoreDifference,
	const double zAlpha = 1.959963984540054, const double zPower = 0.8416212335729143)
{
	if (pairedBlockSd <= 0.0 || targetScoreDifference <= 0.0)
		return 0.0;
	const double blocks = std::ceil(std::pow((zAlpha + zPower) * pairedBlockSd / targetScoreDifference, 2.0));
	return static_cast<int>(2.0 * blocks); // two opposite-starter games per paired seed block
}

int estimatedGamesForPairedWinRate(double alternativeWinRate,
	const double zAlpha = 1.959963984540054, const double zPower = 0.8416212335729143)
{
	const double nullRate = 0.5;
	if (alternativeWinRate <= nullRate || alternativeWinRate >= 1.0)
		return 0.0;
	const double numerator = zAlpha * std::sqrt(nullRate * (1.0 - nullRate))
		+ zPower * std::sqrt(alternativeWinRate * (1.0 - alternativeWinRate));
	const double blocks = std::ceil((numerator * numerator)
		/ std::pow(alternativeWinRate - nullRate, 2.0));
	return static_cast<int>(2.0 * blocks); // two opposite-starter games per paired seed block
}

void printSummary(const ExperimentTotals &totals)
{
	const double n = std::max(1, totals.games);
	const double mean = std::accumulate(totals.scoreDifferences.begin(), totals.scoreDifferences.end(), 0.0) / n;
	const double winRate = (totals.inferenceWins + 0.5 * totals.draws) / n;

	// The actual experimental unit is the matched seed block, not an individual
	// game: each block contains two games using the same seed with opposite starters.
	std::vector<double> pairedBlockMeans;
	int pairedInferenceWins = 0;
	int pairedBaselineWins = 0;
	int pairedTies = 0;
	for (std::size_t i = 0; i + 1 < totals.scoreDifferences.size(); i += 2)
	{
		const double pairedDifference = totals.scoreDifferences[i] + totals.scoreDifferences[i + 1];
		pairedBlockMeans.push_back(pairedDifference / 2.0);
		if (pairedDifference > 0.0) ++pairedInferenceWins;
		else if (pairedDifference < 0.0) ++pairedBaselineWins;
		else ++pairedTies;
	}

	const double pairedN = static_cast<double>(pairedBlockMeans.size());
	const double pairedMean = pairedN > 0.0
		? std::accumulate(pairedBlockMeans.begin(), pairedBlockMeans.end(), 0.0) / pairedN : 0.0;
	double pairedVariance = 0.0;
	for (double value : pairedBlockMeans)
		pairedVariance += (value - pairedMean) * (value - pairedMean);
	const double pairedSd = pairedBlockMeans.size() > 1
		? std::sqrt(pairedVariance / (pairedBlockMeans.size() - 1)) : 0.0;
	const double pairedSe = pairedN > 0.0 ? pairedSd / std::sqrt(pairedN) : 0.0;
	const bool pairedVarianceAvailable = pairedBlockMeans.size() >= 2 && pairedSd > 0.0;
	const double detectableEffect80 = pairedVarianceAvailable
		? (1.959963984540054 + 0.8416212335729143) * pairedSd / std::sqrt(pairedN) : 0.0;

	std::cout << "\n=== Experiment " << totals.name << " ===\n"
		<< "Games: " << totals.games << "\n"
		<< "Inference wins / baseline wins / draws: " << totals.inferenceWins << " / "
		<< totals.baselineWins << " / " << totals.draws << "\n"
		<< "Inference win rate (draw=0.5): " << std::fixed << std::setprecision(4) << winRate << "\n"
		<< "Average inference score: " << (totals.inferenceScore / n) << "\n"
		<< "Average baseline score: " << (totals.baselineScore / n) << "\n"
		<< "Average score difference (inference - baseline): " << mean << "\n"
		<< "Paired seed blocks (2 games, opposite starters): " << pairedBlockMeans.size() << "\n"
		<< "Paired mean score difference per game: " << pairedMean << "\n"
		<< "Paired-block SD / standard error: " << pairedSd << " / " << pairedSe << "\n";
	if (pairedVarianceAvailable)
	{
		std::cout << "95% paired-block normal CI for score difference: [" << pairedMean - 1.96 * pairedSe << ", "
			<< pairedMean + 1.96 * pairedSe << "]\n"
			<< "Approx. 80% power minimum detectable score difference: +/-" << detectableEffect80 << " points/game\n"
			<< "Planning estimate from this run's paired SD (80% power, two-sided alpha=0.05):\n"
			<< "  target +/-5 points/game: " << estimatedGamesForScoreEffect(pairedSd, 5.0) << " games\n"
			<< "  target +/-10 points/game: " << estimatedGamesForScoreEffect(pairedSd, 10.0) << " games\n"
			<< "  target +/-15 points/game: " << estimatedGamesForScoreEffect(pairedSd, 15.0) << " games\n"
			<< "  target +/-20 points/game: " << estimatedGamesForScoreEffect(pairedSd, 20.0) << " games\n"
			<< "Planning estimate for paired-block win probability (80% power, approximate):\n"
			<< "  detect 55% vs 50%: " << estimatedGamesForPairedWinRate(0.55) << " games\n"
			<< "  detect 60% vs 50%: " << estimatedGamesForPairedWinRate(0.60) << " games\n"
			<< "  detect 65% vs 50%: " << estimatedGamesForPairedWinRate(0.65) << " games\n";
	}
	else
		std::cout << "Paired-block CI / power planning: not estimable (need at least 2 non-identical paired blocks).\n";

	std::cout << "Paired blocks inference / baseline / ties: " << pairedInferenceWins << " / "
		<< pairedBaselineWins << " / " << pairedTies << "\n"
		<< "Paired two-sided exact binomial p-value (ties excluded): "
		<< exactTwoSidedBinomialPValue(pairedInferenceWins, pairedBaselineWins) << "\n"
		<< "Total tournament wall time (seconds): " << totals.totalSeconds << "\n"
		<< "Total turns: " << totals.totalTurns << "\n"
		<< "Inference player time / turns / mean sec per turn: " << totals.inferencePlayerSeconds << " / "
		<< totals.inferencePlayerTurns << " / " << (totals.inferencePlayerTurns ?
			totals.inferencePlayerSeconds / totals.inferencePlayerTurns : 0.0) << "\n"
		<< "Baseline player time / turns / mean sec per turn: " << totals.baselinePlayerSeconds << " / "
		<< totals.baselinePlayerTurns << " / " << (totals.baselinePlayerTurns ?
			totals.baselinePlayerSeconds / totals.baselinePlayerTurns : 0.0) << "\n"
		<< "Inference attempts/successes/fallbacks: " << totals.inferenceAttempts << "/"
		<< totals.inferenceSuccesses << "/" << totals.inferenceFallbacks << "\n"
		<< "Inference success rate: " << (totals.inferenceAttempts ?
			static_cast<double>(totals.inferenceSuccesses) / totals.inferenceAttempts : 0.0) << "\n"
		<< "Candidate samples/evaluations: " << totals.candidateSamples << "/" << totals.candidatesEvaluated << "\n"
		<< "Time-budget stops / partial posterior successes / time-budget fallbacks: " << totals.timeBudgetStops << "/"
		<< totals.partialBudgetPosteriors << "/" << totals.timeBudgetFallbacks << "\n"
		<< "Exact prior enumerations / racks: " << totals.exactEnumerationAttempts << "/"
		<< totals.exactCandidatesEnumerated << "\n"
		<< "Observed move outside static top-K: " << totals.observedMovesOutsideStaticTopK << "\n"
		<< "Sampling-stage budget stops: " << totals.samplingBudgetStops << "\n"
		<< "Uninformative pass/exchange/challenge observations: " << totals.uninformativeObservations << "\n"
		<< "Inference time (seconds): " << (totals.inferenceMilliseconds / 1000.0) << "\n"
		<< "Actual leaves known / sampled into candidate support: " << totals.actualLeaveKnown << "/"
		<< totals.actualLeaveCandidateHits << "\n"
		<< "Actual-leave support coverage: " << (totals.actualLeaveKnown ?
			static_cast<double>(totals.actualLeaveCandidateHits) / totals.actualLeaveKnown : 0.0) << "\n"
		<< "Actual leaves top-1 hits: " << totals.actualLeaveTopOneHits << "\n"
		<< "Actual-leave posterior mass (mean over all known racks): " << (totals.actualLeaveKnown ?
			totals.actualLeavePosteriorMass / totals.actualLeaveKnown : 0.0) << "\n"
		<< "Actual-leave posterior mass (mean when true rack was evaluated): " << (totals.actualLeaveLikelihoodEvaluations ?
			totals.actualLeavePosteriorMassWhenEvaluated / totals.actualLeaveLikelihoodEvaluations : 0.0) << "\n"
		<< "Actual-rack likelihood evaluations / mean likelihood: " << totals.actualLeaveLikelihoodEvaluations << "/"
		<< (totals.actualLeaveLikelihoodEvaluations ? totals.actualLeaveLikelihoodSum / totals.actualLeaveLikelihoodEvaluations : 0.0) << "\n"
		<< "Actual-rack mean log likelihood: " << (totals.actualLeaveLikelihoodEvaluations ?
			totals.actualLeaveLogLikelihoodSum / totals.actualLeaveLikelihoodEvaluations : 0.0) << "\n";

	if (totals.games < 400)
		std::cout << "WARNING: This is a pilot/screening sample (<400 games); a nonsignificant result is not evidence of no effect.\n";
	else if (totals.games < 800)
		std::cout << "NOTE: This sample is sized mainly to detect large improvements (about 14-15 score points/game using the original pilot variance), not small effects.\n";
	else
		std::cout << "NOTE: Sample reaches the approximate planning size for a 10-point score difference under the original pilot variance; actual power depends on observed variance.\n";
}

bool runExperiment(Quackle::DataManager &dataManager, const Options &options,
	const std::string &experiment, std::ofstream &csv)
{
	using namespace Quackle;
	ExperimentTotals totals;
	totals.name = experiment;

	const bool fixedIterations = experiment == "A";
	if (!options.quickCheck && options.games < 400)
		std::cout << "WARNING: " << options.games << " games is an exploratory pilot only; use 400+ games for the planned large-effect screen.\n";

	std::cout << "Starting Experiment " << experiment << " (" << options.games << " games) against "
		<< (options.quickCheck ? "Quick-check opponent (1 sec/turn)"
			: (options.opponent == "championship" ? "Championship Player (66 sec/turn)"
				: (options.opponent == "five-minute" ? "Five Minute Championship Player (300 sec/turn)"
					: "Twenty Second Championship Player (20 sec/turn)")))
		<< "; likelihood=" << options.likelihood << "; temperature=" << options.softmaxTemperature << "\n";

	for (int gameIndex = 0; gameIndex < options.games; ++gameIndex)
	{
		// Each adjacent pair uses the same game seed with opposite starters.
		const std::uint32_t gameSeed = options.seed + static_cast<std::uint32_t>(gameIndex / 2);
		dataManager.seedRandomNumbers(gameSeed);
		OpponentModel::resetDiagnostics();

		InferringPlayer inference;
		TwentySecondPlayer twentySecondBaseline;
		TorontoPlayer championshipBaseline;
		FiveMinutePlayer fiveMinuteBaseline;
		ComputerPlayer *baseline = options.opponent == "championship"
			? static_cast<ComputerPlayer *>(&championshipBaseline)
			: (options.opponent == "five-minute"
				? static_cast<ComputerPlayer *>(&fiveMinuteBaseline)
				: static_cast<ComputerPlayer *>(&twentySecondBaseline));

		ComputerParameters baselineParameters = baseline->parameters();
		if (options.quickCheck)
			baselineParameters.secondsPerTurn = 1; // short smoke test only; not a strength comparison
		ComputerParameters inferenceParameters = inference.parameters();
		// Both agents receive the selected opponent category's time allowance in
		// B. This keeps the time-limited comparison fair; inference work counts
		// against the inference player's same per-turn allowance.
		inferenceParameters.secondsPerTurn = baselineParameters.secondsPerTurn;
		inferenceParameters.inferring = true;
		inferenceParameters.fixedIterationsPerCandidate = fixedIterations ? options.fixedIterationsPerCandidate : 0;
		inferenceParameters.binaryOpponentLikelihood = options.likelihood == "binary";
		inferenceParameters.opponentModelSamples = options.inferenceSamples;
		inferenceParameters.opponentModelTimeBudgetMilliseconds = options.inferenceMilliseconds;
		inferenceParameters.opponentModelStaticCandidateCount = options.staticCandidates;
		inferenceParameters.opponentModelSoftmaxTemperature = options.softmaxTemperature;
		inferenceParameters.opponentModelLikelihoodFloor = options.likelihoodFloor;
		inference.setParameters(inferenceParameters);

		// In A both engines receive the same fixed per-candidate iteration count.
		baselineParameters.inferring = false;
		baselineParameters.fixedIterationsPerCandidate = fixedIterations ? options.fixedIterationsPerCandidate : 0;
		baseline->setParameters(baselineParameters);

		inference.setThreadCount(static_cast<std::size_t>(options.threads), ThreadQoS::Balanced);
		baseline->setThreadCount(static_cast<std::size_t>(options.threads), ThreadQoS::Balanced);
		inference.setSimulationSeed(static_cast<std::uint64_t>(gameSeed) ^ 0xA0761D6478BD642FULL);
		baseline->setSimulationSeed(static_cast<std::uint64_t>(gameSeed) ^ 0xE7037ED1A0B428DBULL);

		Player inferencePlayer(MARK_UV("Inference"), Player::ComputerPlayerType, 0);
		inferencePlayer.setComputerPlayer(&inference);
		Player baselinePlayer(MARK_UV("Baseline"), Player::ComputerPlayerType, 1);
		baselinePlayer.setComputerPlayer(baseline);

		PlayerList playerOrder;
		const bool inferenceStarts = (gameIndex % 2) == 0;
		if (inferenceStarts)
		{
			playerOrder.push_back(inferencePlayer);
			playerOrder.push_back(baselinePlayer);
		}
		else
		{
			playerOrder.push_back(baselinePlayer);
			playerOrder.push_back(inferencePlayer);
		}

		Game game;
		game.setPlayers(playerOrder);
		game.associateKnownComputerPlayers();
		game.addPosition();

		std::map<std::string, double> playerSeconds;
		std::map<std::string, int> playerTurns;
		int turns = 0;
		const auto gameStart = std::chrono::steady_clock::now();
		while (!game.currentPosition().gameOver() && turns < 1000)
		{
			const std::string playerName = game.currentPosition().currentPlayer().name() == MARK_UV("Inference")
				? "Inference" : "Baseline";
			const auto turnStart = std::chrono::steady_clock::now();
			game.haveComputerPlay();
			const auto turnEnd = std::chrono::steady_clock::now();
			playerSeconds[playerName] += std::chrono::duration<double>(turnEnd - turnStart).count();
			++playerTurns[playerName];
			++turns;
		}

		if (!game.currentPosition().gameOver())
		{
			std::cerr << "Game " << gameIndex << " exceeded 1000 plies; aborting experiment.\n";
			return false;
		}

		const PlayerList finalPlayers = game.currentPosition().endgameAdjustedScores();
		const int inferenceScore = scoreForName(finalPlayers, MARK_UV("Inference"));
		const int baselineScore = scoreForName(finalPlayers, MARK_UV("Baseline"));
		if (inferenceScore == std::numeric_limits<int>::min() || baselineScore == std::numeric_limits<int>::min())
		{
			std::cerr << "Could not read final scores for game " << gameIndex << "\n";
			return false;
		}

		const int difference = inferenceScore - baselineScore;
		if (difference > 0) ++totals.inferenceWins;
		else if (difference < 0) ++totals.baselineWins;
		else ++totals.draws;
		++totals.games;
		totals.inferenceScore += inferenceScore;
		totals.baselineScore += baselineScore;
		totals.totalTurns += turns;
		totals.scoreDifferences.push_back(difference);
		totals.totalSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - gameStart).count();
		totals.inferencePlayerSeconds += playerSeconds["Inference"];
		totals.baselinePlayerSeconds += playerSeconds["Baseline"];
		totals.inferencePlayerTurns += playerTurns["Inference"];
		totals.baselinePlayerTurns += playerTurns["Baseline"];

		const OpponentModelDiagnostics diag = OpponentModel::diagnostics();
		totals.inferenceAttempts += diag.attempts;
		totals.inferenceSuccesses += diag.successes;
		totals.inferenceFallbacks += diag.fallbacks;
		totals.candidatesEvaluated += diag.candidatesEvaluated;
		totals.candidateSamples += diag.samplesDrawn;
		totals.samplingBudgetStops += diag.samplingBudgetStops;
		totals.timeBudgetStops += diag.timeBudgetExceeded;
		totals.timeBudgetFallbacks += diag.timeBudgetFallbacks;
		totals.partialBudgetPosteriors += diag.partialBudgetPosteriors;
		totals.exactEnumerationAttempts += diag.exactEnumerationAttempts;
		totals.exactCandidatesEnumerated += diag.exactCandidatesEnumerated;
		totals.observedMovesOutsideStaticTopK += diag.observedMovesOutsideStaticTopK;
		totals.uninformativeObservations += diag.uninformativeObservations;
		totals.actualLeaveKnown += diag.actualLeaveKnown;
		totals.actualLeaveCandidateHits += diag.actualLeaveCandidateHits;
		totals.actualLeaveTopOneHits += diag.actualLeaveTopOneHits;
		totals.actualLeaveLikelihoodEvaluations += diag.actualLeaveLikelihoodEvaluations;
		totals.actualLeavePriorProposalMass += diag.actualLeavePriorProposalMass;
		totals.actualLeaveLikelihoodSum += diag.actualLeaveLikelihoodSum;
		totals.actualLeaveLogLikelihoodSum += diag.actualLeaveLogLikelihoodSum;
		totals.actualLeavePosteriorMass += diag.actualLeavePosteriorMass;
		totals.actualLeavePosteriorMassWhenEvaluated += diag.actualLeavePosteriorMassWhenEvaluated;
		totals.inferenceMilliseconds += diag.totalMilliseconds;

		const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - gameStart).count();
		csv << experiment << ',' << options.opponent << ',' << options.likelihood << ',' << options.softmaxTemperature << ','
			<< gameIndex << ',' << gameSeed << ',' << (inferenceStarts ? "Inference" : "Baseline") << ','
			<< inferenceScore << ',' << baselineScore << ',' << difference << ',' << turns << ',' << std::fixed << std::setprecision(3)
			<< elapsed << ',' << diag.attempts << ',' << diag.successes << ',' << diag.fallbacks << ','
			<< diag.samplesDrawn << ',' << diag.candidatesEvaluated << ',' << diag.totalMilliseconds << ','
			<< diag.timeBudgetExceeded << ',' << diag.samplingBudgetStops << ',' << diag.uninformativeObservations << ','
			<< diag.actualLeaveKnown << ',' << diag.actualLeaveTopOneHits << ',' << diag.actualLeavePosteriorMass << ','
			<< diag.partialBudgetPosteriors << ',' << diag.exactEnumerationAttempts << ',' << diag.exactCandidatesEnumerated << ','
			<< diag.observedMovesOutsideStaticTopK << ',' << diag.actualLeaveCandidateHits << ','
			<< diag.actualLeavePriorProposalMass << ',' << diag.actualLeaveLikelihoodEvaluations << ','
			<< diag.actualLeaveLikelihoodSum << ',' << diag.actualLeaveLogLikelihoodSum << ','
			<< diag.timeBudgetFallbacks << ',' << diag.actualLeavePosteriorMassWhenEvaluated << '\n';
		csv.flush();

		if ((gameIndex + 1) % 10 == 0 || gameIndex + 1 == options.games)
			std::cout << "Experiment " << experiment << ": completed " << (gameIndex + 1) << "/" << options.games << " games\n";
	}

	printSummary(totals);
	return true;
}

}

int main(int argc, char **argv)
{
	for (int i = 1; i < argc; ++i)
		if (std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h")
		{
			usage();
			return 0;
		}

	Options options;
	if (!parseOptions(argc, argv, &options))
		return 1;

	Quackle::DataManager dataManager;
	if (!initializeQuackle(dataManager, options))
		return 2;

	std::ofstream csv(options.csvPath.c_str(), std::ios::out | std::ios::trunc);
	if (!csv)
	{
		std::cerr << "Could not open CSV output file: " << options.csvPath << "\n";
		return 3;
	}
	csv << "experiment,opponent,likelihood,softmax_temperature,game,seed,first_player,inference_score,baseline_score,score_difference,turns,elapsed_seconds,"
		"inference_attempts,inference_successes,inference_fallbacks,candidate_samples,candidates_evaluated,"
		"inference_ms,time_budget_stops,sampling_budget_stops,uninformative_observations,"
		"actual_leave_known,actual_leave_top1_hits,actual_leave_posterior_mass,partial_budget_posteriors,"
		"exact_enumeration_attempts,exact_candidates_enumerated,observed_moves_outside_static_topk,"
		"actual_leave_candidate_hits,actual_leave_prior_proposal_mass,actual_leave_likelihood_evaluations,"
		"actual_leave_likelihood_sum,actual_leave_log_likelihood_sum,time_budget_fallbacks,actual_leave_posterior_mass_when_evaluated\n";

	if (options.experiment == "A" || options.experiment == "both")
		if (!runExperiment(dataManager, options, "A", csv)) return 4;
	if (options.experiment == "B" || options.experiment == "both")
		if (!runExperiment(dataManager, options, "B", csv)) return 5;

	std::cout << "Tournament results saved to " << options.csvPath << "\n";
	return 0;
}
