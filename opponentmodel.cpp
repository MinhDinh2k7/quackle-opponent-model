#include "opponentmodel.h"

#include "datamanager.h"
#include "gameparameters.h"
#include "enumerator.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <map>
#include <vector>

using namespace Quackle;

namespace
{

std::mutex diagnosticsMutex;
OpponentModelDiagnostics globalDiagnostics;

void recordAttempt(const OpponentModelDiagnostics &local, bool success, const std::string &reason)
{
	std::lock_guard<std::mutex> lock(diagnosticsMutex);
	++globalDiagnostics.attempts;
	if (success)
		++globalDiagnostics.successes;
	else
	{
		++globalDiagnostics.fallbacks;
		globalDiagnostics.lastFallbackReason = reason;
	}
	globalDiagnostics.samplesDrawn += local.samplesDrawn;
	globalDiagnostics.uniqueCandidates += local.uniqueCandidates;
	globalDiagnostics.candidatesEvaluated += local.candidatesEvaluated;
	globalDiagnostics.cancelled += local.cancelled;
	globalDiagnostics.timeBudgetExceeded += local.timeBudgetExceeded;
	globalDiagnostics.timeBudgetFallbacks += local.timeBudgetFallbacks;
	globalDiagnostics.samplingBudgetStops += local.samplingBudgetStops;
	globalDiagnostics.partialBudgetPosteriors += local.partialBudgetPosteriors;
	globalDiagnostics.exactEnumerationAttempts += local.exactEnumerationAttempts;
	globalDiagnostics.exactCandidatesEnumerated += local.exactCandidatesEnumerated;
	globalDiagnostics.observedMovesOutsideStaticTopK += local.observedMovesOutsideStaticTopK;
	globalDiagnostics.uninformativeObservations += local.uninformativeObservations;
	globalDiagnostics.actualLeaveKnown += local.actualLeaveKnown;
	globalDiagnostics.actualLeaveCandidateHits += local.actualLeaveCandidateHits;
	globalDiagnostics.actualLeaveTopOneHits += local.actualLeaveTopOneHits;
	globalDiagnostics.actualLeaveLikelihoodEvaluations += local.actualLeaveLikelihoodEvaluations;
	globalDiagnostics.actualLeavePriorProposalMass += local.actualLeavePriorProposalMass;
	globalDiagnostics.actualLeaveLikelihoodSum += local.actualLeaveLikelihoodSum;
	globalDiagnostics.actualLeaveLogLikelihoodSum += local.actualLeaveLogLikelihoodSum;
	globalDiagnostics.actualLeavePosteriorMass += local.actualLeavePosteriorMass;
	globalDiagnostics.actualLeavePosteriorMassWhenEvaluated += local.actualLeavePosteriorMassWhenEvaluated;
	globalDiagnostics.totalMilliseconds += local.totalMilliseconds;
}

bool sampleRackFromBag(const Bag &bag, unsigned int rackSize, Rack *rack)
{
	char counts[QUACKLE_FIRST_LETTER + QUACKLE_MAXIMUM_ALPHABET_SIZE];
	bag.letterCounts(counts);

	std::vector<Letter> pool;
	for (Letter letter = 0; letter <= QUACKLE_ALPHABET_PARAMETERS->lastLetter(); ++letter)
	{
		const int count = static_cast<unsigned char>(counts[static_cast<int>(letter)]);
		for (int i = 0; i < count; ++i)
			pool.push_back(letter);
	}

	if (rackSize > pool.size())
		return false;

	LetterString sampled;
	for (unsigned int i = 0; i < rackSize; ++i)
	{
		const int index = QUACKLE_DATAMANAGER->randomInteger(0, static_cast<int>(pool.size()) - 1);
		sampled += pool[static_cast<std::size_t>(index)];
		pool.erase(pool.begin() + index);
	}

	*rack = Rack(String::alphabetize(sampled));
	return true;
}

struct Candidate
{
	Rack leave;
	double priorWeight = 0.0;
};

bool sameMoveChoice(const Move &left, const Move &right)
{
	if (left.action != right.action)
		return false;
	switch (left.action)
	{
	case Move::Place:
	case Move::PlaceError:
		return left.horizontal == right.horizontal && left.startrow == right.startrow
			&& left.startcol == right.startcol && left.tiles() == right.tiles()
			&& left.isChallengedPhoney() == right.isChallengedPhoney();
	case Move::Exchange:
		return String::alphabetize(left.tiles()) == String::alphabetize(right.tiles());
	case Move::BlindExchange:
		return left.tiles().size() == right.tiles().size();
	case Move::Pass:
		return true;
	default:
		return left.tiles() == right.tiles();
	}
}

bool chooseCountAtMost(std::size_t n, std::size_t k, std::size_t limit)
{
	if (k > n)
		return false;
	k = std::min(k, n - k);
	long double value = 1.0L;
	for (std::size_t i = 1; i <= k; ++i)
	{
		value = value * static_cast<long double>(n - k + i) / static_cast<long double>(i);
		if (value > static_cast<long double>(limit))
			return false;
	}
	return value <= static_cast<long double>(limit);
}


void normalize(ProbableRackList &leaves)
{
	double total = 0.0;
	for (const ProbableRack &leave : leaves)
		if (leave.probability > 0.0 && std::isfinite(leave.probability))
			total += leave.probability;

	if (total <= 0.0 || !std::isfinite(total))
	{
		leaves.clear();
		return;
	}

	for (ProbableRack &leave : leaves)
	{
		leave.probability = std::max(0.0, leave.probability) / total;
		leave.possibility = leave.probability;
	}
}


}

double OpponentModel::softmaxChoiceLikelihood(double observedEquity,
	const std::vector<double> &alternativeEquities, double temperature, double likelihoodFloor)
{
	if (!std::isfinite(observedEquity))
		return std::max(1e-12, likelihoodFloor);
	const double safeTemperature = std::max(0.01, temperature);
	const double safeFloor = std::max(1e-12, std::min(1.0, likelihoodFloor));
	double bestEquity = observedEquity;
	for (double equity : alternativeEquities)
		if (std::isfinite(equity))
			bestEquity = std::max(bestEquity, equity);

	double denominator = std::exp(std::max(-700.0, (observedEquity - bestEquity) / safeTemperature));
	const double observedWeight = denominator;
	for (double equity : alternativeEquities)
		if (std::isfinite(equity))
			denominator += std::exp(std::max(-700.0, (equity - bestEquity) / safeTemperature));
	if (!std::isfinite(denominator) || denominator <= 0.0)
		return safeFloor;
	return std::max(safeFloor, observedWeight / denominator);
}

bool OpponentModel::inferOpponentLeaves(const History &history, ProbableRackList &inferredLeaves,
	const OpponentModelOptions &options, const std::function<bool()> &shouldAbort)
{
	using Clock = std::chrono::steady_clock;
	const Clock::time_point start = Clock::now();
	OpponentModelDiagnostics local;
	inferredLeaves.clear();
	std::string fallbackReason;

	auto finish = [&](bool success, const std::string &reason) {
		local.totalMilliseconds = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
		recordAttempt(local, success, reason);
		return success;
	};
	auto fail = [&](const std::string &reason) {
		fallbackReason = reason;
		inferredLeaves.clear();
		return finish(false, fallbackReason);
	};

	if (history.size() < 2)
		return fail("insufficient-history");

	bool previousPositionExists = false;
	const GamePosition &previousPosition = history.previousPosition(&previousPositionExists);
	if (!previousPositionExists)
		return fail("missing-previous-position");

	const GamePosition &currentPosition = history.currentPosition();
	if (previousPosition.players().size() != 2
		|| previousPosition.currentPlayer().id() == currentPosition.currentPlayer().id())
		return fail("unsupported-player-transition");

	const Move &observedMove = previousPosition.moveMade();
	if (observedMove.action == Move::BlindExchange)
		return fail("blind-exchange-uninformative");
	if (observedMove.action != Move::Place && observedMove.action != Move::Exchange
		&& observedMove.action != Move::Pass && observedMove.action != Move::PlaceError)
		return fail("unsupported-move-action");

	const Player &previousPlayer = previousPosition.currentPlayer();
	// Rack length is safe to use even when rack contents are hidden, and it
	// preserves reduced racks near the end of the game.
	unsigned int rackSize = previousPlayer.rack().size();
	if (rackSize == 0 && previousPosition.tilesOnRack() > 0)
		rackSize = static_cast<unsigned int>(previousPosition.tilesOnRack());
	if (rackSize == 0)
		rackSize = QUACKLE_PARAMETERS->rackSize();
	if (rackSize == 0)
		return fail("unknown-rack-size");

	LetterString removedFromRack;
	bool uninformativeObservation = false;
	if (observedMove.action == Move::Place && !observedMove.isChallengedPhoney())
		removedFromRack = observedMove.usedTiles();
	else if (observedMove.action == Move::Exchange)
	{
		removedFromRack = observedMove.usedTiles();
		// The returned tiles are known, but Quackle does not expose a calibrated
		// exchange-choice likelihood. Infer the retained leave conditionally and
		// use its exact unseen-tile prior rather than pretending Exchange is a Place.
		uninformativeObservation = true;
	}
	else
		uninformativeObservation = true; // pass or challenged/invalid place: use the full-rack prior
	local.uninformativeObservations = uninformativeObservation ? 1 : 0;

	if (removedFromRack.size() > rackSize)
		return fail("observed-tile-count-exceeds-rack");

	Bag candidateBag(currentPosition.unseenBag());
	if (!removedFromRack.empty() && observedMove.action == Move::Exchange)
	{
		// Exchanged tiles are back in the unseen pool after the move. They cannot
		// simultaneously be part of the retained leave.
		if (!candidateBag.removeLetters(removedFromRack))
			return fail("exchanged-tiles-not-in-unseen-pool");
	}

	const unsigned int leaveSize = rackSize - static_cast<unsigned int>(removedFromRack.size());
	if (leaveSize > static_cast<unsigned int>(candidateBag.size()))
		return fail("leave-larger-than-unseen-pool");

	if (options.candidateSamples == 0 && options.exactEnumerationLimit == 0)
		return fail("zero-candidate-budget");

	const int timeLimit = std::max(1, options.maximumInferenceMilliseconds);
	const Clock::time_point samplingDeadline = start + std::chrono::milliseconds(std::max(1, timeLimit / 5));
	const Clock::time_point evaluationDeadline = start + std::chrono::milliseconds(timeLimit);
	std::vector<Candidate> candidates;

	// Near the end of a game the unseen pool can be small enough to enumerate
	// every feasible leave. Use exact hypergeometric prior weights in that case;
	// otherwise use Monte Carlo prior samples as before.
	if (options.exactEnumerationLimit > 0
		&& chooseCountAtMost(static_cast<std::size_t>(candidateBag.size()), leaveSize, options.exactEnumerationLimit))
	{
		ProbableRackList exactLeaves;
		Enumerator enumerator(candidateBag);
		enumerator.enumerate(&exactLeaves, leaveSize);
		for (const ProbableRack &leave : exactLeaves)
		{
			Candidate candidate;
			candidate.leave = leave.rack;
			candidate.priorWeight = leave.probability;
			candidates.push_back(candidate);
		}
		local.exactEnumerationAttempts = 1;
		local.exactCandidatesEnumerated = candidates.size();
	}
	else
	{
		if (options.candidateSamples == 0)
			return fail("zero-candidate-sample-budget");
		std::map<LetterString, std::uint64_t> sampledCandidateCounts;
		// Independent draws from the hypergeometric prior. Multiplicity is the
		// Monte Carlo prior weight for each unique multiset leave.
		for (std::size_t sample = 0; sample < options.candidateSamples; ++sample)
		{
			if ((sample & 15U) == 0U)
			{
				if (shouldAbort && shouldAbort())
				{
					++local.cancelled;
					return fail("cancelled");
				}
				if (Clock::now() >= samplingDeadline)
				{
					++local.samplingBudgetStops;
					break;
				}
			}
			Rack sampledLeave;
			if (!sampleRackFromBag(candidateBag, leaveSize, &sampledLeave))
				return fail("candidate-sampling-failed");
			++local.samplesDrawn;
			++sampledCandidateCounts[sampledLeave.tiles()];
		}
		if (sampledCandidateCounts.empty())
			return fail("no-candidates-sampled");
		candidates.reserve(sampledCandidateCounts.size());
		for (const auto &sampledCandidate : sampledCandidateCounts)
		{
			Candidate candidate;
			candidate.leave = Rack(sampledCandidate.first);
			candidate.priorWeight = static_cast<double>(sampledCandidate.second)
				/ static_cast<double>(local.samplesDrawn);
			candidates.push_back(candidate);
		}
	}

	local.uniqueCandidates = candidates.size();
	if (candidates.empty())
		return fail("no-candidates-generated");

	// Privileged self-play diagnostics measure proposal coverage separately
	// from posterior quality. The actual rack is never inserted into the prior.
	Rack actualLeave;
	bool actualLeaveKnown = false;
	if (previousPlayer.racksAreKnown() && observedMove.action != Move::BlindExchange)
	{
		actualLeave = Rack(previousPlayer.rack());
		if (!removedFromRack.empty())
			actualLeave.unload(removedFromRack);
		actualLeaveKnown = actualLeave.size() == leaveSize;
		if (actualLeaveKnown)
		{
			local.actualLeaveKnown = 1;
			for (std::size_t i = 0; i < candidates.size(); ++i)
				if (candidates[i].leave.equals(actualLeave))
				{
					++local.actualLeaveCandidateHits;
					local.actualLeavePriorProposalMass += candidates[i].priorWeight;
					break;
				}
		}
	}

	// Randomize evaluation order. If the wall-clock budget is reached, the
	// evaluated subset is a random subset rather than a lexicographic prefix.
	QUACKLE_DATAMANAGER->shuffle(candidates);
	const bool scoreMoveChoice = !uninformativeObservation;
	std::size_t evaluatedCount = 0;
	bool actualLeaveWasScored = false;
	bool stoppedByDeadline = false;
	for (const Candidate &sampledCandidate : candidates)
	{
		if (shouldAbort && shouldAbort())
		{
			++local.cancelled;
			return fail("cancelled");
		}
		if (Clock::now() >= evaluationDeadline)
		{
			stoppedByDeadline = true;
			break;
		}

		const Rack candidateLeave(sampledCandidate.leave);
		double likelihood = 1.0;
		if (scoreMoveChoice)
		{
			const LetterString reconstructedTiles = String::alphabetize(removedFromRack + candidateLeave.tiles());
			if (reconstructedTiles.size() != rackSize)
				continue;
			GamePosition hypotheticalPosition(previousPosition);
			hypotheticalPosition.setCurrentPlayerRack(Rack(reconstructedTiles), true);
			if (options.likelihoodMode == OpponentModelOptions::BinaryStaticBest)
			{
				const Move &staticBest = hypotheticalPosition.staticBestMove();
				likelihood = sameMoveChoice(staticBest, observedMove) ? 1.0 : 0.0;
			}
			else
			{
				std::vector<double> alternativeEquities;
				const int candidateCount = std::max(1, options.staticCandidateCount);
				hypotheticalPosition.kibitz(candidateCount);
				const MoveList &moves = hypotheticalPosition.moves();
				bool observedFound = false;
				double observedEquity = 0.0;
				alternativeEquities.reserve(moves.size());
				for (const Move &candidateMove : moves)
				{
					if (sameMoveChoice(candidateMove, observedMove))
					{
						observedFound = true;
						observedEquity = candidateMove.equity;
					}
					else
						alternativeEquities.push_back(candidateMove.equity);
				}
				if (!observedFound)
				{
					// The observed move remains evidence even when it is outside the
					// truncated static shortlist. Score it directly and include it in
					// the softmax denominator instead of assigning every such rack
					// the same arbitrary likelihood floor.
					Move scoredObservedMove(observedMove);
					hypotheticalPosition.scoreMove(scoredObservedMove);
					observedEquity = scoredObservedMove.equity;
					++local.observedMovesOutsideStaticTopK;
				}
				likelihood = softmaxChoiceLikelihood(observedEquity, alternativeEquities,
					options.softmaxTemperature, options.likelihoodFloor);
			}
		}
		++local.candidatesEvaluated;
		++evaluatedCount;
		if (actualLeaveKnown && scoreMoveChoice && sampledCandidate.leave.equals(actualLeave))
		{
			actualLeaveWasScored = true;
			++local.actualLeaveLikelihoodEvaluations;
			local.actualLeaveLikelihoodSum += likelihood;
			local.actualLeaveLogLikelihoodSum += std::log(std::max(1e-300, likelihood));
		}
		if (likelihood > 0.0 && std::isfinite(likelihood))
		{
			ProbableRack inferred;
			inferred.rack = candidateLeave;
			inferred.probability = sampledCandidate.priorWeight * likelihood;
			inferred.possibility = inferred.probability;
			inferredLeaves.push_back(inferred);
		}
		// Check every candidate, not every 16 candidates. A slow kibitz can still
		// overrun the limit once, but can no longer consume up to 16 evaluations
		// after the deadline before the timeout is noticed.
		if (Clock::now() >= evaluationDeadline)
		{
			stoppedByDeadline = evaluatedCount < candidates.size();
			break;
		}
	}
	if (stoppedByDeadline)
	{
		++local.timeBudgetExceeded;
		const std::size_t minimumRequired = std::min(
			std::max<std::size_t>(1, options.minimumPartialEvaluations), candidates.size());
		if (evaluatedCount < minimumRequired)
		{
			++local.timeBudgetFallbacks;
			return fail("evaluation-budget-insufficient-candidates");
		}
		if (!inferredLeaves.empty())
			++local.partialBudgetPosteriors;
	}

	if (inferredLeaves.empty())
		return fail("all-candidates-rejected");

	normalize(inferredLeaves);
	if (inferredLeaves.empty() || !validatePosterior(inferredLeaves, candidateBag, leaveSize))
		return fail("posterior-validation-failed");

	// Score the actual rack only after posterior construction. These counters are
	// self-play diagnostics; actual hidden rack information never changes weights.
	if (actualLeaveKnown)
	{
		for (const ProbableRack &candidate : inferredLeaves)
			if (candidate.rack.equals(actualLeave))
			{
				local.actualLeavePosteriorMass = candidate.probability;
				if (actualLeaveWasScored)
					local.actualLeavePosteriorMassWhenEvaluated = candidate.probability;
				break;
			}
		auto best = std::max_element(inferredLeaves.begin(), inferredLeaves.end(),
				[](const ProbableRack &a, const ProbableRack &b) { return a.probability < b.probability; });
		if (best != inferredLeaves.end() && best->rack.equals(actualLeave))
			local.actualLeaveTopOneHits = 1;
	}

	return finish(true, "");
}

bool OpponentModel::validatePosterior(const ProbableRackList &leaves, const Bag &availableTiles,
	unsigned int expectedRackSize, double tolerance)
{
	if (leaves.empty())
		return false;

	double sum = 0.0;
	char availableCounts[QUACKLE_FIRST_LETTER + QUACKLE_MAXIMUM_ALPHABET_SIZE];
	availableTiles.letterCounts(availableCounts);

	for (const ProbableRack &candidate : leaves)
	{
		if (candidate.rack.size() != expectedRackSize || candidate.probability < 0.0
			|| !std::isfinite(candidate.probability))
			return false;
		sum += candidate.probability;

		char candidateCounts[QUACKLE_FIRST_LETTER + QUACKLE_MAXIMUM_ALPHABET_SIZE];
		String::counts(candidate.rack.tiles(), candidateCounts);
		for (int i = 0; i < QUACKLE_FIRST_LETTER + QUACKLE_MAXIMUM_ALPHABET_SIZE; ++i)
			if (candidateCounts[i] > availableCounts[i])
				return false;
	}

	return std::isfinite(sum) && std::abs(sum - 1.0) <= tolerance;
}

OpponentModelDiagnostics OpponentModel::diagnostics()
{
	std::lock_guard<std::mutex> lock(diagnosticsMutex);
	return globalDiagnostics;
}

void OpponentModel::resetDiagnostics()
{
	std::lock_guard<std::mutex> lock(diagnosticsMutex);
	globalDiagnostics = OpponentModelDiagnostics();
}
