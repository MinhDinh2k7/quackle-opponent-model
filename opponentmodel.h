#ifndef QUACKLE_OPPONENTMODEL_H
#define QUACKLE_OPPONENTMODEL_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "enumerator.h"
#include "game.h"

namespace Quackle
{

struct OpponentModelOptions
{
	enum LikelihoodMode
	{
		BinaryStaticBest,
		SoftmaxStaticCandidates
	};

	LikelihoodMode likelihoodMode = SoftmaxStaticCandidates;
	std::size_t candidateSamples = 2048;
	std::size_t exactEnumerationLimit = 4096;
	std::size_t minimumPartialEvaluations = 32;
	int maximumInferenceMilliseconds = 1000;
	int staticCandidateCount = 14;
	double softmaxTemperature = 12.0;
	double likelihoodFloor = 0.0001;
};

struct OpponentModelDiagnostics
{
	std::uint64_t attempts = 0;
	std::uint64_t successes = 0;
	std::uint64_t fallbacks = 0;
	std::uint64_t samplesDrawn = 0;
	std::uint64_t uniqueCandidates = 0;
	std::uint64_t candidatesEvaluated = 0;
	std::uint64_t cancelled = 0;
	std::uint64_t timeBudgetExceeded = 0;
	std::uint64_t timeBudgetFallbacks = 0;
	std::uint64_t samplingBudgetStops = 0;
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
	double totalMilliseconds = 0.0;
	std::string lastFallbackReason;
};

class OpponentModel
{
public:
	// Samples the hidden leave distribution from the unseen-tile prior, then
	// reweights samples with a binary or soft move-choice likelihood.
	static bool inferOpponentLeaves(const History &history, ProbableRackList &inferredLeaves,
		const OpponentModelOptions &options = OpponentModelOptions(),
		const std::function<bool()> &shouldAbort = std::function<bool()>());

	// Checks finite, normalized posterior weights and verifies that every
	// candidate rack is a feasible multiset from availableTiles.
	static bool validatePosterior(const ProbableRackList &leaves, const Bag &availableTiles,
		unsigned int expectedRackSize, double tolerance = 1e-6);

	// Stable softmax choice probability used by the rack-conditioned likelihood model.
	// alternativeEquities contains the competing static candidate moves; the observed
	// move is always included, even when it falls outside the static top-K shortlist.
	static double softmaxChoiceLikelihood(double observedEquity,
		const std::vector<double> &alternativeEquities, double temperature,
		double likelihoodFloor = 0.0001);

	static OpponentModelDiagnostics diagnostics();
	static void resetDiagnostics();
};

}

#endif
