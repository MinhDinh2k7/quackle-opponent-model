#include <cmath>
#include <iostream>

#include "datamanager.h"
#include "move.h"
#include "opponentmodel.h"

namespace
{
Quackle::LetterString encode(const char *text)
{
	return QUACKLE_ALPHABET_PARAMETERS->encode(MARK_UV(text));
}
}

int main()
{
	Quackle::DataManager dataManager;
	Quackle::Bag fullBag;
	fullBag.prepareFullBag();

	Quackle::ProbableRackList posterior;
	posterior.push_back({Quackle::Rack(encode("A?")), 0.25, 0.25});
	posterior.push_back({Quackle::Rack(encode("AE")), 0.75, 0.75});
	if (!Quackle::OpponentModel::validatePosterior(posterior, fullBag, 2))
	{
		std::cerr << "Valid posterior / tile accounting check failed\n";
		return 1;
	}

	Quackle::ProbableRackList badPosterior;
	badPosterior.push_back({Quackle::Rack(encode("??")), 0.4, 0.4});
	badPosterior.push_back({Quackle::Rack(encode("AE")), 0.4, 0.4});
	if (Quackle::OpponentModel::validatePosterior(badPosterior, fullBag, 2))
	{
		std::cerr << "Non-normalized posterior was incorrectly accepted\n";
		return 1;
	}

	Quackle::ProbableRackList impossibleBlankPosterior;
	impossibleBlankPosterior.push_back({Quackle::Rack(encode("???")), 1.0, 1.0});
	if (Quackle::OpponentModel::validatePosterior(impossibleBlankPosterior, fullBag, 3))
	{
		std::cerr << "Impossible blank-tile multiplicity was incorrectly accepted\n";
		return 1;
	}

	Quackle::ProbableRackList oneTilePosterior;
	oneTilePosterior.push_back({Quackle::Rack(encode("Z")), 1.0, 1.0});
	if (!Quackle::OpponentModel::validatePosterior(oneTilePosterior, fullBag, 1))
	{
		std::cerr << "Reduced rack-size posterior check failed\n";
		return 1;
	}

	// An exact small-pool enumeration must include every feasible multiset
	// leave and normalize its hypergeometric prior.
	Quackle::Bag smallBag(encode("AAB?"));
	Quackle::Enumerator exactEnumerator(smallBag);
	Quackle::ProbableRackList exactRacks;
	exactEnumerator.enumerate(&exactRacks, 2);
	double exactPriorSum = 0.0;
	for (const Quackle::ProbableRack &rack : exactRacks)
		exactPriorSum += rack.probability;
	if (exactRacks.size() != 4 || std::abs(exactPriorSum - 1.0) > 1e-6)
	{
		std::cerr << "Exact leave enumeration / prior normalization failed\n";
		return 1;
	}

	// A move outside the static top-K list must retain a rack-dependent,
	// nonzero likelihood instead of receiving the same fixed floor for every rack.
	const std::vector<double> alternatives = {10.0, 8.0, 7.0};
	const double plausibleOutsideTopK = Quackle::OpponentModel::softmaxChoiceLikelihood(9.0, alternatives, 2.0, 1e-6);
	const double implausibleOutsideTopK = Quackle::OpponentModel::softmaxChoiceLikelihood(4.0, alternatives, 2.0, 1e-6);
	if (!(plausibleOutsideTopK > implausibleOutsideTopK && implausibleOutsideTopK > 0.0))
	{
		std::cerr << "Softmax likelihood did not distinguish observed move utility outside top-K\n";
		return 1;
	}
	const double shifted = Quackle::OpponentModel::softmaxChoiceLikelihood(109.0, {110.0, 108.0, 107.0}, 2.0, 1e-6);
	if (std::abs(plausibleOutsideTopK - shifted) > 1e-10)
	{
		std::cerr << "Softmax likelihood is not invariant to adding a common equity offset\n";
		return 1;
	}
	const double sharp = Quackle::OpponentModel::softmaxChoiceLikelihood(10.0, {8.0, 7.0}, 2.0, 1e-6);
	const double diffuse = Quackle::OpponentModel::softmaxChoiceLikelihood(10.0, {8.0, 7.0}, 20.0, 1e-6);
	if (!(sharp > diffuse))
	{
		std::cerr << "Softmax temperature calibration test failed\n";
		return 1;
	}

	dataManager.seedRandomNumbers(123456U);
	const int firstRandomValue = dataManager.randomInteger(0, 1000000);
	dataManager.seedRandomNumbers(123456U);
	const int repeatedRandomValue = dataManager.randomInteger(0, 1000000);
	if (firstRandomValue != repeatedRandomValue)
	{
		std::cerr << "Seeded RNG reproducibility check failed\n";
		return 1;
	}

	const Quackle::Move blankPlay = Quackle::Move::createPlaceMove(7, 7, true, encode("A?"));
	const Quackle::LetterString removed = blankPlay.usedTiles();
	Quackle::Rack originalRack(encode("A?B"));
	Quackle::Rack trueLeave(originalRack);
	if (!trueLeave.unload(removed))
	{
		std::cerr << "Blank-tile rack reconstruction failed to unload played tiles\n";
		return 1;
	}
	const Quackle::Rack reconstructed(Quackle::String::alphabetize(removed + trueLeave.tiles()));
	if (!reconstructed.equals(originalRack))
	{
		std::cerr << "Blank-tile rack reconstruction did not reproduce the original rack\n";
		return 1;
	}

	std::cout << "Opponent-model normalization, tile accounting, exact-prior enumeration, "
		"softmax calibration, and blank reconstruction tests passed\n";
	return 0;
}
