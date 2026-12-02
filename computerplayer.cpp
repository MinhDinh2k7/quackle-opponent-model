/*
 *  Quackle -- Crossword game artificial intelligence and analysis tool
 *  Copyright (C) 2005-2019 Jason Katz-Brown, John O'Laughlin, and John Fultz.
 *
 *  This program is free software; you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation; either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program. If not, see <http://www.gnu.org/licenses/>.
 */

#include "computerplayer.h"
#include "endgameplayer.h"

using namespace Quackle;

ComputerPlayer::ComputerPlayer()
	: m_name(MARK_UV("Computer Player")), m_id(0), m_dispatch(0), m_hasBaseSimulationSeed(false), m_baseSimulationSeed(0)
{
	m_parameters.secondsPerTurn = 10;
	m_parameters.inferring = false;
	m_parameters.fixedIterationsPerCandidate = 0;
	m_parameters.binaryOpponentLikelihood = false;
	m_parameters.opponentModelSamples = 2048;
	m_parameters.opponentModelTimeBudgetMilliseconds = 1000;
	m_parameters.opponentModelStaticCandidateCount = 14;
	m_parameters.opponentModelSoftmaxTemperature = 12.0;
	m_parameters.opponentModelLikelihoodFloor = 0.0001;
}

ComputerPlayer::~ComputerPlayer() {}

void ComputerPlayer::setDispatch(ComputerDispatch *dispatch)
{
	m_dispatch = dispatch;
	m_simulator.setDispatch(dispatch);
}

void ComputerPlayer::setPosition(const GamePosition &position)
{
	m_simulator.setPosition(position);
	if (m_hasBaseSimulationSeed)
		m_simulator.setRandomSeed(m_baseSimulationSeed ^ (static_cast<std::uint64_t>(position.turnNumber() + 1) * 0x9E3779B97F4A7C15ULL));
}

void ComputerPlayer::setPosition(const History &history)
{
	m_simulator.setPosition(history);
	if (m_hasBaseSimulationSeed)
		m_simulator.setRandomSeed(m_baseSimulationSeed ^ (static_cast<std::uint64_t>(history.size() + 1) * 0x9E3779B97F4A7C15ULL));
}

bool ComputerPlayer::shouldAbort()
{
	return m_dispatch && m_dispatch->shouldAbort();
}

void ComputerPlayer::signalFractionDone(double fractionDone)
{
	if (m_dispatch)
		m_dispatch->signalFractionDone(fractionDone);
}

void ComputerPlayer::considerMove(const Move &move)
{
	m_simulator.addConsideredMove(move);
}

void ComputerPlayer::setConsideredMoves(const MoveList &moves)
{
	m_simulator.setConsideredMoves(moves);
}

MoveList ComputerPlayer::moves(int /* nmoves */)
{
	MoveList ret;
	ret.push_back(move());
	return ret;
}

///////

StaticPlayer::StaticPlayer()
{
	m_name = MARK_UV("Static Player");
	m_id = 1;
}

StaticPlayer::~StaticPlayer() {}

Move StaticPlayer::move()
{
	return m_simulator.currentPosition().staticBestMove();
}

MoveList StaticPlayer::moves(int nmoves)
{
	m_simulator.currentPosition().kibitz(nmoves);
	return m_simulator.currentPosition().moves();
}

ScalingDispatch::ScalingDispatch(ComputerDispatch *shadow, double scale, double addition)
	: m_shadow(shadow), m_scale(scale), m_addition(addition)
{
}

bool ScalingDispatch::shouldAbort()
{
	return m_shadow->shouldAbort();
}

void ScalingDispatch::signalFractionDone(double fractionDone)
{
	m_shadow->signalFractionDone(fractionDone * m_scale + m_addition);
}
