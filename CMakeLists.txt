cmake_minimum_required (VERSION 3.16)

project (libquackle)

message("-- Configuring libquackle")

include("${CMAKE_CURRENT_SOURCE_DIR}/Settings.cmake")

find_package(Threads REQUIRED)

set(LIBQUACKLE_SOURCES
	alphabetparameters.cpp
	bag.cpp
	board.cpp
	boardparameters.cpp
	bogowinplayer.cpp
	catchall.cpp
	clock.cpp
	computerplayer.cpp
	computerplayercollection.cpp
	cputopology.cpp
	datamanager.cpp
	endgame.cpp
	endgameplayer.cpp
	enumerator.cpp
	evaluator.cpp
	fixedstring.cpp
	game.cpp
	gameparameters.cpp
	generator.cpp
	lexiconparameters.cpp
	move.cpp
	opponentmodel.cpp
	player.cpp
	playerlist.cpp
	preendgame.cpp
	rack.cpp
	reporter.cpp
	resolvent.cpp
	sim.cpp
	strategyparameters.cpp
)

set(LIBQUACKLE_HEADERS
	alphabetparameters.h
	bag.h
	board.h
	boardparameters.h
	bogowinplayer.h
	catchall.h
	clock.h
	computerplayer.h
	computerplayercollection.h
	cputopology.h
	datamanager.h
	endgame.h
	endgameplayer.h
	enumerator.h
	evaluator.h
	fixedstring.h
	gaddag.h
	game.h
	gameparameters.h
	generator.h
	lexiconparameters.h
	move.h
	opponentmodel.h
	player.h
	playerlist.h
	preendgame.h
	rack.h
	reporter.h
	resolvent.h
	sim.h
	strategyparameters.h
	uv.h
)

add_library(libquackle
	${LIBQUACKLE_SOURCES} ${LIBQUACKLE_HEADERS}
)
set_target_properties(libquackle PROPERTIES OUTPUT_NAME quackle)

target_link_libraries(libquackle Threads::Threads)

# Small invariant tests for posterior normalization, tile accounting, and blanks.
enable_testing()
add_executable(opponentmodel_unit_test test/opponentmodel_test.cpp)
target_include_directories(opponentmodel_unit_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(opponentmodel_unit_test libquackle)
add_test(NAME opponentmodel_unit_test COMMAND opponentmodel_unit_test)

# Headless tournament runner: links only libquackle, so it can be built and
# smoke-tested without the Qt GUI dependencies.
add_executable(opponentmodel_tournament_headless
	test/opponentmodel_tournament.cpp
	test/trademarkedboards.cpp
	test/trademarkedboards.h
)
target_include_directories(opponentmodel_tournament_headless PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/test")
target_link_libraries(opponentmodel_tournament_headless libquackle)
set_target_properties(opponentmodel_tournament_headless PROPERTIES OUTPUT_NAME opponentmodel_tournament)
