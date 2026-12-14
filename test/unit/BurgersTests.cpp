#include "ConservationLaws/Burgers1D.h"
#include "ConservationLaws/Convergence.h"

#include <gtest/gtest.h>

#include <array>
#include <vector>

TEST(Burgers1DTest, RarefactionJumpMatchesExactSolutionAcrossSchemes)
{
	const socl::BurgersJumpParams<double> params {
		.uLeft = 0.5,
		.uRight = 1.5,
		.xJump = 0.5,
		.xMin = 0.0,
		.xMax = 1.0,
		.tEnd = 0.2,
		.nPoints = 401,
		.cfl = 0.4
	};

	const std::array schemes {
		socl::BurgersScheme::Upwind1,
		socl::BurgersScheme::LaxFriedrichs,
		socl::BurgersScheme::LaxWendroff,
		socl::BurgersScheme::Eno3,
		socl::BurgersScheme::Weno5Z,
		socl::BurgersScheme::Weno9Z
	};

	for (const auto scheme : schemes)
	{
		const auto sol = socl::SolveBurgersJump1D(params, scheme);
		std::vector<double> exact(sol.x.size());
		for (std::size_t i = 0; i < sol.x.size(); ++i)
			exact[i] = socl::ExactBurgersRiemann(sol.x[i], params.tEnd, params.uLeft, params.uRight, params.xJump);

		const auto err = socl::ComputeErrorNorms1D(sol.u, exact, sol.dx);
		EXPECT_LT(err.l1, 0.025);
		EXPECT_GE(sol.u.front(), 0.49);
		EXPECT_LE(sol.u.back(), 1.51);
	}
}

TEST(Burgers1DTest, ShockJumpPropagatesAtRankineHugoniotSpeed)
{
	const socl::BurgersJumpParams<double> params {
		.uLeft = 1.5,
		.uRight = 0.5,
		.xJump = 0.3,
		.xMin = 0.0,
		.xMax = 1.0,
		.tEnd = 0.2,
		.nPoints = 401,
		.cfl = 0.4
	};

	const auto sol = socl::SolveBurgersJump1D(params, socl::BurgersScheme::Weno5Z);
	std::vector<double> exact(sol.x.size());
	for (std::size_t i = 0; i < sol.x.size(); ++i)
		exact[i] = socl::ExactBurgersRiemann(sol.x[i], params.tEnd, params.uLeft, params.uRight, params.xJump);

	const auto err = socl::ComputeErrorNorms1D(sol.u, exact, sol.dx);
	EXPECT_LT(err.l1, 0.01);
}
