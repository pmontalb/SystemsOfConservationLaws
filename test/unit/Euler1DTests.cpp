#include "ConservationLaws/Convergence.h"
#include "ConservationLaws/Euler1D.h"

#include <gtest/gtest.h>

#include <vector>

TEST(Euler1DTest, SodShockTubeMatchesExactRiemannAcrossSolvers)
{
	const auto params = socl::SodShockTube<double>(300);
	for (const auto scheme : { socl::Euler1DScheme::LaxFriedrichs, socl::Euler1DScheme::Rusanov, socl::Euler1DScheme::Hll,
							   socl::Euler1DScheme::Hllc, socl::Euler1DScheme::MusclHllc, socl::Euler1DScheme::Eno3Hllc,
							   socl::Euler1DScheme::Weno5Hllc, socl::Euler1DScheme::Weno9Hllc })
	{
		const auto sol = socl::SolveShockTube1D(params, scheme);
		std::vector<double> exactRho(sol.x.size());
		for (std::size_t i = 0; i < sol.x.size(); ++i)
			exactRho[i] = socl::ExactRiemannEuler1D(sol.x[i], params.tEnd, params).rho;

		const auto err = socl::ComputeErrorNorms1D(sol.rho, exactRho, sol.dx);
		EXPECT_LT(err.l1, 0.035);
	}
}

TEST(Euler1DTest, LaxShockTubeMatchesExactRiemann)
{
	const auto params = socl::LaxShockTube<double>(300);
	const auto sol = socl::SolveShockTube1D(params, socl::Euler1DScheme::Weno5Hllc);

	std::vector<double> exactRho(sol.x.size());
	std::vector<double> exactP(sol.x.size());
	for (std::size_t i = 0; i < sol.x.size(); ++i)
	{
		const auto ex = socl::ExactRiemannEuler1D(sol.x[i], params.tEnd, params);
		exactRho[i] = ex.rho;
		exactP[i] = ex.p;
	}

	const auto errRho = socl::ComputeErrorNorms1D(sol.rho, exactRho, sol.dx);
	const auto errP = socl::ComputeErrorNorms1D(sol.p, exactP, sol.dx);
	EXPECT_LT(errRho.l1, 0.02);
	EXPECT_LT(errP.l1, 0.06);
}

TEST(Euler1DTest, MovingPistonCompressionAndExpansionMatchExact)
{
	const socl::Piston1DParams<double> compParams {
		.initial = { .rho = 1.0, .u = 0.0, .p = 1.0 },
		.pistonVelocity = 0.8,
		.xPiston0 = 0.0,
		.xMax = 1.5,
		.tEnd = 0.4,
		.gamma = 1.4,
		.nCells = 300,
		.cfl = 0.4
	};
	const auto compSol = socl::SolvePiston1D(compParams);
	std::vector<double> compExactRho(compSol.x.size());
	for (std::size_t i = 0; i < compSol.x.size(); ++i)
		compExactRho[i] = socl::ExactPiston1D(compSol.x[i], compParams.tEnd, compParams).rho;
	EXPECT_LT(socl::ComputeErrorNorms1D(compSol.rho, compExactRho, compSol.dx).l1, 0.025);

	const socl::Piston1DParams<double> expParams {
		.initial = { .rho = 1.0, .u = 0.0, .p = 1.0 },
		.pistonVelocity = -0.6,
		.xPiston0 = 0.0,
		.xMax = 1.5,
		.tEnd = 0.4,
		.gamma = 1.4,
		.nCells = 300,
		.cfl = 0.4
	};
	const auto expSol = socl::SolvePiston1D(expParams);
	std::vector<double> expExactRho(expSol.x.size());
	for (std::size_t i = 0; i < expSol.x.size(); ++i)
		expExactRho[i] = socl::ExactPiston1D(expSol.x[i], expParams.tEnd, expParams).rho;
	EXPECT_LT(socl::ComputeErrorNorms1D(expSol.rho, expExactRho, expSol.dx).l1, 0.015);
}
