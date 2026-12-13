#include "ConservationLaws/Burgers1D.h"
#include "ConservationLaws/Convergence.h"
#include "ConservationLaws/Euler1D.h"
#include "ConservationLaws/Euler2D.h"

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <vector>

namespace
{
	template<typename Fn>
	double MeasureBurgersSmoothSlope(const std::vector<std::size_t>& grids, const socl::BurgersScheme scheme, Fn&&)
	{
		constexpr double tEnd = 0.12;
		std::vector<double> hVals;
		std::vector<double> l1Vals;
		for (const auto n : grids)
		{
			const auto sol = socl::SolveBurgersSmoothPeriodic1D<double>(n, tEnd, scheme);
			std::vector<double> exact(n);
			for (std::size_t i = 0; i < n; ++i)
				exact[i] = socl::ExactBurgersSmoothSine(sol.x[i], tEnd);
			const auto err = socl::ComputeErrorNorms1D(sol.u, exact, sol.dx);
			hVals.push_back(sol.dx);
			l1Vals.push_back(err.l1);
		}
		return socl::FitLogLogSlope(hVals, l1Vals).slope;
	}
}	 // namespace

TEST(ConvergenceTest, Burgers1DSmoothOrdersMatchTheory)
{
	const std::vector<std::size_t> grids123 { 40, 80, 160, 320 };
	const double pUpwind = MeasureBurgersSmoothSlope(grids123, socl::BurgersScheme::Upwind1, 0);
	const double pLf = MeasureBurgersSmoothSlope(grids123, socl::BurgersScheme::LaxFriedrichs, 0);
	const double pLw = MeasureBurgersSmoothSlope(grids123, socl::BurgersScheme::LaxWendroff, 0);
	const double pEno = MeasureBurgersSmoothSlope(grids123, socl::BurgersScheme::Eno3, 0);
	const double pWeno = MeasureBurgersSmoothSlope({ 20, 40, 80 }, socl::BurgersScheme::Weno5Z, 0);

	EXPECT_NEAR(pUpwind, 1.0, 0.15);
	EXPECT_NEAR(pLf, 1.0, 0.15);
	EXPECT_NEAR(pLw, 2.0, 0.15);
	EXPECT_NEAR(pEno, 3.0, 0.35);
	EXPECT_GT(pWeno, 4.5);
}

TEST(ConvergenceTest, Burgers1DRarefactionJumpOrderMatchesTheory)
{
	const socl::BurgersJumpParams<double> base { .uLeft = 0.5, .uRight = 1.5, .xJump = 0.5, .xMin = 0.0, .xMax = 1.0, .tEnd = 0.2 };
	std::vector<double> hVals;
	std::vector<double> l1Vals;
	for (const std::size_t n : { 101ul, 201ul, 401ul, 801ul })
	{
		auto p = base;
		p.nPoints = n;
		const auto sol = socl::SolveBurgersJump1D(p, socl::BurgersScheme::Weno5Z);
		std::vector<double> exact(n);
		for (std::size_t i = 0; i < n; ++i)
			exact[i] = socl::ExactBurgersRiemann(sol.x[i], p.tEnd, p.uLeft, p.uRight, p.xJump);
		hVals.push_back(sol.dx);
		l1Vals.push_back(socl::ComputeErrorNorms1D(sol.u, exact, sol.dx).l1);
	}
	const double slope = socl::FitLogLogSlope(hVals, l1Vals).slope;
	EXPECT_GT(slope, 0.8);
	EXPECT_LT(slope, 1.3);
}

TEST(ConvergenceTest, Euler1DSmoothEntropyWaveOrdersMatchTheory)
{
	constexpr double tEnd = 0.25;
	constexpr double gamma = 1.4;
	constexpr double twoPi = 2.0 * std::numbers::pi;
	auto runOrder = [&](const std::vector<std::size_t>& grids, const socl::Euler1DScheme scheme)
	{
		std::vector<double> hVals;
		std::vector<double> l1Vals;
		for (const auto n : grids)
		{
			const auto sol = socl::SolveEuler1D<double>(0.0, 1.0, n, tEnd, gamma, 0.4, scheme, true, [&](const double x) noexcept
			{
				return socl::Primitive1D<double> { .rho = 1.0 + 0.2 * std::sin(twoPi * x), .u = 1.0, .p = 1.0 };
			});
			std::vector<double> exact(n);
			for (std::size_t i = 0; i < n; ++i)
				exact[i] = 1.0 + 0.2 * std::sin(twoPi * (sol.x[i] - tEnd));
			hVals.push_back(sol.dx);
			l1Vals.push_back(socl::ComputeErrorNorms1D(sol.rho, exact, sol.dx).l1);
		}
		return socl::FitLogLogSlope(hVals, l1Vals).slope;
	};

	EXPECT_NEAR(runOrder({ 40, 80, 160 }, socl::Euler1DScheme::Hllc), 1.0, 0.15);
	EXPECT_NEAR(runOrder({ 40, 80, 160 }, socl::Euler1DScheme::MusclHllc), 2.0, 0.2);
	EXPECT_NEAR(runOrder({ 40, 80, 160 }, socl::Euler1DScheme::Eno3Hllc), 3.0, 0.35);
	EXPECT_GT(runOrder({ 20, 40, 80 }, socl::Euler1DScheme::Weno5Hllc), 4.5);
}

TEST(ConvergenceTest, Euler1DSodAndPistonShockL1OrdersMatchTheory)
{
	// Discontinuous Riemann problems converge at O(h^1) (or ~0.75-1.0 due to contact discontinuity) in L1
	std::vector<double> hSod;
	std::vector<double> eSod;
	for (const std::size_t n : { 100ul, 200ul, 400ul, 800ul })
	{
		const auto params = socl::SodShockTube<double>(n);
		const auto sol = socl::SolveShockTube1D(params, socl::Euler1DScheme::Weno5Hllc);
		std::vector<double> exact(n);
		for (std::size_t i = 0; i < n; ++i)
			exact[i] = socl::ExactRiemannEuler1D(sol.x[i], params.tEnd, params).rho;
		hSod.push_back(sol.dx);
		eSod.push_back(socl::ComputeErrorNorms1D(sol.rho, exact, sol.dx).l1);
	}
	const double sodSlope = socl::FitLogLogSlope(hSod, eSod).slope;
	EXPECT_GT(sodSlope, 0.7);

	std::vector<double> hPis;
	std::vector<double> ePis;
	for (const std::size_t n : { 100ul, 200ul, 400ul, 800ul })
	{
		const socl::Piston1DParams<double> p { .pistonVelocity = 0.8, .tEnd = 0.4, .nCells = n };
		const auto sol = socl::SolvePiston1D(p);
		std::vector<double> exact(n);
		for (std::size_t i = 0; i < n; ++i)
			exact[i] = socl::ExactPiston1D(sol.x[i], p.tEnd, p).rho;
		hPis.push_back(sol.dx);
		ePis.push_back(socl::ComputeErrorNorms1D(sol.rho, exact, sol.dx).l1);
	}
	const double pistonSlope = socl::FitLogLogSlope(hPis, ePis).slope;
	EXPECT_GT(pistonSlope, 0.75);
}

TEST(ConvergenceTest, Euler2DIsentropicVortexOrdersMatchTheory)
{
	constexpr double tEnd = 0.5;
	auto runOrder2D = [&](const std::vector<std::size_t>& grids, const socl::Euler2DScheme scheme)
	{
		std::vector<double> hVals;
		std::vector<double> l1Vals;
		for (const auto n : grids)
		{
			socl::Euler2DSimulation<double> sim(0.0, 10.0, 0.0, 10.0, n, n, 1.4, true);
			sim.Initialize([](const double x, const double y) noexcept
			{
				return socl::ExactIsentropicVortex2D(x, y, 0.0);
			});
			sim.AdvanceUntil(tEnd, 0.4, scheme);
			const auto sol = sim.ExtractSolution();
			std::vector<double> num(n * n);
			std::vector<double> exact(n * n);
			for (std::size_t i = 0; i < n; ++i)
			{
				for (std::size_t j = 0; j < n; ++j)
				{
					const double x = (static_cast<double>(i) + 0.5) * sol.dx;
					const double y = (static_cast<double>(j) + 0.5) * sol.dy;
					num[i * n + j] = sol.rho(j, i);
					exact[i * n + j] = socl::ExactIsentropicVortex2D(x, y, tEnd).rho;
				}
			}
			hVals.push_back(sol.dx);
			l1Vals.push_back(socl::ComputeErrorNorms2D(num, exact, sol.dx * sol.dy).l1);
		}
		return socl::FitLogLogSlope(hVals, l1Vals).slope;
	};

	EXPECT_NEAR(runOrder2D({ 48, 96, 192 }, socl::Euler2DScheme::Hllc), 1.0, 0.25);
	EXPECT_NEAR(runOrder2D({ 48, 96, 192 }, socl::Euler2DScheme::MusclHllc), 2.0, 0.25);
	EXPECT_GT(runOrder2D({ 48, 64, 96 }, socl::Euler2DScheme::Weno5Hllc), 4.6);
}
