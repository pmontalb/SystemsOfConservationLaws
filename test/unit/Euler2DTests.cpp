#include "ConservationLaws/Euler2D.h"

#include <gtest/gtest.h>

#include <cmath>

TEST(Euler2DTest, RiemannConfig3ProducesFinitePositiveDensityAndPressure)
{
	constexpr std::size_t n = 64;
	socl::Euler2DSimulation<double> sim(0.0, 1.0, 0.0, 1.0, n, n, 1.4, false);
	sim.Initialize([](const double x, const double y) noexcept
	{
		return socl::Riemann2DInitialCondition(x, y, socl::Riemann2DConfig::Config3FourShocks);
	});
	sim.AdvanceUntil(0.3, 0.45, socl::Euler2DScheme::Weno5Hllc);

	const auto sol = sim.ExtractSolution();
	ASSERT_EQ(sol.rho.Rows(), n);
	ASSERT_EQ(sol.rho.Cols(), n);
	for (std::size_t j = 0; j < n; ++j)
	{
		for (std::size_t i = 0; i < n; ++i)
		{
			EXPECT_TRUE(std::isfinite(sol.rho(j, i)));
			EXPECT_GT(sol.rho(j, i), 0.0);
			EXPECT_GT(sol.p(j, i), 0.0);
		}
	}
}
