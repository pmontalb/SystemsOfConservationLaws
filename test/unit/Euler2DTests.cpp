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
			EXPECT_GT(sol.rho(j, i), 0.0);
			EXPECT_LT(sol.rho(j, i), 1e6);
			EXPECT_GT(sol.p(j, i), 0.0);
		}
	}
}

TEST(Euler2DTest, HoledDomainShockDiffractionWithCircleAndSquare)
{
	constexpr std::size_t n = 64;
	for (const auto shape : { socl::ObstacleShape2D::Circle, socl::ObstacleShape2D::Square })
	{
		socl::Euler2DSimulation<double> sim(0.0, 1.0, 0.0, 1.0, n, n, 1.4, false);
		const auto obs = socl::MakeObstacle2D<double>(socl::Riemann2DConfig::HoledDomainShock, shape);
		sim.SetObstacle(obs);
		sim.Initialize([](const double x, const double y) noexcept
		{
			return socl::Riemann2DInitialCondition(x, y, socl::Riemann2DConfig::HoledDomainShock);
		});
		sim.AdvanceUntil(0.25, 0.45, socl::Euler2DScheme::Weno5Hllc);

		const auto sol = sim.ExtractSolution();
		double maxFluidRho = 0.0;
		for (std::size_t j = 0; j < n; ++j)
		{
			for (std::size_t i = 0; i < n; ++i)
			{
				EXPECT_GE(sol.rho(j, i), 0.0);
				EXPECT_LT(sol.rho(j, i), 1e6);
				if (sol.rho(j, i) > 0.0)
				{
					EXPECT_GT(sol.p(j, i), 0.0);
					maxFluidRho = std::max(maxFluidRho, sol.rho(j, i));
				}
			}
		}
		EXPECT_GT(maxFluidRho, 3.8);	// Shock reflection amplifies density above post-shock 3.733
	}
}

TEST(Euler2DTest, MovingCavitySubsonicAndHighSpeedSupersonicSecondOrderPlus)
{
	constexpr std::size_t n = 64;
	{
		socl::Euler2DSimulation<double> sim(0.0, 1.0, 0.0, 1.0, n, n, 1.4, false);
		sim.SetObstacle(socl::MakeObstacle2D<double>(socl::Riemann2DConfig::MovingCavitySubsonic, socl::ObstacleShape2D::Circle));
		sim.Initialize([](const double x, const double y) noexcept
		{
			return socl::Riemann2DInitialCondition(x, y, socl::Riemann2DConfig::MovingCavitySubsonic);
		});
		sim.AdvanceUntil(0.25, 0.45, socl::Euler2DScheme::MusclHllc);
		const auto sol = sim.ExtractSolution();
		double maxFluidRho = 0.0;
		for (std::size_t j = 0; j < n; ++j)
		{
			for (std::size_t i = 0; i < n; ++i)
			{
				EXPECT_GE(sol.rho(j, i), 0.0);
				EXPECT_LT(sol.rho(j, i), 1e6);
				if (sol.rho(j, i) > 0.0)
				{
					EXPECT_GT(sol.p(j, i), 0.0);
					maxFluidRho = std::max(maxFluidRho, sol.rho(j, i));
				}
			}
		}
		EXPECT_GT(maxFluidRho, 1.45);
	}

	{
		socl::Euler2DSimulation<double> sim(0.0, 1.0, 0.0, 1.0, n, n, 1.4, false);
		sim.SetObstacle(socl::MakeObstacle2D<double>(socl::Riemann2DConfig::MovingCavitySupersonic, socl::ObstacleShape2D::Circle));
		sim.Initialize([](const double x, const double y) noexcept
		{
			return socl::Riemann2DInitialCondition(x, y, socl::Riemann2DConfig::MovingCavitySupersonic);
		});
		sim.AdvanceUntil(0.18, 0.40, socl::Euler2DScheme::Weno5Hllc);
		const auto sol = sim.ExtractSolution();
		double maxFluidRho = 0.0;
		for (std::size_t j = 0; j < n; ++j)
		{
			for (std::size_t i = 0; i < n; ++i)
			{
				EXPECT_GE(sol.rho(j, i), 0.0);
				EXPECT_LT(sol.rho(j, i), 1e6);
				if (sol.rho(j, i) > 0.0)
				{
					EXPECT_GT(sol.p(j, i), 0.0);
					maxFluidRho = std::max(maxFluidRho, sol.rho(j, i));
				}
			}
		}
		EXPECT_GT(maxFluidRho, 2.5);	// Supersonic bow shock compression ahead of Mach 2.5 cavity
	}
}

#ifdef SOCL_USE_CUDA
TEST(Euler2DTest, DeviceHighSpeedMovingCavityProducesBowShock)
{
	constexpr std::size_t n = 96;
	for (const auto [shape, scheme] : {
			 std::pair { socl::ObstacleShape2D::Circle, socl::Euler2DScheme::Weno5Hllc },
			 std::pair { socl::ObstacleShape2D::Circle, socl::Euler2DScheme::Weno9Hllc },
			 std::pair { socl::ObstacleShape2D::Square, socl::Euler2DScheme::MusclHllc } })
	{
		socl::Euler2DSimulationDevice<float> sim(0.0f, 1.0f, 0.0f, 1.0f, n, n, 1.4f, false);
		sim.SetObstacle(socl::MakeObstacle2D<float>(socl::Riemann2DConfig::MovingCavitySupersonic, shape));
		sim.Initialize([](const float x, const float y) noexcept
		{
			const auto p = socl::Riemann2DInitialCondition(static_cast<double>(x), static_cast<double>(y), socl::Riemann2DConfig::MovingCavitySupersonic);
			return socl::Primitive2D<float> { static_cast<float>(p.rho), static_cast<float>(p.u), static_cast<float>(p.v), static_cast<float>(p.p) };
		});
		sim.AdvanceUntil(0.18f, 0.35f, scheme, false);

		std::vector<float> hRho(n * n);
		LA_CUDA_CHECK(la::routines::cuda::Copy(hRho.data(), sim.DensityMatrix().Data(), hRho.size()));
		float maxRho = 0.0f;
		for (const float r : hRho)
		{
			EXPECT_GE(r, 0.0f);
			EXPECT_LT(r, 1e6f);
			maxRho = std::max(maxRho, r);
		}
		EXPECT_GT(maxRho, 2.5f);
	}

	// Also verify Riemann Config 3, Config 12, HoledDomainShock, and MovingCavitySupersonic with Weno5Hllc & Weno9Hllc at viewer CFL (0.45)
	for (const auto [cfg, shape, scheme, tEnd] : {
			 std::tuple { socl::Riemann2DConfig::Config3FourShocks, socl::ObstacleShape2D::None, socl::Euler2DScheme::Weno9Hllc, 0.8f },
			 std::tuple { socl::Riemann2DConfig::Config12ShocksAndContacts, socl::ObstacleShape2D::None, socl::Euler2DScheme::Weno9Hllc, 0.25f },
			 std::tuple { socl::Riemann2DConfig::HoledDomainShock, socl::ObstacleShape2D::Circle, socl::Euler2DScheme::Weno9Hllc, 0.40f },
			 std::tuple { socl::Riemann2DConfig::HoledDomainShock, socl::ObstacleShape2D::Square, socl::Euler2DScheme::Weno5Hllc, 0.40f },
			 std::tuple { socl::Riemann2DConfig::HoledDomainShock, socl::ObstacleShape2D::Square, socl::Euler2DScheme::Weno9Hllc, 0.40f },
			 std::tuple { socl::Riemann2DConfig::MovingCavitySupersonic, socl::ObstacleShape2D::Circle, socl::Euler2DScheme::Weno9Hllc, 0.25f },
			 std::tuple { socl::Riemann2DConfig::MovingCavitySupersonic, socl::ObstacleShape2D::Square, socl::Euler2DScheme::Weno9Hllc, 0.25f } })
	{
		socl::Euler2DSimulationDevice<float> sim(0.0f, 1.0f, 0.0f, 1.0f, 128, 128, 1.4f, false);
		sim.SetObstacle(socl::MakeObstacle2D<float>(cfg, shape));
		sim.Initialize([cfg](const float x, const float y) noexcept
		{
			const auto p = socl::Riemann2DInitialCondition(static_cast<double>(x), static_cast<double>(y), cfg);
			return socl::Primitive2D<float> { static_cast<float>(p.rho), static_cast<float>(p.u), static_cast<float>(p.v), static_cast<float>(p.p) };
		});
		sim.AdvanceUntil(tEnd, 0.45f, scheme, false);
		std::vector<float> hRho(128 * 128);
		LA_CUDA_CHECK(la::routines::cuda::Copy(hRho.data(), sim.DensityMatrix().Data(), hRho.size()));
		for (const float r : hRho)
		{
			EXPECT_GE(r, 0.0f);
			EXPECT_LT(r, 1e6f);
		}
	}
}
#endif
