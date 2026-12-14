#include "ConservationLaws/Burgers1D.h"
#include "ConservationLaws/Convergence.h"
#include "ConservationLaws/Euler1D.h"
#include "ConservationLaws/Euler2D.h"

#include <ImVis/ImVis.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <format>
#include <memory>
#include <numbers>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <variant>
#include <vector>

namespace
{
	enum class ViewerTab : int
	{
		Burgers1D = 0,
		ShockTube1D = 1,
		Piston1D = 2,
		Riemann2D = 3,
		Convergence = 4
	};

	struct ViewerState
	{
		ViewerTab activeTab = ViewerTab::Burgers1D;

		// Tab 1: Burgers 1D
		double burgersUL = 0.5;
		double burgersUR = 1.5;
		double burgersTEnd = 0.25;
		double burgersT = 0.25;
		int burgersN = 151;

		// Tab 2: Shock Tube 1D
		int shockTubeKind = 0;	  // 0 = Sod, 1 = Lax
		int shockTubeN = 200;
		double shockTubeTEnd = 0.2;
		double shockTubeT = 0.2;

		// Tab 3: Moving Piston 1D
		double pistonVel = 0.8;
		double pistonTEnd = 0.5;
		double pistonT = 0.5;
		int pistonN = 250;

		bool playing = true;
		double animSpeed = 1.0;

		// Tab 4: 2D Riemann Problem & Holed / Moving-Cavity Euler
		int riemann2DConfig = 0;	// 0 = Config 3, 1 = Config 12, 2 = Holed Shock, 3 = Moving Cavity (Subsonic), 4 = Moving Cavity (Supersonic)
		int riemann2DShape = 0;		// 0 = Circle, 1 = Square
		socl::Euler2DScheme riemann2DScheme = socl::Euler2DScheme::Weno5Hllc;
		int riemann2DN = 128;
		bool riemann2DFloat32 = true;
		bool riemann2DView3D = false;
		bool riemann2DVelocity = false;
		int riemann2DVelArrows = 36;
		float riemann2DVelScale = 0.845f;
		float riemann2DVelWidth = 0.833f;
		float riemann2DVelAlpha = 0.685f;
		bool riemann2DVelColorBySpeed = false;
		bool riemann2DContours = false;
		float riemann2DContourWidth = 0.6f;
		ImVis::Colormap riemann2DCmap = ImVis::Colormap::Jet;
		ImVis::Camera3D riemann3DCam = ImVis::Camera3D::View(-45.0f, 32.0f);
#ifdef SOCL_USE_CUDA
		using Sim2DType = socl::Euler2DSimulationDevice<double>;
		using Sim2DF32 = socl::Euler2DSimulationDevice<float>;
		using Sim2DF64 = socl::Euler2DSimulationDevice<double>;
		using Sim2DVariant = std::variant<std::unique_ptr<Sim2DF32>, std::unique_ptr<Sim2DF64>>;
		std::unordered_map<socl::Euler2DScheme, Sim2DVariant> sim2DCache {};
#else
		using Sim2DType = socl::Euler2DSimulation<double>;
		socl::Euler2DSolution<double> sol2D {};
		std::unordered_map<socl::Euler2DScheme, std::unique_ptr<Sim2DType>> sim2DCache {};
#endif
		double sim2DTargetT = 0.8;

		// Frame timing diagnostics (ms)
		double lastComputeMs = 0.0;
		double lastMinMaxMs = 0.0;
		double lastRenderMs = 0.0;
		double lastFrameTotalMs = 0.0;
		std::size_t lastAdvanceSteps = 0;

		[[nodiscard]] bool HasActiveSim2D() const noexcept
		{
			return sim2DCache.find(riemann2DScheme) != sim2DCache.end();
		}

		template<typename Fn>
		decltype(auto) WithActiveSim2D(Fn&& fn)
		{
#ifdef SOCL_USE_CUDA
			auto& var = sim2DCache.at(riemann2DScheme);
			if (std::holds_alternative<std::unique_ptr<Sim2DF32>>(var))
				return fn(*std::get<std::unique_ptr<Sim2DF32>>(var));
			return fn(*std::get<std::unique_ptr<Sim2DF64>>(var));
#else
			return fn(*sim2DCache.at(riemann2DScheme));
#endif
		}

		[[nodiscard]] double ActiveSim2DTime()
		{
			if (!HasActiveSim2D())
				return 0.0;
			return WithActiveSim2D([](const auto& sim) { return static_cast<double>(sim.Time()); });
		}

		[[nodiscard]] std::size_t ActiveSim2DSteps()
		{
			if (!HasActiveSim2D())
				return 0;
			return WithActiveSim2D([](const auto& sim) { return sim.Steps(); });
		}

		// Tab 5: Convergence
		int convProblem = 0;	// 0 = Burgers Smooth, 1 = Euler1D Smooth, 2 = Sod L1, 3 = Piston L1, 4 = Euler2D Vortex

		// Cached 1D results
		std::array<bool, 16> burgersEnabled { true, true, true, false, true, false, false, false, true, false, false, true, false, true, false, true };
		std::array<socl::BurgersSolution1D<double>, 16> bSols {};
		std::vector<double> bExactX {};
		std::vector<double> bExact {};

		std::array<bool, 11> shockEnabled { true, true, true, true, true, true, true, true, true, true, true };
		std::array<socl::Euler1DSolution<double>, 11> eSols {};
		std::vector<double> eExactX {};
		std::vector<double> eExactRho {}, eExactU {}, eExactP {};

		std::array<bool, 4> pistonEnabled { true, true, true, true };
		std::array<socl::Euler1DSolution<double>, 4> pSols {};
		std::vector<double> pExactX {};
		std::vector<double> pExactRho {}, pExactU {}, pExactP {};

		struct ConvCurve
		{
			std::string name;
			std::vector<double> logH;
			std::vector<double> logErr;
			double slope {};
			double r2 {};
		};
		std::vector<ConvCurve> convCurves {};

		bool burgersReady = false;
		bool shockReady = false;
		bool pistonReady = false;
		bool riemann2DReady = false;
		bool convReady = false;

		void EnsureActiveTabReady()
		{
			if (activeTab == ViewerTab::Burgers1D && !burgersReady)
			{
				RecomputeBurgers();
				burgersReady = true;
			}
			else if (activeTab == ViewerTab::ShockTube1D && !shockReady)
			{
				RecomputeShockTube();
				shockReady = true;
			}
			else if (activeTab == ViewerTab::Piston1D && !pistonReady)
			{
				RecomputePiston();
				pistonReady = true;
			}
			else if (activeTab == ViewerTab::Riemann2D && !riemann2DReady)
			{
				Reset2DRiemann();
				riemann2DReady = true;
			}
			else if (activeTab == ViewerTab::Convergence && !convReady)
			{
				RecomputeConvergence();
				convReady = true;
			}
		}

		void RecomputeBurgers()
		{
			const auto t0 = std::chrono::steady_clock::now();
			const socl::BurgersJumpParams<double> p {
				.uLeft = burgersUL,
				.uRight = burgersUR,
				.xJump = 0.5,
				.xMin = 0.0,
				.xMax = 1.0,
				.tEnd = burgersT,
				.nPoints = static_cast<std::size_t>(burgersN),
				.cfl = 0.4
			};
			constexpr std::array<socl::BurgersScheme, 16> schemes {
				socl::BurgersScheme::Upwind1,
				socl::BurgersScheme::LaxFriedrichs,
				socl::BurgersScheme::LaxWendroff,
				socl::BurgersScheme::MusclMinmod,
				socl::BurgersScheme::MusclVanLeer,
				socl::BurgersScheme::MusclSuperbee,
				socl::BurgersScheme::MusclMc,
				socl::BurgersScheme::Eno2,
				socl::BurgersScheme::Eno3,
				socl::BurgersScheme::Eno5,
				socl::BurgersScheme::Weno3Js,
				socl::BurgersScheme::Weno3Z,
				socl::BurgersScheme::Weno5Js,
				socl::BurgersScheme::Weno5Z,
				socl::BurgersScheme::Weno9Js,
				socl::BurgersScheme::Weno9Z
			};
			for (std::size_t k = 0; k < schemes.size(); ++k)
			{
				if (burgersEnabled[k])
					bSols[k] = socl::SolveBurgersJump1D(p, schemes[k]);
			}
			bExactX.resize(p.nPoints);
			bExact.resize(p.nPoints);
			const double dx = (p.xMax - p.xMin) / static_cast<double>(p.nPoints - 1);
			for (std::size_t i = 0; i < p.nPoints; ++i)
			{
				bExactX[i] = p.xMin + static_cast<double>(i) * dx;
				bExact[i] = socl::ExactBurgersRiemann(bExactX[i], p.tEnd, p.uLeft, p.uRight, p.xJump);
			}
			lastComputeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		}

		void RecomputeShockTube()
		{
			const auto t0 = std::chrono::steady_clock::now();
			auto p = (shockTubeKind == 0) ? socl::SodShockTube<double>(static_cast<std::size_t>(shockTubeN))
										  : socl::LaxShockTube<double>(static_cast<std::size_t>(shockTubeN));
			p.tEnd = shockTubeT;
			constexpr std::array<socl::Euler1DScheme, 11> schemes {
				socl::Euler1DScheme::LaxFriedrichs,
				socl::Euler1DScheme::LaxWendroff,
				socl::Euler1DScheme::Rusanov,
				socl::Euler1DScheme::Hll,
				socl::Euler1DScheme::Hllc,
				socl::Euler1DScheme::MusclHllc,
				socl::Euler1DScheme::Eno3Hllc,
				socl::Euler1DScheme::Eno5Hllc,
				socl::Euler1DScheme::Weno3Hllc,
				socl::Euler1DScheme::Weno5Hllc,
				socl::Euler1DScheme::Weno9Hllc
			};
			for (std::size_t k = 0; k < schemes.size(); ++k)
			{
				if (shockEnabled[k])
					eSols[k] = socl::SolveShockTube1D(p, schemes[k]);
			}

			const std::size_t n = p.nCells;
			const double dx = (p.xMax - p.xMin) / static_cast<double>(n);
			eExactX.resize(n);
			eExactRho.resize(n);
			eExactU.resize(n);
			eExactP.resize(n);
			for (std::size_t i = 0; i < n; ++i)
			{
				eExactX[i] = p.xMin + (static_cast<double>(i) + 0.5) * dx;
				const auto ex = socl::ExactRiemannEuler1D(eExactX[i], p.tEnd, p);
				eExactRho[i] = ex.rho;
				eExactU[i] = ex.u;
				eExactP[i] = ex.p;
			}
			lastComputeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		}

		void RecomputePiston()
		{
			const auto t0 = std::chrono::steady_clock::now();
			const socl::Piston1DParams<double> p {
				.initial = { .rho = 1.0, .u = 0.0, .p = 1.0 },
				.pistonVelocity = pistonVel,
				.xPiston0 = 0.0,
				.xMax = 1.5,
				.tEnd = pistonT,
				.gamma = 1.4,
				.nCells = static_cast<std::size_t>(pistonN),
				.cfl = 0.4
			};
			constexpr std::array<socl::Euler1DScheme, 4> pSchemes {
				socl::Euler1DScheme::Rusanov,
				socl::Euler1DScheme::Hll,
				socl::Euler1DScheme::Hllc,
				socl::Euler1DScheme::MusclHllc
			};
			for (std::size_t k = 0; k < pSchemes.size(); ++k)
			{
				if (pistonEnabled[k])
					pSols[k] = socl::SolvePiston1D(p, pSchemes[k]);
			}
			const std::size_t n = p.nCells;
			const double xStart = p.pistonVelocity * p.tEnd;
			const double dx = (p.xMax - xStart) / static_cast<double>(n);
			pExactX.resize(n);
			pExactRho.resize(n);
			pExactU.resize(n);
			pExactP.resize(n);
			for (std::size_t i = 0; i < n; ++i)
			{
				pExactX[i] = xStart + (static_cast<double>(i) + 0.5) * dx;
				const auto ex = socl::ExactPiston1D(pExactX[i], p.tEnd, p);
				pExactRho[i] = ex.rho;
				pExactU[i] = ex.u;
				pExactP[i] = ex.p;
			}
			lastComputeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		}

		[[nodiscard]] socl::Riemann2DConfig Active2DConfig() const noexcept
		{
			switch (riemann2DConfig)
			{
			case 1: return socl::Riemann2DConfig::Config12ShocksAndContacts;
			case 2: return socl::Riemann2DConfig::HoledDomainShock;
			case 3: return socl::Riemann2DConfig::MovingCavitySubsonic;
			case 4: return socl::Riemann2DConfig::MovingCavitySupersonic;
			default: return socl::Riemann2DConfig::Config3FourShocks;
			}
		}

		[[nodiscard]] socl::ObstacleShape2D Active2DObstacleShape() const noexcept
		{
			if (riemann2DConfig < 2)
				return socl::ObstacleShape2D::None;
			return (riemann2DShape == 0) ? socl::ObstacleShape2D::Circle : socl::ObstacleShape2D::Square;
		}

		void EnsureSim2DCreated(const socl::Euler2DScheme scheme)
		{
			if (sim2DCache.find(scheme) != sim2DCache.end())
				return;
			const std::size_t n = static_cast<std::size_t>(riemann2DN);
			const auto cfg = Active2DConfig();
			const auto shape = Active2DObstacleShape();
#ifdef SOCL_USE_CUDA
			if (riemann2DFloat32)
			{
				auto sim = std::make_unique<Sim2DF32>(0.0f, 1.0f, 0.0f, 1.0f, n, n, 1.4f, false);
				sim->SetObstacle(socl::MakeObstacle2D<float>(cfg, shape));
				sim->Initialize([cfg](const float x, const float y) noexcept
				{
					const auto p = socl::Riemann2DInitialCondition(static_cast<double>(x), static_cast<double>(y), cfg);
					return socl::Primitive2D<float> { static_cast<float>(p.rho), static_cast<float>(p.u), static_cast<float>(p.v), static_cast<float>(p.p) };
				});
				sim2DCache[scheme] = std::move(sim);
			}
			else
			{
				auto sim = std::make_unique<Sim2DF64>(0.0, 1.0, 0.0, 1.0, n, n, 1.4, false);
				sim->SetObstacle(socl::MakeObstacle2D<double>(cfg, shape));
				sim->Initialize([cfg](const double x, const double y) noexcept
				{
					return socl::Riemann2DInitialCondition(x, y, cfg);
				});
				sim2DCache[scheme] = std::move(sim);
			}
#else
			auto sim = std::make_unique<Sim2DType>(0.0, 1.0, 0.0, 1.0, n, n, 1.4, false);
			sim->SetObstacle(socl::MakeObstacle2D<double>(cfg, shape));
			sim->Initialize([cfg](const double x, const double y) noexcept
			{
				return socl::Riemann2DInitialCondition(x, y, cfg);
			});
			sim2DCache[scheme] = std::move(sim);
#endif
		}

		void Reset2DRiemann()
		{
			switch (riemann2DConfig)
			{
			case 1: sim2DTargetT = 0.25; break;
			case 2: sim2DTargetT = 0.40; break;
			case 3: sim2DTargetT = 0.85; break;
			case 4: sim2DTargetT = 0.25; break;
			default: sim2DTargetT = 0.80; break;
			}
			sim2DCache.clear();
			EnsureSim2DCreated(riemann2DScheme);
#ifndef SOCL_USE_CUDA
			sol2D = sim2DCache.at(riemann2DScheme)->ExtractSolution();
#endif
		}

		void ExtractActiveVelocity2D()
		{
			if (!HasActiveSim2D())
				return;
#ifdef SOCL_USE_CUDA
			WithActiveSim2D([](auto& sim) { sim.ExtractVelocity(); });
#endif
		}

		void Advance2DRiemann(const double targetT)
		{
			const auto t0 = std::chrono::steady_clock::now();
			EnsureSim2DCreated(riemann2DScheme);
			WithActiveSim2D([&](auto& sim)
			{
				using RealT = std::remove_cvref_t<decltype(sim.Time())>;
				const std::size_t stepsBefore = sim.Steps();
#ifdef SOCL_USE_CUDA
				sim.AdvanceUntil(static_cast<RealT>(targetT), static_cast<RealT>(0.45), riemann2DScheme, riemann2DVelocity);
#else
				sim.AdvanceUntil(static_cast<RealT>(targetT), static_cast<RealT>(0.45), riemann2DScheme);
				sol2D = sim.ExtractSolution();
#endif
				lastAdvanceSteps = sim.Steps() - stepsBefore;
			});
			lastComputeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		}

		void Switch2DRiemannScheme(const socl::Euler2DScheme newScheme)
		{
			const double targetT = ActiveSim2DTime();
			riemann2DScheme = newScheme;
			EnsureSim2DCreated(newScheme);
			WithActiveSim2D([&](auto& sim)
			{
				using RealT = std::remove_cvref_t<decltype(sim.Time())>;
				if (targetT > 0.0 && static_cast<double>(sim.Time()) < targetT)
				{
#ifdef SOCL_USE_CUDA
					sim.AdvanceUntil(static_cast<RealT>(targetT), static_cast<RealT>(0.45), newScheme, riemann2DVelocity);
#else
					sim.AdvanceUntil(static_cast<RealT>(targetT), static_cast<RealT>(0.45), newScheme);
#endif
				}
#ifndef SOCL_USE_CUDA
				sol2D = sim.ExtractSolution();
#endif
			});
		}

		void RecomputeConvergence()
		{
			convCurves.clear();
			auto makeCurve = [](std::string name, const std::vector<double>& hVals, const std::vector<double>& errVals)
			{
				ConvCurve c {};
				c.name = std::move(name);
				for (std::size_t i = 0; i < hVals.size(); ++i)
				{
					c.logH.push_back(std::log2(hVals[i]));
					c.logErr.push_back(std::log2(errVals[i]));
				}
				const auto fit = socl::FitLogLogSlope(hVals, errVals);
				c.slope = fit.slope;
				c.r2 = fit.r2;
				return c;
			};

			if (convProblem == 0)
			{
				constexpr double tEnd = 0.12;
				const std::array<std::pair<const char*, socl::BurgersScheme>, 16> list { {
					{ "Upwind1 (O(h))", socl::BurgersScheme::Upwind1 },
					{ "Lax-Friedrichs (O(h))", socl::BurgersScheme::LaxFriedrichs },
					{ "Lax-Wendroff (O(h^2))", socl::BurgersScheme::LaxWendroff },
					{ "MUSCL-Minmod (O(h^2))", socl::BurgersScheme::MusclMinmod },
					{ "MUSCL-VanLeer (O(h^2))", socl::BurgersScheme::MusclVanLeer },
					{ "MUSCL-Superbee (O(h^2))", socl::BurgersScheme::MusclSuperbee },
					{ "MUSCL-MC (O(h^2))", socl::BurgersScheme::MusclMc },
					{ "ENO2 (O(h^2))", socl::BurgersScheme::Eno2 },
					{ "ENO3 (O(h^3))", socl::BurgersScheme::Eno3 },
					{ "ENO5 (O(h^5))", socl::BurgersScheme::Eno5 },
					{ "WENO3-JS (O(h^3))", socl::BurgersScheme::Weno3Js },
					{ "WENO3-Z (O(h^3))", socl::BurgersScheme::Weno3Z },
					{ "WENO5-JS (O(h^5))", socl::BurgersScheme::Weno5Js },
					{ "WENO5-Z (O(h^5))", socl::BurgersScheme::Weno5Z },
					{ "WENO9-JS (O(h^9))", socl::BurgersScheme::Weno9Js },
					{ "WENO9-Z (O(h^9))", socl::BurgersScheme::Weno9Z },
				} };
				for (const auto& [name, sc] : list)
				{
					const bool highOrder = (sc == socl::BurgersScheme::Eno5 || sc == socl::BurgersScheme::Weno5Js || sc == socl::BurgersScheme::Weno5Z || sc == socl::BurgersScheme::Weno9Js || sc == socl::BurgersScheme::Weno9Z);
					const std::vector<std::size_t> grids = highOrder ? std::vector<std::size_t> { 20, 40, 80 } : std::vector<std::size_t> { 40, 80, 160, 320 };
					std::vector<double> h, e;
					for (const auto n : grids)
					{
						const auto sol = socl::SolveBurgersSmoothPeriodic1D<double>(n, tEnd, sc);
						std::vector<double> ex(n);
						for (std::size_t i = 0; i < n; ++i)
							ex[i] = socl::ExactBurgersSmoothSine(sol.x[i], tEnd);
						h.push_back(sol.dx);
						e.push_back(socl::ComputeErrorNorms1D(sol.u, ex, sol.dx).l1);
					}
					convCurves.push_back(makeCurve(name, h, e));
				}
			}
			else if (convProblem == 1)
			{
				constexpr double tEnd = 0.25;
				constexpr double twoPi = 2.0 * std::numbers::pi;
				const std::array<std::pair<const char*, socl::Euler1DScheme>, 11> list { {
					{ "Lax-Friedrichs (O(h))", socl::Euler1DScheme::LaxFriedrichs },
					{ "Lax-Wendroff (O(h^2))", socl::Euler1DScheme::LaxWendroff },
					{ "Rusanov (O(h))", socl::Euler1DScheme::Rusanov },
					{ "HLL (O(h))", socl::Euler1DScheme::Hll },
					{ "HLLC (O(h))", socl::Euler1DScheme::Hllc },
					{ "MUSCL-HLLC (O(h^2))", socl::Euler1DScheme::MusclHllc },
					{ "ENO3-HLLC (O(h^3))", socl::Euler1DScheme::Eno3Hllc },
					{ "ENO5-HLLC (O(h^5))", socl::Euler1DScheme::Eno5Hllc },
					{ "WENO3-Z (O(h^3))", socl::Euler1DScheme::Weno3Hllc },
					{ "WENO5-Z (O(h^5))", socl::Euler1DScheme::Weno5Hllc },
					{ "WENO9-Z (O(h^9))", socl::Euler1DScheme::Weno9Hllc },
				} };
				for (const auto& [name, sc] : list)
				{
					const bool highOrder = (sc == socl::Euler1DScheme::Eno5Hllc || sc == socl::Euler1DScheme::Weno5Hllc || sc == socl::Euler1DScheme::Weno9Hllc);
					const std::vector<std::size_t> grids = highOrder ? std::vector<std::size_t> { 20, 40, 80 } : std::vector<std::size_t> { 40, 80, 160 };
					std::vector<double> h, e;
					for (const auto n : grids)
					{
						const auto sol = socl::SolveEuler1D<double>(0.0, 1.0, n, tEnd, 1.4, 0.4, sc, true, [&](const double x) noexcept
						{
							return socl::Primitive1D<double> { .rho = 1.0 + 0.2 * std::sin(twoPi * x), .u = 1.0, .p = 1.0 };
						});
						std::vector<double> ex(n);
						for (std::size_t i = 0; i < n; ++i)
							ex[i] = 1.0 + 0.2 * std::sin(twoPi * (sol.x[i] - tEnd));
						h.push_back(sol.dx);
						e.push_back(socl::ComputeErrorNorms1D(sol.rho, ex, sol.dx).l1);
					}
					convCurves.push_back(makeCurve(name, h, e));
				}
			}
			else if (convProblem == 2)
			{
				for (const auto& [name, sc] : std::array<std::pair<const char*, socl::Euler1DScheme>, 11> { {
						 { "Lax-Friedrichs", socl::Euler1DScheme::LaxFriedrichs },
						 { "Lax-Wendroff", socl::Euler1DScheme::LaxWendroff },
						 { "Rusanov", socl::Euler1DScheme::Rusanov },
						 { "HLL", socl::Euler1DScheme::Hll },
						 { "HLLC", socl::Euler1DScheme::Hllc },
						 { "MUSCL-HLLC", socl::Euler1DScheme::MusclHllc },
						 { "ENO3-HLLC", socl::Euler1DScheme::Eno3Hllc },
						 { "ENO5-HLLC", socl::Euler1DScheme::Eno5Hllc },
						 { "WENO3-Z", socl::Euler1DScheme::Weno3Hllc },
						 { "WENO5-Z", socl::Euler1DScheme::Weno5Hllc },
						 { "WENO9-Z", socl::Euler1DScheme::Weno9Hllc },
					 } })
				{
					std::vector<double> h, e;
					for (const std::size_t n : { 100ul, 200ul, 400ul, 800ul })
					{
						const auto p = socl::SodShockTube<double>(n);
						const auto sol = socl::SolveShockTube1D(p, sc);
						std::vector<double> ex(n);
						for (std::size_t i = 0; i < n; ++i)
							ex[i] = socl::ExactRiemannEuler1D(sol.x[i], p.tEnd, p).rho;
						h.push_back(sol.dx);
						e.push_back(socl::ComputeErrorNorms1D(sol.rho, ex, sol.dx).l1);
					}
					convCurves.push_back(makeCurve(name, h, e));
				}
			}
			else if (convProblem == 3)
			{
				for (const auto& [name, sc] : std::array<std::pair<const char*, socl::Euler1DScheme>, 4> { {
						 { "ALE Rusanov", socl::Euler1DScheme::Rusanov },
						 { "ALE HLL", socl::Euler1DScheme::Hll },
						 { "ALE HLLC", socl::Euler1DScheme::Hllc },
						 { "ALE MUSCL-HLLC", socl::Euler1DScheme::MusclHllc },
					 } })
				{
					std::vector<double> h, e;
					for (const std::size_t n : { 100ul, 200ul, 400ul, 800ul })
					{
						const socl::Piston1DParams<double> p { .pistonVelocity = 0.8, .tEnd = 0.4, .nCells = n };
						const auto sol = socl::SolvePiston1D(p, sc);
						std::vector<double> ex(n);
						for (std::size_t i = 0; i < n; ++i)
							ex[i] = socl::ExactPiston1D(sol.x[i], p.tEnd, p).rho;
						h.push_back(sol.dx);
						e.push_back(socl::ComputeErrorNorms1D(sol.rho, ex, sol.dx).l1);
					}
					convCurves.push_back(makeCurve(name, h, e));
				}
			}
			else
			{
				constexpr double tEnd = 0.5;
				const std::array<std::pair<const char*, socl::Euler2DScheme>, 9> list { {
					{ "Rusanov (O(h))", socl::Euler2DScheme::Rusanov },
					{ "HLL (O(h))", socl::Euler2DScheme::Hll },
					{ "HLLC (O(h))", socl::Euler2DScheme::Hllc },
					{ "MUSCL-HLLC (O(h^2))", socl::Euler2DScheme::MusclHllc },
					{ "ENO3-HLLC (O(h^3))", socl::Euler2DScheme::Eno3Hllc },
					{ "ENO5-HLLC (O(h^5))", socl::Euler2DScheme::Eno5Hllc },
					{ "WENO3-Z (O(h^3))", socl::Euler2DScheme::Weno3Hllc },
					{ "WENO5-Z (O(h^5))", socl::Euler2DScheme::Weno5Hllc },
					{ "WENO9-Z (O(h^9))", socl::Euler2DScheme::Weno9Hllc },
				} };
				for (const auto& [name, sc] : list)
				{
					const bool highOrder = (sc == socl::Euler2DScheme::Eno5Hllc || sc == socl::Euler2DScheme::Weno5Hllc || sc == socl::Euler2DScheme::Weno9Hllc);
					const std::vector<std::size_t> grids = highOrder ? std::vector<std::size_t> { 48, 64, 96 } : std::vector<std::size_t> { 48, 96, 192 };
					std::vector<double> h, e;
					for (const auto n : grids)
					{
						Sim2DType sim(0.0, 10.0, 0.0, 10.0, n, n, 1.4, true);
						sim.Initialize([](const double x, const double y) noexcept { return socl::ExactIsentropicVortex2D(x, y, 0.0); });
						sim.AdvanceUntil(tEnd, 0.4, sc);
#ifdef SOCL_USE_CUDA
						const auto hRho = sim.DensityMatrix().Get();
						const double dx = 10.0 / static_cast<double>(n);
						const double dy = 10.0 / static_cast<double>(n);
#else
						const auto sol = sim.ExtractSolution();
						const double dx = sol.dx;
						const double dy = sol.dy;
#endif
						std::vector<double> num(n * n), ex(n * n);
						for (std::size_t i = 0; i < n; ++i)
						{
							for (std::size_t j = 0; j < n; ++j)
							{
#ifdef SOCL_USE_CUDA
								num[i * n + j] = hRho[i * n + j];
#else
								num[i * n + j] = sol.rho(j, i);
#endif
								ex[i * n + j] = socl::ExactIsentropicVortex2D((static_cast<double>(i) + 0.5) * dx, (static_cast<double>(j) + 0.5) * dy, tEnd).rho;
							}
						}
						h.push_back(dx);
						e.push_back(socl::ComputeErrorNorms2D(num, ex, dx * dy).l1);
					}
					convCurves.push_back(makeCurve(name, h, e));
				}
			}
		}
	};

	void StepMediaCapture(ImVis::App& app, ViewerState& state, const std::filesystem::path& mediaDir, const std::uint64_t frame)
	{
		if (frame == 0)
		{
			state.activeTab = ViewerTab::Burgers1D;
			state.burgersUL = 0.5;
			state.burgersUR = 1.5;
			state.burgersN = 256;
			state.burgersT = 0.001;
			state.burgersEnabled.fill(false);
			state.burgersEnabled[11] = true;	// WENO3-Z
			state.burgersEnabled[13] = true;	// WENO5-Z
			state.burgersEnabled[15] = true;	// WENO9-Z
			state.RecomputeBurgers();
			app.StartRecording(mediaDir / "burgers_1d.gif", 20);
		}
		else if (frame > 0 && frame <= 40)
		{
			state.burgersT = 0.25 * static_cast<double>(frame) / 40.0;
			state.RecomputeBurgers();
			std::this_thread::sleep_for(std::chrono::milliseconds(55));
		}
		else if (frame == 41)
		{
			app.StopRecording();
			state.burgersEnabled.fill(true);
			state.burgersT = 0.20;
			state.RecomputeBurgers();
		}
		else if (frame == 43)
		{
			app.RequestScreenshot(mediaDir / "burgers_1d_rarefaction.png");
		}
		else if (frame == 45)
		{
			state.activeTab = ViewerTab::ShockTube1D;
			state.shockTubeKind = 0;
			state.shockTubeN = 256;
			state.shockTubeT = 0.001;
			state.shockEnabled.fill(false);
			state.shockEnabled[7] = true;	 // ENO5-HLLC
			state.shockEnabled[8] = true;	 // WENO3-Z
			state.shockEnabled[9] = true;	 // WENO5-Z
			state.shockEnabled[10] = true;	 // WENO9-Z
			state.RecomputeShockTube();
			app.StartRecording(mediaDir / "sod_shock_tube.gif", 20);
		}
		else if (frame > 45 && frame <= 85)
		{
			state.shockTubeT = 0.2 * static_cast<double>(frame - 45) / 40.0;
			state.RecomputeShockTube();
			std::this_thread::sleep_for(std::chrono::milliseconds(55));
		}
		else if (frame == 86)
		{
			app.StopRecording();
			state.shockEnabled.fill(true);
			state.shockTubeT = 0.2;
			state.RecomputeShockTube();
		}
		else if (frame == 88)
		{
			app.RequestScreenshot(mediaDir / "sod_shock_tube.png");
		}
		else if (frame == 90)
		{
			state.shockTubeKind = 1;
			state.shockTubeT = 0.14;
			state.RecomputeShockTube();
		}
		else if (frame == 92)
		{
			app.RequestScreenshot(mediaDir / "lax_shock_tube.png");
		}
		else if (frame == 94)
		{
			state.activeTab = ViewerTab::Piston1D;
			state.pistonVel = 0.8;
			state.pistonN = 256;
			state.pistonT = 0.001;
			state.RecomputePiston();
			app.StartRecording(mediaDir / "piston_1d.gif", 20);
		}
		else if (frame > 94 && frame <= 134)
		{
			state.pistonT = 0.5 * static_cast<double>(frame - 94) / 40.0;
			state.RecomputePiston();
			if (frame == 134)
				app.RequestScreenshot(mediaDir / "piston_1d.png");
			std::this_thread::sleep_for(std::chrono::milliseconds(55));
		}
		else if (frame == 135)
		{
			app.StopRecording();
			state.activeTab = ViewerTab::Convergence;
			state.convProblem = 0;
			state.RecomputeConvergence();
		}
		else if (frame == 138)
		{
			app.RequestScreenshot(mediaDir / "convergence_orders.png");
		}
		else if (frame == 140)
		{
			state.activeTab = ViewerTab::Riemann2D;
			state.riemann2DConfig = 0;
			state.riemann2DScheme = socl::Euler2DScheme::Weno5Hllc;
			state.riemann2DN = 1024;
			state.riemann2DFloat32 = true;
			state.riemann2DView3D = false;
			state.riemann2DVelocity = false;
			state.riemann2DContours = false;
			state.riemann2DCmap = ImVis::Colormap::Jet;
			state.riemann3DCam = ImVis::Camera3D::View(-45.0f, 32.0f);
			state.Reset2DRiemann();
			app.StartRecording(mediaDir / "riemann_2d.gif", 20);
		}
		else if (frame > 140 && frame <= 200)
		{
			const double t = 0.8 * static_cast<double>(frame - 140) / 60.0;
			state.Advance2DRiemann(t);
			std::this_thread::sleep_for(std::chrono::milliseconds(55));
		}
		else if (frame == 201)
		{
			app.StopRecording();
			state.riemann2DView3D = false;
			state.riemann2DVelocity = true;
			state.riemann2DContours = false;
			state.ExtractActiveVelocity2D();
		}
		else if (frame == 203)
		{
			app.RequestScreenshot(mediaDir / "riemann_2d.png");
		}
		else if (frame == 205)
		{
			state.riemann2DConfig = 2;	// Holed Domain (Mach 2.0 Shock)
			state.riemann2DShape = 0;	// Circle
			state.riemann2DScheme = socl::Euler2DScheme::Weno5Hllc;
			state.riemann2DN = 1024;
			state.riemann2DFloat32 = true;
			state.riemann2DView3D = false;
			state.riemann2DVelocity = false;
			state.riemann2DContours = false;
			state.riemann2DCmap = ImVis::Colormap::Turbo;
			state.animSpeed = 0.2;
			state.Reset2DRiemann();
			app.StartRecording(mediaDir / "riemann_holed_shock.gif", 20);
		}
		else if (frame > 205 && frame <= 405)
		{
			const double t = 0.002 * static_cast<double>(frame - 205);	// 0.0 -> 0.40 at 0.2 speed
			state.Advance2DRiemann(t);
			std::this_thread::sleep_for(std::chrono::milliseconds(55));
		}
		else if (frame == 406)
		{
			app.StopRecording();
			state.riemann2DConfig = 3;	// Moving Cavity (Subsonic M = 0.65)
			state.riemann2DShape = 0;
			state.riemann2DScheme = socl::Euler2DScheme::Weno5Hllc;
			state.riemann2DN = 1024;
			state.riemann2DFloat32 = true;
			state.riemann2DView3D = false;
			state.riemann2DVelocity = false;
			state.riemann2DContours = false;
			state.riemann2DCmap = ImVis::Colormap::Turbo;
			state.animSpeed = 0.2;
			state.Reset2DRiemann();
			app.StartRecording(mediaDir / "riemann_moving_cavity_subsonic.gif", 20);
		}
		else if (frame > 406 && frame <= 656)
		{
			const double t = 0.002 * static_cast<double>(frame - 406);	// 0.0 -> 0.50 at 0.2 speed
			state.Advance2DRiemann(t);
			std::this_thread::sleep_for(std::chrono::milliseconds(55));
		}
		else if (frame == 657)
		{
			app.StopRecording();
			state.riemann2DConfig = 4;	// High-Speed Moving Cavity (Supersonic M = 2.5)
			state.riemann2DShape = 0;
			state.riemann2DScheme = socl::Euler2DScheme::Weno5Hllc;
			state.riemann2DN = 1024;
			state.riemann2DFloat32 = true;
			state.riemann2DView3D = false;
			state.riemann2DVelocity = false;
			state.riemann2DContours = false;
			state.riemann2DCmap = ImVis::Colormap::Turbo;
			state.animSpeed = 0.2;
			state.Reset2DRiemann();
			app.StartRecording(mediaDir / "riemann_moving_cavity_supersonic.gif", 20);
		}
		else if (frame > 657 && frame <= 782)
		{
			const double t = 0.002 * static_cast<double>(frame - 657);	// 0.0 -> 0.25 at 0.2 speed
			state.Advance2DRiemann(t);
			std::this_thread::sleep_for(std::chrono::milliseconds(55));
		}
		else if (frame == 783)
		{
			app.StopRecording();
		}
		else if (frame == 785)
		{
			app.RequestClose();
		}
	}
}	 // namespace

int main(int argc, char** argv)
{
	std::filesystem::path captureDir {};
	bool captureConvergenceOnly = false;
	if (argc > 2 && std::string_view(argv[1]) == "--capture-media")
	{
		captureDir = argv[2];
		std::filesystem::create_directories(captureDir);
	}
	else if (argc > 2 && std::string_view(argv[1]) == "--capture-convergence")
	{
		captureDir = argv[2];
		captureConvergenceOnly = true;
		std::filesystem::create_directories(captureDir);
	}

	ViewerState state {};
	state.playing = captureDir.empty();
	if (state.playing)
	{
		state.burgersT = 0.001;
		state.shockTubeT = 0.001;
		state.pistonT = 0.001;
	}
	state.EnsureActiveTabReady();

	ImVis::AppConfig cfg {
		.title = "ConservationViewer — Systems of Conservation Laws",
		.width = 1520,
		.height = 940,
		.vsync = captureDir.empty()
	};

	ImVis::App app(cfg);
	app.Run([&](const ImVis::FrameContext& ctx)
	{
		const auto frameStart = std::chrono::steady_clock::now();
		if (!captureDir.empty())
		{
			if (captureConvergenceOnly)
			{
				if (ctx.frameIndex == 0)
				{
					state.activeTab = ViewerTab::Convergence;
					state.convProblem = 0;
					state.RecomputeConvergence();
				}
				else if (ctx.frameIndex == 3)
					app.RequestScreenshot(captureDir / "convergence_orders.png");
				else if (ctx.frameIndex == 5)
					app.RequestClose();
			}
			else
				StepMediaCapture(app, state, captureDir, ctx.frameIndex);
		}
		else
		{
			state.EnsureActiveTabReady();
			if (!state.playing)
			{
				state.lastComputeMs = 0.0;
				state.lastAdvanceSteps = 0;
			}
			if (state.playing)
			{
				const double dtAnim = 0.005 * state.animSpeed;
				if (state.activeTab == ViewerTab::Burgers1D)
				{
					if (state.burgersT < state.burgersTEnd)
					{
						state.burgersT = std::min(state.burgersTEnd, state.burgersT + dtAnim);
						state.RecomputeBurgers();
					}
					if (state.burgersT >= state.burgersTEnd)
						state.playing = false;
				}
				else if (state.activeTab == ViewerTab::ShockTube1D)
				{
					if (state.shockTubeT < state.shockTubeTEnd)
					{
						state.shockTubeT = std::min(state.shockTubeTEnd, state.shockTubeT + dtAnim);
						state.RecomputeShockTube();
					}
					if (state.shockTubeT >= state.shockTubeTEnd)
						state.playing = false;
				}
				else if (state.activeTab == ViewerTab::Piston1D)
				{
					if (state.pistonT < state.pistonTEnd)
					{
						state.pistonT = std::min(state.pistonTEnd, state.pistonT + dtAnim);
						state.RecomputePiston();
					}
					if (state.pistonT >= state.pistonTEnd)
						state.playing = false;
				}
				else if (state.activeTab == ViewerTab::Riemann2D)
				{
					const double curT = state.ActiveSim2DTime();
					if (curT < state.sim2DTargetT)
						state.Advance2DRiemann(std::min(state.sim2DTargetT, curT + 0.01 * state.animSpeed));
					if (state.HasActiveSim2D() && state.ActiveSim2DTime() >= state.sim2DTargetT)
						state.playing = false;
				}
			}
		}

		ImVis::DockSpaceLeftCenter("Controls", "Viewport", 0.25f);

		ImVis::Window("Controls", [&]()
		{
			ImVis::SeparatorText("Problem Suite");
			const std::array<std::string_view, 5> tabNames {
				"1D Burgers Jump",
				"1D Shock Tubes (Sod / Lax)",
				"1D Moving Piston (ALE)",
				"2D Euler Riemann",
				"Convergence Orders"
			};
			auto tabIdx = static_cast<std::size_t>(state.activeTab);
			if (ImVis::Combo("Problem", tabIdx, tabNames))
			{
				state.activeTab = static_cast<ViewerTab>(tabIdx);
				state.EnsureActiveTabReady();
			}

			if (state.activeTab != ViewerTab::Convergence)
			{
				ImVis::SeparatorText("Playback");
				if (ImVis::Button(state.playing ? "Pause" : "Play", { 90.0f, 0.0f }))
					state.playing = !state.playing;
				ImVis::SameLine();
				if (ImVis::Button("Reset t=0", { 90.0f, 0.0f }))
				{
					state.playing = false;
					if (state.activeTab == ViewerTab::Burgers1D) { state.burgersT = 0.001; state.RecomputeBurgers(); }
					else if (state.activeTab == ViewerTab::ShockTube1D) { state.shockTubeT = 0.001; state.RecomputeShockTube(); }
					else if (state.activeTab == ViewerTab::Piston1D) { state.pistonT = 0.001; state.RecomputePiston(); }
					else if (state.activeTab == ViewerTab::Riemann2D) { state.Reset2DRiemann(); }
				}
				ImVis::Slider("Speed", state.animSpeed, 0.2, 3.0);
			}

			constexpr std::array<const char*, 16> burgersLabels {
				"Upwind1", "Lax-Friedrichs", "Lax-Wendroff",
				"MUSCL-Minmod", "MUSCL-VanLeer", "MUSCL-Superbee", "MUSCL-MC",
				"ENO2 + SSP-RK2", "ENO3 + SSP-RK3", "ENO5 + SSP-RK3",
				"WENO3-JS + SSP-RK3", "WENO3-Z + SSP-RK3",
				"WENO5-JS + SSP-RK3", "WENO5-Z + SSP-RK3",
				"WENO9-JS + SSP-RK3", "WENO9-Z + SSP-RK3"
			};
			constexpr std::array<const char*, 11> shockLabels {
				"Lax-Friedrichs", "Lax-Wendroff", "Rusanov", "HLL", "HLLC",
				"MUSCL-HLLC", "ENO3-HLLC", "ENO5-HLLC", "WENO3-Z", "WENO5-Z", "WENO9-Z"
			};
			constexpr std::array<const char*, 4> pistonLabels {
				"ALE Rusanov", "ALE HLL", "ALE HLLC", "ALE MUSCL-HLLC"
			};

			ImVis::SeparatorText("Parameters");
			if (state.activeTab == ViewerTab::Burgers1D)
			{
				bool dirty = false;
				dirty |= ImVis::Slider("u_L (x < 0.5)", state.burgersUL, -1.0, 2.0);
				dirty |= ImVis::Slider("u_R (x > 0.5)", state.burgersUR, -1.0, 2.5);
				dirty |= ImVis::Slider("t", state.burgersT, 0.001, state.burgersTEnd);
				dirty |= ImVis::Slider("Grid N", state.burgersN, 51, 1024);
				ImVis::SeparatorText("Solvers");
				if (ImVis::Button("All##bAll", { 80.0f, 0.0f }))
				{
					state.burgersEnabled.fill(true);
					dirty = true;
				}
				ImVis::SameLine();
				if (ImVis::Button("None##bNone", { 80.0f, 0.0f }))
				{
					state.burgersEnabled.fill(false);
					dirty = true;
				}
				for (std::size_t k = 0; k < burgersLabels.size(); ++k)
					dirty |= ImVis::Checkbox(burgersLabels[k], state.burgersEnabled[k]);
				if (dirty)
					state.RecomputeBurgers();
			}
			else if (state.activeTab == ViewerTab::ShockTube1D)
			{
				bool dirty = false;
				const std::array<std::string_view, 2> kinds { "Sod Shock Tube", "Lax Shock Tube" };
				auto kIdx = static_cast<std::size_t>(state.shockTubeKind);
				if (ImVis::Combo("Tube", kIdx, kinds))
				{
					state.shockTubeKind = static_cast<int>(kIdx);
					state.shockTubeTEnd = (state.shockTubeKind == 0) ? 0.2 : 0.14;
					state.shockTubeT = state.shockTubeTEnd;
					dirty = true;
				}
				dirty |= ImVis::Slider("t", state.shockTubeT, 0.001, state.shockTubeTEnd);
				dirty |= ImVis::Slider("Cells N", state.shockTubeN, 50, 1024);
				ImVis::SeparatorText("Solvers");
				if (ImVis::Button("All##sAll", { 80.0f, 0.0f }))
				{
					state.shockEnabled.fill(true);
					dirty = true;
				}
				ImVis::SameLine();
				if (ImVis::Button("None##sNone", { 80.0f, 0.0f }))
				{
					state.shockEnabled.fill(false);
					dirty = true;
				}
				for (std::size_t k = 0; k < shockLabels.size(); ++k)
					dirty |= ImVis::Checkbox(shockLabels[k], state.shockEnabled[k]);
				if (dirty)
					state.RecomputeShockTube();
			}
			else if (state.activeTab == ViewerTab::Piston1D)
			{
				bool dirty = false;
				dirty |= ImVis::Slider("Piston Velocity u_p", state.pistonVel, -0.8, 1.2);
				dirty |= ImVis::Slider("t", state.pistonT, 0.001, state.pistonTEnd);
				dirty |= ImVis::Slider("Cells N", state.pistonN, 80, 1024);
				ImVis::SeparatorText("Solvers");
				if (ImVis::Button("All##pAll", { 80.0f, 0.0f }))
				{
					state.pistonEnabled.fill(true);
					dirty = true;
				}
				ImVis::SameLine();
				if (ImVis::Button("None##pNone", { 80.0f, 0.0f }))
				{
					state.pistonEnabled.fill(false);
					dirty = true;
				}
				for (std::size_t k = 0; k < pistonLabels.size(); ++k)
					dirty |= ImVis::Checkbox(pistonLabels[k], state.pistonEnabled[k]);
				if (dirty)
					state.RecomputePiston();
			}
			else if (state.activeTab == ViewerTab::Riemann2D)
			{
				bool reset = false;
				const std::array<std::string_view, 5> cfgs {
					"Lax-Liu Config 3 (4 Shocks)",
					"Lax-Liu Config 12 (Shocks + Contacts)",
					"Holed Domain (Mach 2.0 Shock)",
					"Moving Cavity (Subsonic M = 0.65)",
					"High-Speed Moving Cavity (Supersonic M = 2.5)"
				};
				auto cIdx = static_cast<std::size_t>(state.riemann2DConfig);
				if (ImVis::Combo("Configuration", cIdx, cfgs))
				{
					state.riemann2DConfig = static_cast<int>(cIdx);
					reset = true;
				}
				if (state.riemann2DConfig >= 2)
				{
					const std::array<std::string_view, 2> shapes { "Circle", "Square" };
					auto shIdx = static_cast<std::size_t>(state.riemann2DShape);
					if (ImVis::Combo("Cavity Shape", shIdx, shapes))
					{
						state.riemann2DShape = static_cast<int>(shIdx);
						reset = true;
					}
				}
				constexpr std::array<socl::Euler2DScheme, 9> schemeValues2D {
					socl::Euler2DScheme::Rusanov,
					socl::Euler2DScheme::Hll,
					socl::Euler2DScheme::Hllc,
					socl::Euler2DScheme::MusclHllc,
					socl::Euler2DScheme::Eno3Hllc,
					socl::Euler2DScheme::Eno5Hllc,
					socl::Euler2DScheme::Weno3Hllc,
					socl::Euler2DScheme::Weno5Hllc,
					socl::Euler2DScheme::Weno9Hllc
				};
				const std::array<std::string_view, 9> schemes2D {
					"Rusanov", "HLL", "HLLC", "MUSCL-HLLC", "ENO3-HLLC", "ENO5-HLLC", "WENO3-Z", "WENO5-Z", "WENO9-Z"
				};
				std::size_t sIdx = 0;
				for (std::size_t k = 0; k < schemeValues2D.size(); ++k)
				{
					if (schemeValues2D[k] == state.riemann2DScheme)
						sIdx = k;
				}
				if (ImVis::Combo("Scheme", sIdx, schemes2D))
					state.Switch2DRiemannScheme(schemeValues2D[sIdx]);
				reset |= ImVis::Slider("Grid N x N", state.riemann2DN, 48, 1024);
#ifdef SOCL_USE_CUDA
				reset |= ImVis::Checkbox("FP32 (Fast)", state.riemann2DFloat32);
#endif
				ImVis::ColormapPicker("Colormap", state.riemann2DCmap);
				ImVis::Checkbox("3D Surface View", state.riemann2DView3D);
				if (ImVis::Checkbox("Velocity Field", state.riemann2DVelocity) && state.riemann2DVelocity)
					state.ExtractActiveVelocity2D();
				if (state.riemann2DVelocity)
				{
					ImVis::Slider("Arrows / Axis", state.riemann2DVelArrows, 8, 48);
					ImVis::Slider("Arrow Length", state.riemann2DVelScale, 0.2f, 3.0f);
					ImVis::Slider("Arrow Width", state.riemann2DVelWidth, 0.2f, 3.0f);
					ImVis::Slider("Arrow Opacity", state.riemann2DVelAlpha, 0.2f, 1.0f);
					ImVis::Checkbox("Color by Speed", state.riemann2DVelColorBySpeed);
				}
				ImVis::Checkbox("Overlay Contours", state.riemann2DContours);
				if (state.riemann2DContours && !state.riemann2DView3D)
					ImVis::Slider("Contour Width", state.riemann2DContourWidth, 0.1f, 2.5f);
				if (reset)
					state.Reset2DRiemann();
				if (ImVis::Button("Run to tEnd", { 180.0f, 0.0f }))
				{
					if (!state.HasActiveSim2D() || state.ActiveSim2DTime() >= state.sim2DTargetT)
						state.Reset2DRiemann();
					state.Advance2DRiemann(state.sim2DTargetT);
					state.playing = false;
				}
				if (state.HasActiveSim2D())
					ImVis::Text(std::format("Time t = {:.4f} (steps: {}, cached: {})", state.ActiveSim2DTime(), state.ActiveSim2DSteps(), state.sim2DCache.size()));
			}
			else
			{
				const std::array<std::string_view, 5> probs {
					"1D Burgers Smooth (L1)",
					"1D Euler Entropy Wave (L1)",
					"1D Sod Shock Tube (L1)",
					"1D Moving Piston (L1)",
					"2D Euler Isentropic Vortex (L1)"
				};
				auto pIdx = static_cast<std::size_t>(state.convProblem);
				if (ImVis::Combo("Benchmark", pIdx, probs))
				{
					state.convProblem = static_cast<int>(pIdx);
					state.RecomputeConvergence();
				}
				ImVis::SeparatorText("Measured Slopes");
				for (const auto& c : state.convCurves)
					ImVis::Text(std::format("{}: p = {:.3f} (R^2 = {:.4f})", c.name, c.slope, c.r2));
			}
			ImVis::SeparatorText("Frame Timing");
			ImVis::Text(std::format("Compute: {:.2f} ms ({} steps)", state.lastComputeMs, state.lastAdvanceSteps));
			ImVis::Text(std::format("Min/Max: {:.2f} ms | Render: {:.2f} ms", state.lastMinMaxMs, state.lastRenderMs));
			ImVis::Text(std::format("Total Frame: {:.2f} ms", state.lastFrameTotalMs));
		});

		const auto renderStart = std::chrono::steady_clock::now();
		ImVis::Window("Viewport", [&]()
		{
			constexpr std::array<const char*, 16> burgersLabels {
				"Upwind1", "Lax-Friedrichs", "Lax-Wendroff",
				"MUSCL-Minmod", "MUSCL-VanLeer", "MUSCL-Superbee", "MUSCL-MC",
				"ENO2 + SSP-RK2", "ENO3 + SSP-RK3", "ENO5 + SSP-RK3",
				"WENO3-JS + SSP-RK3", "WENO3-Z + SSP-RK3",
				"WENO5-JS + SSP-RK3", "WENO5-Z + SSP-RK3",
				"WENO9-JS + SSP-RK3", "WENO9-Z + SSP-RK3"
			};
			constexpr std::array<const char*, 11> shockLabels {
				"Lax-Friedrichs", "Lax-Wendroff", "Rusanov", "HLL", "HLLC",
				"MUSCL-HLLC", "ENO3-HLLC", "ENO5-HLLC", "WENO3-Z", "WENO5-Z", "WENO9-Z"
			};
			constexpr std::array<const char*, 4> pistonLabels {
				"ALE Rusanov", "ALE HLL", "ALE HLLC", "ALE MUSCL-HLLC"
			};
			const ImVis::Vec2 avail = ImVis::GetContentRegionAvail();
			if (state.activeTab == ViewerTab::Burgers1D)
			{
				ImVis::Plot2D(std::format("1D Inviscid Burgers: Jump (t = {:.3f})##Burgers1D", state.burgersT),
							  { .size = avail },
							  [&](ImVis::Axes2D& ax)
							  {
								  ax.XLabel("x").YLabel("u(x, t)");
								  ax.XLim(0.0, 1.0);
								  const double uLo = std::min(state.burgersUL, state.burgersUR);
								  const double uHi = std::max(state.burgersUL, state.burgersUR);
								  const double uSpan = std::max(0.2, uHi - uLo);
								  ax.YLim(uLo - 0.15 * uSpan, uHi + 0.25 * uSpan);
								  ax.Plot(state.bExactX, state.bExact, { .label = "Exact Riemann", .lineWidth = 2.5f });
								  for (std::size_t k = 0; k < burgersLabels.size(); ++k)
								  {
									  if (state.burgersEnabled[k])
										  ax.Plot(state.bSols[k].x, state.bSols[k].u, { .label = burgersLabels[k] });
								  }
							  });
			}
			else if (state.activeTab == ViewerTab::ShockTube1D)
			{
				const float h = (avail.y - 16.0f) / 3.0f;
				auto plotVar = [&](const char* title, const char* ylab, auto getter, const std::vector<double>& exact)
				{
					ImVis::Plot2D(title, { .size = { avail.x, h } }, [&](ImVis::Axes2D& ax)
					{
						ax.XLabel("x").YLabel(ylab);
						ax.XLim(0.0, 1.0);
						if (!exact.empty())
						{
							const auto [itMin, itMax] = std::minmax_element(exact.begin(), exact.end());
							const double span = std::max(0.2, *itMax - *itMin);
							ax.YLim(*itMin - 0.15 * span, *itMax + 0.25 * span);
						}
						ax.Plot(state.eExactX, exact, { .label = "Exact", .lineWidth = 2.5f });
						for (std::size_t k = 0; k < shockLabels.size(); ++k)
						{
							if (state.shockEnabled[k])
								ax.Plot(state.eSols[k].x, getter(state.eSols[k]), { .label = shockLabels[k] });
						}
					});
				};
				const std::string prefix = std::format("{} (t = {:.3f})", (state.shockTubeKind == 0) ? "Sod Shock Tube" : "Lax Shock Tube", state.shockTubeT);
				plotVar((prefix + " — Density##rho").c_str(), "rho", [](const auto& s) -> const auto& { return s.rho; }, state.eExactRho);
				plotVar((prefix + " — Velocity##vel").c_str(), "u", [](const auto& s) -> const auto& { return s.u; }, state.eExactU);
				plotVar((prefix + " — Pressure##prs").c_str(), "p", [](const auto& s) -> const auto& { return s.p; }, state.eExactP);
			}
			else if (state.activeTab == ViewerTab::Piston1D)
			{
				const float h = (avail.y - 16.0f) / 3.0f;
				const double xPiston = state.pistonVel * state.pistonT;
				const std::array<double, 2> wallX { xPiston, xPiston };
				const std::array<double, 2> wallY { -1.0, 4.0 };
				auto plotPistonVar = [&](const char* title, const char* ylab, double yMin, double yMax, auto getter, const std::vector<double>& exact)
				{
					ImVis::Plot2D(title, { .size = { avail.x, h } }, [&](ImVis::Axes2D& ax)
					{
						ax.XLabel("x").YLabel(ylab);
						ax.XLim(0.0, 1.5);
						ax.YLim(yMin, yMax);
						ax.Plot(wallX, wallY, { .label = "Piston Wall", .lineWidth = 3.0f });
						ax.Plot(state.pExactX, exact, { .label = "Exact Piston", .lineWidth = 2.5f });
						for (std::size_t k = 0; k < pistonLabels.size(); ++k)
						{
							if (state.pistonEnabled[k])
								ax.Plot(state.pSols[k].x, getter(state.pSols[k]), { .label = pistonLabels[k] });
						}
					});
				};
				plotPistonVar(std::format("Moving Piston (x_p = {:.3f}, t = {:.3f}) — Density##pRho", xPiston, state.pistonT).c_str(), "rho", 0.4, 2.4, [](const auto& s) -> const auto& { return s.rho; }, state.pExactRho);
				plotPistonVar("Moving Piston (ALE) — Velocity##pU", "u", -0.8, 1.2, [](const auto& s) -> const auto& { return s.u; }, state.pExactU);
				plotPistonVar("Moving Piston (ALE) — Pressure##pP", "p", 0.2, 3.2, [](const auto& s) -> const auto& { return s.p; }, state.pExactP);
			}
			else if (state.activeTab == ViewerTab::Riemann2D)
			{
				auto render2D = [&](const auto& rhoMat, const auto& uMat, const auto& vMat)
				{
					const float panelW = state.riemann2DView3D ? (avail.x * 0.5f - 4.0f) : avail.x;
					const auto tMinMax0 = std::chrono::steady_clock::now();
					const double lo = static_cast<double>(rhoMat.Minimum());
					const double hi = static_cast<double>(rhoMat.Maximum());
					state.lastMinMaxMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tMinMax0).count();
					ImVis::Plot2D("2D Euler Riemann Problem — Density##Riemann2D",
								  { .size = { panelW - 76.0f, avail.y }, .equalAspect = true, .colormap = state.riemann2DCmap },
								  [&](ImVis::Axes2D& ax)
								  {
									  ax.XLabel("x").YLabel("y");
									  ax.Imagesc(rhoMat, "Riemann2DTex", { 0.0, 1.0 }, { 0.0, 1.0 }, lo, hi,
												 state.riemann2DCmap, state.riemann2DContours, ImVis::RenderBackend::GpuShader, state.riemann2DContourWidth);
									  if (state.riemann2DVelocity)
									  {
										  const std::size_t qStride = std::max<std::size_t>(1, static_cast<std::size_t>(state.riemann2DN) / static_cast<std::size_t>(std::max(1, state.riemann2DVelArrows)));
										  ax.Quiver(uMat, vMat,
													{ .domainX = { 0.0, 1.0 },
													  .domainY = { 0.0, 1.0 },
													  .stride = qStride,
													  .scale = state.riemann2DVelScale,
													  .lineWidth = state.riemann2DVelWidth,
													  .headSizePx = 5.0f,
													  .colorByMagnitude = state.riemann2DVelColorBySpeed,
													  .fixedColor = ImVis::Color4::Black(state.riemann2DVelAlpha),
													  .colormap = state.riemann2DCmap },
													"Riemann2DQuiver",
													ImVis::RenderBackend::GpuShader);
									  }
								  });
					ImVis::SameLine();
					ImVis::Colorbar("rho", lo, hi, state.riemann2DCmap, { 64.0f, avail.y });
					if (state.riemann2DView3D)
					{
						ImVis::SameLine();
						ImVis::Plot3D("2D Euler Riemann Problem — 3D Density##Riemann3D",
									  state.riemann3DCam,
									  { .size = { avail.x - panelW - 8.0f, avail.y }, .colormap = state.riemann2DCmap, .showColorbar = false },
									  [&](ImVis::Axes3D& ax)
									  {
										  ax.Labels("x", "y", "rho");
										  ax.Surf(rhoMat, { .domainX = { 0.0, 1.0 }, .domainY = { 0.0, 1.0 }, .floorContours = state.riemann2DContours });
									  });
					}
				};
#ifdef SOCL_USE_CUDA
				state.WithActiveSim2D([&](const auto& sim)
				{
					render2D(sim.DensityMatrix(), sim.VelocityUMatrix(), sim.VelocityVMatrix());
				});
#else
				render2D(state.sol2D.rho, state.sol2D.u, state.sol2D.v);
#endif
			}
			else
			{
				ImVis::Plot2D("Empirical Convergence Order (log2 L1 Error vs log2 h)##ConvPlot",
							  { .size = avail },
							  [&](ImVis::Axes2D& ax)
							  {
								  ax.XLabel("log2(h)").YLabel("log2(L1 Error)");
								  ax.Legend(ImVis::LegendLocation::East, true);
								  for (const auto& c : state.convCurves)
								  {
									  const std::string lbl = std::format("{} [p={:.2f}]", c.name, c.slope);
									  ax.Plot(c.logH, c.logErr, { .label = lbl, .lineWidth = 2.0f });
								  }
							  });
			}
		});
		state.lastRenderMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - renderStart).count();
		state.lastFrameTotalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - frameStart).count();
	});
	return 0;
}
