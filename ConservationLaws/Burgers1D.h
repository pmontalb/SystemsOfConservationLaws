#pragma once

#include "ConservationLaws/Kernels/Device/EulerKernels.h"

#include <PdeSolver/All.h>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

namespace socl
{
	enum class BurgersScheme : std::uint8_t
	{
		Upwind1,
		LaxFriedrichs,
		LaxWendroff,
		MusclMinmod,
		MusclVanLeer,
		MusclSuperbee,
		MusclMc,
		Eno2,
		Eno3,
		Eno5,
		Weno3Js,
		Weno3Z,
		Weno5Js,
		Weno5Z,
		Weno9Js,
		Weno9Z
	};

	template<std::floating_point RealT = double>
	struct BurgersJumpParams
	{
		RealT uLeft = RealT { 0.5 };
		RealT uRight = RealT { 1.5 };
		RealT xJump = RealT { 0.5 };
		RealT xMin = RealT { 0.0 };
		RealT xMax = RealT { 1.0 };
		RealT tEnd = RealT { 0.2 };
		std::size_t nPoints = 201;
		RealT cfl = RealT { 0.45 };
	};

	template<std::floating_point RealT = double>
	struct BurgersSolution1D
	{
		std::vector<RealT> x {};
		std::vector<RealT> u {};
		RealT dx {};
		RealT dt {};
		std::size_t steps {};
	};

	template<std::floating_point RealT>
	[[nodiscard]] inline RealT ExactBurgersRiemann(const RealT x, const RealT t, const RealT uLeft, const RealT uRight, const RealT xJump) noexcept
	{
		if (t <= RealT { 0 })
			return (x < xJump) ? uLeft : uRight;

		if (uLeft > uRight)
		{
			const RealT shockSpeed = RealT { 0.5 } * (uLeft + uRight);
			return ((x - xJump) < shockSpeed * t) ? uLeft : uRight;
		}
		if (uLeft < uRight)
		{
			const RealT xi = (x - xJump) / t;
			if (xi <= uLeft)
				return uLeft;
			if (xi >= uRight)
				return uRight;
			return xi;
		}
		return uLeft;
	}

	template<std::floating_point RealT>
	[[nodiscard]] inline RealT ExactBurgersSmoothSine(const RealT x, const RealT t, const RealT meanU = RealT { 0.5 }, const RealT ampU = RealT { 0.4 }) noexcept
	{
		// Solve u = u0(x - u*t) by Newton-Raphson (valid before shock formation t < 1/(2*pi*ampU)).
		constexpr RealT twoPi = RealT { 2 } * std::numbers::pi_v<RealT>;
		RealT u = meanU + ampU * std::sin(twoPi * x);
		for (int iter = 0; iter < 30; ++iter)
		{
			const RealT xi = x - u * t;
			const RealT f = u - (meanU + ampU * std::sin(twoPi * xi));
			const RealT df = RealT { 1 } + ampU * twoPi * t * std::cos(twoPi * xi);
			const RealT step = f / df;
			u -= step;
			if (std::abs(step) < RealT { 1e-14 })
				break;
		}
		return u;
	}

	namespace detail::burgers
	{
		template<typename ProblemT, typename FieldT, typename TimeGridT>
		inline void RunPdeSolver(const ProblemT& problem, FieldT& uField, const TimeGridT& timeGrid, const BurgersScheme scheme)
		{
			auto run = [&]<typename SchemeT, typename IntegratorT>()
			{
				pde::Solver<ProblemT, SchemeT, IntegratorT> solver(problem);
				solver.Advance(uField, timeGrid);
			};
			switch (scheme)
			{
				case BurgersScheme::Upwind1: run.template operator()<pde::Upwind1, pde::ExplicitEuler>(); break;
				case BurgersScheme::LaxFriedrichs: run.template operator()<pde::Central2, pde::LaxFriedrichs>(); break;
				case BurgersScheme::LaxWendroff: run.template operator()<pde::Central2, pde::LaxWendroff>(); break;
				case BurgersScheme::MusclMinmod: run.template operator()<pde::MusclMinmod, pde::SspRk2>(); break;
				case BurgersScheme::MusclVanLeer: run.template operator()<pde::MusclVanLeer, pde::SspRk2>(); break;
				case BurgersScheme::MusclSuperbee: run.template operator()<pde::MusclSuperbee, pde::SspRk2>(); break;
				case BurgersScheme::MusclMc: run.template operator()<pde::MusclMc, pde::SspRk2>(); break;
				case BurgersScheme::Eno2: run.template operator()<pde::Eno2, pde::SspRk2>(); break;
				case BurgersScheme::Eno3: run.template operator()<pde::Eno3, pde::SspRk3>(); break;
				case BurgersScheme::Eno5: run.template operator()<pde::Eno5, pde::SspRk3>(); break;
				case BurgersScheme::Weno3Js: run.template operator()<pde::Weno3Js, pde::SspRk3>(); break;
				case BurgersScheme::Weno3Z: run.template operator()<pde::Weno3Z, pde::SspRk3>(); break;
				case BurgersScheme::Weno5Js: run.template operator()<pde::Weno5Js, pde::SspRk3>(); break;
				case BurgersScheme::Weno5Z: run.template operator()<pde::Weno5Z, pde::SspRk3>(); break;
				case BurgersScheme::Weno9Js: run.template operator()<pde::Weno9Js, pde::SspRk3>(); break;
				case BurgersScheme::Weno9Z:
				default: run.template operator()<pde::Weno9Z, pde::SspRk3>(); break;
			}
		}
	}	 // namespace detail::burgers

	template<std::floating_point RealT>
	[[nodiscard]] inline BurgersSolution1D<RealT> SolveBurgersJump1D(const BurgersJumpParams<RealT>& params, const BurgersScheme scheme)
	{
		const auto grid = pde::Grid1D<RealT>::Uniform({ .min = params.xMin, .max = params.xMax, .count = params.nPoints });
		const RealT dx = (params.xMax - params.xMin) / static_cast<RealT>(params.nPoints - 1);
		const RealT maxSpeed = std::max({ std::abs(params.uLeft), std::abs(params.uRight), RealT { 1e-3 } });
		const std::size_t nSteps = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil((params.tEnd * maxSpeed) / (params.cfl * dx))));
		const auto timeGrid = pde::TimeGrid<RealT>::Uniform(RealT { 0 }, params.tEnd, nSteps);

		BurgersSolution1D<RealT> out;
		out.x.resize(params.nPoints);
		for (std::size_t i = 0; i < params.nPoints; ++i)
			out.x[i] = params.xMin + static_cast<RealT>(i) * dx;
		out.dx = dx;
		out.dt = params.tEnd / static_cast<RealT>(nSteps);
		out.steps = nSteps;

#ifdef SOCL_USE_CUDA
		constexpr la::MemoryDomain domain = la::device::defaultDeviceDomain;
#else
		constexpr la::MemoryDomain domain = la::host::defaultHostDomain;
#endif

		pde::BoundarySet1D<RealT> bc {};
		bc.SetLow(0, pde::BoundaryCondition<RealT>::Dirichlet(params.uLeft));
		bc.SetHigh(0, pde::BoundaryCondition<RealT>::Dirichlet(params.uRight));

		const pde::AdvectionPde1D<RealT, domain, pde::AdvectionFluxType::Burgers> problem {
			.grid = grid,
			.velocity = { RealT { 1 } },
			.bc = bc
		};

		auto uHost = pde::MakeField<la::host::defaultHostDomain>(grid, [&](const RealT x) noexcept
		{
			return (x < params.xJump) ? params.uLeft : params.uRight;
		});
		la::Vector<RealT, domain> uField(params.nPoints);
		if constexpr (la::OnHost<domain>())
			uField = std::move(uHost);
		else
			LA_CUDA_CHECK(la::routines::cuda::Copy(uField.Data(), uHost.Data(), params.nPoints));

		detail::burgers::RunPdeSolver(problem, uField, timeGrid, scheme);

		out.u = uField.Get();
		return out;
	}

	template<std::floating_point RealT>
	[[nodiscard]] inline BurgersSolution1D<RealT> SolveBurgersSmoothPeriodic1D(const std::size_t nPoints, const RealT tEnd,
																			  const BurgersScheme scheme, const RealT cfl = RealT { 0.35 })
	{
		const auto grid = pde::Grid1D<RealT>::Periodic({ .min = RealT { 0 }, .max = RealT { 1 }, .count = nPoints });
		const RealT dx = RealT { 1 } / static_cast<RealT>(nPoints);
		constexpr RealT meanU = RealT { 0.5 };
		constexpr RealT ampU = RealT { 0.4 };
		constexpr RealT maxSpeed = meanU + ampU;

		// For 5th/9th-order schemes with 3rd-order SSP-RK3, reduce dt so spatial error dominates temporal error
		RealT dtTarget = cfl * dx / maxSpeed;
		if (scheme == BurgersScheme::Eno5 || scheme == BurgersScheme::Weno5Js || scheme == BurgersScheme::Weno5Z)
			dtTarget = std::min(dtTarget, RealT { 0.35 } * std::pow(dx, RealT { 5.0 / 3.0 }));
		else if (scheme == BurgersScheme::Weno9Js || scheme == BurgersScheme::Weno9Z)
			dtTarget = std::min(dtTarget, RealT { 0.35 } * std::pow(dx, RealT { 2.0 }));
		const std::size_t nSteps = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(tEnd / dtTarget)));
		const auto timeGrid = pde::TimeGrid<RealT>::Uniform(RealT { 0 }, tEnd, nSteps);

		constexpr RealT twoPi = RealT { 2 } * std::numbers::pi_v<RealT>;
		BurgersSolution1D<RealT> out;
		out.x.resize(nPoints);
		for (std::size_t i = 0; i < nPoints; ++i)
			out.x[i] = static_cast<RealT>(i) * dx;
		out.dx = dx;
		out.dt = tEnd / static_cast<RealT>(nSteps);
		out.steps = nSteps;

#ifdef SOCL_USE_CUDA
		constexpr la::MemoryDomain domain = la::device::defaultDeviceDomain;
#else
		constexpr la::MemoryDomain domain = la::host::defaultHostDomain;
#endif

		const pde::AdvectionPde1D<RealT, domain, pde::AdvectionFluxType::Burgers> problem {
			.grid = grid,
			.velocity = { RealT { 1 } },
			.bc = pde::BoundarySet1D<RealT>::Periodic()
		};

		auto uHost = pde::MakeField<la::host::defaultHostDomain>(grid, [&](const RealT x) noexcept
		{
			return meanU + ampU * std::sin(twoPi * x);
		});
		la::Vector<RealT, domain> uField(nPoints);
		if constexpr (la::OnHost<domain>())
			uField = std::move(uHost);
		else
			LA_CUDA_CHECK(la::routines::cuda::Copy(uField.Data(), uHost.Data(), nPoints));

		detail::burgers::RunPdeSolver(problem, uField, timeGrid, scheme);

		out.u = uField.Get();
		return out;
	}
}	 // namespace socl
