#pragma once

#include "ConservationLaws/Kernels/Device/EulerKernels.h"

#include <LinearAlgebra.h>
#include <PdeSolver/Kernels/Host/Eno.h>
#include <PdeSolver/Kernels/Host/Weno.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

namespace socl
{
	enum class Euler1DScheme : std::uint8_t
	{
		LaxFriedrichs = 0,
		LaxWendroff = 1,
		Rusanov = 2,
		Hll = 3,
		Hllc = 4,
		MusclHllc = 5,
		Eno3Hllc = 6,
		Weno5Hllc = 7,
		Weno9Hllc = 8,
		Eno5Hllc = 9,
		Weno3Hllc = 10
	};

	template<std::floating_point RealT = double>
	struct EulerState1D
	{
		RealT rho {};
		RealT mom {};
		RealT energy {};

		[[nodiscard]] constexpr EulerState1D operator+(const EulerState1D& o) const noexcept
		{
			return { rho + o.rho, mom + o.mom, energy + o.energy };
		}

		[[nodiscard]] constexpr EulerState1D operator-(const EulerState1D& o) const noexcept
		{
			return { rho - o.rho, mom - o.mom, energy - o.energy };
		}

		[[nodiscard]] constexpr EulerState1D operator*(const RealT s) const noexcept
		{
			return { rho * s, mom * s, energy * s };
		}
	};

	template<std::floating_point RealT = double>
	struct Primitive1D
	{
		RealT rho {};
		RealT u {};
		RealT p {};
	};

	template<std::floating_point RealT = double>
	struct ShockTube1DParams
	{
		Primitive1D<RealT> left { .rho = 1, .u = 0, .p = 1 };
		Primitive1D<RealT> right { .rho = RealT { 0.125 }, .u = 0, .p = RealT { 0.1 } };
		RealT x0 = RealT { 0.5 };
		RealT xMin = RealT { 0.0 };
		RealT xMax = RealT { 1.0 };
		RealT tEnd = RealT { 0.2 };
		RealT gamma = RealT { 1.4 };
		std::size_t nCells = 200;
		RealT cfl = RealT { 0.45 };
	};

	template<std::floating_point RealT = double>
	struct Euler1DSolution
	{
		std::vector<RealT> x {};
		std::vector<RealT> rho {};
		std::vector<RealT> u {};
		std::vector<RealT> p {};
		RealT dx {};
		RealT dt {};
		std::size_t steps {};
	};

	template<std::floating_point RealT = double>
	struct Piston1DParams
	{
		Primitive1D<RealT> initial { .rho = 1.0, .u = 0.0, .p = 1.0 };
		RealT pistonVelocity = RealT { 0.8 };
		RealT xPiston0 = RealT { 0.0 };
		RealT xMax = RealT { 1.5 };
		RealT tEnd = RealT { 0.5 };
		RealT gamma = RealT { 1.4 };
		std::size_t nCells = 200;
		RealT cfl = RealT { 0.4 };
	};

	template<std::floating_point RealT = double>
	[[nodiscard]] inline ShockTube1DParams<RealT> SodShockTube(const std::size_t nCells = 200) noexcept
	{
		return {
			.left = { .rho = RealT { 1.0 }, .u = RealT { 0.0 }, .p = RealT { 1.0 } },
			.right = { .rho = RealT { 0.125 }, .u = RealT { 0.0 }, .p = RealT { 0.1 } },
			.x0 = RealT { 0.5 },
			.xMin = RealT { 0.0 },
			.xMax = RealT { 1.0 },
			.tEnd = RealT { 0.2 },
			.gamma = RealT { 1.4 },
			.nCells = nCells,
		};
	}

	template<std::floating_point RealT = double>
	[[nodiscard]] inline ShockTube1DParams<RealT> LaxShockTube(const std::size_t nCells = 200) noexcept
	{
		return {
			.left = { .rho = RealT { 0.445 }, .u = RealT { 0.698 }, .p = RealT { 3.528 } },
			.right = { .rho = RealT { 0.5 }, .u = RealT { 0.0 }, .p = RealT { 0.571 } },
			.x0 = RealT { 0.5 },
			.xMin = RealT { 0.0 },
			.xMax = RealT { 1.0 },
			.tEnd = RealT { 0.14 },
			.gamma = RealT { 1.4 },
			.nCells = nCells,
		};
	}

	namespace detail::euler1d
	{
		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState1D<RealT> ToConservative(const Primitive1D<RealT>& w, const RealT gamma) noexcept
		{
			const RealT ke = RealT { 0.5 } * w.rho * w.u * w.u;
			return { w.rho, w.rho * w.u, w.p / (gamma - RealT { 1 }) + ke };
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline Primitive1D<RealT> ToPrimitive(const EulerState1D<RealT>& u, const RealT gamma) noexcept
		{
			const RealT rho = std::max(u.rho, RealT { 1e-12 });
			const RealT vel = u.mom / rho;
			const RealT p = std::max((gamma - RealT { 1 }) * (u.energy - RealT { 0.5 } * rho * vel * vel), RealT { 1e-12 });
			return { rho, vel, p };
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline RealT SoundSpeed(const Primitive1D<RealT>& w, const RealT gamma) noexcept
		{
			return std::sqrt(gamma * std::max(w.p, RealT { 1e-12 }) / std::max(w.rho, RealT { 1e-12 }));
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState1D<RealT> Flux(const EulerState1D<RealT>& u, const RealT gamma) noexcept
		{
			const auto w = ToPrimitive(u, gamma);
			return { u.mom, u.mom * w.u + w.p, w.u * (u.energy + w.p) };
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState1D<RealT> RusanovFlux(const EulerState1D<RealT>& ul, const EulerState1D<RealT>& ur, const RealT gamma) noexcept
		{
			const auto wl = ToPrimitive(ul, gamma);
			const auto wr = ToPrimitive(ur, gamma);
			const RealT sl = std::abs(wl.u) + SoundSpeed(wl, gamma);
			const RealT sr = std::abs(wr.u) + SoundSpeed(wr, gamma);
			const RealT alpha = std::max(sl, sr);
			return (Flux(ul, gamma) + Flux(ur, gamma) - (ur - ul) * alpha) * RealT { 0.5 };
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState1D<RealT> HllFlux(const EulerState1D<RealT>& ul, const EulerState1D<RealT>& ur, const RealT gamma) noexcept
		{
			const auto wl = ToPrimitive(ul, gamma);
			const auto wr = ToPrimitive(ur, gamma);
			const RealT cl = SoundSpeed(wl, gamma);
			const RealT cr = SoundSpeed(wr, gamma);
			const RealT sL = std::min(wl.u - cl, wr.u - cr);
			const RealT sR = std::max(wl.u + cl, wr.u + cr);

			if (sL >= RealT { 0 })
				return Flux(ul, gamma);
			if (sR <= RealT { 0 })
				return Flux(ur, gamma);

			const auto fl = Flux(ul, gamma);
			const auto fr = Flux(ur, gamma);
			const RealT invDiff = RealT { 1 } / (sR - sL);
			return (fl * sR - fr * sL + (ur - ul) * (sL * sR)) * invDiff;
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState1D<RealT> AleHllcFlux(const EulerState1D<RealT>& ul, const EulerState1D<RealT>& ur,
															 const RealT wFace, const RealT gamma) noexcept
		{
			const auto wl = ToPrimitive(ul, gamma);
			const auto wr = ToPrimitive(ur, gamma);
			const RealT cl = SoundSpeed(wl, gamma);
			const RealT cr = SoundSpeed(wr, gamma);

			const RealT sL = std::min(wl.u - cl, wr.u - cr);
			const RealT sR = std::max(wl.u + cl, wr.u + cr);
			const RealT sLAle = sL - wFace;
			const RealT sRAle = sR - wFace;

			if (sLAle >= RealT { 0 })
				return Flux(ul, gamma) - ul * wFace;
			if (sRAle <= RealT { 0 })
				return Flux(ur, gamma) - ur * wFace;

			const RealT num = wr.p - wl.p + wl.rho * wl.u * (sL - wl.u) - wr.rho * wr.u * (sR - wr.u);
			const RealT den = wl.rho * (sL - wl.u) - wr.rho * (sR - wr.u);
			const RealT sStar = num / (std::abs(den) > RealT { 1e-14 } ? den : RealT { 1e-14 });
			const RealT sStarAle = sStar - wFace;

			if (sStarAle >= RealT { 0 })
			{
				const RealT factor = wl.rho * (sL - wl.u) / (sL - sStar);
				const EulerState1D<RealT> uStarL {
					factor,
					factor * sStar,
					factor * (ul.energy / wl.rho + (sStar - wl.u) * (sStar + wl.p / (wl.rho * (sL - wl.u))))
				};
				return (Flux(ul, gamma) - ul * wFace) + (uStarL - ul) * sLAle;
			}
			const RealT factor = wr.rho * (sR - wr.u) / (sR - sStar);
			const EulerState1D<RealT> uStarR {
				factor,
				factor * sStar,
				factor * (ur.energy / wr.rho + (sStar - wr.u) * (sStar + wr.p / (wr.rho * (sR - wr.u))))
			};
			return (Flux(ur, gamma) - ur * wFace) + (uStarR - ur) * sRAle;
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState1D<RealT> HllcFlux(const EulerState1D<RealT>& ul, const EulerState1D<RealT>& ur, const RealT gamma) noexcept
		{
			const auto wl = ToPrimitive(ul, gamma);
			const auto wr = ToPrimitive(ur, gamma);
			const RealT cl = SoundSpeed(wl, gamma);
			const RealT cr = SoundSpeed(wr, gamma);

			const RealT sL = std::min(wl.u - cl, wr.u - cr);
			const RealT sR = std::max(wl.u + cl, wr.u + cr);

			if (sL >= RealT { 0 })
				return Flux(ul, gamma);
			if (sR <= RealT { 0 })
				return Flux(ur, gamma);

			const RealT num = wr.p - wl.p + wl.rho * wl.u * (sL - wl.u) - wr.rho * wr.u * (sR - wr.u);
			const RealT den = wl.rho * (sL - wl.u) - wr.rho * (sR - wr.u);
			const RealT sStar = num / (std::abs(den) > RealT { 1e-14 } ? den : RealT { 1e-14 });

			if (sStar >= RealT { 0 })
			{
				const RealT factor = wl.rho * (sL - wl.u) / (sL - sStar);
				const EulerState1D<RealT> uStarL {
					factor,
					factor * sStar,
					factor * (ul.energy / wl.rho + (sStar - wl.u) * (sStar + wl.p / (wl.rho * (sL - wl.u))))
				};
				return Flux(ul, gamma) + (uStarL - ul) * sL;
			}
			const RealT factor = wr.rho * (sR - wr.u) / (sR - sStar);
			const EulerState1D<RealT> uStarR {
				factor,
				factor * sStar,
				factor * (ur.energy / wr.rho + (sStar - wr.u) * (sStar + wr.p / (wr.rho * (sR - wr.u))))
			};
			return Flux(ur, gamma) + (uStarR - ur) * sR;
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline RealT Minmod(const RealT a, const RealT b) noexcept
		{
			if (a * b <= RealT { 0 })
				return RealT { 0 };
			return (std::abs(a) < std::abs(b)) ? a : b;
		}

		template<std::floating_point RealT>
		struct RoeEigen1D
		{
			std::array<std::array<RealT, 3>, 3> R {};
			std::array<std::array<RealT, 3>, 3> L {};
		};

		template<std::floating_point RealT>
		[[nodiscard]] inline RoeEigen1D<RealT> ComputeRoeEigen(const EulerState1D<RealT>& ul, const EulerState1D<RealT>& ur, const RealT gamma) noexcept
		{
			const auto wl = ToPrimitive(ul, gamma);
			const auto wr = ToPrimitive(ur, gamma);
			const RealT sqL = std::sqrt(wl.rho);
			const RealT sqR = std::sqrt(wr.rho);
			const RealT invSum = RealT { 1 } / (sqL + sqR);

			const RealT hl = (ul.energy + wl.p) / wl.rho;
			const RealT hr = (ur.energy + wr.p) / wr.rho;

			const RealT uTilde = (sqL * wl.u + sqR * wr.u) * invSum;
			const RealT hTilde = (sqL * hl + sqR * hr) * invSum;
			const RealT c2 = std::max((gamma - RealT { 1 }) * (hTilde - RealT { 0.5 } * uTilde * uTilde), RealT { 1e-12 });
			const RealT c = std::sqrt(c2);
			const RealT b1 = (gamma - RealT { 1 }) / c2;
			const RealT b2 = RealT { 0.5 } * uTilde * uTilde * b1;

			RoeEigen1D<RealT> eig;
			eig.R[0] = { RealT { 1 }, RealT { 1 }, RealT { 1 } };
			eig.R[1] = { uTilde - c, uTilde, uTilde + c };
			eig.R[2] = { hTilde - uTilde * c, RealT { 0.5 } * uTilde * uTilde, hTilde + uTilde * c };

			eig.L[0] = { RealT { 0.5 } * (b2 + uTilde / c), -RealT { 0.5 } * (b1 * uTilde + RealT { 1 } / c), RealT { 0.5 } * b1 };
			eig.L[1] = { RealT { 1 } - b2, b1 * uTilde, -b1 };
			eig.L[2] = { RealT { 0.5 } * (b2 - uTilde / c), -RealT { 0.5 } * (b1 * uTilde - RealT { 1 } / c), RealT { 0.5 } * b1 };
			return eig;
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline std::array<RealT, 3> ProjectLeft(const RoeEigen1D<RealT>& eig, const EulerState1D<RealT>& u) noexcept
		{
			return {
				eig.L[0][0] * u.rho + eig.L[0][1] * u.mom + eig.L[0][2] * u.energy,
				eig.L[1][0] * u.rho + eig.L[1][1] * u.mom + eig.L[1][2] * u.energy,
				eig.L[2][0] * u.rho + eig.L[2][1] * u.mom + eig.L[2][2] * u.energy,
			};
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState1D<RealT> ProjectRight(const RoeEigen1D<RealT>& eig, const std::array<RealT, 3>& w) noexcept
		{
			return {
				eig.R[0][0] * w[0] + eig.R[0][1] * w[1] + eig.R[0][2] * w[2],
				eig.R[1][0] * w[0] + eig.R[1][1] * w[1] + eig.R[1][2] * w[2],
				eig.R[2][0] * w[0] + eig.R[2][1] * w[1] + eig.R[2][2] * w[2],
			};
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline RealT PressureFunction(const RealT pStar, const Primitive1D<RealT>& w, const RealT gamma) noexcept
		{
			const RealT c = SoundSpeed(w, gamma);
			if (pStar > w.p)
			{
				const RealT A = RealT { 2 } / ((gamma + RealT { 1 }) * w.rho);
				const RealT B = (gamma - RealT { 1 }) / (gamma + RealT { 1 }) * w.p;
				return (pStar - w.p) * std::sqrt(A / (pStar + B));
			}
			const RealT expVal = (gamma - RealT { 1 }) / (RealT { 2 } * gamma);
			return (RealT { 2 } * c / (gamma - RealT { 1 })) * (std::pow(pStar / w.p, expVal) - RealT { 1 });
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline RealT PressureFunctionDeriv(const RealT pStar, const Primitive1D<RealT>& w, const RealT gamma) noexcept
		{
			const RealT c = SoundSpeed(w, gamma);
			if (pStar > w.p)
			{
				const RealT A = RealT { 2 } / ((gamma + RealT { 1 }) * w.rho);
				const RealT B = (gamma - RealT { 1 }) / (gamma + RealT { 1 }) * w.p;
				const RealT q = std::sqrt(A / (pStar + B));
				return q * (RealT { 1 } - RealT { 0.5 } * (pStar - w.p) / (pStar + B));
			}
			const RealT expVal = -(gamma + RealT { 1 }) / (RealT { 2 } * gamma);
			return (RealT { 1 } / (w.rho * c)) * std::pow(pStar / w.p, expVal);
		}
	}	 // namespace detail::euler1d

	template<std::floating_point RealT>
	[[nodiscard]] inline Primitive1D<RealT> ExactRiemannEuler1D(const RealT x, const RealT t, const ShockTube1DParams<RealT>& params) noexcept
	{
		const auto& wL = params.left;
		const auto& wR = params.right;
		const RealT g = params.gamma;

		if (t <= RealT { 0 })
			return (x < params.x0) ? wL : wR;

		const RealT cL = detail::euler1d::SoundSpeed(wL, g);
		const RealT cR = detail::euler1d::SoundSpeed(wR, g);

		// Two-rarefaction initial guess for pStar
		const RealT g1 = g - RealT { 1 };
		const RealT g2 = RealT { 2 } * g;
		const RealT z = g1 / g2;
		RealT pStar = std::pow((cL + cR - RealT { 0.5 } * g1 * (wR.u - wL.u)) / (cL / std::pow(wL.p, z) + cR / std::pow(wR.p, z)), RealT { 1 } / z);
		pStar = std::max(pStar, RealT { 1e-8 });

		for (int iter = 0; iter < 30; ++iter)
		{
			const RealT f = detail::euler1d::PressureFunction(pStar, wL, g) + detail::euler1d::PressureFunction(pStar, wR, g) + (wR.u - wL.u);
			const RealT df = detail::euler1d::PressureFunctionDeriv(pStar, wL, g) + detail::euler1d::PressureFunctionDeriv(pStar, wR, g);
			const RealT dp = f / df;
			pStar = std::max(pStar - dp, RealT { 1e-8 });
			if (std::abs(dp) < RealT { 1e-12 } * (RealT { 1 } + pStar))
				break;
		}

		const RealT uStar = RealT { 0.5 } * (wL.u + wR.u)
						  + RealT { 0.5 } * (detail::euler1d::PressureFunction(pStar, wR, g) - detail::euler1d::PressureFunction(pStar, wL, g));

		const RealT xi = (x - params.x0) / t;
		if (xi <= uStar)
		{
			// Left of contact discontinuity
			if (pStar > wL.p)
			{
				const RealT ratio = pStar / wL.p;
				const RealT shockSpeed = wL.u - cL * std::sqrt((g + RealT { 1 }) / (RealT { 2 } * g) * ratio + g1 / (RealT { 2 } * g));
				if (xi <= shockSpeed)
					return wL;
				const RealT rhoStarL = wL.rho * (ratio + g1 / (g + RealT { 1 })) / (g1 / (g + RealT { 1 }) * ratio + RealT { 1 });
				return { rhoStarL, uStar, pStar };
			}
			const RealT sHead = wL.u - cL;
			const RealT cStarL = cL * std::pow(pStar / wL.p, z);
			const RealT sTail = uStar - cStarL;
			if (xi <= sHead)
				return wL;
			if (xi >= sTail)
				return { wL.rho * std::pow(pStar / wL.p, RealT { 1 } / g), uStar, pStar };
			const RealT factor = RealT { 2 } / (g + RealT { 1 }) + (g1 / ((g + RealT { 1 }) * cL)) * (wL.u - xi);
			return {
				wL.rho * std::pow(factor, RealT { 2 } / g1),
				(RealT { 2 } / (g + RealT { 1 })) * (cL + RealT { 0.5 } * g1 * wL.u + xi),
				wL.p * std::pow(factor, RealT { 2 } * g / g1)
			};
		}

		// Right of contact discontinuity
		if (pStar > wR.p)
		{
			const RealT ratio = pStar / wR.p;
			const RealT shockSpeed = wR.u + cR * std::sqrt((g + RealT { 1 }) / (RealT { 2 } * g) * ratio + g1 / (RealT { 2 } * g));
			if (xi >= shockSpeed)
				return wR;
			const RealT rhoStarR = wR.rho * (ratio + g1 / (g + RealT { 1 })) / (g1 / (g + RealT { 1 }) * ratio + RealT { 1 });
			return { rhoStarR, uStar, pStar };
		}
		const RealT sHead = wR.u + cR;
		const RealT cStarR = cR * std::pow(pStar / wR.p, z);
		const RealT sTail = uStar + cStarR;
		if (xi >= sHead)
			return wR;
		if (xi <= sTail)
			return { wR.rho * std::pow(pStar / wR.p, RealT { 1 } / g), uStar, pStar };
		const RealT factor = RealT { 2 } / (g + RealT { 1 }) - (g1 / ((g + RealT { 1 }) * cR)) * (wR.u - xi);
		return {
			wR.rho * std::pow(factor, RealT { 2 } / g1),
			(RealT { 2 } / (g + RealT { 1 })) * (-cR + RealT { 0.5 } * g1 * wR.u + xi),
			wR.p * std::pow(factor, RealT { 2 } * g / g1)
		};
	}

	namespace detail::euler1d
	{
		template<std::floating_point RealT>
		inline void FillOutflowGhosts(std::vector<EulerState1D<RealT>>& u, const std::size_t nCells, const std::size_t ng, const bool periodic) noexcept
		{
			if (periodic)
			{
				for (std::size_t g = 0; g < ng; ++g)
				{
					u[g] = u[nCells + g];
					u[ng + nCells + g] = u[ng + g];
				}
				return;
			}
			for (std::size_t g = 0; g < ng; ++g)
			{
				u[g] = u[ng];
				u[ng + nCells + g] = u[ng + nCells - 1];
			}
		}

		template<std::floating_point RealT>
		inline void ComputeRhs1D(const std::vector<EulerState1D<RealT>>& u, std::vector<EulerState1D<RealT>>& rhs,
								 const std::size_t nCells, const std::size_t ng, const RealT dx, const RealT gamma, const Euler1DScheme scheme)
		{
			std::vector<EulerState1D<RealT>> fHalf(nCells + 1);
			const RealT invDx = RealT { 1 } / dx;

			if (scheme == Euler1DScheme::Rusanov || scheme == Euler1DScheme::Hll || scheme == Euler1DScheme::Hllc)
			{
				for (std::size_t i = 0; i <= nCells; ++i)
				{
					const auto& ul = u[ng + i - 1];
					const auto& ur = u[ng + i];
					if (scheme == Euler1DScheme::Rusanov)
						fHalf[i] = RusanovFlux(ul, ur, gamma);
					else if (scheme == Euler1DScheme::Hll)
						fHalf[i] = HllFlux(ul, ur, gamma);
					else
						fHalf[i] = HllcFlux(ul, ur, gamma);
				}
			}
			else if (scheme == Euler1DScheme::MusclHllc)
			{
				for (std::size_t i = 0; i <= nCells; ++i)
				{
					const std::size_t idxL = ng + i - 1;
					const std::size_t idxR = ng + i;
					const auto dL1 = u[idxL] - u[idxL - 1];
					const auto dL2 = u[idxL + 1] - u[idxL];
					const EulerState1D<RealT> slopeL { Minmod(dL1.rho, dL2.rho), Minmod(dL1.mom, dL2.mom), Minmod(dL1.energy, dL2.energy) };
					const auto uL = u[idxL] + slopeL * RealT { 0.5 };

					const auto dR1 = u[idxR] - u[idxR - 1];
					const auto dR2 = u[idxR + 1] - u[idxR];
					const EulerState1D<RealT> slopeR { Minmod(dR1.rho, dR2.rho), Minmod(dR1.mom, dR2.mom), Minmod(dR1.energy, dR2.energy) };
					const auto uR = u[idxR] - slopeR * RealT { 0.5 };

					fHalf[i] = HllcFlux(uL, uR, gamma);
				}
			}
			else if (scheme == Euler1DScheme::Weno9Hllc || scheme == Euler1DScheme::Eno5Hllc)
			{
				// Characteristic-wise WENO9-Z or ENO5 reconstruction + HLLC
				for (std::size_t i = 0; i <= nCells; ++i)
				{
					const std::size_t idxL = ng + i - 1;
					const std::size_t idxR = ng + i;
					const auto eig = ComputeRoeEigen(u[idxL], u[idxR], gamma);

					std::array<std::array<RealT, 3>, 10> w {};
					for (std::size_t s = 0; s < 10; ++s)
						w[s] = ProjectLeft(eig, u[idxL - 4 + s]);

					std::array<RealT, 3> wL {};
					std::array<RealT, 3> wR {};
					for (std::size_t c = 0; c < 3; ++c)
					{
						if (scheme == Euler1DScheme::Eno5Hllc)
						{
							wL[c] = pde::host::kernel::Eno5Reconstruct<RealT>(w[0][c], w[1][c], w[2][c], w[3][c], w[4][c], w[5][c], w[6][c], w[7][c], w[8][c]);
							wR[c] = pde::host::kernel::Eno5Reconstruct<RealT>(w[9][c], w[8][c], w[7][c], w[6][c], w[5][c], w[4][c], w[3][c], w[2][c], w[1][c]);
						}
						else
						{
							wL[c] = pde::host::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(w[0][c], w[1][c], w[2][c], w[3][c], w[4][c], w[5][c], w[6][c], w[7][c], w[8][c]);
							wR[c] = pde::host::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(w[9][c], w[8][c], w[7][c], w[6][c], w[5][c], w[4][c], w[3][c], w[2][c], w[1][c]);
						}
					}

					auto uL = ProjectRight(eig, wL);
					auto uR = ProjectRight(eig, wR);
					const auto pL = ToPrimitive(uL, gamma);
					const auto pR = ToPrimitive(uR, gamma);
					if (uL.rho <= RealT { 1e-10 } || pL.p <= RealT { 1e-10 })
						uL = u[idxL];
					if (uR.rho <= RealT { 1e-10 } || pR.p <= RealT { 1e-10 })
						uR = u[idxR];

					fHalf[i] = HllcFlux(uL, uR, gamma);
				}
			}
			else
			{
				// Characteristic-wise ENO3 / WENO5-Z reconstruction + HLLC
				for (std::size_t i = 0; i <= nCells; ++i)
				{
					const std::size_t idxL = ng + i - 1;
					const std::size_t idxR = ng + i;
					const auto eig = ComputeRoeEigen(u[idxL], u[idxR], gamma);

					std::array<std::array<RealT, 3>, 6> w {};
					for (std::size_t s = 0; s < 6; ++s)
						w[s] = ProjectLeft(eig, u[idxL - 2 + s]);

					std::array<RealT, 3> wL {};
					std::array<RealT, 3> wR {};
					for (std::size_t c = 0; c < 3; ++c)
					{
						if (scheme == Euler1DScheme::Eno3Hllc)
						{
							wL[c] = pde::host::kernel::Eno3Reconstruct<RealT>(w[0][c], w[1][c], w[2][c], w[3][c], w[4][c]);
							wR[c] = pde::host::kernel::Eno3Reconstruct<RealT>(w[5][c], w[4][c], w[3][c], w[2][c], w[1][c]);
						}
						else if (scheme == Euler1DScheme::Weno3Hllc)
						{
							wL[c] = pde::host::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(w[1][c], w[2][c], w[3][c]);
							wR[c] = pde::host::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(w[4][c], w[3][c], w[2][c]);
						}
						else
						{
							wL[c] = pde::host::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(w[0][c], w[1][c], w[2][c], w[3][c], w[4][c]);
							wR[c] = pde::host::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(w[5][c], w[4][c], w[3][c], w[2][c], w[1][c]);
						}
					}

					auto uL = ProjectRight(eig, wL);
					auto uR = ProjectRight(eig, wR);
					// Positivity fallback to 1st-order if reconstruction produces unphysical density/pressure
					const auto pL = ToPrimitive(uL, gamma);
					const auto pR = ToPrimitive(uR, gamma);
					if (uL.rho <= RealT { 1e-10 } || pL.p <= RealT { 1e-10 })
						uL = u[idxL];
					if (uR.rho <= RealT { 1e-10 } || pR.p <= RealT { 1e-10 })
						uR = u[idxR];

					fHalf[i] = HllcFlux(uL, uR, gamma);
				}
			}

			for (std::size_t i = 0; i < nCells; ++i)
				rhs[ng + i] = (fHalf[i] - fHalf[i + 1]) * invDx;
		}
	}	 // namespace detail::euler1d

	template<std::floating_point RealT, typename InitFn>
	[[nodiscard]] inline Euler1DSolution<RealT> SolveEuler1D(const RealT xMin, const RealT xMax, const std::size_t nCells, const RealT tEnd,
															 const RealT gamma, const RealT cfl, const Euler1DScheme scheme,
															 const bool periodic, InitFn&& initPrim)
	{
		constexpr std::size_t ng = 5;
		const RealT dx = (xMax - xMin) / static_cast<RealT>(nCells);
#ifdef SOCL_USE_CUDA
		const std::size_t total = nCells + 2 * ng;
		std::vector<RealT> hR(total), hM(total), hE(total);
		for (std::size_t i = 0; i < nCells; ++i)
		{
			const RealT x = xMin + (static_cast<RealT>(i) + RealT { 0.5 }) * dx;
			const auto uc = detail::euler1d::ToConservative(initPrim(x), gamma);
			hR[ng + i] = uc.rho;
			hM[ng + i] = uc.mom;
			hE[ng + i] = uc.energy;
		}
		la::device::Vector<RealT> dR(total), dM(total), dE(total);
		la::device::Vector<RealT> dR1(total), dM1(total), dE1(total);
		la::device::Vector<RealT> dR2(total), dM2(total), dE2(total);
		la::device::Vector<RealT> dRhsR(total), dRhsM(total), dRhsE(total);
		la::device::Vector<RealT> dWaves(nCells);
		LA_CUDA_CHECK(la::routines::cuda::Copy(dR.Data(), hR.data(), total));
		LA_CUDA_CHECK(la::routines::cuda::Copy(dM.Data(), hM.data(), total));
		LA_CUDA_CHECK(la::routines::cuda::Copy(dE.Data(), hE.data(), total));

		RealT t = 0;
		RealT lastDt = 0;
		RealT cachedDt = 0;
		std::size_t steps = 0;
		const auto sc = static_cast<std::uint8_t>(scheme);

		while (t < tEnd)
		{
			if (steps % 10 == 0 || cachedDt <= RealT { 0 })
			{
				socl::device::kernel::ComputeWaveSpeeds1D(dR.Data(), dM.Data(), dE.Data(), dWaves.Data(), nCells, ng, gamma);
				RealT maxWave = RealT { 1e-6 };
				LA_CUDA_CHECK(la::routines::cuda::Max(maxWave, dWaves.Data(), nCells));
				cachedDt = (cfl * RealT { 0.9 }) * dx / std::max(maxWave, RealT { 1e-6 });
				if (periodic && (scheme == Euler1DScheme::Weno5Hllc || scheme == Euler1DScheme::Weno9Hllc))
					cachedDt = std::min(cachedDt, RealT { 0.35 } * std::pow(dx, RealT { 5.0 / 3.0 }));
			}
			RealT dt = cachedDt;
			const bool finalStep = (t + dt >= tEnd);
			if (finalStep)
				dt = tEnd - t;

			if (scheme == Euler1DScheme::LaxFriedrichs || scheme == Euler1DScheme::LaxWendroff)
			{
				socl::device::kernel::FillGhosts1D(dR.Data(), dM.Data(), dE.Data(), nCells, ng, periodic);
				socl::device::kernel::StepEulerSpaceTime1D(dR.Data(), dM.Data(), dE.Data(), dR1.Data(), dM1.Data(), dE1.Data(),
														   nCells, ng, dx, dt, gamma, scheme == Euler1DScheme::LaxWendroff);
				std::swap(dR, dR1);
				std::swap(dM, dM1);
				std::swap(dE, dE1);
			}
			else if (scheme == Euler1DScheme::Rusanov || scheme == Euler1DScheme::Hll || scheme == Euler1DScheme::Hllc)
			{
				socl::device::kernel::FillGhosts1D(dR.Data(), dM.Data(), dE.Data(), nCells, ng, periodic);
				socl::device::kernel::ComputeRhs1D(dR.Data(), dM.Data(), dE.Data(), dRhsR.Data(), dRhsM.Data(), dRhsE.Data(), nCells, ng, dx, gamma, sc);
				socl::device::kernel::CombineStage1D(dR.Data(), dM.Data(), dE.Data(), dR.Data(), dM.Data(), dE.Data(),
													 dRhsR.Data(), dRhsM.Data(), dRhsE.Data(), dR.Data(), dM.Data(), dE.Data(),
													 RealT { 0 }, RealT { 1 }, dt, nCells, ng);
			}
			else if (scheme == Euler1DScheme::MusclHllc)
			{
				socl::device::kernel::FillGhosts1D(dR.Data(), dM.Data(), dE.Data(), nCells, ng, periodic);
				socl::device::kernel::ComputeRhs1D(dR.Data(), dM.Data(), dE.Data(), dRhsR.Data(), dRhsM.Data(), dRhsE.Data(), nCells, ng, dx, gamma, sc);
				socl::device::kernel::CombineStage1D(dR.Data(), dM.Data(), dE.Data(), dR.Data(), dM.Data(), dE.Data(),
													 dRhsR.Data(), dRhsM.Data(), dRhsE.Data(), dR1.Data(), dM1.Data(), dE1.Data(),
													 RealT { 0 }, RealT { 1 }, dt, nCells, ng);
				socl::device::kernel::FillGhosts1D(dR1.Data(), dM1.Data(), dE1.Data(), nCells, ng, periodic);
				socl::device::kernel::ComputeRhs1D(dR1.Data(), dM1.Data(), dE1.Data(), dRhsR.Data(), dRhsM.Data(), dRhsE.Data(), nCells, ng, dx, gamma, sc);
				socl::device::kernel::CombineStage1D(dR.Data(), dM.Data(), dE.Data(), dR1.Data(), dM1.Data(), dE1.Data(),
													 dRhsR.Data(), dRhsM.Data(), dRhsE.Data(), dR.Data(), dM.Data(), dE.Data(),
													 RealT { 0.5 }, RealT { 0.5 }, dt, nCells, ng);
			}
			else
			{
				socl::device::kernel::FillGhosts1D(dR.Data(), dM.Data(), dE.Data(), nCells, ng, periodic);
				socl::device::kernel::ComputeRhs1D(dR.Data(), dM.Data(), dE.Data(), dRhsR.Data(), dRhsM.Data(), dRhsE.Data(), nCells, ng, dx, gamma, sc);
				socl::device::kernel::CombineStage1D(dR.Data(), dM.Data(), dE.Data(), dR.Data(), dM.Data(), dE.Data(),
													 dRhsR.Data(), dRhsM.Data(), dRhsE.Data(), dR1.Data(), dM1.Data(), dE1.Data(),
													 RealT { 0 }, RealT { 1 }, dt, nCells, ng);
				socl::device::kernel::FillGhosts1D(dR1.Data(), dM1.Data(), dE1.Data(), nCells, ng, periodic);
				socl::device::kernel::ComputeRhs1D(dR1.Data(), dM1.Data(), dE1.Data(), dRhsR.Data(), dRhsM.Data(), dRhsE.Data(), nCells, ng, dx, gamma, sc);
				socl::device::kernel::CombineStage1D(dR.Data(), dM.Data(), dE.Data(), dR1.Data(), dM1.Data(), dE1.Data(),
													 dRhsR.Data(), dRhsM.Data(), dRhsE.Data(), dR2.Data(), dM2.Data(), dE2.Data(),
													 RealT { 0.75 }, RealT { 0.25 }, dt, nCells, ng);
				socl::device::kernel::FillGhosts1D(dR2.Data(), dM2.Data(), dE2.Data(), nCells, ng, periodic);
				socl::device::kernel::ComputeRhs1D(dR2.Data(), dM2.Data(), dE2.Data(), dRhsR.Data(), dRhsM.Data(), dRhsE.Data(), nCells, ng, dx, gamma, sc);
				socl::device::kernel::CombineStage1D(dR.Data(), dM.Data(), dE.Data(), dR2.Data(), dM2.Data(), dE2.Data(),
													 dRhsR.Data(), dRhsM.Data(), dRhsE.Data(), dR.Data(), dM.Data(), dE.Data(),
													 RealT { 1 } / RealT { 3 }, RealT { 2 } / RealT { 3 }, dt, nCells, ng);
			}
			t = finalStep ? tEnd : (t + dt);
			lastDt = dt;
			++steps;
		}

		la::device::Vector<RealT> dOutRho(nCells), dOutU(nCells), dOutP(nCells);
		socl::device::kernel::ExtractPrimitives1D(dR.Data(), dM.Data(), dE.Data(), dOutRho.Data(), dOutU.Data(), dOutP.Data(), nCells, ng, gamma);

		Euler1DSolution<RealT> sol;
		sol.x.resize(nCells);
		for (std::size_t i = 0; i < nCells; ++i)
			sol.x[i] = xMin + (static_cast<RealT>(i) + RealT { 0.5 }) * dx;
		sol.rho = dOutRho.Get();
		sol.u = dOutU.Get();
		sol.p = dOutP.Get();
		sol.dx = dx;
		sol.dt = lastDt;
		sol.steps = steps;
		return sol;
#else
		std::vector<EulerState1D<RealT>> u(nCells + 2 * ng);
		for (std::size_t i = 0; i < nCells; ++i)
		{
			const RealT x = xMin + (static_cast<RealT>(i) + RealT { 0.5 }) * dx;
			u[ng + i] = detail::euler1d::ToConservative(initPrim(x), gamma);
		}
		detail::euler1d::FillOutflowGhosts(u, nCells, ng, periodic);

		std::vector<EulerState1D<RealT>> u1(u.size());
		std::vector<EulerState1D<RealT>> u2(u.size());
		std::vector<EulerState1D<RealT>> rhs(u.size());

		RealT t = 0;
		RealT lastDt = 0;
		std::size_t steps = 0;

		while (t < tEnd)
		{
			RealT maxWave = RealT { 1e-6 };
			for (std::size_t i = 0; i < nCells; ++i)
			{
				const auto w = detail::euler1d::ToPrimitive(u[ng + i], gamma);
				maxWave = std::max(maxWave, std::abs(w.u) + detail::euler1d::SoundSpeed(w, gamma));
			}
			RealT dt = cfl * dx / maxWave;
			if (periodic && scheme == Euler1DScheme::Weno5Hllc)
				dt = std::min(dt, RealT { 0.35 } * std::pow(dx, RealT { 5.0 / 3.0 }));
			const bool finalStep = (t + dt >= tEnd);
			if (finalStep)
				dt = tEnd - t;

			if (scheme == Euler1DScheme::LaxFriedrichs)
			{
				detail::euler1d::FillOutflowGhosts(u, nCells, ng, periodic);
				for (std::size_t i = 0; i < nCells; ++i)
				{
					const auto fl = detail::euler1d::Flux(u[ng + i - 1], gamma);
					const auto fr = detail::euler1d::Flux(u[ng + i + 1], gamma);
					u1[ng + i] = (u[ng + i - 1] + u[ng + i + 1]) * RealT { 0.5 } - (fr - fl) * (RealT { 0.5 } * dt / dx);
				}
				u.swap(u1);
			}
			else if (scheme == Euler1DScheme::LaxWendroff)
			{
				detail::euler1d::FillOutflowGhosts(u, nCells, ng, periodic);
				std::vector<EulerState1D<RealT>> uHalf(nCells + 1);
				for (std::size_t i = 0; i <= nCells; ++i)
				{
					const auto& ul = u[ng + i - 1];
					const auto& ur = u[ng + i];
					uHalf[i] = (ul + ur) * RealT { 0.5 } - (detail::euler1d::Flux(ur, gamma) - detail::euler1d::Flux(ul, gamma)) * (RealT { 0.5 } * dt / dx);
				}
				for (std::size_t i = 0; i < nCells; ++i)
					u1[ng + i] = u[ng + i] - (detail::euler1d::Flux(uHalf[i + 1], gamma) - detail::euler1d::Flux(uHalf[i], gamma)) * (dt / dx);
				u.swap(u1);
			}
			else if (scheme == Euler1DScheme::Rusanov || scheme == Euler1DScheme::Hll || scheme == Euler1DScheme::Hllc)
			{
				detail::euler1d::FillOutflowGhosts(u, nCells, ng, periodic);
				detail::euler1d::ComputeRhs1D(u, rhs, nCells, ng, dx, gamma, scheme);
				for (std::size_t i = 0; i < nCells; ++i)
					u[ng + i] = u[ng + i] + rhs[ng + i] * dt;
			}
			else if (scheme == Euler1DScheme::MusclHllc)
			{
				// SSP-RK2
				detail::euler1d::FillOutflowGhosts(u, nCells, ng, periodic);
				detail::euler1d::ComputeRhs1D(u, rhs, nCells, ng, dx, gamma, scheme);
				for (std::size_t i = 0; i < nCells; ++i)
					u1[ng + i] = u[ng + i] + rhs[ng + i] * dt;
				detail::euler1d::FillOutflowGhosts(u1, nCells, ng, periodic);
				detail::euler1d::ComputeRhs1D(u1, rhs, nCells, ng, dx, gamma, scheme);
				for (std::size_t i = 0; i < nCells; ++i)
					u[ng + i] = u[ng + i] * RealT { 0.5 } + (u1[ng + i] + rhs[ng + i] * dt) * RealT { 0.5 };
			}
			else
			{
				// SSP-RK3 (Shu-Osher)
				detail::euler1d::FillOutflowGhosts(u, nCells, ng, periodic);
				detail::euler1d::ComputeRhs1D(u, rhs, nCells, ng, dx, gamma, scheme);
				for (std::size_t i = 0; i < nCells; ++i)
					u1[ng + i] = u[ng + i] + rhs[ng + i] * dt;

				detail::euler1d::FillOutflowGhosts(u1, nCells, ng, periodic);
				detail::euler1d::ComputeRhs1D(u1, rhs, nCells, ng, dx, gamma, scheme);
				for (std::size_t i = 0; i < nCells; ++i)
					u2[ng + i] = u[ng + i] * RealT { 0.75 } + (u1[ng + i] + rhs[ng + i] * dt) * RealT { 0.25 };

				detail::euler1d::FillOutflowGhosts(u2, nCells, ng, periodic);
				detail::euler1d::ComputeRhs1D(u2, rhs, nCells, ng, dx, gamma, scheme);
				for (std::size_t i = 0; i < nCells; ++i)
					u[ng + i] = u[ng + i] * (RealT { 1 } / RealT { 3 }) + (u2[ng + i] + rhs[ng + i] * dt) * (RealT { 2 } / RealT { 3 });
			}

			t = finalStep ? tEnd : (t + dt);
			lastDt = dt;
			++steps;
		}

		Euler1DSolution<RealT> sol;
		sol.x.resize(nCells);
		sol.rho.resize(nCells);
		sol.u.resize(nCells);
		sol.p.resize(nCells);
		for (std::size_t i = 0; i < nCells; ++i)
		{
			sol.x[i] = xMin + (static_cast<RealT>(i) + RealT { 0.5 }) * dx;
			const auto w = detail::euler1d::ToPrimitive(u[ng + i], gamma);
			sol.rho[i] = w.rho;
			sol.u[i] = w.u;
			sol.p[i] = w.p;
		}
		sol.dx = dx;
		sol.dt = lastDt;
		sol.steps = steps;
		return sol;
#endif
	}

	template<std::floating_point RealT>
	[[nodiscard]] inline Euler1DSolution<RealT> SolveShockTube1D(const ShockTube1DParams<RealT>& params, const Euler1DScheme scheme)
	{
		return SolveEuler1D(params.xMin, params.xMax, params.nCells, params.tEnd, params.gamma, params.cfl, scheme, false,
							[&](const RealT x) noexcept { return (x < params.x0) ? params.left : params.right; });
	}

	template<std::floating_point RealT>
	[[nodiscard]] inline Primitive1D<RealT> ExactPiston1D(const RealT x, const RealT t, const Piston1DParams<RealT>& params) noexcept
	{
		const RealT g = params.gamma;
		const RealT g1 = g - RealT { 1 };
		const RealT up = params.pistonVelocity;
		const auto& w0 = params.initial;
		const RealT c0 = detail::euler1d::SoundSpeed(w0, g);
		const RealT xPiston = params.xPiston0 + up * t;

		if (x < xPiston)
			return w0;
		if (t <= RealT { 0 })
			return w0;

		if (up >= RealT { 0 })
		{
			// Exact piston compression shock:
			// u_p = (2 / (gamma + 1)) * c0 * (M_s - 1 / M_s)
			const RealT alpha = (g + RealT { 1 }) * up / (RealT { 4 } * c0);
			const RealT ms = alpha + std::sqrt(alpha * alpha + RealT { 1 });
			const RealT shockSpeed = w0.u + ms * c0;
			if (x >= params.xPiston0 + shockSpeed * t)
				return w0;
			const RealT rhoPost = w0.rho * ((g + RealT { 1 }) * ms * ms) / (g1 * ms * ms + RealT { 2 });
			const RealT pPost = w0.p * (RealT { 1 } + (RealT { 2 } * g / (g + RealT { 1 })) * (ms * ms - RealT { 1 }));
			return { rhoPost, up, pPost };
		}

		// Exact piston expansion rarefaction wave
		const RealT cStar = std::max(c0 + RealT { 0.5 } * g1 * up, RealT { 1e-12 });
		const RealT rhoStar = w0.rho * std::pow(cStar / c0, RealT { 2 } / g1);
		const RealT pStar = w0.p * std::pow(cStar / c0, RealT { 2 } * g / g1);
		const RealT xTail = params.xPiston0 + (up + cStar) * t;
		const RealT xHead = params.xPiston0 + (w0.u + c0) * t;
		if (x <= xTail)
			return { rhoStar, up, pStar };
		if (x >= xHead)
			return w0;
		const RealT xi = (x - params.xPiston0) / t;
		const RealT factor = RealT { 2 } / (g + RealT { 1 }) - (g1 / ((g + RealT { 1 }) * c0)) * (w0.u - xi);
		return {
			w0.rho * std::pow(factor, RealT { 2 } / g1),
			(RealT { 2 } / (g + RealT { 1 })) * (-c0 + RealT { 0.5 } * g1 * w0.u + xi),
			w0.p * std::pow(factor, RealT { 2 } * g / g1)
		};
	}

	template<std::floating_point RealT>
	[[nodiscard]] inline Euler1DSolution<RealT> SolvePiston1D(const Piston1DParams<RealT>& params, const Euler1DScheme scheme = Euler1DScheme::MusclHllc)
	{
		const std::size_t nCells = params.nCells;
		const RealT g = params.gamma;
		const RealT up = params.pistonVelocity;

		RealT xLeft = params.xPiston0;
		RealT dx = (params.xMax - xLeft) / static_cast<RealT>(nCells);
#ifdef SOCL_USE_CUDA
		const auto u0 = detail::euler1d::ToConservative(params.initial, g);
		std::vector<RealT> hR(nCells, u0.rho), hM(nCells, u0.mom), hE(nCells, u0.energy);
		la::device::Vector<RealT> dR(nCells), dM(nCells), dE(nCells);
		la::device::Vector<RealT> dRNext(nCells), dMNext(nCells), dENext(nCells), dWaves(nCells);
		LA_CUDA_CHECK(la::routines::cuda::Copy(dR.Data(), hR.data(), nCells));
		LA_CUDA_CHECK(la::routines::cuda::Copy(dM.Data(), hM.data(), nCells));
		LA_CUDA_CHECK(la::routines::cuda::Copy(dE.Data(), hE.data(), nCells));

		RealT t = 0;
		RealT lastDt = 0;
		RealT cachedDt = 0;
		std::size_t steps = 0;

		while (t < params.tEnd)
		{
			if (steps % 10 == 0 || cachedDt <= RealT { 0 })
			{
				socl::device::kernel::ComputeWaveSpeeds1D(dR.Data(), dM.Data(), dE.Data(), dWaves.Data(), nCells, 0, g);
				RealT maxWave = RealT { 1e-6 };
				LA_CUDA_CHECK(la::routines::cuda::Max(maxWave, dWaves.Data(), nCells));
				cachedDt = (params.cfl * RealT { 0.9 }) * dx / std::max(maxWave + std::abs(up), RealT { 1e-6 });
			}
			RealT dt = cachedDt;
			const bool finalStep = (t + dt >= params.tEnd);
			if (finalStep)
				dt = params.tEnd - t;

			const RealT xLeftNext = xLeft + up * dt;
			const RealT dxNext = (params.xMax - xLeftNext) / static_cast<RealT>(nCells);
			socl::device::kernel::StepPiston1D(dR.Data(), dM.Data(), dE.Data(), dRNext.Data(), dMNext.Data(), dENext.Data(),
											   nCells, dx, dxNext, dt, up, g, static_cast<std::uint8_t>(scheme));
			std::swap(dR, dRNext);
			std::swap(dM, dMNext);
			std::swap(dE, dENext);
			xLeft = xLeftNext;
			dx = dxNext;
			t = finalStep ? params.tEnd : (t + dt);
			lastDt = dt;
			++steps;
		}

		la::device::Vector<RealT> dOutRho(nCells), dOutU(nCells), dOutP(nCells);
		socl::device::kernel::ExtractPrimitives1D(dR.Data(), dM.Data(), dE.Data(), dOutRho.Data(), dOutU.Data(), dOutP.Data(), nCells, 0, g);

		Euler1DSolution<RealT> sol;
		sol.x.resize(nCells);
		for (std::size_t i = 0; i < nCells; ++i)
			sol.x[i] = xLeft + (static_cast<RealT>(i) + RealT { 0.5 }) * dx;
		sol.rho = dOutRho.Get();
		sol.u = dOutU.Get();
		sol.p = dOutP.Get();
		sol.dx = dx;
		sol.dt = lastDt;
		sol.steps = steps;
		return sol;
#else
		std::vector<EulerState1D<RealT>> u(nCells, detail::euler1d::ToConservative(params.initial, g));
		std::vector<EulerState1D<RealT>> uNext(nCells);

		RealT t = 0;
		RealT lastDt = 0;
		std::size_t steps = 0;

		while (t < params.tEnd)
		{
			RealT maxWave = RealT { 1e-6 };
			for (std::size_t i = 0; i < nCells; ++i)
			{
				const auto w = detail::euler1d::ToPrimitive(u[i], g);
				maxWave = std::max(maxWave, std::abs(w.u - up) + detail::euler1d::SoundSpeed(w, g));
			}
			RealT dt = params.cfl * dx / maxWave;
			const bool finalStep = (t + dt >= params.tEnd);
			if (finalStep)
				dt = params.tEnd - t;

			const RealT xLeftNext = xLeft + up * dt;
			const RealT dxNext = (params.xMax - xLeftNext) / static_cast<RealT>(nCells);

			std::vector<EulerState1D<RealT>> fAle(nCells + 1);

			// Exact moving-wall flux at x = xLeft (grid velocity w = up): F(U_wall) - up * U_wall = (0, p_wall, p_wall * up)
			const auto w0 = detail::euler1d::ToPrimitive(u[0], g);
			const RealT c0 = detail::euler1d::SoundSpeed(w0, g);
			const RealT du = up - w0.u;
			// Acoustic/exact wall pressure approximation
			RealT pWall = std::max(w0.p + w0.rho * c0 * du, RealT { 1e-8 });
			for (int iter = 0; iter < 15; ++iter)
			{
				const RealT f = detail::euler1d::PressureFunction(pWall, w0, g) - du;
				const RealT df = detail::euler1d::PressureFunctionDeriv(pWall, w0, g);
				const RealT dp = f / df;
				pWall = std::max(pWall - dp, RealT { 1e-8 });
				if (std::abs(dp) < RealT { 1e-12 } * (RealT { 1 } + pWall))
					break;
			}
			fAle[0] = { RealT { 0 }, pWall, pWall * up };

			// Interior faces using ALE HLLC (or MUSCL-Minmod + ALE HLLC)
			for (std::size_t i = 1; i < nCells; ++i)
			{
				const RealT faceFrac = RealT { 1 } - static_cast<RealT>(i) / static_cast<RealT>(nCells);
				const RealT wFace = up * faceFrac;
				if (scheme == Euler1DScheme::MusclHllc)
				{
					const auto dL1 = (i >= 2) ? (u[i - 1] - u[i - 2]) : EulerState1D<RealT> {};
					const auto dL2 = u[i] - u[i - 1];
					const EulerState1D<RealT> sL { detail::euler1d::Minmod(dL1.rho, dL2.rho), detail::euler1d::Minmod(dL1.mom, dL2.mom),
												   detail::euler1d::Minmod(dL1.energy, dL2.energy) };
					const auto uL = (i >= 2) ? (u[i - 1] + sL * RealT { 0.5 }) : u[i - 1];

					const auto dR1 = u[i] - u[i - 1];
					const auto dR2 = (i + 1 < nCells) ? (u[i + 1] - u[i]) : EulerState1D<RealT> {};
					const EulerState1D<RealT> sR { detail::euler1d::Minmod(dR1.rho, dR2.rho), detail::euler1d::Minmod(dR1.mom, dR2.mom),
												   detail::euler1d::Minmod(dR1.energy, dR2.energy) };
					const auto uR = (i + 1 < nCells) ? (u[i] - sR * RealT { 0.5 }) : u[i];
					fAle[i] = detail::euler1d::AleHllcFlux(uL, uR, wFace, g);
				}
				else
				{
					fAle[i] = detail::euler1d::AleHllcFlux(u[i - 1], u[i], wFace, g);
				}
			}

			// Right boundary (fixed x = xMax, wFace = 0, outflow)
			fAle[nCells] = detail::euler1d::Flux(u[nCells - 1], g);

			const RealT invDxNext = RealT { 1 } / dxNext;
			for (std::size_t i = 0; i < nCells; ++i)
			{
				uNext[i] = (u[i] * dx - (fAle[i + 1] - fAle[i]) * dt) * invDxNext;
			}

			u.swap(uNext);
			xLeft = xLeftNext;
			dx = dxNext;
			t = finalStep ? params.tEnd : (t + dt);
			lastDt = dt;
			++steps;
		}

		Euler1DSolution<RealT> sol;
		sol.x.resize(nCells);
		sol.rho.resize(nCells);
		sol.u.resize(nCells);
		sol.p.resize(nCells);
		for (std::size_t i = 0; i < nCells; ++i)
		{
			sol.x[i] = xLeft + (static_cast<RealT>(i) + RealT { 0.5 }) * dx;
			const auto w = detail::euler1d::ToPrimitive(u[i], g);
			sol.rho[i] = w.rho;
			sol.u[i] = w.u;
			sol.p[i] = w.p;
		}
		sol.dx = dx;
		sol.dt = lastDt;
		sol.steps = steps;
		return sol;
#endif
	}
}	 // namespace socl
