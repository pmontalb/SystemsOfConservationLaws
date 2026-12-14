#pragma once

#include "ConservationLaws/Kernels/Device/EulerKernels.h"

#include <LinearAlgebra.h>
#include <PdeSolver/Kernels/Host/Eno.h>
#include <PdeSolver/Kernels/Host/Weno.h>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

namespace socl
{
	enum class Euler2DScheme : std::uint8_t
	{
		Rusanov = 0,
		Hll = 1,
		Hllc = 2,
		MusclHllc = 3,
		Weno5Hllc = 4,
		Eno3Hllc = 5,
		Weno3Hllc = 6,
		Weno9Hllc = 7,
		Eno5Hllc = 8
	};

	enum class Riemann2DConfig : std::uint8_t
	{
		Config3FourShocks,
		Config12ShocksAndContacts,
		HoledDomainShock,
		MovingCavitySubsonic,
		MovingCavitySupersonic
	};

	enum class ObstacleShape2D : std::uint8_t
	{
		None = 0,
		Circle = 1,
		Square = 2
	};

	template<std::floating_point RealT = double>
	struct Obstacle2D
	{
		ObstacleShape2D shape = ObstacleShape2D::None;
		RealT cx0 {};
		RealT cy0 {};
		RealT radius {};
		RealT vx {};
		RealT vy {};

		[[nodiscard]] constexpr RealT CenterX(const RealT t) const noexcept { return cx0 + vx * t; }
		[[nodiscard]] constexpr RealT CenterY(const RealT t) const noexcept { return cy0 + vy * t; }
	};

	template<std::floating_point RealT = double>
	[[nodiscard]] constexpr Obstacle2D<RealT> MakeObstacle2D(const Riemann2DConfig cfg, const ObstacleShape2D shape) noexcept
	{
		if (cfg == Riemann2DConfig::HoledDomainShock)
			return { shape, static_cast<RealT>(0.45), static_cast<RealT>(0.50), static_cast<RealT>(0.12), static_cast<RealT>(0.0), static_cast<RealT>(0.0) };
		if (cfg == Riemann2DConfig::MovingCavitySubsonic)
			return { shape, static_cast<RealT>(0.22), static_cast<RealT>(0.50), static_cast<RealT>(0.08), static_cast<RealT>(0.65), static_cast<RealT>(0.0) };
		if (cfg == Riemann2DConfig::MovingCavitySupersonic)
			return { shape, static_cast<RealT>(0.18), static_cast<RealT>(0.50), static_cast<RealT>(0.08), static_cast<RealT>(2.50), static_cast<RealT>(0.0) };
		return {};
	}

	template<std::floating_point RealT = double>
	struct EulerState2D
	{
		RealT rho {};
		RealT momX {};
		RealT momY {};
		RealT energy {};

		[[nodiscard]] constexpr EulerState2D operator+(const EulerState2D& o) const noexcept
		{
			return { rho + o.rho, momX + o.momX, momY + o.momY, energy + o.energy };
		}

		[[nodiscard]] constexpr EulerState2D operator-(const EulerState2D& o) const noexcept
		{
			return { rho - o.rho, momX - o.momX, momY - o.momY, energy - o.energy };
		}

		[[nodiscard]] constexpr EulerState2D operator*(const RealT s) const noexcept
		{
			return { rho * s, momX * s, momY * s, energy * s };
		}
	};

	template<std::floating_point RealT = double>
	struct Primitive2D
	{
		RealT rho {};
		RealT u {};
		RealT v {};
		RealT p {};
	};

	template<std::floating_point RealT = double>
	struct Euler2DSolution
	{
		la::host::Matrix<RealT> rho {};
		la::host::Matrix<RealT> u {};
		la::host::Matrix<RealT> v {};
		la::host::Matrix<RealT> p {};
		RealT dx {};
		RealT dy {};
		RealT t {};
		std::size_t steps {};
	};

	namespace detail::euler2d
	{
		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState2D<RealT> ToConservative(const Primitive2D<RealT>& w, const RealT gamma) noexcept
		{
			const RealT ke = RealT { 0.5 } * w.rho * (w.u * w.u + w.v * w.v);
			return { w.rho, w.rho * w.u, w.rho * w.v, w.p / (gamma - RealT { 1 }) + ke };
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline Primitive2D<RealT> ToPrimitive(const EulerState2D<RealT>& u, const RealT gamma) noexcept
		{
			const RealT rho = std::max(u.rho, RealT { 1e-12 });
			const RealT vx = u.momX / rho;
			const RealT vy = u.momY / rho;
			const RealT p = std::max((gamma - RealT { 1 }) * (u.energy - RealT { 0.5 } * rho * (vx * vx + vy * vy)), RealT { 1e-12 });
			return { rho, vx, vy, p };
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline RealT SoundSpeed(const Primitive2D<RealT>& w, const RealT gamma) noexcept
		{
			return std::sqrt(gamma * std::max(w.p, RealT { 1e-12 }) / std::max(w.rho, RealT { 1e-12 }));
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState2D<RealT> FluxX(const EulerState2D<RealT>& u, const RealT gamma) noexcept
		{
			const auto w = ToPrimitive(u, gamma);
			return { u.momX, u.momX * w.u + w.p, u.momX * w.v, w.u * (u.energy + w.p) };
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState2D<RealT> FluxY(const EulerState2D<RealT>& u, const RealT gamma) noexcept
		{
			const auto w = ToPrimitive(u, gamma);
			return { u.momY, u.momY * w.u, u.momY * w.v + w.p, w.v * (u.energy + w.p) };
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState2D<RealT> HllcFluxAxis(const EulerState2D<RealT>& ul, const EulerState2D<RealT>& ur,
															  const RealT gamma, const Euler2DScheme scheme, const bool xAxis) noexcept
		{
			const auto wl = ToPrimitive(ul, gamma);
			const auto wr = ToPrimitive(ur, gamma);
			const RealT vnL = xAxis ? wl.u : wl.v;
			const RealT vnR = xAxis ? wr.u : wr.v;
			const RealT cl = SoundSpeed(wl, gamma);
			const RealT cr = SoundSpeed(wr, gamma);

			if (scheme == Euler2DScheme::Rusanov)
			{
				const RealT alpha = std::max(std::abs(vnL) + cl, std::abs(vnR) + cr);
				const auto fl = xAxis ? FluxX(ul, gamma) : FluxY(ul, gamma);
				const auto fr = xAxis ? FluxX(ur, gamma) : FluxY(ur, gamma);
				return (fl + fr - (ur - ul) * alpha) * RealT { 0.5 };
			}

			const RealT sL = std::min(vnL - cl, vnR - cr);
			const RealT sR = std::max(vnL + cl, vnR + cr);
			if (sL >= RealT { 0 })
				return xAxis ? FluxX(ul, gamma) : FluxY(ul, gamma);
			if (sR <= RealT { 0 })
				return xAxis ? FluxX(ur, gamma) : FluxY(ur, gamma);

			if (scheme == Euler2DScheme::Hll)
			{
				const auto fl = xAxis ? FluxX(ul, gamma) : FluxY(ul, gamma);
				const auto fr = xAxis ? FluxX(ur, gamma) : FluxY(ur, gamma);
				return (fl * sR - fr * sL + (ur - ul) * (sL * sR)) * (RealT { 1 } / (sR - sL));
			}

			const RealT num = wr.p - wl.p + wl.rho * vnL * (sL - vnL) - wr.rho * vnR * (sR - vnR);
			const RealT den = wl.rho * (sL - vnL) - wr.rho * (sR - vnR);
			const RealT sStar = num / (std::abs(den) > RealT { 1e-14 } ? den : RealT { 1e-14 });

			if (sStar >= RealT { 0 })
			{
				const RealT factor = wl.rho * (sL - vnL) / (sL - sStar);
				const EulerState2D<RealT> uStarL {
					factor,
					xAxis ? (factor * sStar) : (factor * wl.u),
					xAxis ? (factor * wl.v) : (factor * sStar),
					factor * (ul.energy / wl.rho + (sStar - vnL) * (sStar + wl.p / (wl.rho * (sL - vnL))))
				};
				return (xAxis ? FluxX(ul, gamma) : FluxY(ul, gamma)) + (uStarL - ul) * sL;
			}
			const RealT factor = wr.rho * (sR - vnR) / (sR - sStar);
			const EulerState2D<RealT> uStarR {
				factor,
				xAxis ? (factor * sStar) : (factor * wr.u),
				xAxis ? (factor * wr.v) : (factor * sStar),
				factor * (ur.energy / wr.rho + (sStar - vnR) * (sStar + wr.p / (wr.rho * (sR - vnR))))
			};
			return (xAxis ? FluxX(ur, gamma) : FluxY(ur, gamma)) + (uStarR - ur) * sR;
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline RealT VanLeer(const RealT a, const RealT b) noexcept
		{
			if (a * b <= RealT { 0 })
				return RealT { 0 };
			return (RealT { 2 } * a * b) / (a + b);
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState2D<RealT> MinmodState(const EulerState2D<RealT>& a, const EulerState2D<RealT>& b) noexcept
		{
			return { VanLeer(a.rho, b.rho), VanLeer(a.momX, b.momX), VanLeer(a.momY, b.momY), VanLeer(a.energy, b.energy) };
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState2D<RealT> Eno3State(const EulerState2D<RealT>& u0, const EulerState2D<RealT>& u1,
														   const EulerState2D<RealT>& u2, const EulerState2D<RealT>& u3,
														   const EulerState2D<RealT>& u4) noexcept
		{
			return {
				pde::host::kernel::Eno3Reconstruct<RealT>(u0.rho, u1.rho, u2.rho, u3.rho, u4.rho),
				pde::host::kernel::Eno3Reconstruct<RealT>(u0.momX, u1.momX, u2.momX, u3.momX, u4.momX),
				pde::host::kernel::Eno3Reconstruct<RealT>(u0.momY, u1.momY, u2.momY, u3.momY, u4.momY),
				pde::host::kernel::Eno3Reconstruct<RealT>(u0.energy, u1.energy, u2.energy, u3.energy, u4.energy)
			};
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState2D<RealT> Eno5State(const std::array<EulerState2D<RealT>, 9>& s) noexcept
		{
			return {
				pde::host::kernel::Eno5Reconstruct<RealT>(s[0].rho, s[1].rho, s[2].rho, s[3].rho, s[4].rho, s[5].rho, s[6].rho, s[7].rho, s[8].rho),
				pde::host::kernel::Eno5Reconstruct<RealT>(s[0].momX, s[1].momX, s[2].momX, s[3].momX, s[4].momX, s[5].momX, s[6].momX, s[7].momX, s[8].momX),
				pde::host::kernel::Eno5Reconstruct<RealT>(s[0].momY, s[1].momY, s[2].momY, s[3].momY, s[4].momY, s[5].momY, s[6].momY, s[7].momY, s[8].momY),
				pde::host::kernel::Eno5Reconstruct<RealT>(s[0].energy, s[1].energy, s[2].energy, s[3].energy, s[4].energy, s[5].energy, s[6].energy, s[7].energy, s[8].energy)
			};
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState2D<RealT> Weno3State(const EulerState2D<RealT>& u0, const EulerState2D<RealT>& u1,
															const EulerState2D<RealT>& u2) noexcept
		{
			return {
				pde::host::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(u0.rho, u1.rho, u2.rho),
				pde::host::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(u0.momX, u1.momX, u2.momX),
				pde::host::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(u0.momY, u1.momY, u2.momY),
				pde::host::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(u0.energy, u1.energy, u2.energy)
			};
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState2D<RealT> Weno5State(const EulerState2D<RealT>& u0, const EulerState2D<RealT>& u1,
															const EulerState2D<RealT>& u2, const EulerState2D<RealT>& u3,
															const EulerState2D<RealT>& u4) noexcept
		{
			return {
				pde::host::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(u0.rho, u1.rho, u2.rho, u3.rho, u4.rho),
				pde::host::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(u0.momX, u1.momX, u2.momX, u3.momX, u4.momX),
				pde::host::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(u0.momY, u1.momY, u2.momY, u3.momY, u4.momY),
				pde::host::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(u0.energy, u1.energy, u2.energy, u3.energy, u4.energy)
			};
		}

		template<std::floating_point RealT>
		[[nodiscard]] inline EulerState2D<RealT> Weno9State(const std::array<EulerState2D<RealT>, 9>& s) noexcept
		{
			return {
				pde::host::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(s[0].rho, s[1].rho, s[2].rho, s[3].rho, s[4].rho, s[5].rho, s[6].rho, s[7].rho, s[8].rho),
				pde::host::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(s[0].momX, s[1].momX, s[2].momX, s[3].momX, s[4].momX, s[5].momX, s[6].momX, s[7].momX, s[8].momX),
				pde::host::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(s[0].momY, s[1].momY, s[2].momY, s[3].momY, s[4].momY, s[5].momY, s[6].momY, s[7].momY, s[8].momY),
				pde::host::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(s[0].energy, s[1].energy, s[2].energy, s[3].energy, s[4].energy, s[5].energy, s[6].energy, s[7].energy, s[8].energy)
			};
		}
	}	 // namespace detail::euler2d

	template<std::floating_point RealT = double>
	class Euler2DSimulation
	{
	public:
		Euler2DSimulation(const RealT xMin, const RealT xMax, const RealT yMin, const RealT yMax,
						  const std::size_t nx, const std::size_t ny, const RealT gamma, const bool periodic)
			: _xMin(xMin), _xMax(xMax), _yMin(yMin), _yMax(yMax), _nx(nx), _ny(ny), _gamma(gamma), _periodic(periodic),
			  _dx((xMax - xMin) / static_cast<RealT>(nx)), _dy((yMax - yMin) / static_cast<RealT>(ny)),
			  _stride(ny + 2 * _ng), _u((nx + 2 * _ng) * _stride), _u1(_u.size()), _u2(_u.size()), _rhs(_u.size()),
			  _fx((nx + 1) * ny), _fy(nx * (ny + 1))
		{
		}

		void SetObstacle(const Obstacle2D<RealT>& obstacle) noexcept
		{
			_obstacle = obstacle;
		}

		template<typename InitFn>
		void Initialize(InitFn&& initPrim)
		{
			for (std::size_t i = 0; i < _nx; ++i)
			{
				const RealT x = _xMin + (static_cast<RealT>(i) + RealT { 0.5 }) * _dx;
				for (std::size_t j = 0; j < _ny; ++j)
				{
					const RealT y = _yMin + (static_cast<RealT>(j) + RealT { 0.5 }) * _dy;
					At(_u, i + _ng, j + _ng) = detail::euler2d::ToConservative(initPrim(x, y), _gamma);
				}
			}
			_t = 0;
			_steps = 0;
			ApplyObstacle(_u, RealT { 0 });
		}

		RealT AdvanceUntil(const RealT tEnd, const RealT cfl, const Euler2DScheme scheme)
		{
			while (_t < tEnd)
			{
				const RealT dt = ComputeDt(tEnd, cfl, scheme);
				const bool finalStep = (_t + dt >= tEnd);
				Step(dt, scheme);
				if (finalStep)
					_t = tEnd;
			}
			return _t;
		}

		void Step(const RealT dt, const Euler2DScheme scheme)
		{
			if (scheme == Euler2DScheme::Rusanov || scheme == Euler2DScheme::Hll || scheme == Euler2DScheme::Hllc)
			{
				ApplyObstacle(_u, _t);
				FillGhosts(_u);
				ComputeRhs(_u, _rhs, scheme);
				for (std::size_t i = 0; i < _nx; ++i)
					for (std::size_t j = 0; j < _ny; ++j)
						At(_u, i + _ng, j + _ng) = At(_u, i + _ng, j + _ng) + At(_rhs, i + _ng, j + _ng) * dt;
			}
			else if (scheme == Euler2DScheme::MusclHllc)
			{
				ApplyObstacle(_u, _t);
				FillGhosts(_u);
				ComputeRhs(_u, _rhs, scheme);
				for (std::size_t i = 0; i < _nx; ++i)
					for (std::size_t j = 0; j < _ny; ++j)
						At(_u1, i + _ng, j + _ng) = At(_u, i + _ng, j + _ng) + At(_rhs, i + _ng, j + _ng) * dt;

				ApplyObstacle(_u1, _t + dt);
				FillGhosts(_u1);
				ComputeRhs(_u1, _rhs, scheme);
				for (std::size_t i = 0; i < _nx; ++i)
					for (std::size_t j = 0; j < _ny; ++j)
						At(_u, i + _ng, j + _ng) = At(_u, i + _ng, j + _ng) * RealT { 0.5 } + (At(_u1, i + _ng, j + _ng) + At(_rhs, i + _ng, j + _ng) * dt) * RealT { 0.5 };
			}
			else
			{
				// SSP-RK3
				ApplyObstacle(_u, _t);
				FillGhosts(_u);
				ComputeRhs(_u, _rhs, scheme);
				for (std::size_t i = 0; i < _nx; ++i)
					for (std::size_t j = 0; j < _ny; ++j)
						At(_u1, i + _ng, j + _ng) = At(_u, i + _ng, j + _ng) + At(_rhs, i + _ng, j + _ng) * dt;

				ApplyObstacle(_u1, _t + dt);
				FillGhosts(_u1);
				ComputeRhs(_u1, _rhs, scheme);
				for (std::size_t i = 0; i < _nx; ++i)
					for (std::size_t j = 0; j < _ny; ++j)
						At(_u2, i + _ng, j + _ng) = At(_u, i + _ng, j + _ng) * RealT { 0.75 } + (At(_u1, i + _ng, j + _ng) + At(_rhs, i + _ng, j + _ng) * dt) * RealT { 0.25 };

				ApplyObstacle(_u2, _t + RealT { 0.5 } * dt);
				FillGhosts(_u2);
				ComputeRhs(_u2, _rhs, scheme);
				for (std::size_t i = 0; i < _nx; ++i)
					for (std::size_t j = 0; j < _ny; ++j)
						At(_u, i + _ng, j + _ng) = At(_u, i + _ng, j + _ng) * (RealT { 1 } / RealT { 3 }) + (At(_u2, i + _ng, j + _ng) + At(_rhs, i + _ng, j + _ng) * dt) * (RealT { 2 } / RealT { 3 });
			}
			_t += dt;
			++_steps;
			ApplyObstacle(_u, _t);
		}

		[[nodiscard]] RealT ComputeDt(const RealT tEnd, const RealT cfl, const Euler2DScheme scheme) const noexcept
		{
			RealT maxWaveX = RealT { 1e-6 };
			RealT maxWaveY = RealT { 1e-6 };
			for (std::size_t i = 0; i < _nx; ++i)
			{
				for (std::size_t j = 0; j < _ny; ++j)
				{
					const auto w = detail::euler2d::ToPrimitive(At(_u, i + _ng, j + _ng), _gamma);
					const RealT c = detail::euler2d::SoundSpeed(w, _gamma);
					maxWaveX = std::max(maxWaveX, std::abs(w.u) + c);
					maxWaveY = std::max(maxWaveY, std::abs(w.v) + c);
				}
			}
			RealT effCfl = cfl;
			if (scheme == Euler2DScheme::Weno9Hllc)
				effCfl = std::min(effCfl, RealT { 0.25 });
			else if (_obstacle.shape != ObstacleShape2D::None && (scheme == Euler2DScheme::Weno5Hllc || scheme == Euler2DScheme::Eno5Hllc))
				effCfl = std::min(effCfl, RealT { 0.30 });
			RealT dt = effCfl / (maxWaveX / _dx + maxWaveY / _dy);
			if (_periodic && scheme == Euler2DScheme::Weno5Hllc)
				dt = std::min(dt, RealT { 0.35 } * std::pow(std::min(_dx, _dy), RealT { 5.0 / 3.0 }));
			if (_t + dt > tEnd)
				dt = tEnd - _t;
			return dt;
		}

		[[nodiscard]] Euler2DSolution<RealT> ExtractSolution() const
		{
			Euler2DSolution<RealT> sol;
			sol.rho = la::host::Matrix<RealT>(_ny, _nx);
			sol.u = la::host::Matrix<RealT>(_ny, _nx);
			sol.v = la::host::Matrix<RealT>(_ny, _nx);
			sol.p = la::host::Matrix<RealT>(_ny, _nx);
			const RealT cx = _obstacle.CenterX(_t);
			const RealT cy = _obstacle.CenterY(_t);
			for (std::size_t i = 0; i < _nx; ++i)
			{
				const RealT x = _xMin + (static_cast<RealT>(i) + RealT { 0.5 }) * _dx;
				for (std::size_t j = 0; j < _ny; ++j)
				{
					const RealT y = _yMin + (static_cast<RealT>(j) + RealT { 0.5 }) * _dy;
					RealT phi = RealT { 1 }, onx = 0, ony = 0;
					if (_obstacle.shape != ObstacleShape2D::None)
						ObstacleDistanceAndNormal(x, y, cx, cy, phi, onx, ony);
					if (phi <= RealT { 0 })
					{
						sol.rho(j, i) = RealT { 0 };
						sol.u(j, i) = RealT { 0 };
						sol.v(j, i) = RealT { 0 };
						sol.p(j, i) = RealT { 0 };
					}
					else
					{
						const auto w = detail::euler2d::ToPrimitive(At(_u, i + _ng, j + _ng), _gamma);
						sol.rho(j, i) = w.rho;
						sol.u(j, i) = w.u;
						sol.v(j, i) = w.v;
						sol.p(j, i) = w.p;
					}
				}
			}
			sol.dx = _dx;
			sol.dy = _dy;
			sol.t = _t;
			sol.steps = _steps;
			return sol;
		}

		[[nodiscard]] RealT Time() const noexcept { return _t; }
		[[nodiscard]] std::size_t Steps() const noexcept { return _steps; }

	private:
		static constexpr std::size_t _ng = 5;
		RealT _xMin;
		RealT _xMax;
		RealT _yMin;
		RealT _yMax;
		std::size_t _nx;
		std::size_t _ny;
		RealT _gamma;
		bool _periodic;
		RealT _dx;
		RealT _dy;
		std::size_t _stride;
		std::vector<EulerState2D<RealT>> _u;
		std::vector<EulerState2D<RealT>> _u1;
		std::vector<EulerState2D<RealT>> _u2;
		std::vector<EulerState2D<RealT>> _rhs;
		std::vector<EulerState2D<RealT>> _fx;
		std::vector<EulerState2D<RealT>> _fy;
		Obstacle2D<RealT> _obstacle {};
		RealT _t = 0;
		RealT _cachedDt = 0;
		std::size_t _steps = 0;

		void ObstacleDistanceAndNormal(const RealT x, const RealT y, const RealT cx, const RealT cy,
									   RealT& phi, RealT& onx, RealT& ony) const noexcept
		{
			const RealT dxC = x - cx;
			const RealT dyC = y - cy;
			if (_obstacle.shape == ObstacleShape2D::Circle)
			{
				const RealT dist = std::hypot(dxC, dyC);
				phi = dist - _obstacle.radius;
				if (dist > RealT { 1e-12 })
				{
					onx = dxC / dist;
					ony = dyC / dist;
				}
				else
				{
					onx = RealT { 1 };
					ony = RealT { 0 };
				}
				return;
			}
			const RealT ax = std::abs(dxC) - _obstacle.radius;
			const RealT ay = std::abs(dyC) - _obstacle.radius;
			if (ax <= RealT { 0 } && ay <= RealT { 0 })
			{
				if (ax > ay)
				{
					phi = ax;
					onx = (dxC >= RealT { 0 }) ? RealT { 1 } : RealT { -1 };
					ony = RealT { 0 };
				}
				else
				{
					phi = ay;
					onx = RealT { 0 };
					ony = (dyC >= RealT { 0 }) ? RealT { 1 } : RealT { -1 };
				}
				return;
			}
			const RealT px = std::max(ax, RealT { 0 });
			const RealT py = std::max(ay, RealT { 0 });
			phi = std::hypot(px, py);
			if (phi > RealT { 1e-12 })
			{
				onx = (px > RealT { 0 }) ? ((dxC >= RealT { 0 }) ? (px / phi) : (-px / phi)) : RealT { 0 };
				ony = (py > RealT { 0 }) ? ((dyC >= RealT { 0 }) ? (py / phi) : (-py / phi)) : RealT { 0 };
			}
			else
			{
				onx = RealT { 1 };
				ony = RealT { 0 };
			}
		}

		[[nodiscard]] bool SampleFluidBilinear(const std::vector<EulerState2D<RealT>>& u, const RealT cx, const RealT cy,
												const RealT xm, const RealT ym, Primitive2D<RealT>& out) const noexcept
		{
			const RealT fi = std::clamp((xm - _xMin) / _dx - RealT { 0.5 }, RealT { 0 }, static_cast<RealT>(_nx - 1));
			const RealT fj = std::clamp((ym - _yMin) / _dy - RealT { 0.5 }, RealT { 0 }, static_cast<RealT>(_ny - 1));
			const std::size_t i0 = static_cast<std::size_t>(std::floor(fi));
			const std::size_t j0 = static_cast<std::size_t>(std::floor(fj));
			const std::size_t i1 = std::min(i0 + 1, _nx - 1);
			const std::size_t j1 = std::min(j0 + 1, _ny - 1);
			const RealT tx = fi - static_cast<RealT>(i0);
			const RealT ty = fj - static_cast<RealT>(j0);
			const std::size_t ii[4] = { i0, i1, i0, i1 };
			const std::size_t jj[4] = { j0, j0, j1, j1 };
			const RealT ww[4] = { (RealT { 1 } - tx) * (RealT { 1 } - ty), tx * (RealT { 1 } - ty), (RealT { 1 } - tx) * ty, tx * ty };

			RealT wSum = 0;
			RealT rSum = 0, uSum = 0, vSum = 0, pSum = 0;
			for (int k = 0; k < 4; ++k)
			{
				const RealT xn = _xMin + (static_cast<RealT>(ii[k]) + RealT { 0.5 }) * _dx;
				const RealT yn = _yMin + (static_cast<RealT>(jj[k]) + RealT { 0.5 }) * _dy;
				RealT phiN = 0, nxN = 0, nyN = 0;
				ObstacleDistanceAndNormal(xn, yn, cx, cy, phiN, nxN, nyN);
				if (phiN <= RealT { 0 })
					continue;
				const RealT w = ww[k] + RealT { 1e-6 };
				const auto wn = detail::euler2d::ToPrimitive(At(u, ii[k] + _ng, jj[k] + _ng), _gamma);
				wSum += w;
				rSum += w * wn.rho;
				uSum += w * wn.u;
				vSum += w * wn.v;
				pSum += w * wn.p;
			}
			if (wSum <= RealT { 0 })
				return false;
			out = { rSum / wSum, uSum / wSum, vSum / wSum, pSum / wSum };
			return true;
		}

		void ApplyObstacle(std::vector<EulerState2D<RealT>>& u, const RealT tStage)
		{
			if (_obstacle.shape == ObstacleShape2D::None)
				return;
			const RealT cx = _obstacle.CenterX(tStage);
			const RealT cy = _obstacle.CenterY(tStage);
			const RealT hMin = std::min(_dx, _dy);
			const RealT hMax = std::max(_dx, _dy);
			for (std::size_t i = 0; i < _nx; ++i)
			{
				const RealT x = _xMin + (static_cast<RealT>(i) + RealT { 0.5 }) * _dx;
				for (std::size_t j = 0; j < _ny; ++j)
				{
					const RealT y = _yMin + (static_cast<RealT>(j) + RealT { 0.5 }) * _dy;
					RealT phi = 0, onx = 0, ony = 0;
					ObstacleDistanceAndNormal(x, y, cx, cy, phi, onx, ony);
					if (phi > RealT { 0 })
						continue;
					const RealT d = -phi;
					if (d > RealT { 6 } * hMax)
					{
						At(u, i + _ng, j + _ng) = detail::euler2d::ToConservative(Primitive2D<RealT> { RealT { 1.4 }, _obstacle.vx, _obstacle.vy, RealT { 1.0 } }, _gamma);
						continue;
					}
					Primitive2D<RealT> m {};
					const RealT sampleDist = std::max(RealT { 2 } * d, RealT { 0.75 } * hMin);
					bool ok = SampleFluidBilinear(u, cx, cy, x + sampleDist * onx, y + sampleDist * ony, m);
					if (!ok)
					{
						const RealT fallbackDist = d + RealT { 0.75 } * hMin;
						ok = SampleFluidBilinear(u, cx, cy, x + fallbackDist * onx, y + fallbackDist * ony, m);
					}
					if (ok)
					{
						const RealT unRel = (m.u - _obstacle.vx) * onx + (m.v - _obstacle.vy) * ony;
						const RealT refl = (unRel <= RealT { 0 }) ? RealT { 2 } : RealT { 1 };
						const RealT uG = m.u - refl * unRel * onx;
						const RealT vG = m.v - refl * unRel * ony;
						At(u, i + _ng, j + _ng) = detail::euler2d::ToConservative(Primitive2D<RealT> { m.rho, uG, vG, m.p }, _gamma);
					}
				}
			}
		}

		[[nodiscard]] EulerState2D<RealT>& At(std::vector<EulerState2D<RealT>>& buf, const std::size_t i, const std::size_t j) noexcept
		{
			return buf[i * _stride + j];
		}

		[[nodiscard]] const EulerState2D<RealT>& At(const std::vector<EulerState2D<RealT>>& buf, const std::size_t i, const std::size_t j) const noexcept
		{
			return buf[i * _stride + j];
		}

		void FillGhosts(std::vector<EulerState2D<RealT>>& u) noexcept
		{
			for (std::size_t i = _ng; i < _nx + _ng; ++i)
			{
				for (std::size_t g = 0; g < _ng; ++g)
				{
					if (_periodic)
					{
						At(u, i, g) = At(u, i, _ny + g);
						At(u, i, _ng + _ny + g) = At(u, i, _ng + g);
					}
					else
					{
						At(u, i, g) = At(u, i, _ng);
						At(u, i, _ng + _ny + g) = At(u, i, _ng + _ny - 1);
					}
				}
			}
			for (std::size_t g = 0; g < _ng; ++g)
			{
				for (std::size_t j = 0; j < _stride; ++j)
				{
					if (_periodic)
					{
						At(u, g, j) = At(u, _nx + g, j);
						At(u, _ng + _nx + g, j) = At(u, _ng + g, j);
					}
					else
					{
						At(u, g, j) = At(u, _ng, j);
						At(u, _ng + _nx + g, j) = At(u, _ng + _nx - 1, j);
					}
				}
			}
		}

		void ComputeRhs(const std::vector<EulerState2D<RealT>>& u, std::vector<EulerState2D<RealT>>& rhs, const Euler2DScheme scheme) noexcept
		{
			// X-fluxes
			for (std::size_t i = 0; i <= _nx; ++i)
			{
				const std::size_t idxL = _ng + i - 1;
				const std::size_t idxR = _ng + i;
				for (std::size_t j = 0; j < _ny; ++j)
				{
					const std::size_t jIdx = _ng + j;
					EulerState2D<RealT> uL;
					EulerState2D<RealT> uR;
					if (scheme == Euler2DScheme::MusclHllc)
					{
						const auto sL = detail::euler2d::MinmodState(At(u, idxL, jIdx) - At(u, idxL - 1, jIdx), At(u, idxL + 1, jIdx) - At(u, idxL, jIdx));
						const auto sR = detail::euler2d::MinmodState(At(u, idxR, jIdx) - At(u, idxR - 1, jIdx), At(u, idxR + 1, jIdx) - At(u, idxR, jIdx));
						uL = At(u, idxL, jIdx) + sL * RealT { 0.5 };
						uR = At(u, idxR, jIdx) - sR * RealT { 0.5 };
					}
					else if (scheme == Euler2DScheme::Eno3Hllc)
					{
						uL = detail::euler2d::Eno3State(At(u, idxL - 2, jIdx), At(u, idxL - 1, jIdx), At(u, idxL, jIdx), At(u, idxR, jIdx), At(u, idxR + 1, jIdx));
						uR = detail::euler2d::Eno3State(At(u, idxR + 2, jIdx), At(u, idxR + 1, jIdx), At(u, idxR, jIdx), At(u, idxL, jIdx), At(u, idxL - 1, jIdx));
					}
					else if (scheme == Euler2DScheme::Eno5Hllc)
					{
						uL = detail::euler2d::Eno5State<RealT>({ At(u, idxL - 4, jIdx), At(u, idxL - 3, jIdx), At(u, idxL - 2, jIdx), At(u, idxL - 1, jIdx), At(u, idxL, jIdx), At(u, idxR, jIdx), At(u, idxR + 1, jIdx), At(u, idxR + 2, jIdx), At(u, idxR + 3, jIdx) });
						uR = detail::euler2d::Eno5State<RealT>({ At(u, idxR + 4, jIdx), At(u, idxR + 3, jIdx), At(u, idxR + 2, jIdx), At(u, idxR + 1, jIdx), At(u, idxR, jIdx), At(u, idxL, jIdx), At(u, idxL - 1, jIdx), At(u, idxL - 2, jIdx), At(u, idxL - 3, jIdx) });
					}
					else if (scheme == Euler2DScheme::Weno3Hllc || scheme == Euler2DScheme::Weno5Hllc || scheme == Euler2DScheme::Weno9Hllc)
					{
						const std::size_t half = (scheme == Euler2DScheme::Weno3Hllc) ? 2 : ((scheme == Euler2DScheme::Weno5Hllc) ? 3 : 5);
						const std::size_t width = 2 * half;
						std::array<EulerState2D<RealT>, 10> fPlus {};
						std::array<EulerState2D<RealT>, 10> fMinus {};
						RealT alpha = RealT { 1e-6 };
						for (std::size_t s = 0; s < width; ++s)
						{
							const auto& us = At(u, idxL + s - (half - 1), jIdx);
							const auto ws = detail::euler2d::ToPrimitive(us, _gamma);
							alpha = std::max(alpha, std::abs(ws.u) + detail::euler2d::SoundSpeed(ws, _gamma));
						}
						for (std::size_t s = 0; s < width; ++s)
						{
							const auto& us = At(u, idxL + s - (half - 1), jIdx);
							const auto fx = detail::euler2d::FluxX(us, _gamma);
							fPlus[s] = (fx + us * alpha) * RealT { 0.5 };
							fMinus[s] = (fx - us * alpha) * RealT { 0.5 };
						}
						if (scheme == Euler2DScheme::Weno3Hllc)
							_fx[i * _ny + j] = detail::euler2d::Weno3State(fPlus[0], fPlus[1], fPlus[2]) + detail::euler2d::Weno3State(fMinus[3], fMinus[2], fMinus[1]);
						else if (scheme == Euler2DScheme::Weno5Hllc)
							_fx[i * _ny + j] = detail::euler2d::Weno5State(fPlus[0], fPlus[1], fPlus[2], fPlus[3], fPlus[4]) + detail::euler2d::Weno5State(fMinus[5], fMinus[4], fMinus[3], fMinus[2], fMinus[1]);
						else
							_fx[i * _ny + j] = detail::euler2d::Weno9State<RealT>({ fPlus[0], fPlus[1], fPlus[2], fPlus[3], fPlus[4], fPlus[5], fPlus[6], fPlus[7], fPlus[8] }) + detail::euler2d::Weno9State<RealT>({ fMinus[9], fMinus[8], fMinus[7], fMinus[6], fMinus[5], fMinus[4], fMinus[3], fMinus[2], fMinus[1] });
						continue;
					}
					else
					{
						uL = At(u, idxL, jIdx);
						uR = At(u, idxR, jIdx);
					}
					_fx[i * _ny + j] = detail::euler2d::HllcFluxAxis(uL, uR, _gamma, scheme, true);
				}
			}

			// Y-fluxes
			for (std::size_t i = 0; i < _nx; ++i)
			{
				const std::size_t iIdx = _ng + i;
				for (std::size_t j = 0; j <= _ny; ++j)
				{
					const std::size_t jdxL = _ng + j - 1;
					const std::size_t jdxR = _ng + j;
					EulerState2D<RealT> uL;
					EulerState2D<RealT> uR;
					if (scheme == Euler2DScheme::MusclHllc)
					{
						const auto sL = detail::euler2d::MinmodState(At(u, iIdx, jdxL) - At(u, iIdx, jdxL - 1), At(u, iIdx, jdxL + 1) - At(u, iIdx, jdxL));
						const auto sR = detail::euler2d::MinmodState(At(u, iIdx, jdxR) - At(u, iIdx, jdxR - 1), At(u, iIdx, jdxR + 1) - At(u, iIdx, jdxR));
						uL = At(u, iIdx, jdxL) + sL * RealT { 0.5 };
						uR = At(u, iIdx, jdxR) - sR * RealT { 0.5 };
					}
					else if (scheme == Euler2DScheme::Eno3Hllc)
					{
						uL = detail::euler2d::Eno3State(At(u, iIdx, jdxL - 2), At(u, iIdx, jdxL - 1), At(u, iIdx, jdxL), At(u, iIdx, jdxR), At(u, iIdx, jdxR + 1));
						uR = detail::euler2d::Eno3State(At(u, iIdx, jdxR + 2), At(u, iIdx, jdxR + 1), At(u, iIdx, jdxR), At(u, iIdx, jdxL), At(u, iIdx, jdxL - 1));
					}
					else if (scheme == Euler2DScheme::Eno5Hllc)
					{
						uL = detail::euler2d::Eno5State<RealT>({ At(u, iIdx, jdxL - 4), At(u, iIdx, jdxL - 3), At(u, iIdx, jdxL - 2), At(u, iIdx, jdxL - 1), At(u, iIdx, jdxL), At(u, iIdx, jdxR), At(u, iIdx, jdxR + 1), At(u, iIdx, jdxR + 2), At(u, iIdx, jdxR + 3) });
						uR = detail::euler2d::Eno5State<RealT>({ At(u, iIdx, jdxR + 4), At(u, iIdx, jdxR + 3), At(u, iIdx, jdxR + 2), At(u, iIdx, jdxR + 1), At(u, iIdx, jdxR), At(u, iIdx, jdxL), At(u, iIdx, jdxL - 1), At(u, iIdx, jdxL - 2), At(u, iIdx, jdxL - 3) });
					}
					else if (scheme == Euler2DScheme::Weno3Hllc || scheme == Euler2DScheme::Weno5Hllc || scheme == Euler2DScheme::Weno9Hllc)
					{
						const std::size_t half = (scheme == Euler2DScheme::Weno3Hllc) ? 2 : ((scheme == Euler2DScheme::Weno5Hllc) ? 3 : 5);
						const std::size_t width = 2 * half;
						std::array<EulerState2D<RealT>, 10> gPlus {};
						std::array<EulerState2D<RealT>, 10> gMinus {};
						RealT alpha = RealT { 1e-6 };
						for (std::size_t s = 0; s < width; ++s)
						{
							const auto& us = At(u, iIdx, jdxL + s - (half - 1));
							const auto ws = detail::euler2d::ToPrimitive(us, _gamma);
							alpha = std::max(alpha, std::abs(ws.v) + detail::euler2d::SoundSpeed(ws, _gamma));
						}
						for (std::size_t s = 0; s < width; ++s)
						{
							const auto& us = At(u, iIdx, jdxL + s - (half - 1));
							const auto fy = detail::euler2d::FluxY(us, _gamma);
							gPlus[s] = (fy + us * alpha) * RealT { 0.5 };
							gMinus[s] = (fy - us * alpha) * RealT { 0.5 };
						}
						if (scheme == Euler2DScheme::Weno3Hllc)
							_fy[i * (_ny + 1) + j] = detail::euler2d::Weno3State(gPlus[0], gPlus[1], gPlus[2]) + detail::euler2d::Weno3State(gMinus[3], gMinus[2], gMinus[1]);
						else if (scheme == Euler2DScheme::Weno5Hllc)
							_fy[i * (_ny + 1) + j] = detail::euler2d::Weno5State(gPlus[0], gPlus[1], gPlus[2], gPlus[3], gPlus[4]) + detail::euler2d::Weno5State(gMinus[5], gMinus[4], gMinus[3], gMinus[2], gMinus[1]);
						else
							_fy[i * (_ny + 1) + j] = detail::euler2d::Weno9State<RealT>({ gPlus[0], gPlus[1], gPlus[2], gPlus[3], gPlus[4], gPlus[5], gPlus[6], gPlus[7], gPlus[8] }) + detail::euler2d::Weno9State<RealT>({ gMinus[9], gMinus[8], gMinus[7], gMinus[6], gMinus[5], gMinus[4], gMinus[3], gMinus[2], gMinus[1] });
						continue;
					}
					else
					{
						uL = At(u, iIdx, jdxL);
						uR = At(u, iIdx, jdxR);
					}
					_fy[i * (_ny + 1) + j] = detail::euler2d::HllcFluxAxis(uL, uR, _gamma, scheme, false);
				}
			}

			const RealT invDx = RealT { 1 } / _dx;
			const RealT invDy = RealT { 1 } / _dy;
			for (std::size_t i = 0; i < _nx; ++i)
			{
				for (std::size_t j = 0; j < _ny; ++j)
				{
					const auto fxDiff = (_fx[i * _ny + j] - _fx[(i + 1) * _ny + j]) * invDx;
					const auto fyDiff = (_fy[i * (_ny + 1) + j] - _fy[i * (_ny + 1) + j + 1]) * invDy;
					At(rhs, i + _ng, j + _ng) = fxDiff + fyDiff;
				}
			}
		}
	};

	template<std::floating_point RealT>
	[[nodiscard]] inline Primitive2D<RealT> Riemann2DInitialCondition(const RealT x, const RealT y, const Riemann2DConfig cfg) noexcept
	{
		if (cfg == Riemann2DConfig::Config3FourShocks)
		{
			// Lax & Liu (1998) Configuration 3 on [0, 1]^2, junction at (0.8, 0.8), t_end = 0.8
			constexpr RealT x0 = RealT { 0.8 };
			constexpr RealT y0 = RealT { 0.8 };
			if (x >= x0 && y >= y0)
				return { RealT { 1.5 }, RealT { 0.0 }, RealT { 0.0 }, RealT { 1.5 } };
			if (x < x0 && y >= y0)
				return { RealT { 0.5323 }, RealT { 1.206 }, RealT { 0.0 }, RealT { 0.3 } };
			if (x < x0 && y < y0)
				return { RealT { 0.138 }, RealT { 1.206 }, RealT { 1.206 }, RealT { 0.029 } };
			return { RealT { 0.5323 }, RealT { 0.0 }, RealT { 1.206 }, RealT { 0.3 } };
		}

		if (cfg == Riemann2DConfig::Config12ShocksAndContacts)
		{
			// Lax & Liu (1998) Configuration 12 on [0, 1]^2, junction at (0.5, 0.5), t_end = 0.25
			constexpr RealT x0 = RealT { 0.5 };
			constexpr RealT y0 = RealT { 0.5 };
			if (x >= x0 && y >= y0)
				return { RealT { 0.5313 }, RealT { 0.0 }, RealT { 0.0 }, RealT { 0.4 } };
			if (x < x0 && y >= y0)
				return { RealT { 1.0 }, RealT { 0.7276 }, RealT { 0.0 }, RealT { 1.0 } };
			if (x < x0 && y < y0)
				return { RealT { 0.8 }, RealT { 0.0 }, RealT { 0.0 }, RealT { 1.0 } };
			return { RealT { 1.0 }, RealT { 0.0 }, RealT { 0.7276 }, RealT { 1.0 } };
		}

		if (cfg == Riemann2DConfig::HoledDomainShock)
		{
			// Planar Mach 2.0 shock at x = 0.15 propagating into quiescent gamma=1.4 gas (c0 = 1.0)
			if (x < static_cast<RealT>(0.15))
				return { static_cast<RealT>(11.2 / 3.0), static_cast<RealT>(1.25), static_cast<RealT>(0.0), static_cast<RealT>(4.5) };
			return { static_cast<RealT>(1.4), static_cast<RealT>(0.0), static_cast<RealT>(0.0), static_cast<RealT>(1.0) };
		}

		// MovingCavitySubsonic / MovingCavitySupersonic: initially quiescent uniform gas (c0 = 1.0)
		return { static_cast<RealT>(1.4), static_cast<RealT>(0.0), static_cast<RealT>(0.0), static_cast<RealT>(1.0) };
	}

	template<std::floating_point RealT>
	[[nodiscard]] inline Primitive2D<RealT> ExactIsentropicVortex2D(const RealT x, const RealT y, const RealT t, const RealT gamma = RealT { 1.4 }) noexcept
	{
		// Shu's 2D isentropic vortex on periodic [0, 10]^2 translating with (u0, v0) = (1, 1)
		constexpr RealT L = RealT { 10.0 };
		constexpr RealT beta = RealT { 5.0 };
		const RealT xc = RealT { 5.0 } + t;
		const RealT yc = RealT { 5.0 } + t;
		auto wrap = [](RealT d) noexcept
		{
			d = std::fmod(d, L);
			if (d > L * RealT { 0.5 })
				d -= L;
			if (d < -L * RealT { 0.5 })
				d += L;
			return d;
		};
		const RealT dx = wrap(x - xc);
		const RealT dy = wrap(y - yc);
		const RealT r2 = dx * dx + dy * dy;
		const RealT expTerm = std::exp(RealT { 0.5 } * (RealT { 1 } - r2));
		const RealT factor = beta / (RealT { 2 } * std::numbers::pi_v<RealT>);

		const RealT u = RealT { 1 } - factor * expTerm * dy;
		const RealT v = RealT { 1 } + factor * expTerm * dx;
		const RealT temp = RealT { 1 } - ((gamma - RealT { 1 }) * beta * beta / (RealT { 8 } * gamma * std::numbers::pi_v<RealT> * std::numbers::pi_v<RealT>)) * std::exp(RealT { 1 } - r2);
		const RealT rho = std::pow(temp, RealT { 1 } / (gamma - RealT { 1 }));
		const RealT p = std::pow(temp, gamma / (gamma - RealT { 1 }));
		return { rho, u, v, p };
	}

#ifdef SOCL_USE_CUDA
	template<std::floating_point RealT = double>
	class Euler2DSimulationDevice
	{
	public:
		Euler2DSimulationDevice(const RealT xMin, const RealT xMax, const RealT yMin, const RealT yMax,
								const std::size_t nx, const std::size_t ny, const RealT gamma, const bool periodic)
			: _xMin(xMin), _xMax(xMax), _yMin(yMin), _yMax(yMax), _nx(nx), _ny(ny), _gamma(gamma), _periodic(periodic),
			  _dx((xMax - xMin) / static_cast<RealT>(nx)), _dy((yMax - yMin) / static_cast<RealT>(ny)),
			  _stride(ny + 2 * _ng), _total((nx + 2 * _ng) * _stride),
			  _rho(_total), _momX(_total), _momY(_total), _energy(_total),
			  _rho1(_total), _momX1(_total), _momY1(_total), _energy1(_total),
			  _rho2(_total), _momX2(_total), _momY2(_total), _energy2(_total),
			  _rhsRho(_total), _rhsMomX(_total), _rhsMomY(_total), _rhsEnergy(_total),
			  _fxR((nx + 1) * ny), _fxMx((nx + 1) * ny), _fxMy((nx + 1) * ny), _fxE((nx + 1) * ny),
			  _fyR(nx * (ny + 1)), _fyMx(nx * (ny + 1)), _fyMy(nx * (ny + 1)), _fyE(nx * (ny + 1)),
			  _waveSpeeds(nx * ny), _rhoVis(ny, nx), _uVis(ny, nx), _vVis(ny, nx)
		{
		}

		void SetObstacle(const Obstacle2D<RealT>& obstacle) noexcept
		{
			_obstacle = obstacle;
		}

		template<typename InitFn>
		void Initialize(InitFn&& initPrim)
		{
			std::vector<RealT> hR(_total), hMx(_total), hMy(_total), hE(_total);
			for (std::size_t i = 0; i < _nx; ++i)
			{
				const RealT x = _xMin + (static_cast<RealT>(i) + RealT { 0.5 }) * _dx;
				for (std::size_t j = 0; j < _ny; ++j)
				{
					const RealT y = _yMin + (static_cast<RealT>(j) + RealT { 0.5 }) * _dy;
					const auto u = detail::euler2d::ToConservative(initPrim(x, y), _gamma);
					const std::size_t idx = (i + _ng) * _stride + (j + _ng);
					hR[idx] = u.rho;
					hMx[idx] = u.momX;
					hMy[idx] = u.momY;
					hE[idx] = u.energy;
				}
			}
			LA_CUDA_CHECK(la::routines::cuda::Copy(_rho.Data(), hR.data(), _total));
			LA_CUDA_CHECK(la::routines::cuda::Copy(_momX.Data(), hMx.data(), _total));
			LA_CUDA_CHECK(la::routines::cuda::Copy(_momY.Data(), hMy.data(), _total));
			LA_CUDA_CHECK(la::routines::cuda::Copy(_energy.Data(), hE.data(), _total));
			_t = 0;
			_steps = 0;
			ApplyObstacle(_rho, _momX, _momY, _energy, RealT { 0 });
			socl::device::kernel::CopyInteriorToColMajorMatrix2D(_rho.Data(), _rhoVis.Data(), _nx, _ny, _ng, _stride, _rhoVis.LeadingDimension());
			MaskObstacleVis(false);
		}

		void ExtractVelocity() noexcept
		{
			socl::device::kernel::CopyInteriorVelocityToColMajorMatrices2D(_rho.Data(), _momX.Data(), _momY.Data(), _uVis.Data(), _vVis.Data(), _nx, _ny, _ng, _stride, _uVis.LeadingDimension());
			MaskObstacleVis(true);
		}

		RealT AdvanceUntil(const RealT tEnd, const RealT cfl, const Euler2DScheme scheme, const bool extractVelocity = true)
		{
			while (_t < tEnd)
			{
				if (_obstacle.shape != ObstacleShape2D::None || _steps % 10 == 0 || _cachedDt <= RealT { 0 })
					_cachedDt = ComputeDt(tEnd, cfl * static_cast<RealT>(0.9), scheme);
				RealT dt = _cachedDt;
				const bool finalStep = (_t + dt >= tEnd);
				if (finalStep)
					dt = tEnd - _t;
				Step(dt, scheme);
				if (finalStep)
					_t = tEnd;
			}
			socl::device::kernel::CopyInteriorToColMajorMatrix2D(_rho.Data(), _rhoVis.Data(), _nx, _ny, _ng, _stride, _rhoVis.LeadingDimension());
			if (extractVelocity)
				socl::device::kernel::CopyInteriorVelocityToColMajorMatrices2D(_rho.Data(), _momX.Data(), _momY.Data(), _uVis.Data(), _vVis.Data(), _nx, _ny, _ng, _stride, _uVis.LeadingDimension());
			MaskObstacleVis(extractVelocity);
			return _t;
		}

		void Step(const RealT dt, const Euler2DScheme scheme)
		{
			const auto sc = static_cast<std::uint8_t>(scheme);
			auto fillAndRhs = [&](la::device::Vector<RealT>& r, la::device::Vector<RealT>& mx, la::device::Vector<RealT>& my, la::device::Vector<RealT>& e, const RealT tStage)
			{
				ApplyObstacle(r, mx, my, e, tStage);
				socl::device::kernel::FillGhosts2D(r.Data(), mx.Data(), my.Data(), e.Data(), _nx, _ny, _ng, _stride, _periodic);
				socl::device::kernel::ComputeRhs2D(r.Data(), mx.Data(), my.Data(), e.Data(),
												   _rhsRho.Data(), _rhsMomX.Data(), _rhsMomY.Data(), _rhsEnergy.Data(),
												   _fxR.Data(), _fxMx.Data(), _fxMy.Data(), _fxE.Data(),
												   _fyR.Data(), _fyMx.Data(), _fyMy.Data(), _fyE.Data(),
												   _nx, _ny, _ng, _stride, _dx, _dy, _gamma, sc);
			};
			auto combine = [&](const auto& r0, const auto& mx0, const auto& my0, const auto& e0,
							   const auto& r1, const auto& mx1, const auto& my1, const auto& e1,
							   auto& rO, auto& mxO, auto& myO, auto& eO, const RealT a, const RealT b)
			{
				socl::device::kernel::CombineStage2D(r0.Data(), mx0.Data(), my0.Data(), e0.Data(),
													 r1.Data(), mx1.Data(), my1.Data(), e1.Data(),
													 _rhsRho.Data(), _rhsMomX.Data(), _rhsMomY.Data(), _rhsEnergy.Data(),
													 rO.Data(), mxO.Data(), myO.Data(), eO.Data(),
													 a, b, dt, _nx, _ny, _ng, _stride);
			};

			if (scheme == Euler2DScheme::Rusanov || scheme == Euler2DScheme::Hll || scheme == Euler2DScheme::Hllc)
			{
				fillAndRhs(_rho, _momX, _momY, _energy, _t);
				combine(_rho, _momX, _momY, _energy, _rho, _momX, _momY, _energy, _rho, _momX, _momY, _energy, RealT { 0 }, RealT { 1 });
			}
			else if (scheme == Euler2DScheme::MusclHllc)
			{
				fillAndRhs(_rho, _momX, _momY, _energy, _t);
				combine(_rho, _momX, _momY, _energy, _rho, _momX, _momY, _energy, _rho1, _momX1, _momY1, _energy1, RealT { 0 }, RealT { 1 });
				fillAndRhs(_rho1, _momX1, _momY1, _energy1, _t + dt);
				combine(_rho, _momX, _momY, _energy, _rho1, _momX1, _momY1, _energy1, _rho, _momX, _momY, _energy, RealT { 0.5 }, RealT { 0.5 });
			}
			else
			{
				fillAndRhs(_rho, _momX, _momY, _energy, _t);
				combine(_rho, _momX, _momY, _energy, _rho, _momX, _momY, _energy, _rho1, _momX1, _momY1, _energy1, RealT { 0 }, RealT { 1 });
				fillAndRhs(_rho1, _momX1, _momY1, _energy1, _t + dt);
				combine(_rho, _momX, _momY, _energy, _rho1, _momX1, _momY1, _energy1, _rho2, _momX2, _momY2, _energy2, RealT { 0.75 }, RealT { 0.25 });
				fillAndRhs(_rho2, _momX2, _momY2, _energy2, _t + RealT { 0.5 } * dt);
				combine(_rho, _momX, _momY, _energy, _rho2, _momX2, _momY2, _energy2, _rho, _momX, _momY, _energy, RealT { 1 } / RealT { 3 }, RealT { 2 } / RealT { 3 });
			}
			_t += dt;
			++_steps;
			ApplyObstacle(_rho, _momX, _momY, _energy, _t);
		}

		[[nodiscard]] RealT ComputeDt(const RealT tEnd, const RealT cfl, const Euler2DScheme scheme) noexcept
		{
			socl::device::kernel::ComputeWaveSpeeds2D(_rho.Data(), _momX.Data(), _momY.Data(), _energy.Data(),
													   _waveSpeeds.Data(), _nx, _ny, _ng, _stride, RealT { 1 } / _dx, RealT { 1 } / _dy, _gamma);
			RealT maxRate = static_cast<RealT>(1e-6);
			LA_CUDA_CHECK(la::routines::cuda::Max(maxRate, _waveSpeeds.Data(), _nx * _ny));
			RealT effCfl = cfl;
			if (scheme == Euler2DScheme::Weno9Hllc)
				effCfl = std::min(effCfl, static_cast<RealT>(0.25));
			else if (_obstacle.shape != ObstacleShape2D::None && (scheme == Euler2DScheme::Weno5Hllc || scheme == Euler2DScheme::Eno5Hllc))
				effCfl = std::min(effCfl, static_cast<RealT>(0.30));
			RealT dt = effCfl / std::max(maxRate, static_cast<RealT>(1e-6));
			if (_periodic && scheme == Euler2DScheme::Weno5Hllc)
				dt = std::min(dt, static_cast<RealT>(0.35) * std::pow(std::min(_dx, _dy), static_cast<RealT>(5.0 / 3.0)));
			if (_t + dt >= tEnd)
				dt = tEnd - _t;
			return dt;
		}

		[[nodiscard]] const la::device::Matrix<RealT>& DensityMatrix() const noexcept { return _rhoVis; }
		[[nodiscard]] const la::device::Matrix<RealT>& VelocityUMatrix() const noexcept { return _uVis; }
		[[nodiscard]] const la::device::Matrix<RealT>& VelocityVMatrix() const noexcept { return _vVis; }
		[[nodiscard]] RealT Time() const noexcept { return _t; }
		[[nodiscard]] std::size_t Steps() const noexcept { return _steps; }

	private:
		static constexpr std::size_t _ng = 5;
		RealT _xMin, _xMax, _yMin, _yMax;
		std::size_t _nx, _ny;
		RealT _gamma;
		bool _periodic;
		RealT _dx, _dy;
		std::size_t _stride;
		std::size_t _total;
		la::device::Vector<RealT> _rho, _momX, _momY, _energy;
		la::device::Vector<RealT> _rho1, _momX1, _momY1, _energy1;
		la::device::Vector<RealT> _rho2, _momX2, _momY2, _energy2;
		la::device::Vector<RealT> _rhsRho, _rhsMomX, _rhsMomY, _rhsEnergy;
		la::device::Vector<RealT> _fxR, _fxMx, _fxMy, _fxE;
		la::device::Vector<RealT> _fyR, _fyMx, _fyMy, _fyE;
		la::device::Vector<RealT> _waveSpeeds;
		la::device::Matrix<RealT> _rhoVis;
		la::device::Matrix<RealT> _uVis;
		la::device::Matrix<RealT> _vVis;
		Obstacle2D<RealT> _obstacle {};
		RealT _t = 0;
		RealT _cachedDt = 0;
		std::size_t _steps = 0;

		void ApplyObstacle(la::device::Vector<RealT>& r, la::device::Vector<RealT>& mx, la::device::Vector<RealT>& my, la::device::Vector<RealT>& e, const RealT tStage) noexcept
		{
			if (_obstacle.shape == ObstacleShape2D::None)
				return;
			socl::device::kernel::ApplyObstacle2D(r.Data(), mx.Data(), my.Data(), e.Data(),
												  _nx, _ny, _ng, _stride, _xMin, _yMin, _dx, _dy, _gamma,
												  static_cast<std::uint8_t>(_obstacle.shape),
												  _obstacle.CenterX(tStage), _obstacle.CenterY(tStage),
												  _obstacle.radius, _obstacle.vx, _obstacle.vy);
		}

		void MaskObstacleVis(const bool maskVelocity) noexcept
		{
			if (_obstacle.shape == ObstacleShape2D::None)
				return;
			socl::device::kernel::MaskObstacleVis2D(_rhoVis.Data(), _uVis.Data(), _vVis.Data(), maskVelocity,
													_nx, _ny, _rhoVis.LeadingDimension(),
													_xMin, _yMin, _dx, _dy,
													static_cast<std::uint8_t>(_obstacle.shape),
													_obstacle.CenterX(_t), _obstacle.CenterY(_t), _obstacle.radius);
		}
	};
#endif
}	 // namespace socl
