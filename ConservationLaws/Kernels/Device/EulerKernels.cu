#include "EulerKernels.h"

#include "Routines/Device/Cuda/DeviceManager.cuh"

#include <PdeSolver/Kernels/Device/Eno.cuh>
#include <PdeSolver/Kernels/Device/Weno.cuh>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace socl::device::kernel
{
	namespace
	{
		template<typename RealT>
		struct State4
		{
			RealT r, mx, my, e;
		};

		template<typename RealT>
		__device__ __forceinline__ State4<RealT> Add(const State4<RealT>& a, const State4<RealT>& b) noexcept
		{
			return { a.r + b.r, a.mx + b.mx, a.my + b.my, a.e + b.e };
		}

		template<typename RealT>
		__device__ __forceinline__ State4<RealT> Sub(const State4<RealT>& a, const State4<RealT>& b) noexcept
		{
			return { a.r - b.r, a.mx - b.mx, a.my - b.my, a.e - b.e };
		}

		template<typename RealT>
		__device__ __forceinline__ State4<RealT> Scale(const State4<RealT>& a, const RealT s) noexcept
		{
			return { a.r * s, a.mx * s, a.my * s, a.e * s };
		}

		template<typename RealT>
		__device__ __forceinline__ RealT MaxVal(const RealT a, const RealT b) noexcept
		{
			return (a > b) ? a : b;
		}

		template<typename RealT>
		__device__ __forceinline__ RealT MinVal(const RealT a, const RealT b) noexcept
		{
			return (a < b) ? a : b;
		}

		template<typename RealT>
		__device__ __forceinline__ RealT VanLeerDev(const RealT a, const RealT b) noexcept
		{
			if (a * b <= RealT { 0 })
				return RealT { 0 };
			return (RealT { 2 } * a * b) / (a + b);
		}

		template<typename RealT>
		__device__ __forceinline__ RealT MinmodDev(const RealT a, const RealT b) noexcept
		{
			if (a * b <= RealT { 0 })
				return RealT { 0 };
			return (fabs(a) < fabs(b)) ? a : b;
		}

		template<typename RealT>
		__device__ __forceinline__ void Primitives(const State4<RealT>& u, const RealT gamma, RealT& rho, RealT& vx, RealT& vy, RealT& p, RealT& c) noexcept
		{
			rho = MaxVal(u.r, RealT { 1e-6 });
			vx = u.mx / rho;
			vy = u.my / rho;
			p = MaxVal((gamma - RealT { 1 }) * (u.e - RealT { 0.5 } * rho * (vx * vx + vy * vy)), RealT { 1e-6 });
			c = sqrt(gamma * p / rho);
		}

		template<typename RealT>
		__device__ __forceinline__ State4<RealT> FluxAxis(const State4<RealT>& u, const RealT gamma, const bool xAxis) noexcept
		{
			RealT rho, vx, vy, p, c;
			Primitives(u, gamma, rho, vx, vy, p, c);
			if (xAxis)
				return { u.mx, u.mx * vx + p, u.mx * vy, vx * (u.e + p) };
			return { u.my, u.my * vx, u.my * vy + p, vy * (u.e + p) };
		}

		template<typename RealT>
		__device__ __forceinline__ State4<RealT> HllcFluxDev(const State4<RealT>& ul, const State4<RealT>& ur,
															 const RealT gamma, const std::uint8_t scheme, const bool xAxis) noexcept
		{
			RealT rL, vxL, vyL, pL, cL;
			RealT rR, vxR, vyR, pR, cR;
			Primitives(ul, gamma, rL, vxL, vyL, pL, cL);
			Primitives(ur, gamma, rR, vxR, vyR, pR, cR);
			const RealT vnL = xAxis ? vxL : vyL;
			const RealT vnR = xAxis ? vxR : vyR;

			if (scheme == 0)	// Rusanov
			{
				const RealT alpha = MaxVal(fabs(vnL) + cL, fabs(vnR) + cR);
				const auto fl = FluxAxis(ul, gamma, xAxis);
				const auto fr = FluxAxis(ur, gamma, xAxis);
				return Scale(Sub(Add(fl, fr), Scale(Sub(ur, ul), alpha)), RealT { 0.5 });
			}

			const RealT sL = MinVal(vnL - cL, vnR - cR);
			const RealT sR = MaxVal(vnL + cL, vnR + cR);
			if (sL >= RealT { 0 })
				return FluxAxis(ul, gamma, xAxis);
			if (sR <= RealT { 0 })
				return FluxAxis(ur, gamma, xAxis);

			if (scheme == 1)	// HLL
			{
				const auto fl = FluxAxis(ul, gamma, xAxis);
				const auto fr = FluxAxis(ur, gamma, xAxis);
				return Scale(Add(Sub(Scale(fl, sR), Scale(fr, sL)), Scale(Sub(ur, ul), sL * sR)), RealT { 1 } / (sR - sL));
			}

			const RealT num = pR - pL + rL * vnL * (sL - vnL) - rR * vnR * (sR - vnR);
			const RealT den = rL * (sL - vnL) - rR * (sR - vnR);
			const RealT sStar = num / (fabs(den) > RealT { 1e-14 } ? den : RealT { 1e-14 });

			if (sStar >= RealT { 0 })
			{
				const RealT factor = rL * (sL - vnL) / (sL - sStar);
				const State4<RealT> uStarL {
					factor,
					xAxis ? (factor * sStar) : (factor * vxL),
					xAxis ? (factor * vyL) : (factor * sStar),
					factor * (ul.e / rL + (sStar - vnL) * (sStar + pL / (rL * (sL - vnL))))
				};
				return Add(FluxAxis(ul, gamma, xAxis), Scale(Sub(uStarL, ul), sL));
			}
			const RealT factor = rR * (sR - vnR) / (sR - sStar);
			const State4<RealT> uStarR {
				factor,
				xAxis ? (factor * sStar) : (factor * vxR),
				xAxis ? (factor * vyR) : (factor * sStar),
				factor * (ur.e / rR + (sStar - vnR) * (sStar + pR / (rR * (sR - vnR))))
			};
			return Add(FluxAxis(ur, gamma, xAxis), Scale(Sub(uStarR, ur), sR));
		}

		template<typename RealT>
		__device__ __forceinline__ State4<RealT> LoadState(const RealT* r, const RealT* mx, const RealT* my, const RealT* e, const std::size_t idx) noexcept
		{
			return { r[idx], mx[idx], my[idx], e[idx] };
		}

		template<typename RealT>
		__global__ void FillGhostsYKernel(RealT* const rho, RealT* const momX, RealT* const momY, RealT* const energy,
										  const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride, const bool periodic)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t g = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || g >= ng)
				return;
			const std::size_t col = (i + ng) * stride;
			const std::size_t srcLo = periodic ? (ny + g) : ng;
			const std::size_t srcHi = periodic ? (ng + g) : (ng + ny - 1);
			rho[col + g] = rho[col + srcLo];
			momX[col + g] = momX[col + srcLo];
			momY[col + g] = momY[col + srcLo];
			energy[col + g] = energy[col + srcLo];

			rho[col + ng + ny + g] = rho[col + srcHi];
			momX[col + ng + ny + g] = momX[col + srcHi];
			momY[col + ng + ny + g] = momY[col + srcHi];
			energy[col + ng + ny + g] = energy[col + ng + ny + g] * RealT { 0 } + energy[col + srcHi];
		}

		template<typename RealT>
		__global__ void FillGhostsXKernel(RealT* const rho, RealT* const momX, RealT* const momY, RealT* const energy,
										  const std::size_t nx, const std::size_t ng, const std::size_t stride, const bool periodic)
		{
			const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t g = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (j >= stride || g >= ng)
				return;
			const std::size_t srcLo = periodic ? (nx + g) : ng;
			const std::size_t srcHi = periodic ? (ng + g) : (ng + nx - 1);
			rho[g * stride + j] = rho[srcLo * stride + j];
			momX[g * stride + j] = momX[srcLo * stride + j];
			momY[g * stride + j] = momY[srcLo * stride + j];
			energy[g * stride + j] = energy[srcLo * stride + j];

			rho[(ng + nx + g) * stride + j] = rho[srcHi * stride + j];
			momX[(ng + nx + g) * stride + j] = momX[srcHi * stride + j];
			momY[(ng + nx + g) * stride + j] = momY[srcHi * stride + j];
			energy[(ng + nx + g) * stride + j] = energy[srcHi * stride + j];
		}

		template<typename RealT, int HalfWidth, std::uint8_t SchemeId>
		__device__ __forceinline__ State4<RealT> ComputeInterfaceFluxWeno2D(const RealT* rho, const RealT* momX, const RealT* momY, const RealT* energy,
																			const std::size_t idxL, const std::size_t step,
																			const RealT gamma, const bool xAxis) noexcept
		{
			constexpr int width = 2 * HalfWidth;
			State4<RealT> fp[width];
			State4<RealT> fm[width];
			RealT alpha = RealT { 1e-6 };
			for (int s = 0; s < width; ++s)
			{
				const auto u = LoadState(rho, momX, momY, energy, idxL + static_cast<std::ptrdiff_t>(s - (HalfWidth - 1)) * static_cast<std::ptrdiff_t>(step));
				RealT r, vx, vy, p, c;
				Primitives(u, gamma, r, vx, vy, p, c);
				const RealT vn = xAxis ? vx : vy;
				alpha = MaxVal(alpha, fabs(vn) + c);
				fm[s] = u;
				fp[s] = xAxis ? State4<RealT> { u.mx, u.mx * vx + p, u.mx * vy, vx * (u.e + p) }
							  : State4<RealT> { u.my, u.my * vx, u.my * vy + p, vy * (u.e + p) };
			}

			// Project onto local Roe characteristic eigenvectors at the interface before splitting
			const auto uL = fm[HalfWidth - 1];
			const auto uR = fm[HalfWidth];
			RealT rL, vxL, vyL, pL, cL, rR, vxR, vyR, pR, cR;
			Primitives(uL, gamma, rL, vxL, vyL, pL, cL);
			Primitives(uR, gamma, rR, vxR, vyR, pR, cR);
			const RealT sqL = sqrt(rL);
			const RealT sqR = sqrt(rR);
			const RealT invSum = RealT { 1 } / (sqL + sqR);
			const RealT uT = (sqL * vxL + sqR * vxR) * invSum;
			const RealT vT = (sqL * vyL + sqR * vyR) * invSum;
			const RealT vnT = xAxis ? uT : vT;
			const RealT vtT = xAxis ? vT : uT;
			const RealT hL = (uL.e + pL) / rL;
			const RealT hR = (uR.e + pR) / rR;
			const RealT hT = (sqL * hL + sqR * hR) * invSum;
			const RealT q2 = RealT { 0.5 } * (uT * uT + vT * vT);
			const RealT c2 = MaxVal((gamma - RealT { 1 }) * (hT - q2), RealT { 1e-12 });
			const RealT cT = sqrt(c2);
			const RealT b1 = (gamma - RealT { 1 }) / c2;
			const RealT b2 = q2 * b1;
			const RealT invC = RealT { 1 } / cT;

			for (int s = 0; s < width; ++s)
			{
				const auto u = fm[s];
				const auto f = fp[s];
				const auto fPlusS = Scale(Add(f, Scale(u, alpha)), RealT { 0.5 });
				const auto fMinusS = Scale(Sub(f, Scale(u, alpha)), RealT { 0.5 });

				auto toChar = [&](const State4<RealT>& st) noexcept -> State4<RealT>
				{
					const RealT mn = xAxis ? st.mx : st.my;
					const RealT mt = xAxis ? st.my : st.mx;
					return {
						RealT { 0.5 } * (b2 + vnT * invC) * st.r - RealT { 0.5 } * (b1 * vnT + invC) * mn - RealT { 0.5 } * b1 * vtT * mt + RealT { 0.5 } * b1 * st.e,
						(RealT { 1 } - b2) * st.r + b1 * vnT * mn + b1 * vtT * mt - b1 * st.e,
						-vtT * st.r + mt,
						RealT { 0.5 } * (b2 - vnT * invC) * st.r - RealT { 0.5 } * (b1 * vnT - invC) * mn - RealT { 0.5 } * b1 * vtT * mt + RealT { 0.5 } * b1 * st.e
					};
				};

				fp[s] = toChar(fPlusS);
				fm[s] = toChar(fMinusS);
			}

			State4<RealT> wRec {};
			if constexpr (SchemeId == 6)
			{
				wRec = {
					pde::device::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(fp[0].r, fp[1].r, fp[2].r) + pde::device::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(fm[3].r, fm[2].r, fm[1].r),
					pde::device::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(fp[0].mx, fp[1].mx, fp[2].mx) + pde::device::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(fm[3].mx, fm[2].mx, fm[1].mx),
					pde::device::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(fp[0].my, fp[1].my, fp[2].my) + pde::device::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(fm[3].my, fm[2].my, fm[1].my),
					pde::device::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(fp[0].e, fp[1].e, fp[2].e) + pde::device::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(fm[3].e, fm[2].e, fm[1].e)
				};
			}
			else if constexpr (SchemeId == 4)
			{
				wRec = {
					pde::device::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(fp[0].r, fp[1].r, fp[2].r, fp[3].r, fp[4].r) + pde::device::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(fm[5].r, fm[4].r, fm[3].r, fm[2].r, fm[1].r),
					pde::device::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(fp[0].mx, fp[1].mx, fp[2].mx, fp[3].mx, fp[4].mx) + pde::device::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(fm[5].mx, fm[4].mx, fm[3].mx, fm[2].mx, fm[1].mx),
					pde::device::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(fp[0].my, fp[1].my, fp[2].my, fp[3].my, fp[4].my) + pde::device::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(fm[5].my, fm[4].my, fm[3].my, fm[2].my, fm[1].my),
					pde::device::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(fp[0].e, fp[1].e, fp[2].e, fp[3].e, fp[4].e) + pde::device::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(fm[5].e, fm[4].e, fm[3].e, fm[2].e, fm[1].e)
				};
			}
			else if constexpr (SchemeId == 5)
			{
				wRec = {
					pde::device::kernel::Eno3Reconstruct<RealT>(fp[0].r, fp[1].r, fp[2].r, fp[3].r, fp[4].r) + pde::device::kernel::Eno3Reconstruct<RealT>(fm[5].r, fm[4].r, fm[3].r, fm[2].r, fm[1].r),
					pde::device::kernel::Eno3Reconstruct<RealT>(fp[0].mx, fp[1].mx, fp[2].mx, fp[3].mx, fp[4].mx) + pde::device::kernel::Eno3Reconstruct<RealT>(fm[5].mx, fm[4].mx, fm[3].mx, fm[2].mx, fm[1].mx),
					pde::device::kernel::Eno3Reconstruct<RealT>(fp[0].my, fp[1].my, fp[2].my, fp[3].my, fp[4].my) + pde::device::kernel::Eno3Reconstruct<RealT>(fm[5].my, fm[4].my, fm[3].my, fm[2].my, fm[1].my),
					pde::device::kernel::Eno3Reconstruct<RealT>(fp[0].e, fp[1].e, fp[2].e, fp[3].e, fp[4].e) + pde::device::kernel::Eno3Reconstruct<RealT>(fm[5].e, fm[4].e, fm[3].e, fm[2].e, fm[1].e)
				};
			}
			else if constexpr (SchemeId == 8)
			{
				wRec = {
					pde::device::kernel::Eno5Reconstruct<RealT>(fp[0].r, fp[1].r, fp[2].r, fp[3].r, fp[4].r, fp[5].r, fp[6].r, fp[7].r, fp[8].r) + pde::device::kernel::Eno5Reconstruct<RealT>(fm[9].r, fm[8].r, fm[7].r, fm[6].r, fm[5].r, fm[4].r, fm[3].r, fm[2].r, fm[1].r),
					pde::device::kernel::Eno5Reconstruct<RealT>(fp[0].mx, fp[1].mx, fp[2].mx, fp[3].mx, fp[4].mx, fp[5].mx, fp[6].mx, fp[7].mx, fp[8].mx) + pde::device::kernel::Eno5Reconstruct<RealT>(fm[9].mx, fm[8].mx, fm[7].mx, fm[6].mx, fm[5].mx, fm[4].mx, fm[3].mx, fm[2].mx, fm[1].mx),
					pde::device::kernel::Eno5Reconstruct<RealT>(fp[0].my, fp[1].my, fp[2].my, fp[3].my, fp[4].my, fp[5].my, fp[6].my, fp[7].my, fp[8].my) + pde::device::kernel::Eno5Reconstruct<RealT>(fm[9].my, fm[8].my, fm[7].my, fm[6].my, fm[5].my, fm[4].my, fm[3].my, fm[2].my, fm[1].my),
					pde::device::kernel::Eno5Reconstruct<RealT>(fp[0].e, fp[1].e, fp[2].e, fp[3].e, fp[4].e, fp[5].e, fp[6].e, fp[7].e, fp[8].e) + pde::device::kernel::Eno5Reconstruct<RealT>(fm[9].e, fm[8].e, fm[7].e, fm[6].e, fm[5].e, fm[4].e, fm[3].e, fm[2].e, fm[1].e)
				};
			}
			else
			{
				wRec = {
					pde::device::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(fp[0].r, fp[1].r, fp[2].r, fp[3].r, fp[4].r, fp[5].r, fp[6].r, fp[7].r, fp[8].r) + pde::device::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(fm[9].r, fm[8].r, fm[7].r, fm[6].r, fm[5].r, fm[4].r, fm[3].r, fm[2].r, fm[1].r),
					pde::device::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(fp[0].mx, fp[1].mx, fp[2].mx, fp[3].mx, fp[4].mx, fp[5].mx, fp[6].mx, fp[7].mx, fp[8].mx) + pde::device::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(fm[9].mx, fm[8].mx, fm[7].mx, fm[6].mx, fm[5].mx, fm[4].mx, fm[3].mx, fm[2].mx, fm[1].mx),
					pde::device::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(fp[0].my, fp[1].my, fp[2].my, fp[3].my, fp[4].my, fp[5].my, fp[6].my, fp[7].my, fp[8].my) + pde::device::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(fm[9].my, fm[8].my, fm[7].my, fm[6].my, fm[5].my, fm[4].my, fm[3].my, fm[2].my, fm[1].my),
					pde::device::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(fp[0].e, fp[1].e, fp[2].e, fp[3].e, fp[4].e, fp[5].e, fp[6].e, fp[7].e, fp[8].e) + pde::device::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(fm[9].e, fm[8].e, fm[7].e, fm[6].e, fm[5].e, fm[4].e, fm[3].e, fm[2].e, fm[1].e)
				};
			}

			const RealT rOut = wRec.r + wRec.mx + wRec.e;
			const RealT mnOut = (vnT - cT) * wRec.r + vnT * wRec.mx + (vnT + cT) * wRec.e;
			const RealT mtOut = vtT * wRec.r + vtT * wRec.mx + wRec.my + vtT * wRec.e;
			const RealT eOut = (hT - vnT * cT) * wRec.r + q2 * wRec.mx + vtT * wRec.my + (hT + vnT * cT) * wRec.e;
			return { rOut, xAxis ? mnOut : mtOut, xAxis ? mtOut : mnOut, eOut };
		}

		template<typename RealT, std::uint8_t SchemeId>
		__device__ __forceinline__ State4<RealT> ComputeInterfaceFlux2D(const RealT* rho, const RealT* momX, const RealT* momY, const RealT* energy,
																		const std::size_t idxL, const std::size_t step,
																		const RealT gamma, const bool xAxis) noexcept
		{
			if constexpr (SchemeId == 6)
				return ComputeInterfaceFluxWeno2D<RealT, 2, 6>(rho, momX, momY, energy, idxL, step, gamma, xAxis);
			else if constexpr (SchemeId == 4)
				return ComputeInterfaceFluxWeno2D<RealT, 3, 4>(rho, momX, momY, energy, idxL, step, gamma, xAxis);
			else if constexpr (SchemeId == 5)
				return ComputeInterfaceFluxWeno2D<RealT, 3, 5>(rho, momX, momY, energy, idxL, step, gamma, xAxis);
			else if constexpr (SchemeId == 7)
				return ComputeInterfaceFluxWeno2D<RealT, 5, 7>(rho, momX, momY, energy, idxL, step, gamma, xAxis);
			else if constexpr (SchemeId == 8)
				return ComputeInterfaceFluxWeno2D<RealT, 5, 8>(rho, momX, momY, energy, idxL, step, gamma, xAxis);
			else
			{
				const std::size_t idxR = idxL + step;
				State4<RealT> uL = LoadState(rho, momX, momY, energy, idxL);
				State4<RealT> uR = LoadState(rho, momX, momY, energy, idxR);
				if constexpr (SchemeId == 3)	// MUSCL-VanLeer + HLLC
				{
					const auto uLm1 = LoadState(rho, momX, momY, energy, idxL - step);
					const auto uRp1 = LoadState(rho, momX, momY, energy, idxR + step);
					const auto dL1 = Sub(uL, uLm1);
					const auto d = Sub(uR, uL);
					const auto dR2 = Sub(uRp1, uR);
					uL = Add(uL, State4<RealT> { RealT { 0.5 } * VanLeerDev(dL1.r, d.r), RealT { 0.5 } * VanLeerDev(dL1.mx, d.mx), RealT { 0.5 } * VanLeerDev(dL1.my, d.my), RealT { 0.5 } * VanLeerDev(dL1.e, d.e) });
					uR = Sub(uR, State4<RealT> { RealT { 0.5 } * VanLeerDev(d.r, dR2.r), RealT { 0.5 } * VanLeerDev(d.mx, dR2.mx), RealT { 0.5 } * VanLeerDev(d.my, dR2.my), RealT { 0.5 } * VanLeerDev(d.e, dR2.e) });
				}
				return HllcFluxDev(uL, uR, gamma, SchemeId, xAxis);
			}
		}

		template<typename RealT, std::uint8_t SchemeId>
		__global__ void ComputeFluxX2DKernel(const RealT* const rho, const RealT* const momX, const RealT* const momY, const RealT* const energy,
											 RealT* const fxR, RealT* const fxMx, RealT* const fxMy, RealT* const fxE,
											 const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride,
											 const RealT gamma)
		{
			const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t iFace = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (iFace > nx || j >= ny)
				return;
			const std::size_t idxL = (ng + iFace - 1) * stride + (ng + j);
			const auto f = ComputeInterfaceFlux2D<RealT, SchemeId>(rho, momX, momY, energy, idxL, stride, gamma, true);
			const std::size_t outIdx = iFace * ny + j;
			fxR[outIdx] = f.r;
			fxMx[outIdx] = f.mx;
			fxMy[outIdx] = f.my;
			fxE[outIdx] = f.e;
		}

		template<typename RealT, std::uint8_t SchemeId>
		__global__ void ComputeFluxY2DKernel(const RealT* const rho, const RealT* const momX, const RealT* const momY, const RealT* const energy,
											 RealT* const fyR, RealT* const fyMx, RealT* const fyMy, RealT* const fyE,
											 const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride,
											 const RealT gamma)
		{
			const std::size_t jFace = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t i = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || jFace > ny)
				return;
			const std::size_t jdxL = (ng + i) * stride + (ng + jFace - 1);
			const auto f = ComputeInterfaceFlux2D<RealT, SchemeId>(rho, momX, momY, energy, jdxL, 1, gamma, false);
			const std::size_t outIdx = i * (ny + 1) + jFace;
			fyR[outIdx] = f.r;
			fyMx[outIdx] = f.mx;
			fyMy[outIdx] = f.my;
			fyE[outIdx] = f.e;
		}

		template<typename RealT>
		__global__ void AccumulateRhs2DKernel(const RealT* const fxR, const RealT* const fxMx, const RealT* const fxMy, const RealT* const fxE,
											  const RealT* const fyR, const RealT* const fyMx, const RealT* const fyMy, const RealT* const fyE,
											  RealT* const rhsRho, RealT* const rhsMomX, RealT* const rhsMomY, RealT* const rhsEnergy,
											  const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride,
											  const RealT invDx, const RealT invDy)
		{
			const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t i = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || j >= ny)
				return;

			const std::size_t xL = i * ny + j;
			const std::size_t xR = (i + 1) * ny + j;
			const std::size_t yB = i * (ny + 1) + j;
			const std::size_t yT = i * (ny + 1) + (j + 1);
			const std::size_t cell = (i + ng) * stride + (j + ng);

			rhsRho[cell] = (fxR[xL] - fxR[xR]) * invDx + (fyR[yB] - fyR[yT]) * invDy;
			rhsMomX[cell] = (fxMx[xL] - fxMx[xR]) * invDx + (fyMx[yB] - fyMx[yT]) * invDy;
			rhsMomY[cell] = (fxMy[xL] - fxMy[xR]) * invDx + (fyMy[yB] - fyMy[yT]) * invDy;
			rhsEnergy[cell] = (fxE[xL] - fxE[xR]) * invDx + (fyE[yB] - fyE[yT]) * invDy;
		}

		template<typename RealT>
		__global__ void CombineStage2DKernel(const RealT* const r0, const RealT* const mx0, const RealT* const my0, const RealT* const e0,
											 const RealT* const r1, const RealT* const mx1, const RealT* const my1, const RealT* const e1,
											 const RealT* const rhsR, const RealT* const rhsMx, const RealT* const rhsMy, const RealT* const rhsE,
											 RealT* const rOut, RealT* const mxOut, RealT* const myOut, RealT* const eOut,
											 const RealT alpha, const RealT beta, const RealT dt,
											 const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride)
		{
			const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t i = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || j >= ny)
				return;
			const std::size_t cell = (i + ng) * stride + (j + ng);
			const RealT rNew = MaxVal(alpha * r0[cell] + beta * (r1[cell] + dt * rhsR[cell]), RealT { 1e-5 });
			const RealT mxNew = alpha * mx0[cell] + beta * (mx1[cell] + dt * rhsMx[cell]);
			const RealT myNew = alpha * my0[cell] + beta * (my1[cell] + dt * rhsMy[cell]);
			const RealT keMin = RealT { 0.5 } * (mxNew * mxNew + myNew * myNew) / rNew + RealT { 1e-5 };
			const RealT eNew = MaxVal(alpha * e0[cell] + beta * (e1[cell] + dt * rhsE[cell]), keMin);
			rOut[cell] = rNew;
			mxOut[cell] = mxNew;
			myOut[cell] = myNew;
			eOut[cell] = eNew;
		}

		template<typename RealT>
		__global__ void ComputeWaveSpeeds2DKernel(const RealT* const rho, const RealT* const momX, const RealT* const momY, const RealT* const energy,
												  RealT* const waveOut, const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride,
												  const RealT invDx, const RealT invDy, const RealT gamma)
		{
			const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t i = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || j >= ny)
				return;
			const std::size_t cell = (i + ng) * stride + (j + ng);
			RealT r, vx, vy, p, c;
			Primitives(LoadState(rho, momX, momY, energy, cell), gamma, r, vx, vy, p, c);
			waveOut[i * ny + j] = (fabs(vx) + c) * invDx + (fabs(vy) + c) * invDy;
		}

		template<typename RealT>
		__global__ void CopyInteriorToColMajorMatrix2DKernel(const RealT* const src, RealT* const dstMat,
															 const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride,
															 const std::size_t ldMat)
		{
			const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t i = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || j >= ny)
				return;
			dstMat[i * ldMat + j] = src[(i + ng) * stride + (j + ng)];
		}

		template<typename RealT>
		__global__ void CopyInteriorVelocityToColMajorMatrices2DKernel(const RealT* const rho, const RealT* const momX, const RealT* const momY,
																	   RealT* const dstU, RealT* const dstV,
																	   const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride,
																	   const std::size_t ldMat)
		{
			const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t i = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || j >= ny)
				return;
			const std::size_t cell = (i + ng) * stride + (j + ng);
			const RealT r = MaxVal(rho[cell], RealT { 1e-12 });
			const std::size_t outIdx = i * ldMat + j;
			dstU[outIdx] = momX[cell] / r;
			dstV[outIdx] = momY[cell] / r;
		}

		template<typename RealT>
		__device__ inline void ObstacleDistanceAndNormal(const RealT x, const RealT y,
														 const std::uint8_t shape, const RealT cx, const RealT cy, const RealT radius,
														 RealT& phi, RealT& onx, RealT& ony) noexcept
		{
			const RealT dxC = x - cx;
			const RealT dyC = y - cy;
			if (shape == 1)
			{
				const RealT dist = hypot(dxC, dyC);
				phi = dist - radius;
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
			const RealT ax = fabs(dxC) - radius;
			const RealT ay = fabs(dyC) - radius;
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
			const RealT px = MaxVal(ax, RealT { 0 });
			const RealT py = MaxVal(ay, RealT { 0 });
			phi = hypot(px, py);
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

		template<typename RealT>
		__device__ inline bool SampleFluidBilinear(const RealT* const rho, const RealT* const momX, const RealT* const momY, const RealT* const energy,
												   const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride,
												   const RealT xMin, const RealT yMin, const RealT dx, const RealT dy, const RealT gamma,
												   const std::uint8_t shape, const RealT cx, const RealT cy, const RealT radius,
												   const RealT xm, const RealT ym,
												   RealT& rhoOut, RealT& uOut, RealT& vOut, RealT& pOut) noexcept
		{
			const RealT fi = MinVal(MaxVal((xm - xMin) / dx - RealT { 0.5 }, RealT { 0 }), static_cast<RealT>(nx - 1));
			const RealT fj = MinVal(MaxVal((ym - yMin) / dy - RealT { 0.5 }, RealT { 0 }), static_cast<RealT>(ny - 1));
			const std::size_t i0 = static_cast<std::size_t>(floor(fi));
			const std::size_t j0 = static_cast<std::size_t>(floor(fj));
			const std::size_t i1 = (i0 + 1 < nx) ? (i0 + 1) : i0;
			const std::size_t j1 = (j0 + 1 < ny) ? (j0 + 1) : j0;
			const RealT tx = fi - static_cast<RealT>(i0);
			const RealT ty = fj - static_cast<RealT>(j0);

			const std::size_t ii[4] = { i0, i1, i0, i1 };
			const std::size_t jj[4] = { j0, j0, j1, j1 };
			const RealT ww[4] = { (RealT { 1 } - tx) * (RealT { 1 } - ty), tx * (RealT { 1 } - ty), (RealT { 1 } - tx) * ty, tx * ty };

			RealT wSum = 0;
			RealT rSum = 0, uSum = 0, vSum = 0, pSum = 0;
			for (int k = 0; k < 4; ++k)
			{
				const RealT xn = xMin + (static_cast<RealT>(ii[k]) + RealT { 0.5 }) * dx;
				const RealT yn = yMin + (static_cast<RealT>(jj[k]) + RealT { 0.5 }) * dy;
				RealT phiN, nxN, nyN;
				ObstacleDistanceAndNormal(xn, yn, shape, cx, cy, radius, phiN, nxN, nyN);
				if (phiN <= RealT { 0 })
					continue;
				const RealT w = ww[k] + RealT { 1e-6 };
				const std::size_t cell = (ii[k] + ng) * stride + (jj[k] + ng);
				RealT rn, un, vn, pn, cn;
				Primitives(LoadState(rho, momX, momY, energy, cell), gamma, rn, un, vn, pn, cn);
				wSum += w;
				rSum += w * rn;
				uSum += w * un;
				vSum += w * vn;
				pSum += w * pn;
			}
			if (wSum <= RealT { 0 })
				return false;
			rhoOut = rSum / wSum;
			uOut = uSum / wSum;
			vOut = vSum / wSum;
			pOut = pSum / wSum;
			return true;
		}

		template<typename RealT>
		__global__ void ApplyObstacle2DKernel(RealT* const rho, RealT* const momX, RealT* const momY, RealT* const energy,
											  const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride,
											  const RealT xMin, const RealT yMin, const RealT dx, const RealT dy, const RealT gamma,
											  const std::uint8_t shape, const RealT cx, const RealT cy, const RealT radius, const RealT vx, const RealT vy)
		{
			const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t i = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || j >= ny)
				return;

			const RealT x = xMin + (static_cast<RealT>(i) + RealT { 0.5 }) * dx;
			const RealT y = yMin + (static_cast<RealT>(j) + RealT { 0.5 }) * dy;
			RealT phi, onx, ony;
			ObstacleDistanceAndNormal(x, y, shape, cx, cy, radius, phi, onx, ony);
			if (phi > RealT { 0 })
				return;

			const std::size_t cell = (i + ng) * stride + (j + ng);
			const RealT d = -phi;
			const RealT hMin = MinVal(dx, dy);
			const RealT hMax = MaxVal(dx, dy);
			if (d > RealT { 6 } * hMax)
			{
				const RealT rCore = RealT { 1.4 };
				const RealT pCore = RealT { 1.0 };
				rho[cell] = rCore;
				momX[cell] = rCore * vx;
				momY[cell] = rCore * vy;
				energy[cell] = pCore / (gamma - RealT { 1 }) + RealT { 0.5 } * rCore * (vx * vx + vy * vy);
				return;
			}

			RealT rhoM = RealT { 1.4 }, uM = vx, vM = vy, pM = RealT { 1.0 };
			const RealT sampleDist = MaxVal(RealT { 2 } * d, RealT { 0.75 } * hMin);
			bool ok = SampleFluidBilinear(rho, momX, momY, energy, nx, ny, ng, stride, xMin, yMin, dx, dy, gamma,
										  shape, cx, cy, radius, x + sampleDist * onx, y + sampleDist * ony, rhoM, uM, vM, pM);
			if (!ok)
			{
				const RealT fallbackDist = d + RealT { 0.75 } * hMin;
				ok = SampleFluidBilinear(rho, momX, momY, energy, nx, ny, ng, stride, xMin, yMin, dx, dy, gamma,
										 shape, cx, cy, radius, x + fallbackDist * onx, y + fallbackDist * ony, rhoM, uM, vM, pM);
			}
			if (ok)
			{
				const RealT unRel = (uM - vx) * onx + (vM - vy) * ony;
				const RealT refl = (unRel <= RealT { 0 }) ? RealT { 2 } : RealT { 1 };
				const RealT uG = uM - refl * unRel * onx;
				const RealT vG = vM - refl * unRel * ony;
				rho[cell] = rhoM;
				momX[cell] = rhoM * uG;
				momY[cell] = rhoM * vG;
				energy[cell] = pM / (gamma - RealT { 1 }) + RealT { 0.5 } * rhoM * (uG * uG + vG * vG);
			}
		}

		template<typename RealT>
		__global__ void MaskObstacleVis2DKernel(RealT* const rhoVis, RealT* const uVis, RealT* const vVis, const bool maskVelocity,
												const std::size_t nx, const std::size_t ny, const std::size_t ldMat,
												const RealT xMin, const RealT yMin, const RealT dx, const RealT dy,
												const std::uint8_t shape, const RealT cx, const RealT cy, const RealT radius)
		{
			const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			const std::size_t i = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
			if (i >= nx || j >= ny)
				return;

			const RealT x = xMin + (static_cast<RealT>(i) + RealT { 0.5 }) * dx;
			const RealT y = yMin + (static_cast<RealT>(j) + RealT { 0.5 }) * dy;
			RealT phi, onx, ony;
			ObstacleDistanceAndNormal(x, y, shape, cx, cy, radius, phi, onx, ony);
			if (phi <= RealT { 0 })
			{
				const std::size_t outIdx = i * ldMat + j;
				rhoVis[outIdx] = RealT { 0 };
				if (maskVelocity)
				{
					uVis[outIdx] = RealT { 0 };
					vVis[outIdx] = RealT { 0 };
				}
			}
		}
	}	 // namespace

	template<typename RealT>
	void FillGhosts2D(RealT* const rho, RealT* const momX, RealT* const momY, RealT* const energy,
					  const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride, const bool periodic) noexcept
	{
		constexpr dim3 block(32, 4);
		const dim3 gridY(static_cast<unsigned int>((nx + block.x - 1) / block.x),
						 static_cast<unsigned int>((ng + block.y - 1) / block.y));
		FillGhostsYKernel<RealT><<<gridY, block>>>(rho, momX, momY, energy, nx, ny, ng, stride, periodic);

		const dim3 gridX(static_cast<unsigned int>((stride + block.x - 1) / block.x),
						 static_cast<unsigned int>((ng + block.y - 1) / block.y));
		FillGhostsXKernel<RealT><<<gridX, block>>>(rho, momX, momY, energy, nx, ng, stride, periodic);
	}

	template<typename RealT>
	void ComputeRhs2D(const RealT* const rho, const RealT* const momX, const RealT* const momY, const RealT* const energy,
					  RealT* const rhsRho, RealT* const rhsMomX, RealT* const rhsMomY, RealT* const rhsEnergy,
					  RealT* const fxR, RealT* const fxMx, RealT* const fxMy, RealT* const fxE,
					  RealT* const fyR, RealT* const fyMx, RealT* const fyMy, RealT* const fyE,
					  const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride,
					  const RealT dx, const RealT dy, const RealT gamma, const std::uint8_t scheme) noexcept
	{
		constexpr dim3 block(32, 8);
		const dim3 gridX(static_cast<unsigned int>((ny + block.x - 1) / block.x),
						 static_cast<unsigned int>((nx + 1 + block.y - 1) / block.y));
		const dim3 gridY(static_cast<unsigned int>((ny + 1 + block.x - 1) / block.x),
						 static_cast<unsigned int>((nx + block.y - 1) / block.y));
		auto launchFluxes = [&]<std::uint8_t S>()
		{
			ComputeFluxX2DKernel<RealT, S><<<gridX, block>>>(rho, momX, momY, energy, fxR, fxMx, fxMy, fxE, nx, ny, ng, stride, gamma);
			ComputeFluxY2DKernel<RealT, S><<<gridY, block>>>(rho, momX, momY, energy, fyR, fyMx, fyMy, fyE, nx, ny, ng, stride, gamma);
		};
		switch (scheme)
		{
			case 0: launchFluxes.template operator()<0>(); break;
			case 1: launchFluxes.template operator()<1>(); break;
			case 2: launchFluxes.template operator()<2>(); break;
			case 3: launchFluxes.template operator()<3>(); break;
			case 4: launchFluxes.template operator()<4>(); break;
			case 5: launchFluxes.template operator()<5>(); break;
			case 6: launchFluxes.template operator()<6>(); break;
			case 7: launchFluxes.template operator()<7>(); break;
			case 8:
			default: launchFluxes.template operator()<8>(); break;
		}

		const dim3 grid(static_cast<unsigned int>((ny + block.x - 1) / block.x),
						static_cast<unsigned int>((nx + block.y - 1) / block.y));
		AccumulateRhs2DKernel<RealT><<<grid, block>>>(fxR, fxMx, fxMy, fxE, fyR, fyMx, fyMy, fyE,
													  rhsRho, rhsMomX, rhsMomY, rhsEnergy,
													  nx, ny, ng, stride, RealT { 1 } / dx, RealT { 1 } / dy);
	}

	template<typename RealT>
	void CombineStage2D(const RealT* const r0, const RealT* const mx0, const RealT* const my0, const RealT* const e0,
						const RealT* const r1, const RealT* const mx1, const RealT* const my1, const RealT* const e1,
						const RealT* const rhsR, const RealT* const rhsMx, const RealT* const rhsMy, const RealT* const rhsE,
						RealT* const rOut, RealT* const mxOut, RealT* const myOut, RealT* const eOut,
						const RealT alpha, const RealT beta, const RealT dt,
						const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride) noexcept
	{
		constexpr dim3 block(32, 8);
		const dim3 grid(static_cast<unsigned int>((ny + block.x - 1) / block.x),
						static_cast<unsigned int>((nx + block.y - 1) / block.y));
		CombineStage2DKernel<RealT><<<grid, block>>>(r0, mx0, my0, e0, r1, mx1, my1, e1, rhsR, rhsMx, rhsMy, rhsE,
													   rOut, mxOut, myOut, eOut, alpha, beta, dt, nx, ny, ng, stride);
	}

	template<typename RealT>
	void ComputeWaveSpeeds2D(const RealT* const rho, const RealT* const momX, const RealT* const momY, const RealT* const energy,
							 RealT* const waveOut, const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride,
							 const RealT invDx, const RealT invDy, const RealT gamma) noexcept
	{
		constexpr dim3 block(32, 8);
		const dim3 grid(static_cast<unsigned int>((ny + block.x - 1) / block.x),
						static_cast<unsigned int>((nx + block.y - 1) / block.y));
		ComputeWaveSpeeds2DKernel<RealT><<<grid, block>>>(rho, momX, momY, energy, waveOut, nx, ny, ng, stride, invDx, invDy, gamma);
	}

	template<typename RealT>
	void CopyInteriorToColMajorMatrix2D(const RealT* const src, RealT* const dstMat,
										const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride,
										const std::size_t ldMat) noexcept
	{
		constexpr dim3 block(32, 8);
		const dim3 grid(static_cast<unsigned int>((ny + block.x - 1) / block.x),
						static_cast<unsigned int>((nx + block.y - 1) / block.y));
		CopyInteriorToColMajorMatrix2DKernel<RealT><<<grid, block>>>(src, dstMat, nx, ny, ng, stride, ldMat);
		if (!la::device::cuda::Synchronize())
		{
			std::fprintf(stderr, "Euler2D CUDA kernel synchronization failed\n");
			std::exit(EXIT_FAILURE);
		}
	}

	template<typename RealT>
	void CopyInteriorVelocityToColMajorMatrices2D(const RealT* const rho, const RealT* const momX, const RealT* const momY,
												  RealT* const dstU, RealT* const dstV,
												  const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride,
												  const std::size_t ldMat) noexcept
	{
		constexpr dim3 block(32, 8);
		const dim3 grid(static_cast<unsigned int>((ny + block.x - 1) / block.x),
						static_cast<unsigned int>((nx + block.y - 1) / block.y));
		CopyInteriorVelocityToColMajorMatrices2DKernel<RealT><<<grid, block>>>(rho, momX, momY, dstU, dstV, nx, ny, ng, stride, ldMat);
		if (!la::device::cuda::Synchronize())
		{
			std::fprintf(stderr, "Euler2D velocity CUDA kernel synchronization failed\n");
			std::exit(EXIT_FAILURE);
		}
	}

	template<typename RealT>
	void ApplyObstacle2D(RealT* const rho, RealT* const momX, RealT* const momY, RealT* const energy,
						 const std::size_t nx, const std::size_t ny, const std::size_t ng, const std::size_t stride,
						 const RealT xMin, const RealT yMin, const RealT dx, const RealT dy, const RealT gamma,
						 const std::uint8_t shape, const RealT cx, const RealT cy, const RealT radius, const RealT vx, const RealT vy) noexcept
	{
		if (shape == 0)
			return;
		constexpr dim3 block(32, 8);
		const dim3 grid(static_cast<unsigned int>((ny + block.x - 1) / block.x),
						static_cast<unsigned int>((nx + block.y - 1) / block.y));
		ApplyObstacle2DKernel<RealT><<<grid, block>>>(rho, momX, momY, energy, nx, ny, ng, stride, xMin, yMin, dx, dy, gamma, shape, cx, cy, radius, vx, vy);
		if (!la::device::cuda::Synchronize())
		{
			std::fprintf(stderr, "Euler2D obstacle CUDA kernel synchronization failed\n");
			std::exit(EXIT_FAILURE);
		}
	}

	template<typename RealT>
	void MaskObstacleVis2D(RealT* const rhoVis, RealT* const uVis, RealT* const vVis, const bool maskVelocity,
						   const std::size_t nx, const std::size_t ny, const std::size_t ldMat,
						   const RealT xMin, const RealT yMin, const RealT dx, const RealT dy,
						   const std::uint8_t shape, const RealT cx, const RealT cy, const RealT radius) noexcept
	{
		if (shape == 0)
			return;
		constexpr dim3 block(32, 8);
		const dim3 grid(static_cast<unsigned int>((ny + block.x - 1) / block.x),
						static_cast<unsigned int>((nx + block.y - 1) / block.y));
		MaskObstacleVis2DKernel<RealT><<<grid, block>>>(rhoVis, uVis, vVis, maskVelocity, nx, ny, ldMat, xMin, yMin, dx, dy, shape, cx, cy, radius);
		if (!la::device::cuda::Synchronize())
		{
			std::fprintf(stderr, "Euler2D mask CUDA kernel synchronization failed\n");
			std::exit(EXIT_FAILURE);
		}
	}

	template void FillGhosts2D<float>(float*, float*, float*, float*, std::size_t, std::size_t, std::size_t, std::size_t, bool) noexcept;
	template void FillGhosts2D<double>(double*, double*, double*, double*, std::size_t, std::size_t, std::size_t, std::size_t, bool) noexcept;

	template void ComputeRhs2D<float>(const float*, const float*, const float*, const float*, float*, float*, float*, float*, float*, float*, float*, float*, float*, float*, float*, float*, std::size_t, std::size_t, std::size_t, std::size_t, float, float, float, std::uint8_t) noexcept;
	template void ComputeRhs2D<double>(const double*, const double*, const double*, const double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, std::size_t, std::size_t, std::size_t, std::size_t, double, double, double, std::uint8_t) noexcept;

	template void CombineStage2D<float>(const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, float*, float*, float*, float*, float, float, float, std::size_t, std::size_t, std::size_t, std::size_t) noexcept;
	template void CombineStage2D<double>(const double*, const double*, const double*, const double*, const double*, const double*, const double*, const double*, const double*, const double*, const double*, const double*, double*, double*, double*, double*, double, double, double, std::size_t, std::size_t, std::size_t, std::size_t) noexcept;

	template void ComputeWaveSpeeds2D<float>(const float*, const float*, const float*, const float*, float*, std::size_t, std::size_t, std::size_t, std::size_t, float, float, float) noexcept;
	template void ComputeWaveSpeeds2D<double>(const double*, const double*, const double*, const double*, double*, std::size_t, std::size_t, std::size_t, std::size_t, double, double, double) noexcept;

	template void CopyInteriorToColMajorMatrix2D<float>(const float*, float*, std::size_t, std::size_t, std::size_t, std::size_t, std::size_t) noexcept;
	template void CopyInteriorToColMajorMatrix2D<double>(const double*, double*, std::size_t, std::size_t, std::size_t, std::size_t, std::size_t) noexcept;

	template void CopyInteriorVelocityToColMajorMatrices2D<float>(const float*, const float*, const float*, float*, float*, std::size_t, std::size_t, std::size_t, std::size_t, std::size_t) noexcept;
	template void CopyInteriorVelocityToColMajorMatrices2D<double>(const double*, const double*, const double*, double*, double*, std::size_t, std::size_t, std::size_t, std::size_t, std::size_t) noexcept;

	template void ApplyObstacle2D<float>(float*, float*, float*, float*, std::size_t, std::size_t, std::size_t, std::size_t, float, float, float, float, float, std::uint8_t, float, float, float, float, float) noexcept;
	template void ApplyObstacle2D<double>(double*, double*, double*, double*, std::size_t, std::size_t, std::size_t, std::size_t, double, double, double, double, double, std::uint8_t, double, double, double, double, double) noexcept;

	template void MaskObstacleVis2D<float>(float*, float*, float*, bool, std::size_t, std::size_t, std::size_t, float, float, float, float, std::uint8_t, float, float, float) noexcept;
	template void MaskObstacleVis2D<double>(double*, double*, double*, bool, std::size_t, std::size_t, std::size_t, double, double, double, double, std::uint8_t, double, double, double) noexcept;

	// ========================================================================
	// 1D Burgers Space-Time & 1D Euler / Moving Piston Device Kernels
	// ========================================================================
	namespace
	{
		template<typename RealT>
		struct State3
		{
			RealT r, m, e;
		};

		template<typename RealT>
		__device__ __forceinline__ State3<RealT> Add3(const State3<RealT>& a, const State3<RealT>& b) noexcept
		{
			return { a.r + b.r, a.m + b.m, a.e + b.e };
		}

		template<typename RealT>
		__device__ __forceinline__ State3<RealT> Sub3(const State3<RealT>& a, const State3<RealT>& b) noexcept
		{
			return { a.r - b.r, a.m - b.m, a.e - b.e };
		}

		template<typename RealT>
		__device__ __forceinline__ State3<RealT> Scale3(const State3<RealT>& a, const RealT s) noexcept
		{
			return { a.r * s, a.m * s, a.e * s };
		}

		template<typename RealT>
		__device__ __forceinline__ void Prim1D(const State3<RealT>& u, const RealT gamma, RealT& rho, RealT& vel, RealT& p, RealT& c) noexcept
		{
			rho = MaxVal(u.r, RealT { 1e-12 });
			vel = u.m / rho;
			p = MaxVal((gamma - RealT { 1 }) * (u.e - RealT { 0.5 } * rho * vel * vel), RealT { 1e-12 });
			c = sqrt(gamma * p / rho);
		}

		template<typename RealT>
		__device__ __forceinline__ State3<RealT> Flux1D(const State3<RealT>& u, const RealT gamma) noexcept
		{
			RealT rho, vel, p, c;
			Prim1D(u, gamma, rho, vel, p, c);
			return { u.m, u.m * vel + p, vel * (u.e + p) };
		}

		template<typename RealT>
		__device__ __forceinline__ State3<RealT> Hllc1DDev(const State3<RealT>& ul, const State3<RealT>& ur, const RealT gamma, const std::uint8_t mode) noexcept
		{
			RealT rL, uL, pL, cL;
			RealT rR, uR, pR, cR;
			Prim1D(ul, gamma, rL, uL, pL, cL);
			Prim1D(ur, gamma, rR, uR, pR, cR);

			if (mode == 2)	// Rusanov
			{
				const RealT alpha = MaxVal(fabs(uL) + cL, fabs(uR) + cR);
				return Scale3(Sub3(Add3(Flux1D(ul, gamma), Flux1D(ur, gamma)), Scale3(Sub3(ur, ul), alpha)), RealT { 0.5 });
			}

			const RealT sL = MinVal(uL - cL, uR - cR);
			const RealT sR = MaxVal(uL + cL, uR + cR);
			if (sL >= RealT { 0 })
				return Flux1D(ul, gamma);
			if (sR <= RealT { 0 })
				return Flux1D(ur, gamma);

			if (mode == 3)	// HLL
			{
				const auto fl = Flux1D(ul, gamma);
				const auto fr = Flux1D(ur, gamma);
				return Scale3(Add3(Sub3(Scale3(fl, sR), Scale3(fr, sL)), Scale3(Sub3(ur, ul), sL * sR)), RealT { 1 } / (sR - sL));
			}

			const RealT num = pR - pL + rL * uL * (sL - uL) - rR * uR * (sR - uR);
			const RealT den = rL * (sL - uL) - rR * (sR - uR);
			const RealT sStar = num / (fabs(den) > RealT { 1e-14 } ? den : RealT { 1e-14 });

			if (sStar >= RealT { 0 })
			{
				const RealT f = rL * (sL - uL) / (sL - sStar);
				const State3<RealT> uStar { f, f * sStar, f * (ul.e / rL + (sStar - uL) * (sStar + pL / (rL * (sL - uL)))) };
				return Add3(Flux1D(ul, gamma), Scale3(Sub3(uStar, ul), sL));
			}
			const RealT f = rR * (sR - uR) / (sR - sStar);
			const State3<RealT> uStar { f, f * sStar, f * (ur.e / rR + (sStar - uR) * (sStar + pR / (rR * (sR - uR)))) };
			return Add3(Flux1D(ur, gamma), Scale3(Sub3(uStar, ur), sR));
		}

		template<typename RealT>
		__device__ __forceinline__ State3<RealT> AleHllc1DDev(const State3<RealT>& ul, const State3<RealT>& ur, const RealT wFace, const RealT gamma, const std::uint8_t mode = 4) noexcept
		{
			RealT rL, uL, pL, cL;
			RealT rR, uR, pR, cR;
			Prim1D(ul, gamma, rL, uL, pL, cL);
			Prim1D(ur, gamma, rR, uR, pR, cR);

			if (mode == 2)	// ALE Rusanov
			{
				const RealT alpha = MaxVal(fabs(uL - wFace) + cL, fabs(uR - wFace) + cR);
				const auto fl = Sub3(Flux1D(ul, gamma), Scale3(ul, wFace));
				const auto fr = Sub3(Flux1D(ur, gamma), Scale3(ur, wFace));
				return Scale3(Sub3(Add3(fl, fr), Scale3(Sub3(ur, ul), alpha)), RealT { 0.5 });
			}

			const RealT sL = MinVal(uL - cL, uR - cR);
			const RealT sR = MaxVal(uL + cL, uR + cR);
			const RealT sLAle = sL - wFace;
			const RealT sRAle = sR - wFace;
			if (sLAle >= RealT { 0 })
				return Sub3(Flux1D(ul, gamma), Scale3(ul, wFace));
			if (sRAle <= RealT { 0 })
				return Sub3(Flux1D(ur, gamma), Scale3(ur, wFace));

			if (mode == 3)	// ALE HLL
			{
				const auto fl = Sub3(Flux1D(ul, gamma), Scale3(ul, wFace));
				const auto fr = Sub3(Flux1D(ur, gamma), Scale3(ur, wFace));
				return Scale3(Add3(Sub3(Scale3(fl, sRAle), Scale3(fr, sLAle)), Scale3(Sub3(ur, ul), sLAle * sRAle)), RealT { 1 } / (sRAle - sLAle));
			}

			const RealT num = pR - pL + rL * uL * (sL - uL) - rR * uR * (sR - uR);
			const RealT den = rL * (sL - uL) - rR * (sR - uR);
			const RealT sStar = num / (fabs(den) > RealT { 1e-14 } ? den : RealT { 1e-14 });
			const RealT sStarAle = sStar - wFace;

			if (sStarAle >= RealT { 0 })
			{
				const RealT f = rL * (sL - uL) / (sL - sStar);
				const State3<RealT> uStar { f, f * sStar, f * (ul.e / rL + (sStar - uL) * (sStar + pL / (rL * (sL - uL)))) };
				return Add3(Sub3(Flux1D(ul, gamma), Scale3(ul, wFace)), Scale3(Sub3(uStar, ul), sLAle));
			}
			const RealT f = rR * (sR - uR) / (sR - sStar);
			const State3<RealT> uStar { f, f * sStar, f * (ur.e / rR + (sStar - uR) * (sStar + pR / (rR * (sR - uR)))) };
			return Add3(Sub3(Flux1D(ur, gamma), Scale3(ur, wFace)), Scale3(Sub3(uStar, ur), sRAle));
		}

		template<typename RealT>
		__global__ void FillGhosts1DKernel(RealT* const rho, RealT* const mom, RealT* const energy,
										   const std::size_t nCells, const std::size_t ng, const bool periodic)
		{
			const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (g >= ng)
				return;
			const std::size_t srcLo = periodic ? (nCells + g) : ng;
			const std::size_t srcHi = periodic ? (ng + g) : (ng + nCells - 1);
			rho[g] = rho[srcLo];
			mom[g] = mom[srcLo];
			energy[g] = energy[srcLo];
			rho[ng + nCells + g] = rho[srcHi];
			mom[ng + nCells + g] = mom[srcHi];
			energy[ng + nCells + g] = energy[srcHi];
		}

		template<typename RealT>
		__global__ void ComputeWaveSpeeds1DKernel(const RealT* const rho, const RealT* const mom, const RealT* const energy,
												  RealT* const waveOut, const std::size_t nCells, const std::size_t ng, const RealT gamma)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i >= nCells)
				return;
			RealT r, u, p, c;
			Prim1D(State3<RealT> { rho[ng + i], mom[ng + i], energy[ng + i] }, gamma, r, u, p, c);
			waveOut[i] = fabs(u) + c;
		}

		template<typename RealT>
		__global__ void StepEulerSpaceTime1DKernel(const RealT* const rIn, const RealT* const mIn, const RealT* const eIn,
												   RealT* const rOut, RealT* const mOut, RealT* const eOut,
												   const std::size_t nCells, const std::size_t ng, const RealT dtOverDx, const RealT gamma, const bool isLw)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i >= nCells)
				return;
			const std::size_t c = ng + i;
			const State3<RealT> uL { rIn[c - 1], mIn[c - 1], eIn[c - 1] };
			const State3<RealT> uC { rIn[c], mIn[c], eIn[c] };
			const State3<RealT> uR { rIn[c + 1], mIn[c + 1], eIn[c + 1] };
			if (!isLw)
			{
				const auto uNew = Sub3(Scale3(Add3(uL, uR), RealT { 0.5 }), Scale3(Sub3(Flux1D(uR, gamma), Flux1D(uL, gamma)), RealT { 0.5 } * dtOverDx));
				rOut[c] = uNew.r;
				mOut[c] = uNew.m;
				eOut[c] = uNew.e;
			}
			else
			{
				const auto uHalfL = Sub3(Scale3(Add3(uL, uC), RealT { 0.5 }), Scale3(Sub3(Flux1D(uC, gamma), Flux1D(uL, gamma)), RealT { 0.5 } * dtOverDx));
				const auto uHalfR = Sub3(Scale3(Add3(uC, uR), RealT { 0.5 }), Scale3(Sub3(Flux1D(uR, gamma), Flux1D(uC, gamma)), RealT { 0.5 } * dtOverDx));
				const auto uNew = Sub3(uC, Scale3(Sub3(Flux1D(uHalfR, gamma), Flux1D(uHalfL, gamma)), dtOverDx));
				rOut[c] = uNew.r;
				mOut[c] = uNew.m;
				eOut[c] = uNew.e;
			}
		}

		template<typename RealT>
		__device__ __forceinline__ State3<RealT> ComputeCharInterfaceFlux1D(const RealT* const rho, const RealT* const mom, const RealT* const energy,
																			const std::size_t idxL, const std::size_t idxR, const RealT gamma, const std::uint8_t scheme) noexcept
		{
			const State3<RealT> uL { rho[idxL], mom[idxL], energy[idxL] };
			const State3<RealT> uR { rho[idxR], mom[idxR], energy[idxR] };
			if (scheme <= 4)
				return Hllc1DDev(uL, uR, gamma, scheme);

			if (scheme == 5)	// MusclHllc
			{
				const State3<RealT> uLm1 { rho[idxL - 1], mom[idxL - 1], energy[idxL - 1] };
				const State3<RealT> uRp1 { rho[idxR + 1], mom[idxR + 1], energy[idxR + 1] };
				const auto dL1 = Sub3(uL, uLm1);
				const auto d = Sub3(uR, uL);
				const auto dR2 = Sub3(uRp1, uR);
				const auto recL = Add3(uL, State3<RealT> { RealT { 0.5 } * MinmodDev(dL1.r, d.r), RealT { 0.5 } * MinmodDev(dL1.m, d.m), RealT { 0.5 } * MinmodDev(dL1.e, d.e) });
				const auto recR = Sub3(uR, State3<RealT> { RealT { 0.5 } * MinmodDev(d.r, dR2.r), RealT { 0.5 } * MinmodDev(d.m, dR2.m), RealT { 0.5 } * MinmodDev(d.e, dR2.e) });
				return Hllc1DDev(recL, recR, gamma, 4);
			}

			// Roe eigenvectors for characteristic-wise ENO3 / WENO5-Z / WENO9-Z
			RealT rL, vL, pL, cL, rR, vR, pR, cR;
			Prim1D(uL, gamma, rL, vL, pL, cL);
			Prim1D(uR, gamma, rR, vR, pR, cR);
			const RealT sqL = sqrt(rL);
			const RealT sqR = sqrt(rR);
			const RealT invSum = RealT { 1 } / (sqL + sqR);
			const RealT hL = (uL.e + pL) / rL;
			const RealT hR = (uR.e + pR) / rR;
			const RealT uT = (sqL * vL + sqR * vR) * invSum;
			const RealT hT = (sqL * hL + sqR * hR) * invSum;
			const RealT c2 = MaxVal((gamma - RealT { 1 }) * (hT - RealT { 0.5 } * uT * uT), RealT { 1e-12 });
			const RealT cT = sqrt(c2);
			const RealT b1 = (gamma - RealT { 1 }) / c2;
			const RealT b2 = RealT { 0.5 } * uT * uT * b1;

			auto projL = [&](const std::size_t idx, RealT& w0, RealT& w1, RealT& w2)
			{
				const RealT r = rho[idx], m = mom[idx], e = energy[idx];
				w0 = RealT { 0.5 } * (b2 + uT / cT) * r - RealT { 0.5 } * (b1 * uT + RealT { 1 } / cT) * m + RealT { 0.5 } * b1 * e;
				w1 = (RealT { 1 } - b2) * r + b1 * uT * m - b1 * e;
				w2 = RealT { 0.5 } * (b2 - uT / cT) * r - RealT { 0.5 } * (b1 * uT - RealT { 1 } / cT) * m + RealT { 0.5 } * b1 * e;
			};

			RealT wL[3] {}, wR[3] {};
			if (scheme == 8 || scheme == 9)	// Weno9Hllc or Eno5Hllc
			{
				RealT s0[10], s1[10], s2[10];
				for (int k = 0; k < 10; ++k)
					projL(idxL - 4 + static_cast<std::size_t>(k), s0[k], s1[k], s2[k]);
				if (scheme == 9)
				{
					wL[0] = pde::device::kernel::Eno5Reconstruct<RealT>(s0[0], s0[1], s0[2], s0[3], s0[4], s0[5], s0[6], s0[7], s0[8]);
					wL[1] = pde::device::kernel::Eno5Reconstruct<RealT>(s1[0], s1[1], s1[2], s1[3], s1[4], s1[5], s1[6], s1[7], s1[8]);
					wL[2] = pde::device::kernel::Eno5Reconstruct<RealT>(s2[0], s2[1], s2[2], s2[3], s2[4], s2[5], s2[6], s2[7], s2[8]);
					wR[0] = pde::device::kernel::Eno5Reconstruct<RealT>(s0[9], s0[8], s0[7], s0[6], s0[5], s0[4], s0[3], s0[2], s0[1]);
					wR[1] = pde::device::kernel::Eno5Reconstruct<RealT>(s1[9], s1[8], s1[7], s1[6], s1[5], s1[4], s1[3], s1[2], s1[1]);
					wR[2] = pde::device::kernel::Eno5Reconstruct<RealT>(s2[9], s2[8], s2[7], s2[6], s2[5], s2[4], s2[3], s2[2], s2[1]);
				}
				else
				{
					wL[0] = pde::device::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(s0[0], s0[1], s0[2], s0[3], s0[4], s0[5], s0[6], s0[7], s0[8]);
					wL[1] = pde::device::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(s1[0], s1[1], s1[2], s1[3], s1[4], s1[5], s1[6], s1[7], s1[8]);
					wL[2] = pde::device::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(s2[0], s2[1], s2[2], s2[3], s2[4], s2[5], s2[6], s2[7], s2[8]);
					wR[0] = pde::device::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(s0[9], s0[8], s0[7], s0[6], s0[5], s0[4], s0[3], s0[2], s0[1]);
					wR[1] = pde::device::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(s1[9], s1[8], s1[7], s1[6], s1[5], s1[4], s1[3], s1[2], s1[1]);
					wR[2] = pde::device::kernel::Weno9Reconstruct<RealT, pde::WenoWeighting::Z>(s2[9], s2[8], s2[7], s2[6], s2[5], s2[4], s2[3], s2[2], s2[1]);
				}
			}
			else if (scheme == 10)	// Weno3Hllc
			{
				RealT s0[4], s1[4], s2[4];
				for (int k = 0; k < 4; ++k)
					projL(idxL - 1 + static_cast<std::size_t>(k), s0[k], s1[k], s2[k]);
				wL[0] = pde::device::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(s0[0], s0[1], s0[2]);
				wL[1] = pde::device::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(s1[0], s1[1], s1[2]);
				wL[2] = pde::device::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(s2[0], s2[1], s2[2]);
				wR[0] = pde::device::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(s0[3], s0[2], s0[1]);
				wR[1] = pde::device::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(s1[3], s1[2], s1[1]);
				wR[2] = pde::device::kernel::Weno3Reconstruct<RealT, pde::WenoWeighting::Z>(s2[3], s2[2], s2[1]);
			}
			else
			{
				RealT s0[6], s1[6], s2[6];
				for (int k = 0; k < 6; ++k)
					projL(idxL - 2 + static_cast<std::size_t>(k), s0[k], s1[k], s2[k]);
				if (scheme == 6)	// Eno3Hllc
				{
					wL[0] = pde::device::kernel::Eno3Reconstruct<RealT>(s0[0], s0[1], s0[2], s0[3], s0[4]);
					wL[1] = pde::device::kernel::Eno3Reconstruct<RealT>(s1[0], s1[1], s1[2], s1[3], s1[4]);
					wL[2] = pde::device::kernel::Eno3Reconstruct<RealT>(s2[0], s2[1], s2[2], s2[3], s2[4]);
					wR[0] = pde::device::kernel::Eno3Reconstruct<RealT>(s0[5], s0[4], s0[3], s0[2], s0[1]);
					wR[1] = pde::device::kernel::Eno3Reconstruct<RealT>(s1[5], s1[4], s1[3], s1[2], s1[1]);
					wR[2] = pde::device::kernel::Eno3Reconstruct<RealT>(s2[5], s2[4], s2[3], s2[2], s2[1]);
				}
				else	// Weno5Hllc
				{
					wL[0] = pde::device::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(s0[0], s0[1], s0[2], s0[3], s0[4]);
					wL[1] = pde::device::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(s1[0], s1[1], s1[2], s1[3], s1[4]);
					wL[2] = pde::device::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(s2[0], s2[1], s2[2], s2[3], s2[4]);
					wR[0] = pde::device::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(s0[5], s0[4], s0[3], s0[2], s0[1]);
					wR[1] = pde::device::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(s1[5], s1[4], s1[3], s1[2], s1[1]);
					wR[2] = pde::device::kernel::Weno5Reconstruct<RealT, pde::WenoWeighting::Z>(s2[5], s2[4], s2[3], s2[2], s2[1]);
				}
			}

			auto projR = [&](const RealT a0, const RealT a1, const RealT a2) -> State3<RealT>
			{
				return {
					a0 + a1 + a2,
					(uT - cT) * a0 + uT * a1 + (uT + cT) * a2,
					(hT - uT * cT) * a0 + RealT { 0.5 } * uT * uT * a1 + (hT + uT * cT) * a2
				};
			};
			State3<RealT> recL = projR(wL[0], wL[1], wL[2]);
			State3<RealT> recR = projR(wR[0], wR[1], wR[2]);
			RealT tr, tu, tp, tc;
			Prim1D(recL, gamma, tr, tu, tp, tc);
			if (recL.r <= RealT { 1e-10 } || tp <= RealT { 1e-10 })
				recL = uL;
			Prim1D(recR, gamma, tr, tu, tp, tc);
			if (recR.r <= RealT { 1e-10 } || tp <= RealT { 1e-10 })
				recR = uR;
			return Hllc1DDev(recL, recR, gamma, 4);
		}

		template<typename RealT>
		__global__ void ComputeRhs1DKernel(const RealT* const rho, const RealT* const mom, const RealT* const energy,
										   RealT* const rhsRho, RealT* const rhsMom, RealT* const rhsEnergy,
										   const std::size_t nCells, const std::size_t ng, const RealT invDx, const RealT gamma, const std::uint8_t scheme)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i >= nCells)
				return;
			const auto fL = ComputeCharInterfaceFlux1D(rho, mom, energy, ng + i - 1, ng + i, gamma, scheme);
			const auto fR = ComputeCharInterfaceFlux1D(rho, mom, energy, ng + i, ng + i + 1, gamma, scheme);
			const auto rhs = Scale3(Sub3(fL, fR), invDx);
			rhsRho[ng + i] = rhs.r;
			rhsMom[ng + i] = rhs.m;
			rhsEnergy[ng + i] = rhs.e;
		}

		template<typename RealT>
		__global__ void CombineStage1DKernel(const RealT* const r0, const RealT* const m0, const RealT* const e0,
											 const RealT* const r1, const RealT* const m1, const RealT* const e1,
											 const RealT* const rhsR, const RealT* const rhsM, const RealT* const rhsE,
											 RealT* const rOut, RealT* const mOut, RealT* const eOut,
											 const RealT alpha, const RealT beta, const RealT dt, const std::size_t nCells, const std::size_t ng)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i >= nCells)
				return;
			const std::size_t c = ng + i;
			rOut[c] = alpha * r0[c] + beta * (r1[c] + dt * rhsR[c]);
			mOut[c] = alpha * m0[c] + beta * (m1[c] + dt * rhsM[c]);
			eOut[c] = alpha * e0[c] + beta * (e1[c] + dt * rhsE[c]);
		}

		template<typename RealT>
		__global__ void ExtractPrimitives1DKernel(const RealT* const rhoIn, const RealT* const momIn, const RealT* const energyIn,
												   RealT* const rhoOut, RealT* const uOut, RealT* const pOut,
												   const std::size_t nCells, const std::size_t ng, const RealT gamma)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i >= nCells)
				return;
			RealT r, u, p, c;
			Prim1D(State3<RealT> { rhoIn[ng + i], momIn[ng + i], energyIn[ng + i] }, gamma, r, u, p, c);
			rhoOut[i] = r;
			uOut[i] = u;
			pOut[i] = p;
		}

		template<typename RealT>
		__global__ void StepPiston1DKernel(const RealT* const rIn, const RealT* const mIn, const RealT* const eIn,
										   RealT* const rOut, RealT* const mOut, RealT* const eOut,
										   const std::size_t nCells, const RealT dx, const RealT dxNext, const RealT dt, const RealT up, const RealT gamma, const std::uint8_t scheme)
		{
			const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
			if (i >= nCells)
				return;

			auto wallFlux = [&](RealT& outP) -> State3<RealT>
			{
				RealT r0, u0, p0, c0;
				Prim1D(State3<RealT> { rIn[0], mIn[0], eIn[0] }, gamma, r0, u0, p0, c0);
				const RealT du = up - u0;
				RealT pWall = MaxVal(p0 + r0 * c0 * du, RealT { 1e-8 });
				const RealT g1 = gamma - RealT { 1 };
				const RealT A = RealT { 2 } / ((gamma + RealT { 1 }) * r0);
				const RealT B = (g1 / (gamma + RealT { 1 })) * p0;
				for (int iter = 0; iter < 15; ++iter)
				{
					RealT f, df;
					if (pWall > p0)
					{
						const RealT q = sqrt(A / (pWall + B));
						f = (pWall - p0) * q - du;
						df = q * (RealT { 1 } - RealT { 0.5 } * (pWall - p0) / (pWall + B));
					}
					else
					{
						f = (RealT { 2 } * c0 / g1) * (pow(pWall / p0, g1 / (RealT { 2 } * gamma)) - RealT { 1 }) - du;
						df = (RealT { 1 } / (r0 * c0)) * pow(pWall / p0, -(gamma + RealT { 1 }) / (RealT { 2 } * gamma));
					}
					const RealT dp = f / df;
					pWall = MaxVal(pWall - dp, RealT { 1e-8 });
					if (fabs(dp) < RealT { 1e-12 } * (RealT { 1 } + pWall))
						break;
				}
				outP = pWall;
				return { RealT { 0 }, pWall, pWall * up };
			};

			auto interiorFaceFlux = [&](const std::size_t face) -> State3<RealT>
			{
				const RealT wFace = up * (RealT { 1 } - static_cast<RealT>(face) / static_cast<RealT>(nCells));
				const State3<RealT> uL { rIn[face - 1], mIn[face - 1], eIn[face - 1] };
				const State3<RealT> uR { rIn[face], mIn[face], eIn[face] };
				if (scheme == 5)
				{
					const State3<RealT> dL1 = (face >= 2) ? Sub3(uL, State3<RealT> { rIn[face - 2], mIn[face - 2], eIn[face - 2] }) : State3<RealT> {};
					const State3<RealT> dL2 = Sub3(uR, uL);
					const State3<RealT> recL = (face >= 2) ? Add3(uL, State3<RealT> { RealT { 0.5 } * MinmodDev(dL1.r, dL2.r), RealT { 0.5 } * MinmodDev(dL1.m, dL2.m), RealT { 0.5 } * MinmodDev(dL1.e, dL2.e) }) : uL;
					const State3<RealT> dR2 = (face + 1 < nCells) ? Sub3(State3<RealT> { rIn[face + 1], mIn[face + 1], eIn[face + 1] }, uR) : State3<RealT> {};
					const State3<RealT> recR = (face + 1 < nCells) ? Sub3(uR, State3<RealT> { RealT { 0.5 } * MinmodDev(dL2.r, dR2.r), RealT { 0.5 } * MinmodDev(dL2.m, dR2.m), RealT { 0.5 } * MinmodDev(dL2.e, dR2.e) }) : uR;
					return AleHllc1DDev(recL, recR, wFace, gamma, 4);
				}
				return AleHllc1DDev(uL, uR, wFace, gamma, scheme);
			};

			RealT dummyP = 0;
			const State3<RealT> fL = (i == 0) ? wallFlux(dummyP) : interiorFaceFlux(i);
			const State3<RealT> fR = (i + 1 == nCells) ? Flux1D(State3<RealT> { rIn[nCells - 1], mIn[nCells - 1], eIn[nCells - 1] }, gamma) : interiorFaceFlux(i + 1);
			const State3<RealT> uNew = Scale3(Sub3(Scale3(State3<RealT> { rIn[i], mIn[i], eIn[i] }, dx), Scale3(Sub3(fR, fL), dt)), RealT { 1 } / dxNext);
			rOut[i] = uNew.r;
			mOut[i] = uNew.m;
			eOut[i] = uNew.e;
		}
	}	 // namespace

	template<typename RealT>
	void FillGhosts1D(RealT* const rho, RealT* const mom, RealT* const energy, const std::size_t nCells, const std::size_t ng, const bool periodic) noexcept
	{
		FillGhosts1DKernel<RealT><<<1, static_cast<unsigned int>(ng)>>>(rho, mom, energy, nCells, ng, periodic);
	}

	template<typename RealT>
	void ComputeWaveSpeeds1D(const RealT* const rho, const RealT* const mom, const RealT* const energy, RealT* const waveOut,
							 const std::size_t nCells, const std::size_t ng, const RealT gamma) noexcept
	{
		constexpr unsigned int block = 256;
		const unsigned int grid = static_cast<unsigned int>((nCells + block - 1) / block);
		ComputeWaveSpeeds1DKernel<RealT><<<grid, block>>>(rho, mom, energy, waveOut, nCells, ng, gamma);
	}

	template<typename RealT>
	void StepEulerSpaceTime1D(const RealT* const rIn, const RealT* const mIn, const RealT* const eIn,
							  RealT* const rOut, RealT* const mOut, RealT* const eOut,
							  const std::size_t nCells, const std::size_t ng, const RealT dx, const RealT dt, const RealT gamma, const bool isLaxWendroff) noexcept
	{
		constexpr unsigned int block = 256;
		const unsigned int grid = static_cast<unsigned int>((nCells + block - 1) / block);
		StepEulerSpaceTime1DKernel<RealT><<<grid, block>>>(rIn, mIn, eIn, rOut, mOut, eOut, nCells, ng, dt / dx, gamma, isLaxWendroff);
	}

	template<typename RealT>
	void ComputeRhs1D(const RealT* const rho, const RealT* const mom, const RealT* const energy,
					  RealT* const rhsRho, RealT* const rhsMom, RealT* const rhsEnergy,
					  const std::size_t nCells, const std::size_t ng, const RealT dx, const RealT gamma, const std::uint8_t scheme) noexcept
	{
		constexpr unsigned int block = 256;
		const unsigned int grid = static_cast<unsigned int>((nCells + block - 1) / block);
		ComputeRhs1DKernel<RealT><<<grid, block>>>(rho, mom, energy, rhsRho, rhsMom, rhsEnergy, nCells, ng, RealT { 1 } / dx, gamma, scheme);
	}

	template<typename RealT>
	void CombineStage1D(const RealT* const r0, const RealT* const m0, const RealT* const e0,
						const RealT* const r1, const RealT* const m1, const RealT* const e1,
						const RealT* const rhsR, const RealT* const rhsM, const RealT* const rhsE,
						RealT* const rOut, RealT* const mOut, RealT* const eOut,
						const RealT alpha, const RealT beta, const RealT dt, const std::size_t nCells, const std::size_t ng) noexcept
	{
		constexpr unsigned int block = 256;
		const unsigned int grid = static_cast<unsigned int>((nCells + block - 1) / block);
		CombineStage1DKernel<RealT><<<grid, block>>>(r0, m0, e0, r1, m1, e1, rhsR, rhsM, rhsE, rOut, mOut, eOut, alpha, beta, dt, nCells, ng);
	}

	template<typename RealT>
	void ExtractPrimitives1D(const RealT* const rhoIn, const RealT* const momIn, const RealT* const energyIn,
							 RealT* const rhoOut, RealT* const uOut, RealT* const pOut,
							 const std::size_t nCells, const std::size_t ng, const RealT gamma) noexcept
	{
		constexpr unsigned int block = 256;
		const unsigned int grid = static_cast<unsigned int>((nCells + block - 1) / block);
		ExtractPrimitives1DKernel<RealT><<<grid, block>>>(rhoIn, momIn, energyIn, rhoOut, uOut, pOut, nCells, ng, gamma);
		if (!la::device::cuda::Synchronize())
		{
			std::fprintf(stderr, "ExtractPrimitives1D synchronization failed\n");
			std::exit(EXIT_FAILURE);
		}
	}

	template<typename RealT>
	void StepPiston1D(const RealT* const rIn, const RealT* const mIn, const RealT* const eIn,
					  RealT* const rOut, RealT* const mOut, RealT* const eOut,
					  const std::size_t nCells, const RealT dx, const RealT dxNext, const RealT dt, const RealT up, const RealT gamma, const std::uint8_t scheme) noexcept
	{
		constexpr unsigned int block = 256;
		const unsigned int grid = static_cast<unsigned int>((nCells + block - 1) / block);
		StepPiston1DKernel<RealT><<<grid, block>>>(rIn, mIn, eIn, rOut, mOut, eOut, nCells, dx, dxNext, dt, up, gamma, scheme);
	}

	template void FillGhosts1D<float>(float*, float*, float*, std::size_t, std::size_t, bool) noexcept;
	template void FillGhosts1D<double>(double*, double*, double*, std::size_t, std::size_t, bool) noexcept;

	template void ComputeWaveSpeeds1D<float>(const float*, const float*, const float*, float*, std::size_t, std::size_t, float) noexcept;
	template void ComputeWaveSpeeds1D<double>(const double*, const double*, const double*, double*, std::size_t, std::size_t, double) noexcept;

	template void StepEulerSpaceTime1D<float>(const float*, const float*, const float*, float*, float*, float*, std::size_t, std::size_t, float, float, float, bool) noexcept;
	template void StepEulerSpaceTime1D<double>(const double*, const double*, const double*, double*, double*, double*, std::size_t, std::size_t, double, double, double, bool) noexcept;

	template void ComputeRhs1D<float>(const float*, const float*, const float*, float*, float*, float*, std::size_t, std::size_t, float, float, std::uint8_t) noexcept;
	template void ComputeRhs1D<double>(const double*, const double*, const double*, double*, double*, double*, std::size_t, std::size_t, double, double, std::uint8_t) noexcept;

	template void CombineStage1D<float>(const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, float*, float*, float*, float, float, float, std::size_t, std::size_t) noexcept;
	template void CombineStage1D<double>(const double*, const double*, const double*, const double*, const double*, const double*, const double*, const double*, const double*, double*, double*, double*, double, double, double, std::size_t, std::size_t) noexcept;

	template void ExtractPrimitives1D<float>(const float*, const float*, const float*, float*, float*, float*, std::size_t, std::size_t, float) noexcept;
	template void ExtractPrimitives1D<double>(const double*, const double*, const double*, double*, double*, double*, std::size_t, std::size_t, double) noexcept;

	template void StepPiston1D<float>(const float*, const float*, const float*, float*, float*, float*, std::size_t, float, float, float, float, float, std::uint8_t) noexcept;
	template void StepPiston1D<double>(const double*, const double*, const double*, double*, double*, double*, std::size_t, double, double, double, double, double, std::uint8_t) noexcept;
}	 // namespace socl::device::kernel
