#pragma once

#include <cstddef>
#include <cstdint>

#ifdef SOCL_USE_CUDA

namespace socl::device::kernel
{
	template<typename RealT>
	void FillGhosts2D(RealT* rho, RealT* momX, RealT* momY, RealT* energy,
					  std::size_t nx, std::size_t ny, std::size_t ng, std::size_t stride, bool periodic) noexcept;

	template<typename RealT>
	void ComputeRhs2D(const RealT* rho, const RealT* momX, const RealT* momY, const RealT* energy,
					  RealT* rhsRho, RealT* rhsMomX, RealT* rhsMomY, RealT* rhsEnergy,
					  RealT* fxR, RealT* fxMx, RealT* fxMy, RealT* fxE,
					  RealT* fyR, RealT* fyMx, RealT* fyMy, RealT* fyE,
					  std::size_t nx, std::size_t ny, std::size_t ng, std::size_t stride,
					  RealT dx, RealT dy, RealT gamma, std::uint8_t scheme) noexcept;

	template<typename RealT>
	void CombineStage2D(const RealT* r0, const RealT* mx0, const RealT* my0, const RealT* e0,
						const RealT* r1, const RealT* mx1, const RealT* my1, const RealT* e1,
						const RealT* rhsR, const RealT* rhsMx, const RealT* rhsMy, const RealT* rhsE,
						RealT* rOut, RealT* mxOut, RealT* myOut, RealT* eOut,
						RealT alpha, RealT beta, RealT dt,
						std::size_t nx, std::size_t ny, std::size_t ng, std::size_t stride) noexcept;

	template<typename RealT>
	void ComputeWaveSpeeds2D(const RealT* rho, const RealT* momX, const RealT* momY, const RealT* energy,
							 RealT* waveOut, std::size_t nx, std::size_t ny, std::size_t ng, std::size_t stride,
							 RealT invDx, RealT invDy, RealT gamma) noexcept;

	template<typename RealT>
	void CopyInteriorToColMajorMatrix2D(const RealT* src, RealT* dstMat,
										std::size_t nx, std::size_t ny, std::size_t ng, std::size_t stride,
										std::size_t ldMat) noexcept;

	template<typename RealT>
	void CopyInteriorVelocityToColMajorMatrices2D(const RealT* rho, const RealT* momX, const RealT* momY,
												  RealT* dstU, RealT* dstV,
												  std::size_t nx, std::size_t ny, std::size_t ng, std::size_t stride,
												  std::size_t ldMat) noexcept;

	template<typename RealT>
	void ApplyObstacle2D(RealT* rho, RealT* momX, RealT* momY, RealT* energy,
						 std::size_t nx, std::size_t ny, std::size_t ng, std::size_t stride,
						 RealT xMin, RealT yMin, RealT dx, RealT dy, RealT gamma,
						 std::uint8_t shape, RealT cx, RealT cy, RealT radius, RealT vx, RealT vy) noexcept;

	template<typename RealT>
	void MaskObstacleVis2D(RealT* rhoVis, RealT* uVis, RealT* vVis, bool maskVelocity,
						   std::size_t nx, std::size_t ny, std::size_t ldMat,
						   RealT xMin, RealT yMin, RealT dx, RealT dy,
						   std::uint8_t shape, RealT cx, RealT cy, RealT radius) noexcept;

	// ---- 1D Euler & Moving Piston Device Kernels ----
	template<typename RealT>
	void FillGhosts1D(RealT* rho, RealT* mom, RealT* energy, std::size_t nCells, std::size_t ng, bool periodic) noexcept;

	template<typename RealT>
	void ComputeWaveSpeeds1D(const RealT* rho, const RealT* mom, const RealT* energy, RealT* waveOut,
							 std::size_t nCells, std::size_t ng, RealT gamma) noexcept;

	template<typename RealT>
	void StepEulerSpaceTime1D(const RealT* rIn, const RealT* mIn, const RealT* eIn,
							  RealT* rOut, RealT* mOut, RealT* eOut,
							  std::size_t nCells, std::size_t ng, RealT dx, RealT dt, RealT gamma, bool isLaxWendroff) noexcept;

	template<typename RealT>
	void ComputeRhs1D(const RealT* rho, const RealT* mom, const RealT* energy,
					  RealT* rhsRho, RealT* rhsMom, RealT* rhsEnergy,
					  std::size_t nCells, std::size_t ng, RealT dx, RealT gamma, std::uint8_t scheme) noexcept;

	template<typename RealT>
	void CombineStage1D(const RealT* r0, const RealT* m0, const RealT* e0,
						const RealT* r1, const RealT* m1, const RealT* e1,
						const RealT* rhsR, const RealT* rhsM, const RealT* rhsE,
						RealT* rOut, RealT* mOut, RealT* eOut,
						RealT alpha, RealT beta, RealT dt, std::size_t nCells, std::size_t ng) noexcept;

	template<typename RealT>
	void ExtractPrimitives1D(const RealT* rhoIn, const RealT* momIn, const RealT* energyIn,
							 RealT* rhoOut, RealT* uOut, RealT* pOut,
							 std::size_t nCells, std::size_t ng, RealT gamma) noexcept;

	template<typename RealT>
	void StepPiston1D(const RealT* rIn, const RealT* mIn, const RealT* eIn,
					  RealT* rOut, RealT* mOut, RealT* eOut,
					  std::size_t nCells, RealT dx, RealT dxNext, RealT dt, RealT up, RealT gamma, std::uint8_t scheme = 5) noexcept;

	extern template void FillGhosts1D<float>(float*, float*, float*, std::size_t, std::size_t, bool) noexcept;
	extern template void FillGhosts1D<double>(double*, double*, double*, std::size_t, std::size_t, bool) noexcept;

	extern template void ComputeWaveSpeeds1D<float>(const float*, const float*, const float*, float*, std::size_t, std::size_t, float) noexcept;
	extern template void ComputeWaveSpeeds1D<double>(const double*, const double*, const double*, double*, std::size_t, std::size_t, double) noexcept;

	extern template void StepEulerSpaceTime1D<float>(const float*, const float*, const float*, float*, float*, float*, std::size_t, std::size_t, float, float, float, bool) noexcept;
	extern template void StepEulerSpaceTime1D<double>(const double*, const double*, const double*, double*, double*, double*, std::size_t, std::size_t, double, double, double, bool) noexcept;

	extern template void ComputeRhs1D<float>(const float*, const float*, const float*, float*, float*, float*, std::size_t, std::size_t, float, float, std::uint8_t) noexcept;
	extern template void ComputeRhs1D<double>(const double*, const double*, const double*, double*, double*, double*, std::size_t, std::size_t, double, double, std::uint8_t) noexcept;

	extern template void CombineStage1D<float>(const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, float*, float*, float*, float, float, float, std::size_t, std::size_t) noexcept;
	extern template void CombineStage1D<double>(const double*, const double*, const double*, const double*, const double*, const double*, const double*, const double*, const double*, double*, double*, double*, double, double, double, std::size_t, std::size_t) noexcept;

	extern template void ExtractPrimitives1D<float>(const float*, const float*, const float*, float*, float*, float*, std::size_t, std::size_t, float) noexcept;
	extern template void ExtractPrimitives1D<double>(const double*, const double*, const double*, double*, double*, double*, std::size_t, std::size_t, double) noexcept;

	extern template void StepPiston1D<float>(const float*, const float*, const float*, float*, float*, float*, std::size_t, float, float, float, float, float, std::uint8_t) noexcept;
	extern template void StepPiston1D<double>(const double*, const double*, const double*, double*, double*, double*, std::size_t, double, double, double, double, double, std::uint8_t) noexcept;

	extern template void FillGhosts2D<float>(float*, float*, float*, float*, std::size_t, std::size_t, std::size_t, std::size_t, bool) noexcept;
	extern template void FillGhosts2D<double>(double*, double*, double*, double*, std::size_t, std::size_t, std::size_t, std::size_t, bool) noexcept;

	extern template void ComputeRhs2D<float>(const float*, const float*, const float*, const float*, float*, float*, float*, float*, float*, float*, float*, float*, float*, float*, float*, float*, std::size_t, std::size_t, std::size_t, std::size_t, float, float, float, std::uint8_t) noexcept;
	extern template void ComputeRhs2D<double>(const double*, const double*, const double*, const double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, double*, std::size_t, std::size_t, std::size_t, std::size_t, double, double, double, std::uint8_t) noexcept;

	extern template void CombineStage2D<float>(const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, float*, float*, float*, float*, float, float, float, std::size_t, std::size_t, std::size_t, std::size_t) noexcept;
	extern template void CombineStage2D<double>(const double*, const double*, const double*, const double*, const double*, const double*, const double*, const double*, const double*, const double*, const double*, const double*, double*, double*, double*, double*, double, double, double, std::size_t, std::size_t, std::size_t, std::size_t) noexcept;

	extern template void ComputeWaveSpeeds2D<float>(const float*, const float*, const float*, const float*, float*, std::size_t, std::size_t, std::size_t, std::size_t, float, float, float) noexcept;
	extern template void ComputeWaveSpeeds2D<double>(const double*, const double*, const double*, const double*, double*, std::size_t, std::size_t, std::size_t, std::size_t, double, double, double) noexcept;

	extern template void CopyInteriorToColMajorMatrix2D<float>(const float*, float*, std::size_t, std::size_t, std::size_t, std::size_t, std::size_t) noexcept;
	extern template void CopyInteriorToColMajorMatrix2D<double>(const double*, double*, std::size_t, std::size_t, std::size_t, std::size_t, std::size_t) noexcept;

	extern template void CopyInteriorVelocityToColMajorMatrices2D<float>(const float*, const float*, const float*, float*, float*, std::size_t, std::size_t, std::size_t, std::size_t, std::size_t) noexcept;
	extern template void CopyInteriorVelocityToColMajorMatrices2D<double>(const double*, const double*, const double*, double*, double*, std::size_t, std::size_t, std::size_t, std::size_t, std::size_t) noexcept;

	extern template void ApplyObstacle2D<float>(float*, float*, float*, float*, std::size_t, std::size_t, std::size_t, std::size_t, float, float, float, float, float, std::uint8_t, float, float, float, float, float) noexcept;
	extern template void ApplyObstacle2D<double>(double*, double*, double*, double*, std::size_t, std::size_t, std::size_t, std::size_t, double, double, double, double, double, std::uint8_t, double, double, double, double, double) noexcept;

	extern template void MaskObstacleVis2D<float>(float*, float*, float*, bool, std::size_t, std::size_t, std::size_t, float, float, float, float, std::uint8_t, float, float, float) noexcept;
	extern template void MaskObstacleVis2D<double>(double*, double*, double*, bool, std::size_t, std::size_t, std::size_t, double, double, double, double, std::uint8_t, double, double, double) noexcept;
}	 // namespace socl::device::kernel

#endif
