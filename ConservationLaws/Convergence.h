#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <vector>

namespace socl
{
	template<std::floating_point RealT = double>
	struct ErrorNorms
	{
		RealT l1 {};
		RealT l2 {};
		RealT linf {};
	};

	template<std::floating_point RealT = double>
	struct ConvergenceRow
	{
		std::size_t n {};
		RealT h {};
		ErrorNorms<RealT> errors {};
		RealT orderL1 {};
		RealT orderL2 {};
		RealT orderLinf {};
	};

	template<std::floating_point RealT = double>
	struct RegressionFit
	{
		RealT slope {};
		RealT r2 {};
	};

	template<std::floating_point RealT>
	[[nodiscard]] inline ErrorNorms<RealT> ComputeErrorNorms1D(const std::vector<RealT>& num, const std::vector<RealT>& exact, const RealT dx) noexcept
	{
		if (num.empty() || num.size() != exact.size())
			return {};

		RealT sum1 {};
		RealT sum2 {};
		RealT maxErr {};
		for (std::size_t i = 0; i < num.size(); ++i)
		{
			const RealT e = std::abs(num[i] - exact[i]);
			sum1 += e;
			sum2 += e * e;
			maxErr = std::max(maxErr, e);
		}
		return ErrorNorms<RealT> {
			.l1 = sum1 * dx,
			.l2 = std::sqrt(sum2 * dx),
			.linf = maxErr,
		};
	}

	template<std::floating_point RealT>
	[[nodiscard]] inline ErrorNorms<RealT> ComputeErrorNorms2D(const std::vector<RealT>& num, const std::vector<RealT>& exact, const RealT cellArea) noexcept
	{
		if (num.empty() || num.size() != exact.size())
			return {};

		RealT sum1 {};
		RealT sum2 {};
		RealT maxErr {};
		for (std::size_t i = 0; i < num.size(); ++i)
		{
			const RealT e = std::abs(num[i] - exact[i]);
			sum1 += e;
			sum2 += e * e;
			maxErr = std::max(maxErr, e);
		}
		return ErrorNorms<RealT> {
			.l1 = sum1 * cellArea,
			.l2 = std::sqrt(sum2 * cellArea),
			.linf = maxErr,
		};
	}

	template<std::floating_point RealT>
	[[nodiscard]] inline std::vector<ConvergenceRow<RealT>> BuildConvergenceTable(const std::vector<std::size_t>& resolutions,
																				  const std::vector<RealT>& spacings,
																				  const std::vector<ErrorNorms<RealT>>& errors)
	{
		std::vector<ConvergenceRow<RealT>> rows;
		rows.reserve(resolutions.size());
		for (std::size_t k = 0; k < resolutions.size(); ++k)
		{
			ConvergenceRow<RealT> row {
				.n = resolutions[k],
				.h = spacings[k],
				.errors = errors[k],
			};
			if (k > 0)
			{
				const RealT logH = std::log(spacings[k - 1] / spacings[k]);
				if (logH > RealT { 0 })
				{
					if (errors[k].l1 > RealT { 0 } && errors[k - 1].l1 > RealT { 0 })
						row.orderL1 = std::log(errors[k - 1].l1 / errors[k].l1) / logH;
					if (errors[k].l2 > RealT { 0 } && errors[k - 1].l2 > RealT { 0 })
						row.orderL2 = std::log(errors[k - 1].l2 / errors[k].l2) / logH;
					if (errors[k].linf > RealT { 0 } && errors[k - 1].linf > RealT { 0 })
						row.orderLinf = std::log(errors[k - 1].linf / errors[k].linf) / logH;
				}
			}
			rows.push_back(row);
		}
		return rows;
	}

	template<std::floating_point RealT>
	[[nodiscard]] inline RegressionFit<RealT> FitLogLogSlope(const std::vector<RealT>& hValues, const std::vector<RealT>& errValues) noexcept
	{
		const std::size_t n = std::min(hValues.size(), errValues.size());
		if (n < 2)
			return {};

		RealT sumX {};
		RealT sumY {};
		std::size_t validCount = 0;
		for (std::size_t i = 0; i < n; ++i)
		{
			if (hValues[i] > RealT { 0 } && errValues[i] > RealT { 0 })
			{
				sumX += std::log2(hValues[i]);
				sumY += std::log2(errValues[i]);
				++validCount;
			}
		}
		if (validCount < 2)
			return {};

		const RealT meanX = sumX / static_cast<RealT>(validCount);
		const RealT meanY = sumY / static_cast<RealT>(validCount);

		RealT sxx {};
		RealT syy {};
		RealT sxy {};
		for (std::size_t i = 0; i < n; ++i)
		{
			if (hValues[i] > RealT { 0 } && errValues[i] > RealT { 0 })
			{
				const RealT dx = std::log2(hValues[i]) - meanX;
				const RealT dy = std::log2(errValues[i]) - meanY;
				sxx += dx * dx;
				syy += dy * dy;
				sxy += dx * dy;
			}
		}
		if (sxx <= RealT { 0 })
			return {};

		const RealT slope = sxy / sxx;
		const RealT r2 = (syy > RealT { 0 }) ? (sxy * sxy) / (sxx * syy) : RealT { 1 };
		return { .slope = slope, .r2 = r2 };
	}
}	 // namespace socl
