#pragma once
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace tracking {
using Millis = std::int64_t;
using Eigen::Matrix2d;
using Eigen::Vector2d;

struct Estimate {
    Vector2d x;
    Matrix2d P;
};

// Timestamps denote the physical time of a measurement, not its time of delivery.
// The caller selects the timestamp so the no-delay ablation can use this same code.
class GateKF {
    double R_, accel_var_;
    Millis period_, last_ = -1;
    Estimate posterior_{Vector2d::Zero(), Matrix2d::Zero()};

public:
    GateKF(double pos_std, double accel_std, Millis period_ms)
        : R_(pos_std * pos_std), accel_var_(accel_std * accel_std), period_(period_ms) {
        if (!(pos_std > 0 && accel_std >= 0 && period_ > 0 &&
              std::isfinite(R_) && std::isfinite(accel_var_)))
            throw std::invalid_argument("Invalid sensor noise, process noise or period");
    }

    // Queries always start from the last corrected state. A prediction for
    // crossing time must not change the prior for the next sensor packet.
    Estimate predict(Millis target_ms) const {
        if (last_ < 0 || target_ms < last_)
            throw std::invalid_argument("Need an observation at or before the target time");
        Estimate result = posterior_;
        for (Millis left = target_ms - last_; left > 0;) {
            const Millis step = std::min(period_, left);
            const double dt = step * .001;
            Matrix2d F;
            F << 1., dt, 0., 1.;
            const Vector2d G(.5 * dt * dt, dt);
            result.x = F * result.x;
            result.P = F * result.P * F.transpose() + accel_var_ * G * G.transpose();
            left -= step;
        }
        return result;
    }

    bool update(Millis stamp_ms, double z) {
        if (stamp_ms < 0 || !std::isfinite(z))
            throw std::invalid_argument("Expected finite position and nonnegative time");
        if (stamp_ms <= last_) return false;
        if (last_ < 0) {
            posterior_.x << z, 0.;
            posterior_.P << R_, 0., 0., 4.;
        } else {
            const Estimate prior = predict(stamp_ms);
            // H = [1, 0]. One position measurement also corrects velocity.
            const double innovation = z - prior.x(0);
            const double S = prior.P(0, 0) + R_;
            const Vector2d K = prior.P.col(0) / S;
            posterior_.x = prior.x + K * innovation;
            // Joseph form: P+ = (I-KH) P- (I-KH)' + K R K'.
            Matrix2d residual = Matrix2d::Identity();
            residual.col(0) -= K;
            posterior_.P = residual * prior.P * residual.transpose() + R_ * K * K.transpose();
        }
        last_ = stamp_ms;
        return true;
    }
};
}  // namespace tracking
