#include <Eigen/Core>
#include <cmath>
#include <stdexcept>
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include "gate_kf.hpp"

// Deterministic part of a constant-velocity prediction. No measurement update.
Eigen::Vector2d predict_cv(const Eigen::Vector2d& state, double dt) {
    if (!std::isfinite(dt) || dt < 0 || !state.allFinite())
        throw std::invalid_argument("Need finite [y, vy] and nonnegative dt in seconds");
    Eigen::Matrix2d F;
    F << 1., dt, 0., 1.;
    return F * state;
}

PYBIND11_MODULE(gate_state, m) {
    namespace py = pybind11;
    using tracking::GateKF;
    using tracking::Millis;
    py::class_<GateKF>(m, "GateKF")
        .def(py::init<double, double, Millis>(), py::arg("pos_std"),
             py::arg("accel_std"), py::arg("period_ms") = 20)
        .def("update", &GateKF::update, py::arg("stamp_ms"), py::arg("z"))
        .def("predict", [](const GateKF& kf, Millis t) {
            auto estimate = kf.predict(t);
            return py::make_tuple(estimate.x, estimate.P);
        }, py::arg("target_ms"));
    m.def("predict_cv", &predict_cv, pybind11::arg("state"), pybind11::arg("dt"));
    m.attr("eigen_version") = pybind11::make_tuple(
        EIGEN_WORLD_VERSION, EIGEN_MAJOR_VERSION, EIGEN_MINOR_VERSION);
}
