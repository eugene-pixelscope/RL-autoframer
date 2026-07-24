#include "px/ball_interpolator.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace px::autoframer_ml;

PYBIND11_MODULE(_ball_interpolator, module) {
    module.doc() = R"doc(
C++ t-cam ball interpolation runtime.

The binding executes the exact same C++ state machine and TorchScript model
used by the future px-auto-framer integration. All world coordinates are metres
inside this API; convert MQ pose.root millimetres before ingesting.
)doc";

    py::class_<BallObservation>(module, "BallObservation")
        .def(py::init<>())
        .def_readwrite("received_at_s", &BallObservation::received_at_s)
        .def_readwrite("position_m", &BallObservation::position_m)
        .def_readwrite("velocity_mps", &BallObservation::velocity_mps)
        .def_readwrite("confidence", &BallObservation::confidence)
        .def_readwrite("entity_id", &BallObservation::entity_id);

    py::class_<PersonObservation>(module, "PersonObservation")
        .def(py::init<>())
        .def_readwrite("entity_id", &PersonObservation::entity_id)
        .def_readwrite("position_m", &PersonObservation::position_m)
        .def_readwrite("confidence", &PersonObservation::confidence);

    py::class_<BallBelief>(module, "BallBelief")
        .def_readonly("evaluated_at_s", &BallBelief::evaluated_at_s)
        .def_readonly("source_received_at_s", &BallBelief::source_received_at_s)
        .def_readonly("position_m", &BallBelief::position_m)
        .def_readonly("velocity_mps", &BallBelief::velocity_mps)
        .def_readonly("covariance_m2", &BallBelief::covariance_m2)
        .def_readonly("confidence", &BallBelief::confidence)
        .def_readonly("observed", &BallBelief::observed)
        .def_readonly("age_s", &BallBelief::age_s)
        .def_readonly("mode_probabilities", &BallBelief::mode_probabilities)
        .def_readonly("entity_id", &BallBelief::entity_id);

    py::class_<BallInterpolator>(module, "BallInterpolator", R"doc(
Stateful interpolator intended to sit before px-auto-framer EntityCache.

Use one instance for a match stream. Call ingest_ball() and
ingest_person_snapshot() from the MQ receive path, then predict() at each camera
worker tick. All calls must use timestamps from the same monotonic clock.
)doc")
        .def(py::init<std::string, float, float>(), py::arg("model_path"),
             py::arg("maximum_horizon_s") = 2.0F,
             py::arg("fresh_observation_s") = 0.05F)
        .def("ingest_ball", &BallInterpolator::ingest_ball)
        .def("ingest_person_snapshot", &BallInterpolator::ingest_person_snapshot)
        .def("predict", &BallInterpolator::predict)
        .def("reset", &BallInterpolator::reset);
}
