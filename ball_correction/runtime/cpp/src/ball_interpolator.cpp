#include "px/ball_interpolator.hpp"

#include <torch/script.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace px::autoframer_ml {
namespace {

constexpr std::size_t kHistory = 12;
constexpr std::size_t kPlayers = 6;

struct PersonState {
    std::array<float, 3> position{};
    std::array<float, 3> velocity{};
    double received_at_s = 0.0;
    float confidence = 1.0F;
};

float clamp_component(float value, float limit) {
    return std::clamp(value, -limit, limit);
}

}  // namespace

class BallInterpolator::Impl {
public:
    Impl(std::string model_path, float maximum_horizon_s, float fresh_observation_s)
        : module_(torch::jit::load(std::move(model_path), torch::kCPU)),
          maximum_horizon_s_(maximum_horizon_s),
          fresh_observation_s_(fresh_observation_s) {
        if (maximum_horizon_s_ <= 0.0F) {
            throw std::invalid_argument("maximum_horizon_s must be positive");
        }
        if (fresh_observation_s_ < 0.0F) {
            throw std::invalid_argument("fresh_observation_s must be non-negative");
        }
        module_.eval();
    }

    void ingest_ball(const BallObservation& observation) {
        std::scoped_lock lock(mutex_);
        if (!balls_.empty() && observation.received_at_s < balls_.back().received_at_s) {
            return;
        }
        balls_.push_back(observation);
        while (balls_.size() > kHistory) balls_.pop_front();
    }

    void ingest_person_snapshot(double received_at_s,
                                const std::vector<PersonObservation>& persons) {
        std::scoped_lock lock(mutex_);
        std::unordered_map<std::string, PersonState> next;
        next.reserve(persons.size());
        for (const auto& person : persons) {
            if (person.entity_id.empty()) continue;
            PersonState state;
            state.position = person.position_m;
            state.received_at_s = received_at_s;
            state.confidence = person.confidence;
            if (auto previous = persons_.find(person.entity_id); previous != persons_.end()) {
                const double dt = received_at_s - previous->second.received_at_s;
                if (dt > 1e-4) {
                    for (std::size_t axis = 0; axis < 3; ++axis) {
                        state.velocity[axis] = clamp_component(
                            static_cast<float>((state.position[axis]
                                                - previous->second.position[axis]) / dt),
                            12.0F);
                    }
                }
            }
            next.emplace(person.entity_id, state);
        }
        persons_ = std::move(next);
    }

    std::optional<BallBelief> predict(double now_s) const {
        std::scoped_lock lock(mutex_);
        if (balls_.empty()) return std::nullopt;
        const BallObservation& anchor = balls_.back();
        const float age = static_cast<float>(std::max(0.0, now_s - anchor.received_at_s));
        if (age > maximum_horizon_s_) return std::nullopt;

        torch::InferenceMode inference_guard;
        auto sequence = torch::zeros({1, static_cast<long>(kHistory), 6}, torch::kFloat32);
        const std::size_t start = kHistory - balls_.size();
        auto sequence_access = sequence.accessor<float, 3>();
        for (std::size_t index = 0; index < balls_.size(); ++index) {
            const auto& sample = balls_[index];
            const std::size_t row = start + index;
            sequence_access[0][row][0] = sample.position_m[0] - anchor.position_m[0];
            sequence_access[0][row][1] = sample.position_m[1] - anchor.position_m[1];
            sequence_access[0][row][2] = sample.velocity_mps[0];
            sequence_access[0][row][3] = sample.velocity_mps[1];
            sequence_access[0][row][4] = static_cast<float>(
                sample.received_at_s - anchor.received_at_s);
            sequence_access[0][row][5] = 1.0F;
        }

        struct Candidate {
            float distance;
            const PersonState* person;
        };
        std::vector<Candidate> candidates;
        candidates.reserve(persons_.size());
        for (const auto& [id, person] : persons_) {
            (void)id;
            const float dx = person.position[0] - anchor.position_m[0];
            const float dy = person.position[1] - anchor.position_m[1];
            candidates.push_back({std::hypot(dx, dy), &person});
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& a, const Candidate& b) {
                      return a.distance < b.distance;
                  });

        auto players = torch::zeros({1, static_cast<long>(kPlayers), 7}, torch::kFloat32);
        auto player_access = players.accessor<float, 3>();
        const std::size_t selected = std::min(kPlayers, candidates.size());
        for (std::size_t row = 0; row < selected; ++row) {
            const PersonState& person = *candidates[row].person;
            const float dx = person.position[0] - anchor.position_m[0];
            const float dy = person.position[1] - anchor.position_m[1];
            const float distance = std::max(candidates[row].distance, 1e-3F);
            const float relative_vx = person.velocity[0] - anchor.velocity_mps[0];
            const float relative_vy = person.velocity[1] - anchor.velocity_mps[1];
            player_access[0][row][0] = dx;
            player_access[0][row][1] = dy;
            player_access[0][row][2] = person.velocity[0];
            player_access[0][row][3] = person.velocity[1];
            player_access[0][row][4] = distance;
            player_access[0][row][5] = (relative_vx * dx + relative_vy * dy) / distance;
            player_access[0][row][6] = 1.0F;
        }

        auto horizon = torch::tensor({{age}}, torch::kFloat32);
        auto output = module_.forward({sequence, horizon, players}).toTensor().to(torch::kCPU);
        output = output.contiguous();
        if (output.dim() != 2 || output.size(0) != 1 || output.size(1) < 9) {
            throw std::runtime_error("ball model must return [batch, >=9]");
        }
        const auto values = output.accessor<float, 2>();
        const float sx = std::max(values[0][2], 1e-3F);
        const float sy = std::max(values[0][3], 1e-3F);
        const float rho = std::clamp(values[0][4], -0.95F, 0.95F);
        const float covariance_xy = rho * sx * sy;
        const float trace = sx * sx + sy * sy;
        const float discriminant = std::sqrt(std::max(
            std::pow(sx * sx - sy * sy, 2.0F) + 4.0F * covariance_xy * covariance_xy,
            0.0F));
        const float major_sigma = std::sqrt(std::max((trace + discriminant) / 2.0F, 1e-6F));
        const float uncertainty_quality = 1.0F / (1.0F + std::pow(major_sigma / 2.0F, 2.0F));
        const float temporal_quality = std::exp(-age / 1.5F);

        BallBelief belief;
        belief.evaluated_at_s = now_s;
        belief.source_received_at_s = anchor.received_at_s;
        belief.position_m = anchor.position_m;
        if (age > fresh_observation_s_) {
            belief.position_m[0] += values[0][0];
            belief.position_m[1] += values[0][1];
        }
        belief.velocity_mps = anchor.velocity_mps;
        belief.covariance_m2 = {sx * sx, covariance_xy, covariance_xy, sy * sy};
        belief.confidence = std::clamp(anchor.confidence * uncertainty_quality * temporal_quality,
                                       0.0F, 1.0F);
        belief.observed = age <= fresh_observation_s_;
        belief.age_s = age;
        belief.mode_probabilities = {
            values[0][5], values[0][6], values[0][7], values[0][8]};
        belief.entity_id = anchor.entity_id;
        return belief;
    }

    void reset() {
        std::scoped_lock lock(mutex_);
        balls_.clear();
        persons_.clear();
    }

private:
    mutable std::mutex mutex_;
    mutable torch::jit::Module module_;
    std::deque<BallObservation> balls_;
    std::unordered_map<std::string, PersonState> persons_;
    float maximum_horizon_s_;
    float fresh_observation_s_;
};

BallInterpolator::BallInterpolator(std::string model_path, float maximum_horizon_s,
                                   float fresh_observation_s)
    : impl_(std::make_unique<Impl>(std::move(model_path), maximum_horizon_s,
                                  fresh_observation_s)) {}
BallInterpolator::~BallInterpolator() = default;
BallInterpolator::BallInterpolator(BallInterpolator&&) noexcept = default;
BallInterpolator& BallInterpolator::operator=(BallInterpolator&&) noexcept = default;
void BallInterpolator::ingest_ball(const BallObservation& observation) {
    impl_->ingest_ball(observation);
}
void BallInterpolator::ingest_person_snapshot(
    double received_at_s, const std::vector<PersonObservation>& persons) {
    impl_->ingest_person_snapshot(received_at_s, persons);
}
std::optional<BallBelief> BallInterpolator::predict(double now_s) const {
    return impl_->predict(now_s);
}
void BallInterpolator::reset() { impl_->reset(); }

}  // namespace px::autoframer_ml
