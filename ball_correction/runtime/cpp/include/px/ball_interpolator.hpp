#pragma once

/**
 * @file ball_interpolator.hpp
 * Stateful C++ inference API for correcting intermittent t-cam ball messages.
 *
 * Integration with px-auto-framer:
 *
 * 1. Call ingest_ball() when BallMessageHandler receives an object/ball message.
 * 2. Call ingest_person_snapshot() when a person message arrives.
 * 3. At the autoframer tick, call predict() with the same process monotonic clock.
 * 4. Feed BallBelief::position_m * 1000 to the existing EntityCache as pose.root.
 *
 * Payload timestamps are deliberately not used for age. replay/source/output
 * timestamps may belong to different clocks, whereas received_at_s and now_s
 * must come from one monotonic clock in the consuming process.
 */

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace px::autoframer_ml {

struct BallObservation {
    double received_at_s = 0.0;
    std::array<float, 3> position_m{};
    std::array<float, 3> velocity_mps{};
    float confidence = 0.0F;
    std::string entity_id = "ball";
};

struct PersonObservation {
    std::string entity_id;
    std::array<float, 3> position_m{};
    float confidence = 1.0F;
};

struct BallBelief {
    double evaluated_at_s = 0.0;
    double source_received_at_s = 0.0;
    std::array<float, 3> position_m{};
    std::array<float, 3> velocity_mps{};
    // Row-major XY covariance in square metres: [xx, xy, yx, yy].
    std::array<float, 4> covariance_m2{};
    float confidence = 0.0F;
    bool observed = false;
    float age_s = 0.0F;
    std::array<float, 4> mode_probabilities{};
    std::string entity_id = "ball";
};

class BallInterpolator {
public:
    /** Load the TorchScript physics/player ball model once.
     *
     * @param model_path Path to physics_player_ball_v1.pt.
     * @param maximum_horizon_s Prediction is invalid after this age.
     * @param fresh_observation_s Samples younger than this remain anchored to
     *        the actual measurement rather than applying a learned residual.
     */
    explicit BallInterpolator(std::string model_path,
                              float maximum_horizon_s = 2.0F,
                              float fresh_observation_s = 0.05F);
    ~BallInterpolator();
    BallInterpolator(BallInterpolator&&) noexcept;
    BallInterpolator& operator=(BallInterpolator&&) noexcept;
    BallInterpolator(const BallInterpolator&) = delete;
    BallInterpolator& operator=(const BallInterpolator&) = delete;

    /// Add a real t-cam ball observation. Out-of-order samples are ignored.
    void ingest_ball(const BallObservation& observation);

    /** Replace the latest person snapshot and estimate per-ID velocity.
     * Positions outside the pitch should be filtered by the caller or the
     * upstream entity gate before this call.
     */
    void ingest_person_snapshot(double received_at_s,
                                const std::vector<PersonObservation>& persons);

    /** Evaluate the ball at now_s.
     *
     * Returns nullopt before the first ball message and after
     * maximum_horizon_s.  The method is thread-safe and CPU inference only by
     * default; move the scripted module explicitly if GPU inference is wanted.
     */
    std::optional<BallBelief> predict(double now_s) const;

    /// Clear ball/person history, for service restart or replay seek.
    void reset();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace px::autoframer_ml
