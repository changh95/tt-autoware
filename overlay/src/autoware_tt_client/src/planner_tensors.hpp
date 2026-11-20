// SPDX-License-Identifier: Apache-2.0
// The 15 raw input tensors of the diffusion-planner server (ttaw `INPUT_SCHEMA`, batch 1), used by
// tt_client_probe --synthetic and by the tests. Private header: not installed.
#ifndef PLANNER_TENSORS_HPP_
#define PLANNER_TENSORS_HPP_

#include "autoware/tt_client/npz.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace autoware::tt_client
{

struct TensorSpec
{
  const char * name;
  std::vector<std::int64_t> shape;
};

inline const std::vector<TensorSpec> & planner_input_specs()
{
  static const std::vector<TensorSpec> specs = {
    {"sampled_trajectories", {1, 321, 81, 4}},
    {"ego_agent_past", {1, 31, 4}},
    {"ego_current_state", {1, 10}},
    {"neighbor_agents_past", {1, 320, 31, 11}},
    {"static_objects", {1, 5, 10}},
    {"lanes", {1, 140, 20, 33}},
    {"lanes_speed_limit", {1, 140, 1}},
    {"route_lanes", {1, 25, 20, 33}},
    {"route_lanes_speed_limit", {1, 25, 1}},
    {"polygons", {1, 10, 40, 3}},
    {"line_strings", {1, 60, 20, 4}},
    {"goal_pose", {1, 4}},
    {"ego_shape", {1, 3}},
    {"turn_indicators", {1, 31}},
    {"delay", {1, 1}}};
  return specs;
}

/// Deterministic synthetic inputs: an ego at (0,0) heading +x at 5 m/s, no neighbours (all-zero rows), a
/// filler pattern elsewhere. `storage` owns the floats; the returned views point into it.
inline std::vector<NamedF32> make_synthetic_inputs(std::vector<std::vector<float>> & storage)
{
  const auto & specs = planner_input_specs();
  storage.clear();
  storage.reserve(specs.size());
  std::vector<NamedF32> views;
  for (const auto & s : specs) {
    storage.emplace_back(static_cast<std::size_t>(element_count(s.shape)), 0.0f);
    auto & v = storage.back();
    const std::string name = s.name;
    if (name == "ego_current_state") {
      v = {0.f, 0.f, 1.f, 0.f, 5.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    } else if (name == "goal_pose") {
      v = {50.f, 0.f, 1.f, 0.f};
    } else if (name == "ego_shape") {
      v = {2.75f, 4.8f, 1.9f};
    } else if (name == "turn_indicators") {
      std::fill(v.begin(), v.end(), 1.0f);
    } else if (name != "neighbor_agents_past" && name != "delay") {
      for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = 0.001f * static_cast<float>(i % 997);
      }
    }
    views.push_back(NamedF32{name, s.shape, v.data()});
  }
  return views;
}

}  // namespace autoware::tt_client

#endif  // PLANNER_TENSORS_HPP_
