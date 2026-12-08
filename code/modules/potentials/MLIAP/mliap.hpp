#ifndef MLIAP_HPP
#define MLIAP_HPP

#include <atom.hpp>
#include <iostream>
#include <iomanip>
#include "yaml-cpp/yaml.h"
#include "particles.hpp"
#include <torch/script.h>

class MLIAP : public Calc {
public:
    MLIAP() = default;
    explicit MLIAP(const YAML::Node& node);
    ~MLIAP() override = default;

    std::string model_path = "model.pt";
    std::string device_str = "cuda";

    void init(const particles_instance& particles) override;
    double potential(const particles_instance& particles) override;
    void force(const particles_instance& particles, type_f& f) override;

private:
    torch::Device device_{"cuda"};
    torch::jit::script::Module module_;
    int64_t N_at = 0;
    type_x::HostMirror evaluation_x_;

    double configured_cutoff_ = 0.0;
    double model_cutoff_ = 0.0;
    const Neighbor_list* graph_neighbors_ = nullptr;
    std::uint64_t graph_generation_ = 0;
    torch::Tensor edge_index_cpu_;
    torch::Tensor edge_index_;

    void update_graph(const particles_instance& particles);
    c10::impl::GenericDict evaluate(const particles_instance& particles, bool compute_forces);
};

#endif
