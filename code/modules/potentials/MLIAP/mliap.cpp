#include "mliap.hpp"
#include <cmath>
#include "global.hpp"

const std::unordered_map<std::string, int64_t> element_to_atomic = {
    {"H", 1}, {"C", 6},  {"N", 7},  {"O", 8}
};

torch::Tensor labels_to_species(const std::vector<std::string>& labels, torch::Device device) {
    std::vector<int64_t> atomic_numbers;
    atomic_numbers.reserve(labels.size());

    for (const auto& symbol : labels) {
        auto it = element_to_atomic.find(symbol);
        if (it != element_to_atomic.end()) {
            atomic_numbers.push_back(it->second);
        } else {
            throw std::runtime_error("Unknown element symbol: " + symbol);
        }
    }

    torch::Tensor species = torch::from_blob(
        atomic_numbers.data(), {static_cast<int64_t>(atomic_numbers.size())},
        torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU)
    ).clone();

    return species.to(device);
}

MLIAP::MLIAP(const YAML::Node& node) {
    if (node["model_path"]) model_path = node["model_path"].as<std::string>();
    if (node["device"]) device_str = node["device"].as<std::string>();
    if (node["cutoff"]) configured_cutoff_ = node["cutoff"].as<double>();
}

void MLIAP::init(const particles_instance& particles) {
    N_at = particles.N;
    evaluation_x_ = Kokkos::create_mirror(particles.x);
    device_ = torch::Device(device_str);
    module_ = torch::jit::load(model_path, device_);
    module_.eval();
    module_.setattr("compute_forces", false);
    module_.setattr("compute_stress", false);

    model_cutoff_ = configured_cutoff_;
    for (const char* attribute : {"cutoff", "r_max"}) {
        if (!module_.hasattr(attribute)) continue;
        auto value = module_.attr(attribute);
        model_cutoff_ = value.isTensor() ? value.toTensor().item<double>() : value.toScalar().toDouble();
        break;
    }
    if (!std::isfinite(model_cutoff_) || model_cutoff_ <= 0.0) {
        throw std::runtime_error("MLIAP requires a positive model cutoff or an explicit cutoff in its YAML configuration.");
    }
    if (!particles.neighbor_list || particles.neighbor_list->neighbor_cutoff < model_cutoff_) {
        throw std::runtime_error("MLIAP requires a neighbor-list cutoff at least as large as the model cutoff.");
    }
    graph_neighbors_ = nullptr;
    edge_index_cpu_ = torch::Tensor();
    edge_index_ = torch::Tensor();
}

void MLIAP::update_graph(const particles_instance& particles) {
    auto& neighbors = *particles.neighbor_list;
    if (edge_index_.defined() && graph_neighbors_ == &neighbors && graph_generation_ == neighbors.generation) return;

    Kokkos::deep_copy(neighbors.h_verlet_list, neighbors.verlet_list);
    Kokkos::deep_copy(neighbors.h_neighbour_count, neighbors.neighbour_count);
    Kokkos::deep_copy(neighbors.h_x_last, neighbors.x_last);

    // Keep the shared list's full skin, measured from its build positions.
    const double graph_cutoff = model_cutoff_ + std::sqrt(neighbors.skin_distance_squared);
    const double graph_cutoff_squared = graph_cutoff * graph_cutoff;
    std::vector<int64_t> row_src;
    std::vector<int64_t> row_dst;
    for (int64_t i = 0; i < N_at; ++i) {
        for (int j = 0; j < neighbors.h_neighbour_count(i); ++j) {
            int64_t neighbor = neighbors.h_verlet_list(i, j);
            double r2 = 0.0;
            for (int d = 0; d < dim_space; ++d) {
                double dx = neighbors.h_x_last(neighbor, d) - neighbors.h_x_last(i, d);
                dx -= std::round(dx / particles.L[d]) * particles.L[d];
                r2 += dx * dx;
            }
            if (r2 >= graph_cutoff_squared) continue;
            row_src.push_back(i);
            row_dst.push_back(neighbor);
            row_src.push_back(neighbor);
            row_dst.push_back(i);
        }
    }
    const int64_t n_edges = row_src.size();
    auto edge_index_cpu = torch::empty({2, n_edges}, torch::TensorOptions().dtype(torch::kInt64));
    auto edges = edge_index_cpu.accessor<int64_t, 2>();
    for (int64_t edge = 0; edge < n_edges; ++edge) {
        edges[0][edge] = row_src[edge];
        edges[1][edge] = row_dst[edge];
    }
    auto edge_index = edge_index_cpu.to(device_);
    edge_index_cpu_ = edge_index_cpu;
    edge_index_ = edge_index;
    graph_neighbors_ = &neighbors;
    graph_generation_ = neighbors.generation;
}

c10::impl::GenericDict MLIAP::evaluate(const particles_instance& particles, bool compute_forces) {
    Kokkos::deep_copy(evaluation_x_, particles.x);
    auto coordinates_cpu = torch::empty({N_at, 3}, torch::TensorOptions().dtype(torch::kFloat32));
    auto coordinates_access = coordinates_cpu.accessor<float, 2>();
    for (int64_t i = 0; i < N_at; ++i) {
        for (int d = 0; d < dim_space; ++d) coordinates_access[i][d] = static_cast<float>(evaluation_x_(i, d));
    }
    update_graph(particles);

    const int64_t n_edges = edge_index_cpu_.size(1);
    auto shifts_cpu = torch::empty({n_edges, 3}, coordinates_cpu.options());
    auto shifts_access = shifts_cpu.accessor<float, 2>();
    auto edges = edge_index_cpu_.accessor<int64_t, 2>();
    for (int64_t edge = 0; edge < n_edges; ++edge) {
        for (int d = 0; d < dim_space; ++d) {
            double dx = evaluation_x_(edges[1][edge], d) - evaluation_x_(edges[0][edge], d);
            shifts_access[edge][d] = static_cast<float>(-std::round(dx / particles.L[d]) * particles.L[d]);
        }
    }
    auto cell_cpu = torch::zeros({1, 3, 3}, coordinates_cpu.options());
    auto cell_access = cell_cpu.accessor<float, 3>();
    for (int d = 0; d < dim_space; ++d) cell_access[0][d][d] = static_cast<float>(particles.L[d]);

    std::vector<torch::jit::IValue> inputs;
    inputs.reserve(8);
    inputs.push_back(coordinates_cpu.to(device_));
    inputs.push_back(labels_to_species(particles.label_xyz, device_));
    inputs.push_back(edge_index_);
    inputs.push_back(torch::zeros({N_at}, torch::TensorOptions().dtype(torch::kInt64).device(device_)));
    inputs.push_back(shifts_cpu.to(device_));
    inputs.push_back(cell_cpu.to(device_));
    inputs.push_back(c10::IValue());
    inputs.push_back(c10::IValue());

    module_.setattr("compute_forces", compute_forces);
    auto output = module_.forward(inputs);
    if (!output.isGenericDict()) throw std::runtime_error("Expected MLIAP forward to return a dict.");
    return output.toGenericDict();
}

double MLIAP::potential(const particles_instance& particles) {
    auto output = evaluate(particles, false);
    return output.at("energy").toTensor().item<double>() * evtointernal;
}

void tensor_forces_to_kokkos(const torch::Tensor& forces_in, type_f& f) {
    torch::Tensor t = forces_in.to(torch::kCPU);
    if (t.dtype() != torch::kFloat64) t = t.to(torch::kFloat64);
    if (!t.is_contiguous()) t = t.contiguous();
    const double* src = t.data_ptr<double>();
    for (int64_t i = 0; i < f.extent(0); ++i) {
        f(i, 0) = -src[i * 3 + 0] * evtointernal;
        f(i, 1) = -src[i * 3 + 1] * evtointernal;
        f(i, 2) = -src[i * 3 + 2] * evtointernal;
    }
}

void MLIAP::force(const particles_instance& particles, type_f& f) {
    auto output = evaluate(particles, true);
    tensor_forces_to_kokkos(output.at("forces").toTensor(), f);
}
