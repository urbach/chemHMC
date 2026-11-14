#include "Neighbor_list.hpp"
#include <Kokkos_Core.hpp>
#include <cmath>
#include "Input_reader.hpp"
#include "particles.hpp"
#include "global.hpp"

void Neighbor_list_cell::init_verlet_list(YAML::Node& doc, particles_instance& particles) {
    int N = particles.N;
    int max_neighbors;
    if (doc["particles"]["MaxNeighbors"]) {
        max_neighbors = check_and_assign_value<int>(doc["particles"], "MaxNeighbors");
    } else {
        max_neighbors = 50; // should be replaced by good estimate
    }

    // Set cutoff
    double coul_cutoff = 0.0;
    double lj_cutoff = 0.0;
    if (doc["coulomb"]["cutoff"]) {
        coul_cutoff = check_and_assign_value<double>(doc["coulomb"], "cutoff");
    }
    if (doc["LJ"]["cutoff"]) {
        lj_cutoff = check_and_assign_value<double>(doc["LJ"], "cutoff");
    }
    if (coul_cutoff > lj_cutoff) neighbor_cutoff = coul_cutoff;
    else neighbor_cutoff = lj_cutoff;
    // square the cutoff and add a skin distance
    neighbor_cutoff_squared = neighbor_cutoff*neighbor_cutoff*1.2;
    double skin_distance = std::sqrt(neighbor_cutoff_squared) - neighbor_cutoff;
    skin_distance_squared = skin_distance * skin_distance;
    verlet_list = Kokkos::View<int**>("verlet_list", N, max_neighbors);
    h_verlet_list = Kokkos::create_mirror_view(verlet_list);

    x_last = Kokkos::View<double*[3]>("x_last", N);
    h_x_last = Kokkos::create_mirror_view(x_last);
    disp2 = Kokkos::View<double*>("disp2", N);
    h_disp2 = Kokkos::create_mirror_view(disp2);

    Kokkos::deep_copy(h_verlet_list, 0);
    Kokkos::deep_copy(verlet_list, h_verlet_list);

    neighbour_count = Kokkos::View<int*>("neighbour_count", N);
    h_neighbour_count = Kokkos::create_mirror_view(neighbour_count);
    build(particles);
    Kokkos::deep_copy(disp2, 0.0);
}

void Neighbor_list_cell::build_verlet_list(particles_instance& particles) {
    Neighbor_list::build_verlet_list(particles);
}

void Neighbor_list_cell::build_initial_cell_list(particles_instance& particles) {
    
}
